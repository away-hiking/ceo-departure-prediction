"""Module 6: Claude writes the narrative for each row from processed/narrative_inputs/ (OpenRouter Batch API).

Inputs come from src/narrative_inputs.py (factors picked by code, facts table, masked or unmasked filing
excerpts). One request per row. Code then checks each answer:
  - every quote appears word for word in the text sent (same check as Modules 3-4);
  - every cited source label appears in the text sent;
  - every number in an item's text appears in the facts table or in that item's quote
    (the bottom line's numbers in the facts table);
  - order and count of factors match the facts table; word count.

Modes (no API call unless --submit):
  --estimate             tokens and cost for the chosen rows, for each model
  --submit               send the chosen rows as one batch, wait, save, log spend
  --collect BATCH_ID     fetch a batch submitted earlier
Rows: --sample (4 fixed rows: 2 today, 2 historical), --rows C0002:2026 ..., or --all (every row in
processed/narrative_rows.csv). Model: --model haiku|sonnet|opus (default sonnet).

Writes processed/narratives.csv (one line per row and model) and logs spend in processed/api_spend.csv.
A submit is refused if spend so far plus its worst case would pass the cap.
Usage: .venv/Scripts/python.exe -m src.write_narratives --run full --sample --estimate

Full run (--source full, the default; Dec 6): reads full_narrative_rows.csv and full_narrative_inputs/ (built by
src.narrative_inputs), writes full_narratives.csv, logs spend in full_api_spend.csv against the $90 full-run cap.
--provider anthropic (default for the full run; the OpenRouter keys hit their budgets Dec 4) sends a Message Batch
through ANTHROPIC_API_KEY. --key-budget refuses a submit if the Anthropic key's total logged spend (spend lines
labeled "-anthropic") plus the batch's worst case would pass it (user, Dec 5: $35 on that key).
--sample in the full run picks 4 rows: 2 of today's (highest and median AI estimate) and 2 past cases.
Usage: .venv/Scripts/python.exe -m src.write_narratives --run full --sample --submit --key-budget 35
"""
import argparse
import json
import re
import time
from datetime import datetime

import pandas as pd
import requests

import src.classify_departures as cd
from src.classify_departures import API, TERMINAL, headers, spent, verify
from src.extract_ai_features import CHARS_PER_TOKEN, MODELS, file_lock
from src.paths import PROJECT_ROOT, run_paths

MAX_TOKENS = 3000             # full-run sample (Dec 6): 1,068-1,375 output tokens incl. thinking
EXPECTED_OUT = 1300           # full-run sample mean, rounded up
CHUNK = 100                   # requests per Anthropic batch; the key budget is checked before each
EFFORT = "medium"
PROMPT = (PROJECT_ROOT / "src" / "prompts" / "narrative.md").read_text(encoding="utf-8")
MASKED_NOTE = ("\n\nThis company's names, tickers, brands, CEO and calendar years are masked ([Company], [CEO], "
               "[Brand A], [FY], [FY-1]...). Keep the masks exactly as written. Do not try to identify the "
               "company or say anything about what happened after the prediction date.")
TODAY_NOTE = "\n\nUse the company's and the CEO's names as given in the documents."
SAMPLE = ["C0002:2026", "C0021:2026", "C0015:2024", "C0012:2025"]   # trial; see the Module 6 log entry
FULL = True                    # set from --source
PROVIDER = "anthropic"
ANTHROPIC_IDS = {"haiku": "claude-haiku-5-5", "sonnet": "claude-sonnet-5-5", "opus": "claude-opus-5-5"}


def fname(name):
    return f"full_{name}" if FULL else name


def full_sample(rows):
    t = rows[rows.status.eq("open")].sort_values("p_ai")
    h = rows[rows.status.ne("open")].sort_values("label")
    return [t.iloc[-1], t.iloc[len(t) // 2], h.iloc[0], h.iloc[-1]]       # top, median; one stay, one departure

ITEM = {"type": "object", "properties": {"text": {"type": "string"}, "source": {"type": "string"},
                                          "quote": {"type": "string"}, "source_2": {"type": "string"},
                                          "quote_2": {"type": "string"}},    # second quote: user decision, Dec 1
        "required": ["text", "source", "quote", "source_2", "quote_2"], "additionalProperties": False}
SCHEMA = {"type": "object", "properties": {
    "bottom_line": {"type": "string"},
    "raises": {"type": "array", "items": ITEM}, "lowers": {"type": "array", "items": ITEM},
    "watch": {"type": "array", "items": ITEM}},
    "required": ["bottom_line", "raises", "lowers", "watch"], "additionalProperties": False}


def pick(P, a):
    rows = pd.read_csv(P / fname("narrative_rows.csv"))
    if a.sample and FULL:
        keys = [f"{r.company_id}:{r.year}" for r in full_sample(rows)]
    else:
        keys = SAMPLE if a.sample else a.rows if a.rows else [f"{c}:{y}" for c, y in zip(rows.company_id, rows.year)]
    key = rows.company_id + ":" + rows.year.astype(str)
    missing = set(keys) - set(key)
    if missing:
        raise SystemExit(f"Not built yet (run src.narrative_inputs): {sorted(missing)}")
    return rows[key.isin(keys)]


def build(P, rows, model):
    out = []
    for r in rows.itertuples():
        text = (P / fname("narrative_inputs") / f"{r.company_id}_{r.year}.txt").read_text(encoding="utf-8")
        out.append({"id": f"{r.company_id}_{r.year}_N_{model}", "company_id": r.company_id, "year": r.year,
                    "masked": bool(r.masked), "text": text,
                    "system": PROMPT + (MASKED_NOTE if r.masked else TODAY_NOTE)})
    return out


def estimate(inputs, model):
    _, pin, pout = MODELS[model]
    tin = sum(len(i["system"]) + len(i["text"]) + 800 for i in inputs) / CHARS_PER_TOKEN   # +800: schema
    return tin, tin * pin + EXPECTED_OUT * len(inputs) * pout, tin * pin + MAX_TOKENS * len(inputs) * pout


def body(i):
    return {"max_tokens": MAX_TOKENS, "system": i["system"], "thinking": {"type": "adaptive"},
            "output_config": {"effort": EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}},
            "messages": [{"role": "user", "content": i["text"]}]}


NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def numbers(s):
    return {n.replace(",", "").rstrip(".") for n in NUM.findall(s or "")}


def facts_lines(text, header):
    block = text.split("=== SOURCE GROUP A")[0]
    part = block.split(header)[1] if header in block else ""
    return [ln for ln in part.split("\n\n")[0].splitlines() if ln.startswith("- ") and "none above" not in ln]


def check(ans, text):
    facts = text.split("=== SOURCE GROUP A")[0]
    fnums = numbers(facts)
    problems, nq, ok = [], 0, 0
    for n in numbers(ans["bottom_line"]) - fnums:
        problems.append(f"bottom line number {n} not in facts")
    for part in ("raises", "lowers", "watch"):
        for k, it in enumerate(ans[part], 1):
            pairs = [(it["source"], it["quote"])]
            if (it.get("quote_2") or "").strip() or (it.get("source_2") or "").strip():
                pairs.append((it.get("source_2") or "", it.get("quote_2") or ""))
            for j, (srcl, q) in enumerate(pairs, 1):
                q, tag = q.strip(), f"{part} {k}" + (f" quote {j}" if j > 1 else "")
                if srcl.strip().upper() == "FACTS TABLE":
                    continue
                nq += 1
                seg = excerpt(text, srcl)
                if seg is not None and verify(q, seg):
                    ok += 1
                elif not verify(q, text):
                    problems.append(f"{tag}: quote not found")
                elif seg is None:
                    problems.append(f"{tag}: source label not found (quote is in the documents)")
                else:
                    problems.append(f"{tag}: quote found, but not in the cited source")
            q = " ".join(p[1] for p in pairs)
            for n in numbers(it["text"]) - fnums - numbers(q):
                problems.append(f"{part} {k}: number {n} not in facts or quote")
    for part, header in (("raises", "RAISE THE ESTIMATE"), ("lowers", "LOWER THE ESTIMATE")):
        want = len(facts_lines(text, header))
        if len(ans[part]) != want:
            problems.append(f"{part}: {len(ans[part])} items for {want} factors")
    words = len(" ".join([ans["bottom_line"]] + [it["text"] for p in ("raises", "lowers", "watch")
                                                 for it in ans[p]]).split())
    if words > MAX_WORDS:
        problems.append(f"{words} words (limit {MAX_WORDS})")
    return nq, ok, problems


MAX_WORDS = 280          # prompt asks for about 250, excluding quotes and source labels (user decision, Dec 1)
NEXT_LABEL = re.compile(r"\n\n\[|\|\| \[|\n--- |\n=== ")


def excerpt(text, label):
    """The excerpt a source label points to: from the label to the next label. None if the label, with
    brackets and dashes removed, does not appear exactly in the text."""
    lab = re.sub(r"^[\[\-=\s]+|[\]\-=\s]+$", "", label.strip()).lower()
    pos = text.lower().find(lab) if lab else -1
    if pos < 0:
        return None
    nxt = NEXT_LABEL.search(text, pos + len(lab))
    return text[pos:nxt.start() if nxt else len(text)]


def assemble(ans):
    src = lambda x: x["source"] + (f"; {x['source_2']}" if (x.get("source_2") or "").strip() else "")
    sec = lambda title, items: f"{title}\n" + "\n".join(f"- {x['text']} [{src(x)}]" for x in items) \
        if items else f"{title}\n- None stood out."
    return "\n\n".join([ans["bottom_line"], sec("What raises the risk", ans["raises"]),
                        sec("What lowers the risk", ans["lowers"]), sec("What to watch", ans["watch"])])


def submit(P, inputs, model, label):
    _, expected, worst = estimate(inputs, model)
    if spent_p(P) + worst > cd.cap():
        raise SystemExit(f"Refused: spent ${spent_p(P):.2f} + worst case ${worst:.2f} > cap ${cd.cap():.2f}")
    payload = {"endpoint": "/v1/messages", "model": MODELS[model][0], "completion_window": "24h",
               "requests": [{"custom_id": i["id"], "body": body(i)} for i in inputs]}   # "requests" last
    r = requests.post(f"{API}/batches", headers=headers(), json=payload, timeout=300)
    if r.status_code >= 400:
        raise SystemExit(f"Batch refused ({r.status_code}): {r.text[:500]}")
    batch_id = r.json()["id"]
    f = P / fname("api_batches.csv")
    pd.DataFrame([{"time": datetime.now().isoformat(timespec="seconds"), "label": label, "batch": batch_id,
                   "requests": len(inputs), "accessions": " ".join(i["id"] for i in inputs)}]
                 ).to_csv(f, mode="a", header=not f.exists(), index=False)
    print(f"Batch {batch_id}: {len(inputs)} requests, expected ${expected:.2f}, worst ${worst:.2f}. Waiting...",
          flush=True)
    return collect(P, batch_id, inputs, model, label)


def spent_p(P):
    return spent(type("p", (), {"processed": P}))


def collect(P, batch_id, inputs, model, label):
    while True:
        try:
            r = requests.get(f"{API}/batches/{batch_id}", headers=headers(), timeout=60)
            b = r.json() if r.ok else {}
        except requests.RequestException as e:      # a network blip shouldn't lose a submitted batch
            print(f"status check failed, retrying: {type(e).__name__}", flush=True)
            b = {}
        if b.get("status") in TERMINAL:
            break
        time.sleep(30)
    print(f"Batch {batch_id}: {b['status']}, counts {b.get('request_counts')}", flush=True)
    res_all, cursor = [], None
    while True:
        params = {"limit": 500, **({"cursor": cursor} if cursor else {})}
        page = requests.get(f"{API}/batches/{batch_id}/results", headers=headers(), params=params,
                            timeout=120).json()
        res_all += page["data"]
        if not page.get("has_more"):
            break
        cursor = page["next_cursor"]
    return save(P, batch_id, res_all, inputs, model, label, (b.get("usage") or {}).get("cost"))


def key_spent(P):
    f = P / fname("api_spend.csv")
    if not f.exists():
        return 0.0
    s = pd.read_csv(f)
    return float(s[s.label.astype(str).str.contains("anthropic")].cost_usd.sum())


def anthropic_client():
    import anthropic
    from dotenv import dotenv_values
    key = dotenv_values(PROJECT_ROOT / ".env").get("ANTHROPIC_API_KEY")
    if not key or not key.startswith("sk-ant-"):
        raise SystemExit("No Anthropic key in .env (ANTHROPIC_API_KEY=sk-ant-...)")
    return anthropic.Anthropic(api_key=key)


def anthropic_submit(P, inputs, model, label, key_budget):
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    _, expected, worst = estimate(inputs, model)
    if spent_p(P) + worst > cd.cap():
        raise SystemExit(f"Refused: spent ${spent_p(P):.2f} + worst case ${worst:.2f} > cap ${cd.cap():.2f}")
    if key_budget is None:
        raise SystemExit("--key-budget is required with the Anthropic key (user: $35)")
    print(f"Run: {len(inputs)} requests, expected ${expected:.2f}, worst ${worst:.2f}", flush=True)
    for k in range(0, len(inputs), CHUNK):           # one batch at a time, each checked against the key budget
        part = inputs[k:k + CHUNK]
        _, part_exp, part_worst = estimate(part, model)
        if key_spent(P) + part_worst > key_budget:
            raise SystemExit(f"Stopped before batch {k // CHUNK + 1}: Anthropic key spent ${key_spent(P):.2f} + worst "
                             f"case ${part_worst:.2f} > key budget ${key_budget:.2f}. Rerun to resume.")
        reqs = [Request(custom_id=i["id"], params=MessageCreateParamsNonStreaming(model=ANTHROPIC_IDS[model],
                                                                                  **body(i))) for i in part]
        b = anthropic_client().messages.batches.create(requests=reqs)
        f = P / fname("api_batches.csv")
        pd.DataFrame([{"time": datetime.now().isoformat(timespec="seconds"), "label": f"{label}-anthropic",
                       "batch": b.id, "requests": len(part), "accessions": " ".join(i["id"] for i in part)}]
                     ).to_csv(f, mode="a", header=not f.exists(), index=False)
        print(f"Batch {b.id} (anthropic {model}): {len(part)} requests ({k + len(part)}/{len(inputs)}), expected "
              f"${part_exp:.2f}, worst ${part_worst:.2f}. Waiting...", flush=True)
        anthropic_collect(P, b.id, part, model, label)


def anthropic_collect(P, batch_id, inputs, model, label):
    client = anthropic_client()
    while True:
        b = client.messages.batches.retrieve(batch_id)
        if b.processing_status == "ended":
            break
        time.sleep(30)
    print(f"Batch {batch_id}: ended, counts {b.request_counts.to_dict()}", flush=True)
    res_all = []
    for r in client.messages.batches.results(batch_id):
        if r.result.type == "succeeded":
            res_all.append({"custom_id": r.custom_id,
                            "response": {"status_code": 200, "body": r.result.message.to_dict()}})
        else:
            err = getattr(getattr(r.result, "error", None), "error", None)
            res_all.append({"custom_id": r.custom_id,
                            "error": {"message": f"{r.result.type}: {getattr(err, 'message', '')}"}})
    return save(P, batch_id, res_all, inputs, model, label + "-anthropic", None)


def save(P, batch_id, res_all, inputs, model, label, reported):
    keep = P / "api_results"
    keep.mkdir(exist_ok=True)
    (keep / f"{batch_id}.jsonl").write_text("\n".join(json.dumps(x) for x in res_all), encoding="utf-8")
    by_id = {i["id"]: i for i in inputs}
    rows, tin, tout = [], 0, 0
    for res in res_all:
        i = by_id[res["custom_id"]]
        base = {"company_id": i["company_id"], "year": i["year"], "model": model, "masked": i["masked"],
                "batch": batch_id}
        if res.get("error") or res["response"]["status_code"] != 200:
            rows.append({**base, "status": f"error:{(res.get('error') or {}).get('message', '')[:200]}"})
            continue
        msg = res["response"]["body"]
        u = msg.get("usage", {})
        tin, tout = tin + u.get("input_tokens", 0), tout + u.get("output_tokens", 0)
        text = next((c["text"] for c in msg["content"] if c["type"] == "text"), "")
        if msg.get("stop_reason") != "end_turn" or not text:
            rows.append({**base, "status": f"stop:{msg.get('stop_reason')}"})
            continue
        try:
            ans = json.loads(text)
        except json.JSONDecodeError:
            rows.append({**base, "status": "bad_json"})
            continue
        nq, ok, problems = check(ans, i["text"])
        narrative = assemble(ans)
        rows.append({**base, "status": "ok", "words": len(narrative.split()), "quotes": nq, "quotes_ok": ok,
                     "problems": " | ".join(problems), "narrative": narrative, "answer_json": json.dumps(ans),
                     "output_tokens": u.get("output_tokens")})
    _, pin, pout = MODELS[model]
    c = float(reported) if reported is not None else tin * pin + tout * pout
    with file_lock(P / "ai_features.lock"):
        f = P / fname("api_spend.csv")
        pd.DataFrame([{"time": datetime.now().isoformat(timespec="seconds"), "step": "write_narratives",
                       "label": label, "batch": batch_id, "requests": len(inputs), "input_tokens": tin,
                       "output_tokens": tout, "cost_usd": round(c, 4),
                       "cost_source": "openrouter" if reported is not None else "computed"}]
                     ).to_csv(f, mode="a", header=not f.exists(), index=False)
        new = pd.DataFrame(rows)
        out = P / fname("narratives.csv")
        if out.exists():
            old = pd.read_csv(out)
            key = lambda d: d.company_id + "_" + d.year.astype(str) + "_" + d.model
            new = pd.concat([old[~key(old).isin(set(key(new)))], new])
        new.to_csv(out, index=False)
    print(f"{len(res_all)} results, {tin:,} input / {tout:,} output tokens, ${c:.4f}; "
          f"total spent ${spent_p(P):.2f}")
    print(pd.DataFrame(rows).drop(columns=["narrative", "answer_json"], errors="ignore").to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", default="sonnet", choices=list(MODELS))
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--rows", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--collect")
    ap.add_argument("--label", default="")
    ap.add_argument("--source", choices=["full", "trial"], default="full")
    ap.add_argument("--provider", choices=["anthropic", "openrouter"])
    ap.add_argument("--key-budget", type=float, help="most the Anthropic key may have spent in all (user: $35)")
    a = ap.parse_args()
    global FULL, PROVIDER
    FULL = cd.FULL = a.source == "full"
    PROVIDER = a.provider or ("anthropic" if FULL else "openrouter")
    P = run_paths(a.run).processed
    rows = pick(P, a)
    print(rows[["company", "year", "status", "label", "masked", "p_ai", "chars"]].to_string(index=False))
    print(f"spent so far ${spent_p(P):.2f} of ${cd.cap():.0f}; Anthropic key ${key_spent(P):.2f}")
    for mdl in ([a.model] if (a.submit or a.collect) else list(MODELS)):
        tin, exp, worst = estimate(build(P, rows, mdl), mdl)
        print(f"{mdl:6s} {len(rows)} requests: ~{tin:,.0f} input tokens; expected ${exp:.3f}, worst ${worst:.3f} "
              f"(${exp / len(rows):.4f} per narrative)")
    inputs = build(P, rows, a.model)
    out = P / fname("narratives.csv")
    if a.submit and a.all and out.exists():          # resume: skip rows already answered by this model
        n = pd.read_csv(out)
        done = set(n[n.status.eq("ok") & n.model.eq(a.model)].apply(lambda x: f"{x.company_id}_{x.year}_N_{a.model}", axis=1))
        inputs = [i for i in inputs if i["id"] not in done]
        print(f"{len(done)} already written; {len(inputs)} to send")
    label = a.label or ("narr-sample" if a.sample else "narr-run")
    if a.collect:
        fetch = anthropic_collect if a.collect.startswith("msgbatch_") else collect
        fetch(P, a.collect, inputs, a.model, a.label or "collect")
    elif a.submit and PROVIDER == "anthropic":
        anthropic_submit(P, inputs, a.model, label, a.key_budget)
    elif a.submit:
        submit(P, inputs, a.model, label)


if __name__ == "__main__":
    main()
