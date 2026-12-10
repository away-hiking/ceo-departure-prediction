"""Module 4: Claude scores the 8 AI features from the masked inputs (OpenRouter Batch API).

Plan and prompts: AI_Feature_Plan.md (approved by the user Nov 29). Inputs come from src/ai_inputs.py
(processed/ai_inputs/<company_id>_<year>_<call>.txt); this script only sends them and checks the answers.
Three requests per company-year (calls A, B, C). Each answer has a score, an exact quote and a reason;
code checks every quote against the text that was sent.

Modes (no API call unless --submit):
  --estimate             tokens and cost for the chosen rows
  --submit               send the chosen rows as one batch, wait, save, log spend
  --collect BATCH_ID     fetch a batch submitted earlier
Rows: --pilot (5 labeled rows, seed 1710: 2 departures, 3 stays), or --rows C0002:2017 ..., or --all.
Model: --model haiku|sonnet|opus (default haiku).

Writes processed/ai_features_raw.csv (one line per row, model and feature) and logs spend in
processed/api_spend.csv. A submit is refused if spend so far plus its worst case would pass the cap.
Usage: .venv/Scripts/python.exe -m src.extract_ai_features --run full --source trial --pilot --estimate

Full run (--source full, the default; Dec 5): inputs from processed/full_ai_inputs/ (src/ai_inputs.py), rows
labeled or open, answers in full_ai_features_raw.csv, spend in full_api_spend.csv against the $90 full-run cap
(counted with the classifier's spend). --provider anthropic (default for the full run) sends Message Batches
through ANTHROPIC_API_KEY (model claude-haiku-5-5), split into batches of --chunk requests (size limit), sent
one at a time; --key-budget stops before a batch whose worst case would take this run past it (user: $35 of
credit on the key); answered requests are skipped, so a rerun resumes; cost is computed from tokens at the batch prices in MODELS. --sample N picks
N random rows (seed 1710) for a cost test. The prompts are the trial's, unchanged (they also describe [Brand A]
masks, which the full run doesn't use).
Usage: .venv/Scripts/python.exe -m src.extract_ai_features --run full --sample 30 --estimate
       .venv/Scripts/python.exe -m src.extract_ai_features --run full --all --submit --key-budget 35
"""
import argparse
import json
import os
import time
from contextlib import contextmanager
from datetime import datetime

import pandas as pd
import requests

import src.classify_departures as cd
from src.classify_departures import API, TERMINAL, headers, spent, verify
from src.paths import PROJECT_ROOT, run_paths

FULL = True          # set from --source; full-run files and the $90 cap
PROVIDER = "anthropic"
ANTHROPIC_IDS = {"haiku": "claude-haiku-5-5", "sonnet": "claude-sonnet-5-5", "opus": "claude-opus-5-5"}


def fname(name):
    """Full-run files carry the full_ prefix."""
    return f"full_{name}" if FULL else name

MODELS = {  # OpenRouter id, batch $ per input token, batch $ per output token (models list, checked Nov 29)
    "haiku": ("anthropic/claude-haiku-5.5", 0.05e-6, 0.25e-6),
    "sonnet": ("anthropic/claude-sonnet-5.5", 1.00e-6, 5.00e-6),
    "opus": ("anthropic/claude-opus-5.5", 2.00e-6, 10.00e-6),
}
MAX_TOKENS = 6000
EFFORT = "medium"
CHARS_PER_TOKEN = 2.64          # measured on Module 3's bill
PROMPTS = PROJECT_ROOT / "src" / "prompts"
COMMON = (PROMPTS / "ai_features_common.md").read_text(encoding="utf-8")
CALLS = {
    "A": ("ai_features_A_10k.md", {
        "new_risks": ["0", "1", "2", "3"],
        "strategic_upheaval": ["0", "1", "2", "3"],
        "problem_persistence": ["0", "1", "2", "3"]}),
    "B": ("ai_features_B_releases.md", {
        "guidance_cut": ["0", "1", "2"],
        "ceo_tone": ["-2", "-1", "0", "1", "2"],
        "blame_attribution": ["outside", "mixed", "owned", "no_poor_results"]}),
    "C": ("ai_features_C_governance.md", {
        "successor_signals": ["0", "1", "2"],
        "shareholder_pressure": ["0", "1", "2"]}),
}


def schema(features):
    item = lambda levels: {
        "type": "object",
        "properties": {"score": {"type": "string", "enum": levels + ["no_information"]},
                       "quote": {"type": "string"}, "reason": {"type": "string"}},
        "required": ["score", "quote", "reason"], "additionalProperties": False}
    return {"type": "object", "properties": {f: item(v) for f, v in features.items()},
            "required": list(features), "additionalProperties": False}


COMMON_UNMASKED = (PROMPTS / "ai_features_common_unmasked.md").read_text(encoding="utf-8")
GUESS = (PROMPTS / "ai_guess_company.md").read_text(encoding="utf-8")
GUESS_SCHEMA = {"type": "object", "properties": {
    "company": {"type": "string"}, "fiscal_year_end_year": {"type": "string"},
    "confidence": {"type": "integer"}, "clues": {"type": "array", "items": {"type": "string"}}},
    "required": ["company", "fiscal_year_end_year", "confidence", "clues"], "additionalProperties": False}


def system_prompt(i):
    if i["variant"] == "guess":
        return GUESS
    common = COMMON_UNMASKED if i["variant"] == "unmasked" else COMMON
    return common + "\n\n" + (PROMPTS / CALLS[i["call"]][0]).read_text(encoding="utf-8")


def compare_rows(p):
    """20 labeled rows for the model comparisons and hindsight tests (seed 1710: 6 departures, 14 stays,
    shuffled); Opus uses the first 10. Saved once so every run uses the same rows."""
    f = p.processed / "ai_compare_rows.csv"
    if not f.exists():
        b = pd.read_csv(p.processed / "baseline_features.csv")
        lab = b[b.status.eq("labeled")]
        rows = pd.concat([lab[lab.label.eq(1)].sample(6, random_state=1710),
                          lab[lab.label.eq(0)].sample(14, random_state=1710)]).sample(frac=1, random_state=1710)
        rows[["company_id", "company", "year", "label"]].to_csv(f, index=False)
    return pd.read_csv(f)


def pick_rows(p, a):
    f = pd.read_csv(p.processed / fname("baseline_features.csv"))
    if FULL and a.merger_rows:                       # decision 11 check (user, Dec 6): the dropped merger rows
        from src.ai_inputs import merger_accessions
        return f[f.accession.astype(str).isin(merger_accessions(p.processed))][["company_id", "year"]]
    if FULL:
        f = f[f.status.isin(["labeled", "open"])]
        # Two 10-Ks in one filing year (K1375365 2025, K1457543 2013): inputs are named by company-year and hold
        # the later 10-K's text, so send one request per company-year. The earlier row gets no AI features
        # (imputed and flagged at merge), so it never sees filings made after its prediction date.
        f = f.sort_values("tenk_date").drop_duplicates(["company_id", "year"], keep="last")
        if a.sample:
            return f.sample(a.sample, random_state=1710)[["company_id", "year"]]
    if a.pilot:
        lab = f[f.status.eq("labeled")]
        return pd.concat([lab[lab.label.eq(1)].sample(2, random_state=1710),
                          lab[lab.label.eq(0)].sample(3, random_state=1710)])[["company_id", "year"]]
    if a.compare:
        return compare_rows(p)[["company_id", "year"]].head(a.compare)
    if a.rows:
        return pd.DataFrame([x.split(":") for x in a.rows], columns=["company_id", "year"]).astype({"year": int})
    return f[["company_id", "year"]]


def build(p, rows, model, variant="masked", calls="ABC"):
    folder = p.processed / fname("ai_inputs_unmasked" if variant == "unmasked" else "ai_inputs")
    read = lambda r, c: (folder / f"{r.company_id}_{r.year}_{c}.txt").read_text(encoding="utf-8")
    out = []
    for r in rows.itertuples():
        base = {"company_id": r.company_id, "year": r.year, "variant": variant}
        if variant == "guess":   # one request per row: all three masked inputs together
            out.append({**base, "id": f"{r.company_id}_{r.year}_G_{model}_guess", "call": "G",
                        "text": "\n\n".join(read(r, c) for c in CALLS)})
            continue
        for call in [c for c in CALLS if c in calls]:
            out.append({**base, "id": f"{r.company_id}_{r.year}_{call}_{model}_{variant}", "call": call,
                        "text": read(r, call)})
    return out


def estimate(inputs, model):
    _, pin, pout = MODELS[model]
    tin = sum(len(system_prompt(i)) + 1500 + len(i["text"]) for i in inputs) / CHARS_PER_TOKEN
    return tin, tin * pin + 1500 * len(inputs) * pout, tin * pin + MAX_TOKENS * len(inputs) * pout


def body(i):
    sch = GUESS_SCHEMA if i["variant"] == "guess" else schema(CALLS[i["call"]][1])
    return {"max_tokens": MAX_TOKENS, "system": system_prompt(i), "thinking": {"type": "adaptive"},
            "output_config": {"effort": EFFORT, "format": {"type": "json_schema", "schema": sch}},
            "messages": [{"role": "user", "content": i["text"]}]}


def anthropic_client():
    import anthropic
    from dotenv import dotenv_values
    key = dotenv_values(PROJECT_ROOT / ".env").get("ANTHROPIC_API_KEY")
    if not key or not key.startswith("sk-ant-"):
        raise SystemExit("No Anthropic key in .env (ANTHROPIC_API_KEY=sk-ant-...)")
    return anthropic.Anthropic(api_key=key)


def anthropic_submit(p, inputs, model, label, chunk, key_budget=None):
    """One batch at a time: submit, wait, save, then the next. Before each batch, this run's actual spend plus
    that batch's worst case must stay within key_budget (user, Dec 5: $35 of credit on the Anthropic key), and
    total spend plus the remaining worst case within the $90 full-run cap. Rows already answered are skipped,
    so a stopped run resumes where it left off."""
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    raw = p.processed / fname("ai_features_raw.csv")
    if raw.exists():
        r = pd.read_csv(raw)
        done = set(r[r.status.eq("ok")].apply(
            lambda x: f"{x.company_id}_{x.year}_{x.call}_{x.model}_{x.variant}", axis=1))
        before = len(inputs)
        inputs = [i for i in inputs if i["id"] not in done]
        print(f"{before - len(inputs)} requests already answered; {len(inputs)} to send", flush=True)
    _, expected, worst = estimate(inputs, model)
    if spent(p) + worst > cd.cap():
        raise SystemExit(f"Refused: spent ${spent(p):.2f} + worst case ${worst:.2f} > cap ${cd.cap():.2f}")
    print(f"Run: {len(inputs)} requests, expected ${expected:.2f}, worst ${worst:.2f}", flush=True)
    client = anthropic_client()
    run_spend = 0.0
    for k in range(0, len(inputs), chunk):
        part = inputs[k:k + chunk]
        _, _, part_worst = estimate(part, model)
        if key_budget is not None and run_spend + part_worst > key_budget:
            raise SystemExit(f"Stopped before batch {k // chunk + 1}: this run spent ${run_spend:.2f}, next batch "
                             f"worst case ${part_worst:.2f}, key budget ${key_budget:.2f}. Rerun to resume.")
        reqs = [Request(custom_id=i["id"], params=MessageCreateParamsNonStreaming(model=ANTHROPIC_IDS[model],
                                                                                  **body(i))) for i in part]
        b = client.messages.batches.create(requests=reqs)
        f = p.processed / fname("api_batches.csv")
        pd.DataFrame([{"time": datetime.now().isoformat(timespec="seconds"), "label": f"{label}-anthropic",
                       "batch": b.id, "requests": len(part), "accessions": " ".join(i["id"] for i in part)}]
                     ).to_csv(f, mode="a", header=not f.exists(), index=False)
        print(f"Batch {b.id}: {len(part)} requests ({k + len(part)}/{len(inputs)}), worst ${part_worst:.2f}",
              flush=True)
        s0 = spent(p)
        anthropic_collect(p, b.id, part, model, label)
        run_spend += spent(p) - s0
        print(f"This run so far: ${run_spend:.2f}", flush=True)


def anthropic_collect(p, batch_id, inputs, model, label):
    client = anthropic_client()
    while True:
        b = client.messages.batches.retrieve(batch_id)
        if b.processing_status == "ended":
            break
        time.sleep(60)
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
    return parse(p, batch_id, res_all, inputs, model, label + "-anthropic", None)


def submit(p, inputs, model, label):
    _, expected, worst = estimate(inputs, model)
    if spent(p) + worst > cd.cap():
        raise SystemExit(f"Refused: spent ${spent(p):.2f} + worst case ${worst:.2f} > cap ${cd.cap():.2f}")
    # OpenRouter requires "requests" to be the last field.
    payload = {"endpoint": "/v1/messages", "model": MODELS[model][0], "completion_window": "24h",
               "requests": [{"custom_id": i["id"], "body": body(i)} for i in inputs]}
    r = requests.post(f"{API}/batches", headers=headers(), json=payload, timeout=300)
    if r.status_code >= 400:
        raise SystemExit(f"Batch refused ({r.status_code}): {r.text[:500]}")
    batch_id = r.json()["id"]
    f = p.processed / fname("api_batches.csv")
    pd.DataFrame([{"time": datetime.now().isoformat(timespec="seconds"), "label": label, "batch": batch_id,
                   "requests": len(inputs), "accessions": " ".join(i["id"] for i in inputs)}]
                 ).to_csv(f, mode="a", header=not f.exists(), index=False)
    print(f"Batch {batch_id}: {len(inputs)} requests, expected ${expected:.2f}, worst ${worst:.2f}. Waiting...",
          flush=True)
    return collect(p, batch_id, inputs, model, label)


def collect(p, batch_id, inputs, model, label):
    while True:
        r = requests.get(f"{API}/batches/{batch_id}", headers=headers(), timeout=60)
        b = r.json() if r.ok else {}
        if b.get("status") in TERMINAL:
            break
        if "status" not in b:
            print(f"status check: HTTP {r.status_code} {r.text[:200]}", flush=True)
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
    return parse(p, batch_id, res_all, inputs, model, label, (b.get("usage") or {}).get("cost"))


def parse(p, batch_id, res_all, inputs, model, label, reported):
    """Check each answer (JSON, quotes against the text sent) and save; shared by both providers."""
    by_id = {i["id"]: i for i in inputs}
    rows, tin, tout = [], 0, 0
    for res in res_all:
        i = by_id[res["custom_id"]]
        base = {"company_id": i["company_id"], "year": i["year"], "call": i["call"], "model": model,
                "variant": i["variant"], "batch": batch_id}
        if res.get("error") or res["response"]["status_code"] != 200:
            rows.append({**base, "feature": "*", "status": f"error:{(res.get('error') or {}).get('message', '')[:200]}"})
            continue
        msg = res["response"]["body"]
        u = msg.get("usage", {})
        tin, tout = tin + u.get("input_tokens", 0), tout + u.get("output_tokens", 0)
        text = next((c["text"] for c in msg["content"] if c["type"] == "text"), "")
        if msg.get("stop_reason") != "end_turn" or not text:
            rows.append({**base, "feature": "*", "status": f"stop:{msg.get('stop_reason')}"})
            continue
        try:
            ans = json.loads(text)
        except json.JSONDecodeError:
            rows.append({**base, "feature": "*", "status": "bad_json", "reason": text[:300]})
            continue
        if i["variant"] == "guess":
            rows.append({**base, "feature": "company_guess", "status": "ok", "score": ans.get("company"),
                         "quote": " | ".join(ans.get("clues", [])),
                         "reason": f"year {ans.get('fiscal_year_end_year')}, confidence {ans.get('confidence')}",
                         "output_tokens": u.get("output_tokens")})
            continue
        for feat, v in ans.items():
            q = v.get("quote", "")
            rows.append({**base, "feature": feat, "status": "ok", "score": v.get("score"), "quote": q,
                         "quote_verified": (verify(q, i["text"]) if q else None), "reason": v.get("reason"),
                         "output_tokens": u.get("output_tokens")})
    _, pin, pout = MODELS[model]
    c = float(reported) if reported is not None else tin * pin + tout * pout
    keep = p.processed / "api_results"   # raw answers, so a parsing bug never costs a rerun
    keep.mkdir(exist_ok=True)
    (keep / f"{batch_id}.jsonl").write_text("\n".join(json.dumps(x) for x in res_all), encoding="utf-8")
    with file_lock(p.processed / fname("ai_features.lock")):
        return save(p, rows, res_all, batch_id, label, inputs, tin, tout, c, reported)


@contextmanager
def file_lock(path):
    """Several batches may finish together; only one process at a time updates the shared CSV files."""
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            time.sleep(1)
    try:
        yield
    finally:
        os.close(fd)
        os.remove(path)


def save(p, rows, res_all, batch_id, label, inputs, tin, tout, c, reported):
    f = cd.spend_file(p)
    pd.DataFrame([{"time": datetime.now().isoformat(timespec="seconds"), "step": "extract_ai_features",
                   "label": label, "batch": batch_id, "requests": len(inputs), "input_tokens": tin,
                   "output_tokens": tout, "cost_usd": round(c, 4),
                   "cost_source": "openrouter" if reported is not None else "computed"}]
                 ).to_csv(f, mode="a", header=not f.exists(), index=False)
    new = pd.DataFrame(rows)
    out = p.processed / fname("ai_features_raw.csv")
    if out.exists():
        old = pd.read_csv(out)
        key = lambda d: d.company_id + "_" + d.year.astype(str) + "_" + d.call + "_" + d.model + "_" + d.variant
        new = pd.concat([old[~key(old).isin(set(key(new)))], new])
    new.to_csv(out, index=False)
    print(f"{len(res_all)} results, {tin:,} input / {tout:,} output tokens, ${c:.4f}; total spent ${spent(p):.2f}")
    return new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", default="haiku", choices=list(MODELS))
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--rows", nargs="*")
    ap.add_argument("--compare", type=int, help="first N of the 20 saved comparison rows")
    ap.add_argument("--calls", default="ABC", help="which requests per row, e.g. C for governance only")
    ap.add_argument("--variant", default="masked", choices=["masked", "repeat", "unmasked", "guess"],
                    help="repeat = masked inputs again, saved separately, to measure run-to-run variation")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--collect")
    ap.add_argument("--label", default="")
    ap.add_argument("--source", choices=["full", "trial"], default="full")
    ap.add_argument("--provider", choices=["anthropic", "openrouter"], default=None,
                    help="default: anthropic for the full run, openrouter for the trial")
    ap.add_argument("--merger-rows", action="store_true",
                    help="full run: the dropped merger rows only (mergers-as-stays check; user, Dec 6)")
    ap.add_argument("--sample", type=int, help="full run: N random labeled/open rows (seed 1710)")
    ap.add_argument("--chunk", type=int, default=1500, help="requests per Anthropic batch")
    ap.add_argument("--key-budget", type=float, help="most this run may spend on the Anthropic key (user: $35)")
    a = ap.parse_args()
    global FULL, PROVIDER
    FULL = a.source == "full"
    cd.FULL = FULL                                   # spend file and cap: full_api_spend.csv, $90
    PROVIDER = a.provider or ("anthropic" if FULL else "openrouter")
    p = run_paths(a.run)
    rows = pick_rows(p, a)
    inputs = build(p, rows, a.model, a.variant, a.calls)
    tin, exp, worst = estimate(inputs, a.model)
    print(f"{len(rows)} rows, {len(inputs)} requests on {a.model} ({PROVIDER}): ~{tin:,.0f} input tokens; "
          f"expected ${exp:.2f}, worst ${worst:.2f}; spent so far ${spent(p):.2f} of ${cd.cap():.0f}")
    if len(rows) <= 40:
        print(rows.to_string(index=False))
    label = a.label or ("pilot" if a.pilot else f"sample{a.sample}" if a.sample else "run")
    if a.collect:
        if a.collect.startswith("msgbatch_"):
            anthropic_collect(p, a.collect, inputs, a.model, label)
        else:
            collect(p, a.collect, inputs, a.model, label)
    elif a.submit:
        if PROVIDER == "anthropic":
            anthropic_submit(p, inputs, a.model, label, a.chunk, a.key_budget)
        else:
            submit(p, inputs, a.model, label)


if __name__ == "__main__":
    main()
