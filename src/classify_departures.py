"""Module 3, step 3: Claude classifies the keyword-flagged 8-Ks (OpenRouter Batch API, Sonnet 5.5).

Claude reports facts from each filing (prompt: src/prompts/classify_departure.md); code applies the
label rules in Project_Plan.md, Module 3:
  counted = CEO exit announced, and not an interim CEO's exit, not a temporary leave, not tied to a
  merger/acquisition/spin-off, and not only a contract term.
First-announcement dating and row labels are a later step.

Modes (no API call unless --submit):
  --estimate            token and cost estimate, no API call, SDK not needed
  --submit --pilot      send the pilot filings in src/pilot_departures.csv
  --submit --all        send every flagged 8-K not yet classified
  --collect BATCH_ID    fetch a batch submitted earlier (e.g. if the wait was interrupted)
--direct sends requests one by one (standard price) instead of a batch. Every submit waits for its batch, saves results, and logs spend in processed/api_spend.csv. A submit is
refused if spend so far plus its worst-case cost would pass the trial cap.

Writes processed/departure_classifications.csv (one row per 8-K classified).

--model haiku|sonnet (default sonnet). Sonnet writes departure_classifications.csv, which feeds the labels;
another model writes departure_classifications_<model>.csv (Dec 1: Haiku tested against the Sonnet labels).

Full run (--source full, default; Dec 4, 2026): the hybrid agreed Dec 1. Haiku reads every flagged 8-K in
full_departure_screen.csv (--submit --all, or --submit --pilot N for a random sample first); Sonnet re-reads
those Haiku marks "yes" or "unclear" (--submit --reread); --merge writes full_departure_classifications.csv
(Sonnet's answer where it re-read, else Haiku's) and counts Haiku "no" answers on 8-Ks with departure wording.
Text from the text cache; the 10-K signer hint from full_ceo_signers.csv (built on first use). Answers go to
full_classifications_<model>.csv; spend is logged in full_api_spend.csv and capped at $90 counted from zero.
The trial version is --source trial.

Usage: .venv/Scripts/python.exe -m src.classify_departures --run full --submit --pilot 100 --direct
       .venv/Scripts/python.exe -m src.classify_departures --run full --source trial --estimate
"""
import argparse
import json
import re
import time
import warnings
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

from src.ceo_departures import CEO_PATTERN
from src.paths import PROJECT_ROOT, run_paths

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

MODELS = {  # OpenRouter id, batch $ per input token, batch $ per output token (models list, checked Nov 27/29)
    "sonnet": ("anthropic/claude-sonnet-5.5", 1.00e-6, 5.00e-6),   # Project_Plan.md: Sonnet; trial labels
    "haiku": ("anthropic/claude-haiku-5.5", 0.05e-6, 0.25e-6),     # Dec 1 test against the Sonnet labels
}
MAX_TOKENS = 4000                            # thinking + answer; truncated answers are retried by hand
EFFORT = "medium"
CAP_USD = 20.0                               # trial API cap (Project_Plan.md), all modules combined
FULL_CAP_USD = 90.0                          # full-run cap (user, Dec 1), all modules, counted from zero
EXCERPT_OVER = 200_000                       # characters; longer parts are cut to CEO passages
PROMPT = (PROJECT_ROOT / "src" / "prompts" / "classify_departure.md").read_text(encoding="utf-8")

REASONS = ["retirement", "planned_succession", "resignation", "removal_or_forced", "health", "death",
           "move_to_executive_chair", "merger_or_acquisition", "spin_off", "other", "not_stated", "none"]
SCHEMA = {
    "type": "object",
    "properties": {
        "announces_ceo_exit": {"type": "string", "enum": ["yes", "no", "unclear"]},
        "departing_ceo": {"type": "string"},
        "departing_ceo_was_interim": {"type": "boolean"},
        "temporary_leave": {"type": "boolean"},
        "previously_announced": {"type": "boolean"},
        "reason": {"type": "string", "enum": REASONS},
        "tied_to_deal": {"type": "boolean"},
        "successor": {"type": "string"},
        "successor_role": {"type": "string", "enum": ["permanent_ceo", "interim_or_acting", "not_named"]},
        "effective_date": {"type": "string"},
        "contract_term_only": {"type": "boolean"},
        "evidence": {"type": "string"},
        "note": {"type": "string"},
    },
    "additionalProperties": False,
}
SCHEMA["required"] = list(SCHEMA["properties"])


def sentences(path):
    text = BeautifulSoup(path.read_bytes(), "lxml").get_text(" ", strip=True)
    return re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text))


def part_text(path):
    """Full text, or for very long parts only the sentences near a CEO mention (said in the label)."""
    ss = sentences(path)
    text = " ".join(ss)
    if len(text) <= EXCERPT_OVER:
        return text, False
    keep = sorted({j for i, s in enumerate(ss) if CEO_PATTERN.search(s)
                   for j in range(max(0, i - 2), min(len(ss), i + 3))})
    return " [...] ".join(ss[j] for j in keep), True


def latest_signer(signers, cid, filed):
    s = signers[signers.company_id.eq(cid) & signers.filed.lt(filed)]
    return s.sort_values("filed").signer.iloc[-1] if len(s) else ""


def build_inputs(p, accessions):
    m = pd.read_csv(p.processed / "filings_manifest.csv")
    screen = pd.read_csv(p.processed / "departure_screen.csv").set_index("accession")
    names = pd.read_csv(p.processed / "companies.csv").set_index("company_id").company
    sig = pd.read_csv(p.processed / "ceo_signatures.csv").rename(columns={"tenk_date": "filed"})
    look = pd.read_csv(p.processed / "tenure_lookback.csv")
    signers = pd.concat([sig[["company_id", "filed", "signer"]], look[["company_id", "filed", "signer"]]])
    out = []
    for acc in accessions:
        g = m[m.accession.eq(acc) & m.status.eq("ok")
              & (m.part.eq("main") | m.part.str.upper().str.startswith("EX-99"))]
        g = g.sort_values("part", key=lambda s: s.ne("main"))
        row = screen.loc[acc]
        blocks, excerpted, full = [], False, []
        for f in g.itertuples():
            text, cut = part_text(p.root / f.file)
            excerpted |= cut
            label = "Main document" if f.part == "main" else f"Exhibit {f.part.upper().replace('EX-', '')}"
            blocks.append(f"[{label}{' (excerpt: sentences near CEO mentions only)' if cut else ''}]\n{text}")
            full.append(text)
        header = (f"Registrant: {names[row.company_id]}\nFiling date: {row.filed}\n"
                  f"CEO who signed the registrant's most recent 10-K before this filing: "
                  f"{latest_signer(signers, row.company_id, row.filed) or 'unknown'}\n\n")
        out.append({"accession": acc, "company_id": row.company_id, "filed": row.filed,
                    "excerpted": excerpted, "text": header + "\n\n".join(blocks),
                    "source": " ".join(full)})
    return out


def counted(r):
    return (r["announces_ceo_exit"] == "yes" and not r["departing_ceo_was_interim"]
            and not r["temporary_leave"] and not r["tied_to_deal"] and not r["contract_term_only"])


def verify(evidence, source):
    """True if every piece of the quote appears in the filing. Claude sometimes shortens a quote with
    "..." or joins two bullet points, so pieces are split at ellipses and sentence ends and checked
    separately (pieces under 15 letters/digits are skipped)."""
    norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
    if not isinstance(evidence, str) or not evidence:
        return False
    src = norm(source)
    pieces = [norm(x) for x in re.split(r"\.\.\.|…|(?<=[.:;])\s+", evidence)]
    pieces = [x for x in pieces if len(x) >= 15]
    return bool(pieces) and all(x in src for x in pieces)


def cost(inp, out, model="sonnet"):
    _, pin, pout = MODELS[model]
    return inp * pin + out * pout


FULL = False   # set by --source full: full-run files, spend counted from zero against FULL_CAP_USD


def out_file(p, model):
    """Trial: Sonnet answers feed the labels; any other model goes to its own file for comparison.
    Full run: one file per model; the merged hybrid answer is full_departure_classifications.csv."""
    if FULL:
        return p.processed / f"full_classifications_{model}.csv"
    name = "departure_classifications.csv" if model == "sonnet" else f"departure_classifications_{model}.csv"
    return p.processed / name


def spend_file(p):
    return p.processed / ("full_api_spend.csv" if FULL else "api_spend.csv")


def cap():
    return FULL_CAP_USD if FULL else CAP_USD


def spent(p):
    f = spend_file(p)
    return pd.read_csv(f).cost_usd.sum() if f.exists() else 0.0


API = "https://openrouter.ai/api/v1"
TERMINAL = {"completed", "failed", "expired", "cancelled"}


KEY_VAR = "OPENROUTER_API_KEY"   # --key-var picks another .env variable (e.g. a second OpenRouter key)


def headers():
    from dotenv import dotenv_values
    env = dotenv_values(PROJECT_ROOT / ".env")
    key = env.get(KEY_VAR)
    if KEY_VAR != "OPENROUTER_API_KEY" and not key:
        raise SystemExit(f"No {KEY_VAR} in .env")
    if not key and (env.get("ANTHROPIC_API_KEY") or "").startswith("sk-or-"):
        key = env["ANTHROPIC_API_KEY"]   # an OpenRouter key saved under the older variable name
    if not key:
        raise SystemExit(f"No OpenRouter key in .env ({KEY_VAR})")
    return {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}


def body(i):
    return {"max_tokens": MAX_TOKENS, "system": PROMPT, "thinking": {"type": "adaptive"},
            "output_config": {"effort": EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}},
            "messages": [{"role": "user", "content": i["text"]}]}


def submit(p, inputs, label, model="sonnet"):
    est_in = sum(len(PROMPT) + len(i["text"]) for i in inputs) / 3.5    # generous chars-per-token
    worst = cost(est_in, MAX_TOKENS * len(inputs), model)
    if spent(p) + worst > cap():
        raise SystemExit(f"Refused: spent ${spent(p):.2f} + worst case ${worst:.2f} > cap ${cap():.2f}")
    # OpenRouter requires "requests" to be the last field.
    payload = {"endpoint": "/v1/messages", "model": MODELS[model][0], "completion_window": "24h",
               "requests": [{"custom_id": i["accession"], "body": body(i)} for i in inputs]}
    r = requests.post(f"{API}/batches", headers=headers(), json=payload, timeout=300)
    if r.status_code >= 400:
        raise SystemExit(f"Batch refused ({r.status_code}): {r.text[:500]}")
    batch_id = r.json()["id"]
    f = p.processed / ("full_api_batches.csv" if FULL else "api_batches.csv")
    pd.DataFrame([{"time": datetime.now().isoformat(timespec="seconds"), "label": label, "batch": batch_id,
                   "requests": len(inputs), "accessions": " ".join(i["accession"] for i in inputs)}]
                 ).to_csv(f, mode="a", header=not f.exists(), index=False)
    print(f"Batch {batch_id} ({model}: {len(inputs)} requests, worst case ${worst:.2f}. Waiting...", flush=True)
    return collect(p, batch_id, inputs, label, model)


def collect(p, batch_id, inputs, label, model="sonnet"):
    while True:
        r = requests.get(f"{API}/batches/{batch_id}", headers=headers(), timeout=60)
        b = r.json() if r.ok else {}
        if b.get("status") in TERMINAL:
            break
        if "status" not in b:   # just after creation the batch may not be readable yet
            print(f"status check: HTTP {r.status_code} {r.text[:200]}", flush=True)
        time.sleep(60)
    print(f"Batch {batch_id}: {b['status']}, counts {b.get('request_counts')}", flush=True)
    rows_in, cursor = [], None
    while True:
        params = {"limit": 500, **({"cursor": cursor} if cursor else {})}
        page = requests.get(f"{API}/batches/{batch_id}/results", headers=headers(), params=params,
                            timeout=120).json()
        rows_in += page["data"]
        if not page.get("has_more"):
            break
        cursor = page["next_cursor"]
    reported = (b.get("usage") or {}).get("cost")
    return save(p, batch_id, inputs, label, model, rows_in, reported)


# ---------------------------------------------------------------- direct Anthropic API (Dec 4, 2026)
# Both OpenRouter keys hit their workspace budgets on Dec 4; --provider anthropic sends the same requests
# through the user's own Anthropic key (ANTHROPIC_API_KEY in .env) with the official anthropic package.
# Batch prices are the same as OpenRouter's (MODELS); Anthropic reports no dollar cost, so spend is
# computed from token counts.
PROVIDER = "openrouter"
ANTHROPIC_IDS = {"sonnet": "claude-sonnet-5-5", "haiku": "claude-haiku-5-5"}


def anthropic_client():
    import anthropic
    from dotenv import dotenv_values
    key = dotenv_values(PROJECT_ROOT / ".env").get("ANTHROPIC_API_KEY")
    if not key or not key.startswith("sk-ant-"):
        raise SystemExit("No Anthropic key in .env (ANTHROPIC_API_KEY=sk-ant-...)")
    return anthropic.Anthropic(api_key=key)


def anthropic_submit(p, inputs, label, model):
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    est_in = sum(len(PROMPT) + len(i["text"]) for i in inputs) / 3.5
    worst = cost(est_in, MAX_TOKENS * len(inputs), model)
    if spent(p) + worst > cap():
        raise SystemExit(f"Refused: spent ${spent(p):.2f} + worst case ${worst:.2f} > cap ${cap():.2f}")
    reqs = [Request(custom_id=i["accession"],
                    params=MessageCreateParamsNonStreaming(model=ANTHROPIC_IDS[model], **body(i)))
            for i in inputs]
    batch = anthropic_client().messages.batches.create(requests=reqs)
    f = p.processed / ("full_api_batches.csv" if FULL else "api_batches.csv")
    pd.DataFrame([{"time": datetime.now().isoformat(timespec="seconds"), "label": label, "batch": batch.id,
                   "requests": len(inputs), "accessions": " ".join(i["accession"] for i in inputs)}]
                 ).to_csv(f, mode="a", header=not f.exists(), index=False)
    print(f"Batch {batch.id} (anthropic {model}: {len(inputs)} requests, worst case ${worst:.2f}. Waiting...",
          flush=True)
    return anthropic_collect(p, batch.id, inputs, label, model)


def anthropic_collect(p, batch_id, inputs, label, model):
    client = anthropic_client()
    while True:
        b = client.messages.batches.retrieve(batch_id)
        if b.processing_status == "ended":
            break
        time.sleep(60)
    print(f"Batch {batch_id}: ended, counts {b.request_counts.to_dict()}", flush=True)
    rows_in = []
    for r in client.messages.batches.results(batch_id):
        if r.result.type == "succeeded":
            rows_in.append({"custom_id": r.custom_id,
                            "response": {"status_code": 200, "body": r.result.message.to_dict()}})
        else:
            err = getattr(getattr(r.result, "error", None), "error", None)
            rows_in.append({"custom_id": r.custom_id,
                            "error": {"message": f"{r.result.type}: {getattr(err, 'message', '')}"}})
    return save(p, batch_id, inputs, label + "-anthropic", model, rows_in, None)


def direct(p, inputs, label, model, workers=4):
    """Send requests one by one (standard price, about twice batch) when the batch queue stalls (Dec 1)."""
    from concurrent.futures import ThreadPoolExecutor
    worst = cost(sum(len(PROMPT) + len(i["text"]) for i in inputs) / 3.5, MAX_TOKENS * len(inputs), model) * 2
    if spent(p) + worst > cap():
        raise SystemExit(f"Refused: spent ${spent(p):.2f} + worst case ${worst:.2f} > cap ${cap():.2f}")

    def one(i):
        for attempt in range(4):
            try:
                r = requests.post(f"{API}/messages", headers=headers(), timeout=300,
                                  json={"model": MODELS[model][0], **body(i)})
                if r.status_code == 200:
                    return {"custom_id": i["accession"], "response": {"status_code": 200, "body": r.json()}}
                err = f"HTTP {r.status_code}: {r.text[:150]}"
            except requests.RequestException as e:
                err = str(e)[:150]
            time.sleep(10 * (attempt + 1))
        return {"custom_id": i["accession"], "error": {"message": err}}

    print(f"Direct ({model}): {len(inputs)} requests, worst case ${worst:.2f}", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        rows_in = list(ex.map(one, inputs))
    reported = sum(((x.get("response") or {}).get("body", {}).get("usage") or {}).get("cost") or 0 for x in rows_in)
    run_id = f"direct-{datetime.now():%Y%m%dT%H%M%S}"
    return save(p, run_id, inputs, label, model, rows_in, reported)


def save(p, batch_id, inputs, label, model, rows_in, reported):
    by_id = {i["accession"]: i for i in inputs}
    rows, tin, tout = [], 0, 0
    for res in rows_in:
        i = by_id[res["custom_id"]]
        base = {"accession": i["accession"], "company_id": i["company_id"], "filed": i["filed"],
                "excerpted": i["excerpted"], "model": MODELS[model][0], "batch": batch_id}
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
            r = json.loads(text)
        except json.JSONDecodeError:
            rows.append({**base, "status": "bad_json", "note": text[:300]})
            continue
        rows.append({**base, "status": "ok", **r, "counted": counted(r),
                     "evidence_verified": verify(r["evidence"], i["source"])})
    c = float(reported) if reported is not None else cost(tin, tout, model)
    log = pd.DataFrame([{"time": datetime.now().isoformat(timespec="seconds"), "step": "classify_departures",
                         "label": label, "batch": batch_id, "requests": len(inputs), "input_tokens": tin,
                         "output_tokens": tout, "cost_usd": round(c, 4),
                         "cost_source": "openrouter" if reported is not None else "computed"}])
    f = spend_file(p)
    log.to_csv(f, mode="a", header=not f.exists(), index=False)
    new = pd.DataFrame(rows)
    out = out_file(p, model)
    if out.exists():
        old = pd.read_csv(out)
        new = pd.concat([old[~old.accession.isin(new.accession)], new])
    new.to_csv(out, index=False)
    print(f"{len(rows)} results, {tin:,} input / {tout:,} output tokens, ${c:.2f}; total spent ${spent(p):.2f}")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- full run (Dec 4, 2026)

def excerpt(ss):
    """Same rule as part_text, on sentences already split from the text cache."""
    text = " ".join(ss)
    if len(text) <= EXCERPT_OVER:
        return text, False
    keep = sorted({j for i, s in enumerate(ss) if CEO_PATTERN.search(s)
                   for j in range(max(0, i - 2), min(len(ss), i + 3))})
    return " [...] ".join(ss[j] for j in keep), True


def full_signers(p):
    """CEO who signed each 10-K: the pre-2012 look-back plus every row's 10-K, re-read with the fixed
    reader (the input check's signers predate the Dec 3 name fixes). Cached in full_ceo_signers.csv."""
    from src.download_tenure import ceo_signer
    from src.text_cache import cached_text
    out = p.processed / "full_ceo_signers.csv"
    if out.exists():
        return pd.read_csv(out, dtype=str)
    look = pd.read_csv(p.processed / "full_tenure_lookback.csv", dtype=str)
    look = look[["company_id", "filed", "signer"]].assign(source="lookback")
    rows = pd.read_csv(p.processed / "full_rows.csv", dtype=str)
    m = pd.read_csv(p.processed / "full_filings_manifest.csv", dtype=str)
    main = m[m.part.eq("main") & m.status.eq("ok") & m.kind.eq("10-K")].drop_duplicates("accession")
    main = main.set_index("accession").file
    got = []
    for r in rows.itertuples():
        name = ceo_signer(cached_text(p.root, main[r.accession]), full=True)[0] if r.accession in main else None
        got.append({"company_id": r.company_id, "filed": r.tenk_date, "signer": name or "", "source": "row"})
    df = pd.concat([look, pd.DataFrame(got)]).fillna("")
    df = (df[df.signer.ne("")].drop_duplicates(["company_id", "filed"])
          .sort_values(["company_id", "filed"]).reset_index(drop=True))
    df.to_csv(out, index=False)
    found = rows.set_index(["company_id", "tenk_date"]).index.isin(df.set_index(["company_id", "filed"]).index)
    print(f"wrote {out.name}: {len(df)} signed 10-Ks; {(~found).sum()} of {len(rows)} rows with no signer found")
    return df


def full_build_inputs(p, accessions):
    from src.text_cache import cached_text
    m = pd.read_csv(p.processed / "full_filings_manifest.csv", dtype=str)
    m = m[m.accession.isin(accessions) & m.status.eq("ok")
          & (m.part.eq("main") | m.part.str.upper().str.startswith("EX-99"))].drop_duplicates(["accession", "part"])
    parts = {acc: g.sort_values("part", key=lambda s: s.ne("main")) for acc, g in m.groupby("accession")}
    # 16 8-Ks are filed jointly by two company keys (e.g. Baker Hughes and its parent): read once, under the first key.
    screen = (pd.read_csv(p.processed / "full_departure_screen.csv", dtype=str)
              .drop_duplicates("accession").set_index("accession"))
    names = pd.read_csv(p.processed / "full_companies.csv", dtype=str).set_index("company_id").name
    from src.download_tenure import surname
    signers = full_signers(p)
    # About 450 signed names run two names together ("Tracey T. Travis Fabrizio Freda": the CFO, then the CEO);
    # for names over four words the hint gives only the surname, which is the CEO's.
    signers["signer"] = signers.signer.map(lambda n: n if len(n.split()) <= 4 else surname(n).title())
    out = []
    for acc in accessions:
        row = screen.loc[acc]
        blocks, excerpted, full = [], False, []
        for f in parts[acc].itertuples():
            text, cut = excerpt(re.split(r"(?<=[.!?])\s+", cached_text(p.root, f.file)))
            excerpted |= cut
            label = "Main document" if f.part == "main" else f"Exhibit {f.part.upper().replace('EX-', '')}"
            blocks.append(f"[{label}{' (excerpt: sentences near CEO mentions only)' if cut else ''}]\n{text}")
            full.append(text)
        header = (f"Registrant: {names[row.company_id]}\nFiling date: {row.filed}\n"
                  f"CEO who signed the registrant's most recent 10-K before this filing: "
                  f"{latest_signer(signers, row.company_id, row.filed) or 'unknown'}\n\n")
        out.append({"accession": acc, "company_id": row.company_id, "filed": row.filed,
                    "excerpted": excerpted, "text": header + "\n\n".join(blocks), "source": " ".join(full)})
    return out


def full_merge(p, screen):
    """Hybrid answer per flagged 8-K: Sonnet's where it re-read the filing, otherwise Haiku's.
    Also counts Haiku "no" answers on 8-Ks the screen flagged with departure wording (the hybrid's
    weak spot: those are never re-read)."""
    h = pd.read_csv(out_file(p, "haiku"))
    h = h[h.status.eq("ok")]
    so = out_file(p, "sonnet")
    s = pd.read_csv(so) if so.exists() else pd.DataFrame(columns=h.columns)
    s = s[s.status.eq("ok")]
    reread = h.announces_ceo_exit.isin(["yes", "unclear"])
    missing = set(h[reread].accession) - set(s.accession)
    final = pd.concat([s[s.accession.isin(h[reread].accession)], h[~reread]]).assign(
        hybrid_source=lambda d: d.model.str.contains("sonnet").map({True: "sonnet", False: "haiku"}))
    # one row per company key: a jointly filed 8-K counts for both keys
    final = (final.drop(columns=["company_id", "filed"])
             .merge(screen[screen.flagged.eq("True")][["accession", "company_id", "filed", "kind", "rule"]],
                    on="accession"))
    final.sort_values(["company_id", "filed"]).to_csv(p.processed / "full_departure_classifications.csv", index=False)
    no = h[~reread].merge(screen[["accession", "rule"]].drop_duplicates("accession"), on="accession")
    flagged = screen[screen.flagged.eq("True")].accession.nunique()
    print(f"{len(h)} of {flagged} flagged 8-Ks read by Haiku: {h.announces_ceo_exit.value_counts().to_dict()}")
    print(f"Sonnet re-reads: {len(s[s.accession.isin(h[reread].accession)])} done, {len(missing)} still to do")
    print(f"Haiku 'no' answers: {len(no)}; on 8-Ks with departure wording: {(no.rule == 'departure').sum()}")
    print(f"wrote full_departure_classifications.csv: {len(final)} rows, {int(final.counted.fillna(False).astype(bool).sum())} counted")


def full_main(p, a):
    global FULL
    FULL = True
    screen = pd.read_csv(p.processed / "full_departure_screen.csv", dtype=str)
    flagged = screen[screen.flagged.eq("True")].accession.drop_duplicates().tolist()
    done = lambda model: (set(pd.read_csv(out_file(p, model)).query("status == 'ok'").accession)
                          if out_file(p, model).exists() else set())
    if a.estimate:
        inputs = full_build_inputs(p, flagged)
        tok = [(len(PROMPT) + len(i["text"])) / 4 for i in inputs]
        print(f"{len(inputs)} flagged 8-Ks; {sum(i['excerpted'] for i in inputs)} excerpted; "
              f"~{sum(tok)/1e6:.1f}M input tokens (median {sorted(tok)[len(tok) // 2]:,.0f}, max {max(tok):,.0f})")
        return
    if a.merge:
        return full_merge(p, screen)
    if a.collect:
        log = pd.read_csv(p.processed / "full_api_batches.csv").set_index("batch").loc[a.collect]
        fetch = anthropic_collect if a.collect.startswith("msgbatch_") else collect
        return fetch(p, a.collect, full_build_inputs(p, log.accessions.split()), log.label, a.model)
    if not a.submit:
        raise SystemExit("choose --estimate, --submit (--pilot N | --all | --reread), --merge or --collect")
    if a.reread:   # Sonnet re-reads Haiku's "yes" and "unclear"
        h = pd.read_csv(out_file(p, "haiku"))
        todo = h[h.status.eq("ok") & h.announces_ceo_exit.isin(["yes", "unclear"])].accession
        todo, model, label = [x for x in todo if x not in done("sonnet")], "sonnet", "full-reread"
    else:
        model = "haiku"
        todo = [x for x in flagged if x not in done("haiku")]
        if a.pilot:
            todo = pd.Series(todo).sample(min(a.pilot, len(todo)), random_state=0).tolist()
        label = f"full-haiku-{'pilot' if a.pilot else 'all'}"
    if a.limit:
        todo = todo[:a.limit]
    if not todo:
        return print("nothing left to send")
    label += "-direct" if a.direct else ""
    if PROVIDER == "anthropic":
        if a.direct:
            raise SystemExit("--direct is OpenRouter only")
        anthropic_submit(p, full_build_inputs(p, todo), label, model)
    else:
        (direct if a.direct else submit)(p, full_build_inputs(p, todo), label, model)
    full_merge(p, screen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--pilot", nargs="?", const=True, default=False,
                    help="trial: the pilot file; full: a random sample of N flagged 8-Ks (Haiku)")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--collect")
    ap.add_argument("--model", default="sonnet", choices=list(MODELS))
    ap.add_argument("--direct", action="store_true", help="send requests one by one instead of a batch")
    ap.add_argument("--source", choices=["full", "trial"], default="full")
    ap.add_argument("--reread", action="store_true", help="full: Sonnet re-reads Haiku's yes/unclear")
    ap.add_argument("--merge", action="store_true", help="full: write the hybrid answers, no API call")
    ap.add_argument("--limit", type=int, help="full: send at most this many")
    ap.add_argument("--key-var", default="OPENROUTER_API_KEY", help="the .env variable holding the API key")
    ap.add_argument("--provider", choices=["openrouter", "anthropic"], default="openrouter",
                    help="full: anthropic sends batches through ANTHROPIC_API_KEY (Dec 4)")
    a = ap.parse_args()
    ap_provider = a.provider
    global KEY_VAR, PROVIDER
    KEY_VAR, PROVIDER = a.key_var, ap_provider
    p = run_paths(a.run)
    if a.source == "full":
        a.pilot = int(a.pilot) if a.pilot else 0
        return full_main(p, a)
    pilot = pd.read_csv(PROJECT_ROOT / "src" / "pilot_departures.csv")
    screen = pd.read_csv(p.processed / "departure_screen.csv")
    flagged = screen[screen.flagged].accession.tolist()

    if a.estimate:
        inputs = build_inputs(p, flagged)
        tok = [(len(PROMPT) + len(i["text"])) / 4 for i in inputs]   # ~4 characters per token
        n = len(inputs)
        print(f"{n} flagged 8-Ks; {sum(i['excerpted'] for i in inputs)} excerpted; "
              f"~{sum(tok)/1e6:.2f}M input tokens (median {sorted(tok)[n // 2]:,.0f}, max {max(tok):,.0f})")
        for out_tok in (800, 1500, 2500):
            print(f"  if ~{out_tok} output tokens each: ${cost(sum(tok), out_tok * n, a.model):.2f} (batch)")
        print(f"  worst case (every answer hits {MAX_TOKENS} tokens): ${cost(sum(tok), MAX_TOKENS * n, a.model):.2f}")
        pil = [t for t, i in zip(tok, inputs) if i["accession"] in set(pilot.accession)]
        print(f"pilot: {len(pil)} filings, ~{sum(pil)/1e3:.0f}K input tokens, "
              f"~${cost(sum(pil), 1500 * len(pil), a.model):.2f}")
        Path(p.processed / "classify_example_input.txt").write_text(
            PROMPT + "\n\n=== USER MESSAGE ===\n" + inputs[flagged.index(pilot.accession[1])]["text"],
            encoding="utf-8")
        return

    if a.submit and a.pilot:
        res = submit(p, build_inputs(p, pilot.accession.tolist()), "pilot")
        cmp = pilot.merge(res, on=["accession", "company_id", "filed"], how="left")
        cmp["match"] = cmp.expected_counted.eq("yes") == cmp.counted.fillna(False).astype(bool)
        print(cmp[["company_id", "filed", "expected_counted", "counted", "match", "announces_ceo_exit",
                   "reason", "evidence_verified", "basis"]].to_string())
        print(f"pilot: {cmp.match.sum()} of {len(cmp)} match")
    elif a.collect:
        log = pd.read_csv(p.processed / "api_batches.csv").set_index("batch").loc[a.collect]
        collect(p, a.collect, build_inputs(p, log.accessions.split()), log.label, a.model)
    elif a.submit and a.all:
        done_f = out_file(p, a.model)
        done = set(pd.read_csv(done_f).query("status == 'ok'").accession) if done_f.exists() else set()
        todo = build_inputs(p, [x for x in flagged if x not in done])
        label = ("all" if a.model == "sonnet" else f"all-{a.model}") + ("-direct" if a.direct else "")
        (direct if a.direct else submit)(p, todo, label, a.model)
    else:
        ap.error("choose --estimate, --submit --pilot or --submit --all")


if __name__ == "__main__":
    main()
