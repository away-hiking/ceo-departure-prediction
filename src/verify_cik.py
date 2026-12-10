"""Check candidate SEC IDs against 10-K filing history, offline (cached indexes only).

For each ticker, counts how many of its index years (2012+) each candidate filed a 10-K in,
while the ticker was in the index. Writes processed/cik_verified.csv.

Usage:
    .venv/Scripts/python.exe -m src.verify_cik --run full
"""

import argparse
import json

import pandas as pd

from src.membership import load_spells
from src.paths import run_paths

WINDOW_START = pd.Timestamp("2012-01-01")
TODAY = pd.Timestamp("2026-11-25")
FORMS = ["10-K", "10-KT"]


def load_company(raw_edgar, cik):
    path = raw_edgar / f"CIK{cik:010d}.json"
    if not path.exists():
        return None
    sub = json.loads(path.read_text(encoding="utf-8"))
    frames = [sub["filings"]["recent"]]
    for page in sub["filings"].get("files", []):
        p = raw_edgar / page["name"]
        if p.exists():
            frames.append(json.loads(p.read_text(encoding="utf-8")))
    dates = sorted({d for f in frames for d, form in zip(f["filingDate"], f["form"])
                    if form in FORMS})
    return {"name": sub.get("name"), "former": sub.get("formerNames", []),
            "tickers": sub.get("tickers", []), "tenks": pd.to_datetime(dates)}


def coverage(company, spells):
    """10-Ks filed while in the index, and the approximate number expected."""
    n, expected = 0, 0.0
    for _, s in spells.iterrows():
        start = max(s["start_date"], WINDOW_START)
        end = min(s["end_date"], TODAY) if pd.notna(s["end_date"]) else TODAY
        n += int(((company["tenks"] >= start) & (company["tenks"] < end)).sum())
        expected += max((end - start).days, 0) / 365.25
    return n, expected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    paths = run_paths(parser.parse_args().run)
    matches = pd.read_csv(paths.processed / "cik_matches.csv", keep_default_na=False)
    spells = load_spells(paths.root.name)
    spells = spells[spells["end_date"].isna() | (spells["end_date"] > WINDOW_START)]

    rows = []
    for _, m in matches.iterrows():
        g = spells[spells["ticker"] == m["ticker"]]
        ciks = [int(float(m[c])) for c in ("wiki_cik", "sec_cik") if m[c] != ""]
        ciks += [int(x) for x in m["name_ciks"].split(";") if x]
        scored, expected = [], 0.0
        for cik in dict.fromkeys(ciks):
            co = load_company(paths.raw_edgar, cik)
            if co is None:
                continue
            n, expected = coverage(co, g)
            if n:
                scored.append((n, cik, co["name"]))
        scored.sort(reverse=True)
        # Complete: at most one filing short of what the time in the index implies.
        complete = [s for s in scored if s[0] >= expected - 1.0]
        if not ciks:
            result = "no candidate"
        elif not scored:
            result = "no 10-K while in index"
        elif len(complete) == 1 and len(scored) == 1:
            result = "settled"
        elif len(complete) == 1:
            result = "one complete, others partial"
        elif len(complete) > 1:
            result = "several complete"
        else:
            result = "incomplete 10-K history"
        rows.append({
            "ticker": m["ticker"], "active": m["active"], "match_status": m["status"],
            "result": result, "first_start": m["first_start"], "last_end": m["last_end"],
            "expected": round(expected, 1), "wiki_names": m["wiki_names"],
            "candidates": "; ".join(f"{c}:{nm}:{n}" for n, c, nm in scored),
        })
    out = pd.DataFrame(rows)
    out.to_csv(paths.processed / "cik_verified.csv", index=False)
    out["agreed"] = out["match_status"].str.startswith("agree")
    print(pd.crosstab(out["result"], out["agreed"]).to_string())
    print(out[out["result"] != "settled"]
          [["ticker", "result", "match_status", "first_start", "last_end", "expected", "candidates"]]
          .to_csv(index=False, sep="|"))


if __name__ == "__main__":
    main()
