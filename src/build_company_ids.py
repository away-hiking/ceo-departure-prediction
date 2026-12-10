"""Build permanent company IDs (trial companies) from src/company_ids.csv and cached SEC indexes.

src/company_ids.csv is the hand-listed source: which SEC IDs and tickers belong to each permanent
ID, and when. This script adds company names (from SEC) and index spells, then checks that every
trial 10-K belongs to exactly one permanent ID.

Writes processed/companies.csv, processed/company_identifiers.csv and processed/trial_rows.csv.
Blank start = from the beginning; blank end = still in use.

Usage: .venv/Scripts/python.exe -m src.build_company_ids --run full
"""
import argparse
import json

import pandas as pd

from src.edgar import get_filings, set_cache_dir
from src.membership import load_spells
from src.paths import PROJECT_ROOT, run_paths
from src.trial_filings import TRIAL

LO, HI = "0000-00-00", "9999-99-99"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    p = run_paths(ap.parse_args().run)
    set_cache_dir(p.raw_edgar)
    src = pd.read_csv(PROJECT_ROOT / "src" / "company_ids.csv", dtype=str, keep_default_na=False)
    assert not (src == "").all(axis=1).any() and src.status.ne("").all(), "malformed source row"
    ids = src[src.kind.eq("sec_id")]
    out = src.to_dict("records")

    def cached(cik):
        return (p.raw_edgar / f"CIK{int(cik):010d}.json").exists()

    # Names: SEC's former names (dates are approximate: filings under each name), cut to the
    # dates the SEC ID applied.
    for r in ids.itertuples():
        if not cached(r.value):
            continue
        j = json.loads((p.raw_edgar / f"CIK{int(r.value):010d}.json").read_text(encoding="utf-8"))
        names = [(n["name"], n["from"][:10], n["to"][:10]) for n in j["formerNames"]]
        names.append((j["name"], max((n[2] for n in names), default=""), ""))
        for name, a, b in names:
            a, b = max(a or LO, r.start or LO), min(b or HI, r.end or HI)
            if a < b:
                out.append({"company_id": r.company_id, "company": r.company, "kind": "name",
                            "value": name, "start": "" if a == LO else a,
                            "end": "" if b == HI else b,
                            "evidence": f"SEC ID {r.value}",
                            "status": "SEC name; dates approximate"})

    # Index spells, under the membership list's own (sometimes backdated) ticker, trimmed to the
    # dates the company filed under its SEC IDs. The end is the first day out of the index.
    spells = load_spells(p.root.name)
    label = {str(c): company for company, (_, cs) in TRIAL.items() for c, _, _ in cs}
    for cid, g in ids.groupby("company_id"):
        ticks = next(TRIAL[label[v]][0] for v in g.value if v in label)
        filed = pd.concat([get_filings(int(v)) for v in g.value if cached(v)]).filingDate
        first = max(g.start.min() if g.start.ne("").all() else LO, str(filed.min().date()))
        if g.start.eq("").any() and str(filed.min().date()) < "2000-01-01":
            first = LO  # older than electronic filing; the spell may start earlier
        last = max(x or HI for x in g.end)
        for s in spells[spells.ticker.isin(ticks)].itertuples():
            a = str(s.start_date.date())
            b = HI if pd.isna(s.end_date) else str(s.end_date.date())
            a, b = max(a, first), min(b, last)
            if a >= b:
                continue
            out.append({"company_id": cid, "company": g.company.iloc[0], "kind": "index_ticker",
                        "value": s.ticker, "start": a, "end": "" if b == HI else b,
                        "evidence": "membership list", "status": "ticker may be backdated"})

    d = pd.DataFrame(out).sort_values(["company_id", "kind", "start"])
    d.to_csv(p.processed / "company_identifiers.csv", index=False)
    src[["company_id", "company"]].drop_duplicates().to_csv(
        p.processed / "companies.csv", index=False)

    # Assign every counted trial 10-K to a permanent ID; require exactly one.
    t = pd.read_csv(p.processed / "trial_tenks.csv", keep_default_na=False)
    rows, bad = [], []
    for r in t[t.status.eq("ok")].itertuples():
        day = r.filed[:10]
        hits = set()
        for c, _, _ in TRIAL[r.company][1]:
            f = get_filings(c)
            f = f[f.form.isin(["10-K", "10-KT"]) & f.filingDate.eq(day)]
            g = ids[ids.value.eq(str(c)) & (ids.start.replace("", LO) <= day)
                    & (ids.end.replace("", HI) >= day)]
            hits |= {(cid, str(c), x.accessionNumber, x.url)
                     for x in f.itertuples() for cid in g.company_id}
        ok = [h for h in hits if len(d[(d.company_id == h[0]) & (d.kind == "index_ticker")
                                       & (d.start <= day) & (d.end.replace("", HI) > day)])]
        if len(ok) != 1 or len(hits) != 1:
            bad.append((r.company, day, hits, len(ok)))
        else:
            rows.append((ok[0][0], r.year, day, *ok[0][1:]))
    res = pd.DataFrame(rows, columns=["company_id", "year", "tenk_date", "sec_id", "accession",
                                      "url"]).sort_values(["company_id", "year"])
    res.to_csv(p.processed / "trial_rows.csv", index=False)
    print(d.kind.value_counts().to_string())
    print(d[d.kind.isin(["name", "index_ticker"])][
        ["company_id", "kind", "value", "start", "end"]].to_string(index=False))
    print(len(res), "rows assigned; duplicates:",
          res.duplicated(["company_id", "year"]).sum(), "| problems:", bad)
    print(res.groupby("company_id").size().to_dict())


if __name__ == "__main__":
    main()
