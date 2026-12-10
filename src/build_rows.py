"""Full run, Module 1: the company-year list (one row per company and 10-K accession), offline (Dec 1, 2026).

Built from processed/sec_id_dates.csv (which SEC ID applies when, company keys) and the cached SEC indexes.
Replaces the trial's src/trial_filings.py and src/build_company_ids.py (trial_rows.csv) for the full run.

A 10-K (or 10-KT) is a row if:
  - it was filed under one of the company key's SEC IDs while that ID applied ([start, end) in sec_id_dates.csv);
  - on its filing date the company was in the S&P 500 under any ticker with the same company key (membership is
    tested per company key, not per ticker: DXC's 2017 row is a CSC 10-K filed in DXC's spell). For tickers that
    the membership list shares between two companies ("different": AGN, IR, CEG, SNDK), membership is the ID's own
    dates, since the ticker's spell covers both companies;
  - it was filed in 2012-2026.
One row per company key and accession (Xerox's combined 10-Ks, CCE/CCEP and GOOG/GOOGL are counted once).

Flags: multi_10k = the company filed two or more counted 10-Ks that calendar year (CareFusion 2013, Super Micro
2025); window_open = the 12 months after the filing date aren't over yet (same rule as src/build_labels.py).

Writes processed/full_rows.csv and processed/full_companies.csv (one row per company key, incl. those with no row).
Usage: .venv/Scripts/python.exe -m src.build_rows --run full
"""
import argparse
from datetime import date

import pandas as pd

from src.edgar import get_filings, set_cache_dir
from src.paths import run_paths

TENK = ["10-K", "10-KT"]
FIRST_YEAR, LAST_YEAR = 2012, 2026
YEAR = pd.DateOffset(years=1)
TODAY = pd.Timestamp(date.today())
FAR = pd.Timestamp("2100-01-01")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    p = run_paths(ap.parse_args().run)
    set_cache_dir(p.raw_edgar)
    s = pd.read_csv(p.processed / "sec_id_dates.csv", parse_dates=["spell_start", "spell_end", "start", "end"])
    ids = s.dropna(subset=["cik"]).assign(cik=lambda d: d.cik.astype(int))

    # Membership periods per company key: ticker spells, or the ID's own dates for shared ("different") tickers.
    mem = ids.assign(m0=ids.spell_start.where(ids.kind.ne("different"), ids.start),
                     m1=ids.spell_end.where(ids.kind.ne("different"), ids.end))
    mem = mem[["company_key", "ticker", "m0", "m1"]].drop_duplicates()

    def tickers_on(key, d):
        g = mem[mem.company_key.eq(key) & (mem.m0 <= d) & (mem.m1.fillna(FAR) > d)]
        return sorted(set(g.ticker))

    rows, outside = [], []
    for r in ids.itertuples():
        f = get_filings(r.cik)
        end = r.end if pd.notna(r.end) else FAR
        k = f[f.form.isin(TENK) & (f.filingDate >= r.start) & (f.filingDate < end)
              & f.filingDate.dt.year.between(FIRST_YEAR, LAST_YEAR)]
        for x in k.itertuples():
            t = tickers_on(r.company_key, x.filingDate)
            rec = {"company_id": r.company_key, "cik": r.cik, "sec_name": x.company, "tickers": ";".join(t),
                   "year": x.filingDate.year, "tenk_date": x.filingDate.date(), "form": x.form,
                   "report_date": x.reportDate, "accession": x.accessionNumber, "url": x.url,
                   "id_kind": r.kind}
            (rows if t else outside).append(rec)

    out = (pd.DataFrame(rows).drop_duplicates(["company_id", "accession"])
           .sort_values(["company_id", "tenk_date", "accession"]).reset_index(drop=True))
    out["multi_10k"] = out.groupby(["company_id", "year"]).accession.transform("size") > 1
    out["window_open"] = pd.to_datetime(out.tenk_date) + YEAR > TODAY
    out.to_csv(p.processed / "full_rows.csv", index=False)

    comp = (ids.sort_values("start").groupby("company_key")
            .agg(name=("sec_name", "last"), tickers=("ticker", lambda x: ";".join(dict.fromkeys(x))),
                 ciks=("cik", lambda x: ";".join(map(str, dict.fromkeys(x)))))
            .reset_index().rename(columns={"company_key": "company_id"}))
    comp["rows"] = comp.company_id.map(out.groupby("company_id").size()).fillna(0).astype(int)
    comp.to_csv(p.processed / "full_companies.csv", index=False)

    # Checks
    dup_acc = out.groupby("accession").company_id.nunique()
    print(f"rows: {len(out)}; company-years: {out[['company_id', 'year']].drop_duplicates().shape[0]}; "
          f"companies with rows: {out.company_id.nunique()} of {comp.shape[0]}; "
          f"10-Ks under 2+ companies: {(dup_acc > 1).sum()}")
    print("multi_10k company-years:",
          out[out.multi_10k][["company_id", "sec_name", "year"]].drop_duplicates().values.tolist())
    print(f"window open: {out.window_open.sum()}; 10-Ks under an applying ID but outside membership: "
          f"{len(pd.DataFrame(outside).drop_duplicates(['company_id', 'accession'])) if outside else 0}")
    print("no SEC ID:", s[s.cik.isna()].ticker.tolist())
    print("\nrows per filing year:\n" + out.groupby("year").size().to_string())

    # Trial check: same 10-Ks (by accession) as trial_rows.csv for the trial companies.
    tr = p.processed / "trial_rows.csv"
    if tr.exists():
        t = pd.read_csv(tr, dtype=str)
        keys = set(out[out.accession.isin(t.accession)].company_id)
        mine = set(out[out.company_id.isin(keys)].accession)
        print(f"\ntrial check: trial 10-Ks {len(t)}, found {t.accession.isin(out.accession).sum()}; "
              f"extra rows for those companies: {len(mine - set(t.accession))}")
        m = t.merge(out[["accession", "company_id"]], on="accession", suffixes=("_trial", ""))
        print("trial ID -> company key:", m.groupby("company_id_trial").company_id.unique()
              .apply(lambda x: ";".join(x)).to_dict())


if __name__ == "__main__":
    main()
