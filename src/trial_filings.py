"""List each trial company's 10-Ks by calendar year, 2012-2026 (offline, cached indexes).

Writes processed/trial_tenks.csv: one row per company and year, with a reason when nothing counts.

Usage: .venv/Scripts/python.exe -m src.trial_filings --run full
"""
import argparse

import pandas as pd

from src.edgar import get_filings, set_cache_dir
from src.membership import load_spells
from src.paths import run_paths

TODAY = pd.Timestamp("2026-11-25")
# company: (tickers in the membership list, [(SEC ID, first date used, last date used)])
ALL = ("1990-01-01", "2030-01-01")
TRIAL = {
    "Disney": (["DIS"], [(1001039, "1990-01-01", "2019-03-19"), (1744489, "2019-03-20", ALL[1])]),
    "Starbucks": (["SBUX"], [(829224, *ALL)]),
    "Celgene": (["CELG"], [(816284, *ALL)]),
    "Twitter": (["TWTR"], [(1418091, *ALL)]),
    "Gap": (["GPS"], [(39911, *ALL)]),
    "Walgreens": (["WBA"], [(104207, *ALL), (1618921, *ALL)]),
    "CSX": (["CSX"], [(277948, *ALL)]),
    "United Airlines": (["UAL"], [(100517, *ALL)]),
    "DXC": (["DXC"], [(23082, "1990-01-01", "2017-05-31"), (1688568, "2017-06-01", ALL[1])]),
    "Baker Hughes": (["BHGE", "BKR"], [(808362, "1990-01-01", "2017-07-02"),
                                       (1701605, "2017-07-03", ALL[1])]),
    "Apollo": (["APO"], [(1858681, *ALL)]),
    "Cadence": (["CDNS"], [(813672, *ALL)]),
    "KLA": (["KLAC"], [(319201, *ALL)]),
    "Lamb Weston": (["LW"], [(1679273, *ALL)]),
    "Otis": (["OTIS"], [(1781335, *ALL)]),
    "PPL": (["PPL"], [(922224, *ALL)]),
    "Public Storage": (["PSA"], [(1393311, *ALL)]),
    "SanDisk (old)": (["SNDK"], [(1000180, *ALL)]),
    "SanDisk (new)": (["SNDK"], [(2023554, *ALL)]),
    "Target": (["TGT"], [(27419, *ALL)]),
    "Take-Two": (["TTWO"], [(946581, *ALL)]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    p = run_paths(ap.parse_args().run)
    set_cache_dir(p.raw_edgar)
    spells = load_spells(p.root.name)
    rows = []
    for company, (ticks, ids) in TRIAL.items():
        g = spells[spells.ticker.isin(ticks)]
        frames = []
        for cik, first, last in ids:
            df = get_filings(cik)
            df = df[df.form.isin(["10-K", "10-KT"]) & (df.filingDate >= first) & (df.filingDate <= last)]
            frames.append(df)
            if not len(df):
                print("NO 10-Ks:", company, cik)
            else:
                print(company, "|", df.company.iloc[0], cik, len(df))
        f = pd.concat(frames)
        for year in range(2012, 2027):
            y = f[f.filingDate.dt.year == year].sort_values("filingDate")
            ok = [d for d in y.filingDate
                  if ((g.start_date <= d) & (g.end_date.isna() | (g.end_date > d))).any()]
            lo, hi = pd.Timestamp(year, 1, 1), min(pd.Timestamp(year, 12, 31), TODAY)
            in_year = ((g.start_date <= hi) & (g.end_date.isna() | (g.end_date > lo))).any()
            if len(ok) > 1:
                status = "two or more 10-Ks"
            elif ok:
                status = "ok"
            elif len(y):
                status = "filed while not in index"
            elif in_year:
                status = "in index, no 10-K"
            else:
                status = "not in index, no 10-K"
            rows.append({"company": company, "year": year, "status": status,
                         "filed": ";".join(f"{r.filingDate.date()} ({r.form}, FY end {r.reportDate})"
                                           for r in y.itertuples())})
    out = pd.DataFrame(rows)
    out.to_csv(p.processed / "trial_tenks.csv", index=False)
    print(out.status.value_counts().to_string())
    print(out.pivot(index="company", columns="year", values="status").replace(
        {"ok": "Y", "filed while not in index": "n", "in index, no 10-K": "GAP",
         "not in index, no 10-K": ".", "two or more 10-Ks": "2+"}).to_string())
    print(out[out.status.isin(["in index, no 10-K", "two or more 10-Ks"])].to_string())
    print(out[out.company.isin(["Twitter", "Gap", "SanDisk (new)", "SanDisk (old)", "Walgreens", "DXC", "Baker Hughes", "Lamb Weston", "Otis", "Disney"])
              & out.filed.ne("")][["company", "year", "status", "filed"]].to_string())


if __name__ == "__main__":
    main()
