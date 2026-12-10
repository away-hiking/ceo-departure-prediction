"""Combine verified matches and hand-listed resolutions into processed/cik_map.csv (offline).

Usage: .venv/Scripts/python.exe -m src.build_cik_map --run full
Resolutions were proposed by Claude and kept only with SEC 10-K evidence. A match resting on
today's ticker alone, or on conflicting sources, is not accepted automatically.
"""
import argparse

import pandas as pd

from src.membership import load_spells
from src.paths import PROJECT_ROOT, run_paths
from src.verify_cik import WINDOW_START, coverage, load_company

NO_SEC_FILINGS = {"FRC", "SBNY"}  # banks reporting to bank regulators, not the SEC (from memory)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    p = run_paths(ap.parse_args().run)
    ver = pd.read_csv(p.processed / "cik_verified.csv", keep_default_na=False)
    res = pd.read_csv(PROJECT_ROOT / "src" / "cik_resolutions.csv", dtype=str)
    res = dict(zip(res.ticker, res.ciks))
    spells = load_spells(p.root.name)
    spells = spells[spells.end_date.isna() | (spells.end_date > WINDOW_START)]
    rows = []
    for _, v in ver.iterrows():
        t, g = v.ticker, spells[spells.ticker == v.ticker]
        strong = v.match_status.startswith(("agree", "single: name", "several", "single: wiki"))
        if t in res:
            ciks, how = [int(c) for c in res[t].split(";")], "resolution"
        elif v.result == "settled" and strong:
            ciks, how = [int(v.candidates.split(":")[0])], "auto"
        elif v.match_status.startswith("agree"):
            ciks, how = [], "agreed, no 10-K while in index"
        else:
            ciks, how = [], "unresolved"
        if t in NO_SEC_FILINGS:
            ciks, how = [], "no SEC filings"
        n, names, expected = 0, [], v.expected
        for c in ciks:
            co = load_company(p.raw_edgar, c)
            if co is None:
                names.append(f"{c}: NOT CACHED")
                continue
            k, expected = coverage(co, g)
            n += k
            names.append(co["name"])
        rows.append({"ticker": t, "ciks": ";".join(map(str, ciks)), "names": "; ".join(names),
                     "how": how, "tenks_in_index": n, "expected": round(expected, 1),
                     "result": v.result, "match_status": v.match_status,
                     "first_start": v.first_start, "last_end": v.last_end,
                     "wiki_names": v.wiki_names, "candidates": v.candidates})
    out = pd.DataFrame(rows)
    out.to_csv(p.processed / "cik_map.csv", index=False)
    print(out.how.value_counts().to_string())
    cols = ["ticker", "how", "names", "tenks_in_index", "expected", "first_start", "last_end",
            "wiki_names", "candidates", "match_status"]
    print(out[out.how.isin(["unresolved", "agreed, no 10-K while in index"])][cols].to_csv(index=False, sep="|"))
    short = out[out.ciks.ne("") & (out.tenks_in_index < out.expected - 1.0)]
    print("SHORT\n", short[cols[:7]].to_csv(index=False, sep="|"))
    over = out[out.tenks_in_index > out.expected + 1.5]
    print("OVER\n", over[cols[:7]].to_csv(index=False, sep="|"))
    print("ROWS", len(out), "distinct ciks", len({c for x in out.ciks for c in x.split(";") if c}))


if __name__ == "__main__":
    main()
