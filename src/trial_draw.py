"""Draw random trial companies (fixed seed) from processed/cik_map.csv.

Usage: .venv/Scripts/python.exe -m src.trial_draw --run full
"""
import argparse
import random

import pandas as pd

from src.paths import run_paths

SEED = 1710
HAND_PICKED = ["DIS", "SBUX", "CELG", "TWTR", "GPS", "WBA", "CSX", "UAL", "DXC", "BHGE"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    p = run_paths(ap.parse_args().run)
    d = pd.read_csv(p.processed / "cik_map.csv", keep_default_na=False)
    d = d[d.ciks.ne("") & (d.tenks_in_index > 0)]
    # Tickers sharing any SEC ID are one company (renames, share classes).
    groups = []
    for _, r in d.iterrows():
        ids, ticks = set(r.ciks.split(";")), {r.ticker}
        for g in [g for g in groups if g[0] & ids]:
            ids |= g[0]
            ticks |= g[1]
            groups.remove(g)
        groups.append((ids, ticks))
    pool = sorted(sorted(g[1]) for g in groups if not g[1] & set(HAND_PICKED))
    print(len(groups), "companies;", len(pool), "in the draw")
    pick = [t for g in sorted(random.Random(SEED).sample(pool, 10)) for t in g]
    show = d[d.ticker.isin(HAND_PICKED + pick)]
    print(show[["ticker", "names", "first_start", "last_end", "tenks_in_index"]].to_csv(index=False, sep="|"))
    print("random:", pick)


if __name__ == "__main__":
    main()
