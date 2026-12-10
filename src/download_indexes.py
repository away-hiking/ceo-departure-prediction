"""Download SEC filing indexes for every candidate SEC ID in processed/cik_matches.csv.

Cached files are skipped. Stops if raw/edgar grows by more than 1 GB. Failures are listed and
saved, never silently dropped.

Usage:
    .venv/Scripts/python.exe -m src.download_indexes --run full --limit 20
"""

import argparse

import pandas as pd
import requests

from src.edgar import get_filings, set_cache_dir
from src.paths import run_paths

MAX_BYTES = 1024 ** 3


def candidate_ciks(matches: pd.DataFrame) -> list[int]:
    ciks: list[int] = []
    for _, r in matches.iterrows():
        found = [int(float(r[c])) for c in ("wiki_cik", "sec_cik") if r[c] != ""]
        found += [int(x) for x in r["name_ciks"].split(";") if x]
        ciks += found
    return list(dict.fromkeys(ciks))


def folder_bytes(folder) -> int:
    return sum(p.stat().st_size for p in folder.glob("*.json"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--limit", type=int, help="only the first N candidates")
    args = parser.parse_args()
    paths = run_paths(args.run)
    set_cache_dir(paths.raw_edgar)

    matches = pd.read_csv(paths.processed / "cik_matches.csv", keep_default_na=False)
    ciks = candidate_ciks(matches)
    if args.limit:
        ciks = ciks[: args.limit]
    start_bytes, failures, errors_in_row = folder_bytes(paths.raw_edgar), [], 0
    for i, cik in enumerate(ciks, 1):
        try:
            df = get_filings(cik)
            errors_in_row = 0
            if args.limit:
                tenk = df[df["form"].isin(["10-K", "10-K405"])]["filingDate"]
                print(cik, df["company"].iloc[0], len(df), "filings;", len(tenk), "10-Ks",
                      tenk.min().date() if len(tenk) else "", tenk.max().date() if len(tenk) else "")
            if df.empty:
                failures.append((cik, "no filings"))
        except requests.RequestException as e:
            failures.append((cik, str(e)))
            errors_in_row += 1
            refused = e.response is not None and e.response.status_code in (403, 429)
            if refused or errors_in_row >= 5:
                print("stopping: the SEC is refusing requests or errors are repeating:", e)
                break
        except (KeyError, ValueError, IndexError) as e:
            failures.append((cik, f"{type(e).__name__}: {e}"))
        if i % 50 == 0:
            print(f"{i}/{len(ciks)}", flush=True)
            if folder_bytes(paths.raw_edgar) - start_bytes > MAX_BYTES:
                print("stopping: over 1 GB")
                break
    print(f"done; downloaded {(folder_bytes(paths.raw_edgar) - start_bytes) / 1e6:.0f} MB; "
          f"{len(failures)} failures")
    for f in failures:
        print("  FAILED", *f)
    pd.DataFrame(failures, columns=["cik", "error"]).to_csv(
        paths.processed / "index_failures.csv", index=False)


if __name__ == "__main__":
    main()
