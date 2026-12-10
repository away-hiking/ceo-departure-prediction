"""Find candidate CEO-departure 8-Ks and download them with the two prior 10-Ks.

For each company:
  1. List its 8-K filings that report Item 5.02 (officer/director changes).
  2. Download each one and screen its text for a CEO departure: a sentence that
     mentions the chief executive officer together with a departure word
     (retire, resign, step down, succeed, ...). This is a deliberately broad keyword
     screen. It will let through some non-departures, which a later Claude
     classification step will weed out.
  3. For each candidate, download the two most recent 10-Ks filed *before* the 8-K,
     as business context available at the time.

Outputs (under data/<run>/, see src/paths.py):
  raw/filings/<TICKER>/<filing date>_<form>_<accession>.htm   downloaded documents
  processed/ceo_departure_candidates.csv                       one row per candidate

Usage:
    .venv/Scripts/python.exe -m src.ceo_departures DIS SBUX --since 2018-01-01 --run sample
"""

import argparse
import re
import warnings
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

from src.edgar import download_document, get_filings, set_cache_dir, ticker_to_cik
from src.paths import PROJECT_ROOT, run_paths

CEO_PATTERN = re.compile(r"chief\s+executive\s+officer|\bCEO\b", re.IGNORECASE)
DEPARTURE_PATTERN = re.compile(
    r"retire|resign|step(?:ping|ped)?\s+down|depart|terminat|separat|transition|"
    r"succe(?:ed|ssor|ssion)|cease|leave|leaving|death|passed\s+away|removed",
    re.IGNORECASE,
)
TEN_K_FORMS = ["10-K", "10-K405"]  # 10-K405 is an older variant; amendments are excluded

# Newer filings are inline-XBRL XHTML; the HTML parser reads them fine.
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)


def _local_path(filings_dir: Path, ticker: str, row: pd.Series) -> Path:
    date = row["filingDate"].strftime("%Y-%m-%d")
    suffix = row["primaryDocument"].rsplit(".", 1)[-1]
    return filings_dir / ticker / f"{date}_{row['form']}_{row['accessionNumber']}.{suffix}"


def _text_of(path: Path) -> str:
    html = path.read_bytes()
    return BeautifulSoup(html, "lxml").get_text(" ", strip=True)


def ceo_departure_evidence(text: str) -> str | None:
    """Return the first sentence that pairs the CEO with a departure word, or None."""
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if CEO_PATTERN.search(sentence) and DEPARTURE_PATTERN.search(sentence):
            return sentence[:500]
    return None


def find_candidates(ticker: str, since: str, filings_dir: Path) -> list[dict]:
    cik = ticker_to_cik(ticker)
    filings = get_filings(cik)

    is_8k = filings["form"].isin(["8-K", "8-K/A"])
    has_502 = filings["items"].fillna("").str.split(",").apply(lambda items: "5.02" in items)
    in_range = filings["filingDate"] >= pd.Timestamp(since)
    item_502 = filings[is_8k & has_502 & in_range]
    ten_ks = filings[filings["form"].isin(TEN_K_FORMS)]

    candidates = []
    for _, filing in item_502.iterrows():
        path = download_document(filing["url"], _local_path(filings_dir, ticker, filing))
        evidence = ceo_departure_evidence(_text_of(path))
        if evidence is None:
            continue

        prior = ten_ks[ten_ks["filingDate"] < filing["filingDate"]].head(2)  # newest first
        row = {
            "ticker": ticker,
            "cik": cik,
            "company": filing["company"],
            "event_date": filing["filingDate"].date(),
            "form": filing["form"],
            "accession": filing["accessionNumber"],
            "url": filing["url"],
            "local_path": path.relative_to(PROJECT_ROOT).as_posix(),
            "evidence": evidence,
        }
        for i, (_, ten_k) in enumerate(prior.iterrows(), start=1):
            ten_k_path = download_document(ten_k["url"], _local_path(filings_dir, ticker, ten_k))
            row[f"10k_{i}_date"] = ten_k["filingDate"].date()
            row[f"10k_{i}_url"] = ten_k["url"]
            row[f"10k_{i}_local_path"] = ten_k_path.relative_to(PROJECT_ROOT).as_posix()
        candidates.append(row)

    print(f"{ticker}: {len(item_502)} Item 5.02 8-Ks since {since}, "
          f"{len(candidates)} mention a CEO departure")
    return candidates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("tickers", nargs="+")
    parser.add_argument("--since", default="2018-01-01")
    parser.add_argument("--run", required=True, help="run folder under data/, e.g. sample")
    args = parser.parse_args()

    paths = run_paths(args.run)
    set_cache_dir(paths.raw_edgar)
    rows = []
    for ticker in args.tickers:
        rows.extend(find_candidates(ticker.upper(), args.since, paths.raw_filings))

    df = pd.DataFrame(rows)
    output_csv = paths.processed / "ceo_departure_candidates.csv"
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"\nWrote {len(df)} candidates to {output_csv.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
