"""Minimal SEC EDGAR client: company lookup, filing history, and 8-K Item 5.02 filings.

SEC rules (https://www.sec.gov/os/accessing-edgar-data):
  - Every request must send a User-Agent identifying you, e.g. "Jane Doe jane@example.com".
  - Stay under 10 requests per second.

Filing indexes are cached under data/<run>/raw/edgar/ (see src/paths.py) so repeated runs
don't re-download. Call set_cache_dir() to choose the run's folder.

Usage:
    .venv/Scripts/python.exe -m src.edgar AAPL MSFT --since 2018-01-01 --run sample
"""

import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

from src.paths import PROJECT_ROOT, run_paths

MIN_SECONDS_BETWEEN_REQUESTS = 0.15  # ~7 requests/second, under the SEC's limit of 10

load_dotenv(PROJECT_ROOT / ".env")

_session = requests.Session()
_last_request_time = 0.0
_cache_dir: Path | None = None


def set_cache_dir(path: Path) -> None:
    """Choose where filing indexes are cached (normally a run's raw/edgar folder)."""
    global _cache_dir
    _cache_dir = path


def _user_agent() -> str:
    ua = os.getenv("SEC_USER_AGENT", "").strip()
    if not ua or "@" not in ua:
        raise RuntimeError(
            "Set SEC_USER_AGENT in .env to your name and email, "
            'e.g. SEC_USER_AGENT="Jane Doe jane@example.com"'
        )
    return ua


def _get(url: str) -> requests.Response:
    """GET from the SEC with the required User-Agent and rate limiting."""
    global _last_request_time
    wait = MIN_SECONDS_BETWEEN_REQUESTS - (time.monotonic() - _last_request_time)
    if wait > 0:
        time.sleep(wait)
    _last_request_time = time.monotonic()  # the limit is timed from request start to start
    resp = _session.get(url, headers={"User-Agent": _user_agent()}, timeout=60)
    resp.raise_for_status()
    return resp


def _get_json(url: str, cache_name: str, refresh: bool = False) -> dict:
    """GET a JSON document from the SEC, using a local cache."""
    if _cache_dir is None:
        raise RuntimeError("Call set_cache_dir() before fetching EDGAR indexes.")
    cache_path = _cache_dir / cache_name
    if cache_path.exists() and not refresh:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    data = _get(url).json()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(data), encoding="utf-8")
    return data


def download_document(url: str, dest: Path, refresh: bool = False) -> Path:
    """Download a filing document (e.g., an 8-K or 10-K .htm) to dest, unless already there."""
    if dest.exists() and not refresh:
        return dest
    content = _get(url).content
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(content)
    return dest


def get_company_tickers(refresh: bool = False) -> pd.DataFrame:
    """All companies with a ticker on EDGAR: columns cik, ticker, name."""
    data = _get_json(
        "https://www.sec.gov/files/company_tickers.json", "company_tickers.json", refresh
    )
    df = pd.DataFrame(data.values()).rename(columns={"cik_str": "cik", "title": "name"})
    return df[["cik", "ticker", "name"]]


def ticker_to_cik(ticker: str) -> int:
    tickers = get_company_tickers()
    match = tickers[tickers["ticker"].str.upper() == ticker.upper()]
    if match.empty:
        raise ValueError(f"Ticker not found on EDGAR: {ticker}")
    return int(match.iloc[0]["cik"])


def get_filings(cik: int, refresh: bool = False) -> pd.DataFrame:
    """Full filing history for a company (all forms), one row per filing.

    The submissions API returns the most recent ~1,000 filings inline and older ones in
    separate pages. Large companies file many Form 4s, so the older pages are needed to
    reach back several years.
    """
    padded = f"{cik:010d}"
    sub = _get_json(
        f"https://data.sec.gov/submissions/CIK{padded}.json", f"CIK{padded}.json", refresh
    )
    frames = [pd.DataFrame(sub["filings"]["recent"])]
    for page in sub["filings"].get("files", []):
        older = _get_json(
            f"https://data.sec.gov/submissions/{page['name']}", page["name"], refresh
        )
        frames.append(pd.DataFrame(older))

    df = pd.concat(frames, ignore_index=True)
    if df.empty:  # some SEC IDs have no filings; the columns then have no string type
        return df.assign(cik=cik, company=sub.get("name"), url=None)
    df["cik"] = cik
    df["company"] = sub.get("name")
    df["filingDate"] = pd.to_datetime(df["filingDate"])
    df["url"] = (
        f"https://www.sec.gov/Archives/edgar/data/{cik}/"
        + df["accessionNumber"].str.replace("-", "")
        + "/"
        + df["primaryDocument"]
    )
    return df.sort_values("filingDate", ascending=False, ignore_index=True)


def get_item_502_filings(cik: int, since: str | None = None) -> pd.DataFrame:
    """8-K filings that report Item 5.02 (departure/appointment of directors or officers).

    Item 5.02 covers all officers and directors, not just the CEO, so these are
    candidate departure events that still need classifying.
    """
    df = get_filings(cik)
    is_8k = df["form"].isin(["8-K", "8-K/A"])
    has_502 = df["items"].fillna("").str.split(",").apply(lambda items: "5.02" in items)
    out = df[is_8k & has_502]
    if since:
        out = out[out["filingDate"] >= pd.Timestamp(since)]
    return out[["cik", "company", "form", "filingDate", "items", "accessionNumber", "url"]]


def main() -> None:
    parser = argparse.ArgumentParser(description="List 8-K Item 5.02 filings for tickers.")
    parser.add_argument("tickers", nargs="+")
    parser.add_argument("--since", default="2018-01-01")
    parser.add_argument("--run", required=True, help="run folder under data/, e.g. sample")
    args = parser.parse_args()

    set_cache_dir(run_paths(args.run).raw_edgar)
    for ticker in args.tickers:
        cik = ticker_to_cik(ticker)
        filings = get_item_502_filings(cik, since=args.since)
        print(f"\n{ticker} (CIK {cik}): {len(filings)} Item 5.02 filings since {args.since}")
        if not filings.empty:
            print(
                filings[["filingDate", "form", "items", "url"]]
                .head(10)
                .to_string(index=False)
            )


if __name__ == "__main__":
    main()
