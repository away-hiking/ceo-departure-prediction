"""Download the files used to match S&P 500 tickers to SEC IDs (CIKs).

Skips files already present. Stops any download above MAX_BYTES.

Usage:
    .venv/Scripts/python.exe -m src.download_matching --run full
"""

import argparse

import requests

from src.edgar import _user_agent
from src.paths import run_paths

MAX_BYTES = 200 * 1024 * 1024
GENERIC_AGENT = "Mozilla/5.0 (compatible; research-script)"  # no personal details

SEC_FILES = {
    "company_tickers.json": "https://www.sec.gov/files/company_tickers.json",
    "cik-lookup-data.txt": "https://www.sec.gov/Archives/edgar/cik-lookup-data.txt",
}
WIKI_FILES = {
    "wikipedia_current.html": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
    "wikipedia_changes.html":
        "https://en.wikipedia.org/wiki/Historical_components_of_the_S%26P_500",
}


def download(url, dest, agent):
    if dest.exists():
        print(f"already there: {dest.name}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    total = 0
    with requests.get(url, headers={"User-Agent": agent}, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with part.open("wb") as f:
            for chunk in resp.iter_content(1 << 20):
                total += len(chunk)
                if total > MAX_BYTES:
                    raise RuntimeError(f"{url} is over {MAX_BYTES:,} bytes; stopped")
                f.write(chunk)
    part.rename(dest)
    print(f"{dest.name}: {total:,} bytes")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    raw = run_paths(parser.parse_args().run).root / "raw"
    for name, url in SEC_FILES.items():
        download(url, raw / "edgar" / name, _user_agent())
    for name, url in WIKI_FILES.items():
        download(url, raw / "membership" / name, GENERIC_AGENT)


if __name__ == "__main__":
    main()
