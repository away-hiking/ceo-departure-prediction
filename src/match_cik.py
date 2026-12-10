"""Match S&P 500 tickers (members since 2012) to SEC IDs, using only downloaded files.

Evidence, kept separate so conflicts are visible:
  wiki_cik   CIK on Wikipedia's current-members page (current members only)
  sec_cik    CIK in the SEC's current ticker table (a reused ticker can be the wrong company)
  name_ciks  CIKs whose SEC name equals the company name in Wikipedia's change list

Writes processed/cik_matches.csv. Statuses starting with "agree" have two independent sources;
everything else needs checking.

Usage:
    .venv/Scripts/python.exe -m src.match_cik --run full
"""

import argparse
import json
import re
from collections import defaultdict

import pandas as pd
from bs4 import BeautifulSoup

from src.membership import load_spells
from src.paths import run_paths

SUFFIXES = {"inc", "incorporated", "corp", "corporation", "co", "company", "companies", "ltd",
            "limited", "plc", "llc", "lp", "nv", "sa", "the", "holdings", "holding", "group",
            "and", "new", "de", "class", "a", "b", "c"}


def norm(name: str) -> str:
    name = re.sub(r"/[A-Z]{2,4}/?\s*$", "", name.upper())  # "/DE/" and similar
    words = re.sub(r"[^a-z0-9 ]", " ", name.lower().replace("'", "").replace(".", "")).split()
    return " ".join(w for w in words if w not in SUFFIXES)


def ticker_key(ticker: str) -> str:
    return ticker.upper().replace(".", "-")


def wiki_tables(raw):
    """Current members {ticker: cik} and change-list rows (date, side, ticker, name)."""
    soup = BeautifulSoup(
        (raw / "membership" / "wikipedia_current.html").read_text(encoding="utf-8"), "lxml")
    current = {}
    for tr in soup.find(id="constituents").find_all("tr")[1:]:
        c = [x.get_text(" ", strip=True) for x in tr.find_all(["td", "th"])]
        current[ticker_key(c[0])] = (int(c[6]), c[1])

    soup = BeautifulSoup(
        (raw / "membership" / "wikipedia_changes.html").read_text(encoding="utf-8"), "lxml")
    changes = []
    for tr in soup.find(id="changes").find_all("tr")[2:]:
        c = [x.get_text(" ", strip=True) for x in tr.find_all(["td", "th"])]
        if len(c) < 5:
            print("  short change row skipped:", c)
            continue
        date = pd.to_datetime(c[0])
        for side, tick, name in (("add", c[1], c[2]), ("remove", c[3], c[4])):
            if tick:
                changes.append((date, side, ticker_key(tick), name))
    return current, changes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    paths = run_paths(parser.parse_args().run)
    raw = paths.root / "raw"

    sec_table = json.loads((raw / "edgar" / "company_tickers.json").read_text(encoding="utf-8"))
    sec = {v["ticker"].upper(): (int(v["cik_str"]), v["title"]) for v in sec_table.values()}

    current, changes = wiki_tables(raw)
    names = defaultdict(set)
    for date, _side, tick, name in changes:
        if date >= pd.Timestamp("2005-01-01") and name:
            names[tick].add(name)

    lookup = defaultdict(set)
    wanted = {norm(n) for ns in names.values() for n in ns}
    with (raw / "edgar" / "cik-lookup-data.txt").open(encoding="latin-1") as f:
        for line in f:
            m = re.match(r"(.*):(\d{10}):\s*$", line)
            if m and m.group(1):
                key = norm(m.group(1))
                if key in wanted and key:
                    lookup[key].add(int(m.group(2)))

    spells = load_spells(paths.root.name)
    spells = spells[spells["end_date"].isna() | (spells["end_date"] > "2012-01-01")]
    rows = []
    for tick, g in spells.groupby("ticker"):
        key = ticker_key(tick)
        active = bool(g["end_date"].isna().any())
        wiki_cik = current.get(key, (None, None))[0]
        sec_cik, sec_name = sec.get(key, (None, None))
        by_name = set().union(*(lookup.get(norm(n), set()) for n in names[key])) \
            if key in names else set()
        if active and wiki_cik and wiki_cik == sec_cik:
            status = "agree: wiki + sec"
        elif active and wiki_cik and sec_cik:
            status = "conflict: wiki vs sec"
        elif sec_cik and sec_cik in by_name:
            status = "agree: sec + name"
        elif sec_cik and by_name:
            status = "conflict: sec vs name"
        elif len(by_name) == 1:
            status = "single: name only"
        elif by_name:
            status = "several name matches"
        elif sec_cik:
            status = "single: sec ticker only"
        elif wiki_cik:
            status = "single: wiki only"
        else:
            status = "none"
        rows.append({
            "ticker": tick, "active": active, "status": status,
            "first_start": g["start_date"].min().date(),
            "last_end": None if active else g["end_date"].max().date(),
            "wiki_names": "; ".join(sorted(names.get(key, []))),
            "wiki_cik": wiki_cik, "sec_cik": sec_cik, "sec_name": sec_name,
            "name_ciks": ";".join(map(str, sorted(by_name))),
        })
    out = pd.DataFrame(rows)
    paths.processed.mkdir(parents=True, exist_ok=True)
    out.to_csv(paths.processed / "cik_matches.csv", index=False)
    print(len(out), "tickers")
    print(out.groupby(["active", "status"]).size().to_string())
    print("\nNot agreed (active):")
    print(out[out.active & ~out.status.str.startswith("agree")].to_string())


if __name__ == "__main__":
    main()
