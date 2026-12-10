"""Module 3, step 1: keyword screen of every downloaded 8-K for a possible CEO departure (no AI).

Reads each 8-K's main document and its Exhibit 99 files (the press release often carries the
news). An 8-K is flagged if any sentence pairs "chief executive officer"/"CEO" with a departure
word (the rule in src/ceo_departures.py) or a handover word (WIDER: "executive chair", "promoted",
"appointed", "named", "assume", "become"). WIDER was added after the trial missed two handovers to
executive chair (Starbucks Dec 2016, Celgene Jan 2016). Deliberately broad: Claude classifies the flags.

Writes processed/departure_screen.csv: one row per 8-K (all of them, flagged or not), with the
first evidence sentence, the number of matching sentences, and whether the filing lists Item 5.02.

Full run (--source full, default; Dec 3, 2026): the same rule on every 8-K in full_filings_manifest.csv (main
document and Exhibit 99 files); text through the text cache (src/text_cache.py, lxml, saved under
processed/filing_text/ for the classifier and features). Writes processed/full_departure_screen.csv;
--companies limits it to some company keys (a test then writes full_departure_screen_sample.csv).
The trial version (--source trial) is unchanged and writes departure_screen.csv.

Usage: .venv/Scripts/python.exe -m src.screen_departures --run full [--companies K1001039 K27419]
       .venv/Scripts/python.exe -m src.screen_departures --run full --source trial
"""
import argparse
import re
import time
import warnings

import pandas as pd
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

from src.ceo_departures import CEO_PATTERN, DEPARTURE_PATTERN
from src.paths import run_paths

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
WIDER = re.compile(r"executive\s+chair|promot|appoint|named|assum|becom", re.IGNORECASE)


def sentences(path):
    text = BeautifulSoup(path.read_bytes(), "lxml").get_text(" ", strip=True)
    return re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text))


def split(text):
    return re.split(r"(?<=[.!?])\s+", text)


def screen(cid, acc, g, read):
    hits = []
    for f in g.sort_values("part", key=lambda s: s.ne("main")).itertuples():
        for s in read(f.file):
            if CEO_PATTERN.search(s):
                if DEPARTURE_PATTERN.search(s):
                    hits.append(("departure", f.part, s[:500]))
                elif WIDER.search(s):
                    hits.append(("handover", f.part, s[:500]))
    return {"company_id": cid, "filed": g.filed.iloc[0], "accession": acc,
            "kind": g.kind.iloc[0], "form": g.form.iloc[0], "item_502": g.kind.iloc[0] == "8-K 5.02",
            "parts": len(g), "flagged": bool(hits), "n_hits": len(hits),
            "rule": "departure" if any(h[0] == "departure" for h in hits) else ("handover" if hits else ""),
            "hit_part": hits[0][1] if hits else "", "evidence": hits[0][2] if hits else ""}


def full_main(p, companies=None):
    from src.text_cache import cached_text
    m = pd.read_csv(p.processed / "full_filings_manifest.csv", dtype=str)
    m = m[m.kind.str.startswith("8-K") & m.status.eq("ok")
          & (m.part.eq("main") | m.part.str.upper().str.startswith("EX-99"))]
    if companies:
        m = m[m.company_id.isin(companies)]
    groups = list(m.groupby(["company_id", "accession"], sort=False))
    t0, out = time.time(), []
    for i, ((cid, acc), g) in enumerate(groups):
        out.append(screen(cid, acc, g, lambda f: split(cached_text(p.root, f))))
        if (i + 1) % 2000 == 0:
            print(f"{i + 1}/{len(groups)} 8-Ks, {time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame(out).sort_values(["company_id", "filed"])
    name = "full_departure_screen" + ("_sample" if companies else "") + ".csv"
    df.to_csv(p.processed / name, index=False)
    print(f"wrote processed/{name}: {len(df)} 8-Ks, {df.flagged.sum()} flagged, {time.time() - t0:.0f} s")
    print(df.groupby("kind").agg(eightks=("flagged", "size"), flagged=("flagged", "sum"),
                                 handover_only=("rule", lambda r: (r == "handover").sum())).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--source", choices=["full", "trial"], default="full")
    ap.add_argument("--companies", nargs="+")
    a = ap.parse_args()
    p = run_paths(a.run)
    if a.source == "full":
        return full_main(p, a.companies)
    m = pd.read_csv(p.processed / "filings_manifest.csv")
    m = m[m.kind.str.startswith("8-K") & m.status.eq("ok")
          & (m.part.eq("main") | m.part.str.upper().str.startswith("EX-99"))]
    out = []
    for (cid, acc), g in m.groupby(["company_id", "accession"], sort=False):
        hits = []
        for f in g.sort_values("part", key=lambda s: s.ne("main")).itertuples():
            for s in sentences(p.root / f.file):
                if CEO_PATTERN.search(s):
                    if DEPARTURE_PATTERN.search(s):
                        hits.append(("departure", f.part, s[:500]))
                    elif WIDER.search(s):
                        hits.append(("handover", f.part, s[:500]))
        out.append({"company_id": cid, "filed": g.filed.iloc[0], "accession": acc,
                    "kind": g.kind.iloc[0], "item_502": g.kind.iloc[0] == "8-K 5.02",
                    "parts": len(g), "flagged": bool(hits), "n_hits": len(hits),
                    "rule": "departure" if any(h[0] == "departure" for h in hits) else ("handover" if hits else ""),
                    "hit_part": hits[0][1] if hits else "", "evidence": hits[0][2] if hits else ""})
    df = pd.DataFrame(out).sort_values(["company_id", "filed"])
    df.to_csv(p.processed / "departure_screen.csv", index=False)
    print(df.groupby("kind").agg(eightks=("flagged", "size"), flagged=("flagged", "sum"),
                                 handover_only=("rule", lambda r: (r == "handover").sum())).to_string())


if __name__ == "__main__":
    main()
