"""Module 3: an AI-readable packet for the outside check of the label hand-check sheet (no AI).

ChatGPT's first pass couldn't use the sheet's links (Excel HYPERLINK formulas, and EDGAR's list page is hard
for AI tools to open). This writes the same 30 rows as plain Markdown, with plain URLs and, for each row,
every 8-K the company filed in the answer window, taken from the SEC's own filing index (cached in
raw/edgar), with item numbers and direct document links. For 8-Ks reporting Item 5.02 (officer changes) or
flagged by our keyword screen, it also quotes the sentences that mention the CEO (from our downloaded copy).

Writes processed/label_check_packet.md.

Usage: .venv/Scripts/python.exe -m src.label_check_packet --run full
"""
import argparse
import re
import warnings

import pandas as pd
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

from src.ceo_departures import CEO_PATTERN
from src.edgar import get_filings, set_cache_dir
from src.paths import run_paths

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
MAX_SENTENCES, MAX_CHARS = 4, 350
URL = re.compile(r'HYPERLINK\("([^"]+)"')


def plain(cell):
    m = URL.search(str(cell))
    return m.group(1) if m else ""


def ceo_sentences(paths):
    out = []
    for path in paths:
        text = BeautifulSoup(path.read_bytes(), "lxml").get_text(" ", strip=True)
        for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text)):
            if CEO_PATTERN.search(s) and len(out) < MAX_SENTENCES:
                out.append(s[:MAX_CHARS])
    return out


def sec_ids_on(ids, cid, day):
    s = ids[ids.company_id.eq(cid) & ids.kind.eq("sec_id")]
    keep = s[(s.start.isna() | (pd.to_datetime(s.start) <= day)) & (s.end.isna() | (pd.to_datetime(s.end) >= day))]
    return [int(v) for v in (keep if len(keep) else s).value]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    p = run_paths(ap.parse_args().run)
    set_cache_dir(p.raw_edgar)
    sheet = pd.read_csv(p.processed / "hand_check_labels.csv", encoding="utf-8-sig")
    ids = pd.read_csv(p.processed / "company_identifiers.csv")
    man = pd.read_csv(p.processed / "filings_manifest.csv")
    man = man[man.status.eq("ok") & (man.part.eq("main") | man.part.str.upper().str.startswith("EX-99"))]
    screen = pd.read_csv(p.processed / "departure_screen.csv")
    flagged = set(screen[screen.flagged].accession)
    cid_of = pd.read_csv(p.processed / "companies.csv").set_index("company").company_id

    lines = ["# Label check packet", "",
             "Plain-text version of hand_check_labels.csv for an outside reviewer. Each row lists every 8-K the "
             "company filed in the answer window, from the SEC's filing index, with item numbers and direct "
             "links. Item 5.02 is the item for officer and director changes, where CEO departures are reported. "
             "For 8-Ks with Item 5.02 or flagged by our keyword screen, the sentences mentioning the CEO are "
             f"quoted (up to {MAX_SENTENCES}, from the main document and press-release exhibits).", ""]
    for r in sheet.itertuples():
        cid = cid_of[r.company]
        start, end = pd.Timestamp(r.tenk_date), pd.Timestamp(r.answer_window_ends)
        lines += [f"## check_id {r.check_id}: {r.company}, {r.year}", "",
                  f"- 10-K filed: {r.tenk_date}; answer window: after {r.tenk_date} up to {r.answer_window_ends}",
                  f"- CEO who signed this 10-K: {r.ceo_signed_10k}; next 10-K signed by: "
                  f"{r.next_10k_signed_by if isinstance(r.next_10k_signed_by, str) else '(no later row)'}",
                  f"- Our result: {r.our_result} ({r.our_reason})"]
        if isinstance(r.event_date, str):
            lines.append(f"- Event we relied on: {r.event_date}, departing CEO {r.departing_ceo}, successor "
                         f"{r.successor if isinstance(r.successor, str) else '(none named)'}")
        if isinstance(r.quote_from_8k, str):
            lines.append(f"- Quote from that 8-K: \"{r.quote_from_8k}\"")
        for label, col in (("Event 8-K", r.event_8k), ("This 10-K", r.tenk)):
            if plain(col):
                lines.append(f"- {label}: {plain(col)}")
        filings = pd.concat([get_filings(c) for c in sec_ids_on(ids, cid, start)])
        win = filings[filings.form.isin(["8-K", "8-K/A"]) & (filings.filingDate > start)
                      & (filings.filingDate <= end)].sort_values("filingDate")
        lines += ["", f"8-Ks filed in the window ({len(win)}):", ""]
        for f in win.itertuples():
            items = f.items if isinstance(f.items, str) and f.items else "(not listed)"
            lines.append(f"- {f.filingDate:%Y-%m-%d} {f.form}, items {items}: {f.url}")
            if "5.02" in items.split(",") or f.accessionNumber in flagged:
                parts = man[man.accession.eq(f.accessionNumber)].sort_values("part", key=lambda s: s.ne("main"))
                quotes = ceo_sentences([p.root / x for x in parts.file])
                if not len(parts):
                    lines.append("  - (not in our download)")
                for q in quotes:
                    lines.append(f"  - \"{q}\"")
                if len(parts) and not quotes:
                    lines.append("  - (no sentence mentions the CEO)")
        lines.append("")
    out = p.processed / "label_check_packet.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out} ({len(sheet)} rows, {out.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
