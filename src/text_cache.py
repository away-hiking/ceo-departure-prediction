"""Plain-text copies of downloaded filings, so feature code doesn't re-parse large HTML each time.

Offline. Reads raw/filings/... (never edits it) and writes processed/filing_text/<same path>.txt.
Text = every text node joined by single spaces (script and style dropped), like
src.download_tenure.text_of but faster (lxml instead of BeautifulSoup).

Usage: .venv/Scripts/python.exe -m src.text_cache --run full --kinds 10-K Proxy
"""
import argparse
import re

import lxml.html
import pandas as pd

from src.paths import run_paths


def decode(raw: bytes) -> str:
    """UTF-8 if valid, else Windows-1252 (older EDGAR filings), with any XML declaration removed."""
    try:
        s = raw.decode("utf-8")
    except UnicodeDecodeError:
        s = raw.decode("cp1252", "replace")
    return re.sub(r"^\s*<\?xml[^>]*\?>", "", s)


def html_text(raw: bytes) -> str:
    s = decode(raw)
    try:
        doc = lxml.html.fromstring(s)
    except Exception:
        return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", s)).strip()
    for bad in doc.xpath("//script|//style"):
        bad.drop_tree()
    return c1_fix(re.sub(r"\s+", " ", " ".join(doc.itertext())).strip())


def c1_fix(t: str) -> str:
    """Old filings write curly quotes as &#146; etc., which decode to C1 control characters."""
    return re.sub(r"[\x80-\x9f]", lambda m: bytes([ord(m.group())]).decode("cp1252", "ignore"), t)


def cached_text(root, file):
    """Text of raw file `file` (path relative to the run root), cached under processed/filing_text/."""
    out = root / "processed" / "filing_text" / (str(file) + ".txt")
    if out.exists():
        return c1_fix(out.read_text(encoding="utf-8"))
    t = html_text((root / file).read_bytes())
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(t, encoding="utf-8")
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--kinds", nargs="+", required=True)
    a = ap.parse_args()
    p = run_paths(a.run)
    m = pd.read_csv(p.processed / "filings_manifest.csv")
    m = m[m.status.eq("ok") & m.kind.isin(a.kinds)]
    for i, f in enumerate(m.file):
        cached_text(p.root, f)
        if i % 50 == 0:
            print(i, len(m), flush=True)
    print("done", len(m))


if __name__ == "__main__":
    main()
