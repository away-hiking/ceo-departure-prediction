"""Module 6: prepare narratives for display (offline; no API call). User decision, Dec 6.

Reads processed/full_narratives.csv (Sonnet) and the inputs in full_narrative_inputs/, and sorts every bullet:
  - checked:  passed every check in src/write_narratives.py;
  - inexact:  the claim is backed, but the quote isn't a character-for-character match, the source label is off,
              or the quote is the input's own "none found" marker; shown as written with a "quote not exact" note;
  - replaced: unsupported. A bullet that cites a filing but gives no quote, or uses a number found nowhere in the
              text Claude was given (and not a rounding of a number in its quote). A "raises"/"lowers" bullet is
              replaced by a plain line written by code from the facts table (always true to our data);
  - dropped:  an unsupported "watch" bullet (no factor behind it to fall back on).
Word-count flags are ignored here. Writes processed/full_narratives_display.csv: one line per row, with the
display text and a JSON list of bullets (section, text, sources, quotes, flag).
Usage: .venv/Scripts/python.exe -m src.narrative_display --run full
"""
import argparse
import json
import re

import pandas as pd

from src.paths import run_paths
from src.write_narratives import facts_lines, numbers

SECTIONS = [("raises", "What raises the risk", "RAISE THE ESTIMATE"),
            ("lowers", "What lowers the risk", "LOWER THE ESTIMATE"),
            ("watch", "What to watch", None)]
NOTE_INEXACT = "quote not exact"
NOTE_REPLACED = "written by code from our data: the AI explanation lacked a supporting quote"


def plain_line(fact):
    """A facts-table line in reader terms: drop the log-odds figure and the source name."""
    m = re.match(r"- (.+?): (.+?), (above|below) the training average\. Push on this company: (\w+) .*?\)\. "
                 r"(In the model, .+?)\. Source", fact)
    if not m:
        return re.sub(r"\s*\([+-]?\d+\.\d+ log-odds[^)]*\)", "", fact.lstrip("- ")).split(" Source:")[0]
    label, val, side, strength, pattern = m.groups()
    return f"{label}: {val}, {side} the training average. {pattern} ({strength} push)."


def rounded_in(n, quote):
    """True if n (e.g. 21.9) is a rounding of a number in the quote at thousands/millions/billions scale."""
    try:
        x = float(n)
    except ValueError:
        return False
    for q in numbers(quote):
        try:
            v = float(q)
        except ValueError:
            continue
        if any(abs(round(v / s, 1) - x) < 1e-9 or abs(round(v / s) - x) < 1e-9 for s in (1e3, 1e6, 1e9)):
            return True
    return False


def classify(part, k, it, problems, flat):
    tag = f"{part} {k}"
    mine = [p for p in problems if p == tag or p.startswith(tag + ":") or p.startswith(tag + " quote")]
    mine = [p for p in mine if "words (limit" not in p]
    quotes = [q for q in (it["quote"], it.get("quote_2") or "") if q.strip()]
    sources = [s for s in (it["source"], it.get("source_2") or "") if s.strip()]
    pairs = [(it["source"], it["quote"]), (it.get("source_2") or "", it.get("quote_2") or "")]
    if any(s.strip() and s.strip().upper() != "FACTS TABLE" and not q.strip() for s, q in pairs):
        return "unsupported", "a cited filing has no quote"
    for p in mine:
        m = re.search(r"number ([\d.]+) not in facts or quote", p)
        if m and m.group(1).replace(".", "", 1) and m.group(1) not in flat \
                and not rounded_in(m.group(1), " ".join(quotes)):
            return "unsupported", f"number {m.group(1)} not in the filings"
    return ("inexact", "; ".join(mine)) if mine else ("checked", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    P = run_paths(a.run).processed
    n = pd.read_csv(P / "full_narratives.csv")
    n = n[n.model.eq("sonnet") & n.status.eq("ok")]
    out, log = [], []
    for r in n.itertuples():
        text = (P / "full_narrative_inputs" / f"{r.company_id}_{r.year}.txt").read_text(encoding="utf-8")
        flat = re.sub(r"[\s,]", "", text)
        ans = json.loads(r.answer_json)
        problems = [p.strip() for p in str(r.problems).split(" | ")] if isinstance(r.problems, str) else []
        bullets, body = [], [ans["bottom_line"]]
        for part, title, header in SECTIONS:
            facts = facts_lines(text, header) if header else []
            lines = []
            for k, it in enumerate(ans[part], 1):
                flag, why = classify(part, k, it, problems, flat)
                b = {"section": part, "text": it["text"],
                     "sources": [s for s in (it["source"], it.get("source_2") or "") if s.strip()],
                     "quotes": [q for q in (it["quote"], it.get("quote_2") or "") if q.strip()],
                     "flag": flag, "why": why}
                if flag == "unsupported":
                    log.append({"company_id": r.company_id, "year": r.year, "section": part, "item": k, "why": why,
                                "original": it["text"]})
                    if part == "watch" or k > len(facts):
                        b["flag"] = "dropped"
                        bullets.append(b)
                        continue
                    b.update(text=plain_line(facts[k - 1]), sources=["FACTS TABLE"], quotes=[], flag="replaced")
                bullets.append(b)
                src = "; ".join(b["sources"])
                note = {"inexact": f" ({NOTE_INEXACT})", "replaced": f" ({NOTE_REPLACED})"}.get(b["flag"], "")
                lines.append(f"- {b['text']} [{src}]{note}")
            body.append(f"{title}\n" + ("\n".join(lines) if lines else "- None stood out."))
        flags = pd.Series([b["flag"] for b in bullets]).value_counts().to_dict()
        out.append({"company_id": r.company_id, "year": r.year, "masked": r.masked, "narrative": "\n\n".join(body),
                    "bullets_json": json.dumps(bullets), **{f"n_{f}": flags.get(f, 0)
                                                           for f in ("checked", "inexact", "replaced", "dropped")}})
    d = pd.DataFrame(out)
    d.to_csv(P / "full_narratives_display.csv", index=False)
    pd.DataFrame(log).to_csv(P / "full_narratives_replaced.csv", index=False)
    print(f"{len(d)} narratives; bullets: " + ", ".join(f"{f} {int(d[f'n_{f}'].sum())}"
                                                       for f in ("checked", "inexact", "replaced", "dropped")))
    print(f"narratives with every bullet checked: {(d.n_inexact + d.n_replaced + d.n_dropped).eq(0).sum()}")
    print(pd.DataFrame(log).to_string(index=False))


if __name__ == "__main__":
    main()
