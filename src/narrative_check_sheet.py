"""Module 6: packet for an outside AI (ChatGPT, Gemini) to cross-check the 10 past-case narratives.

User decision (Dec 1): ChatGPT and Gemini cross-check the narratives instead of the user's hand check (as in
Module 4). Each tool checks every claim in all 10 cases (the plan's full/skim split saved human time, which
doesn't apply here) and rates each narrative's usefulness 1-5.

The packet is self-contained and masked, like the narratives: the writer's instructions, then for each case the
exact text the writer read (facts table and filing excerpts) and the narrative's claims. Cases are in random
order (seed 1710) and labeled Case 1..10. Real company, year and outcome go only to the key file, which the
tools never see, so neither the company nor whether the CEO left colours their verdicts.

Writes, in processed/:
  narrative_check_packet_part1.md, narrative_check_packet_part2.md   (cases 1-5 and 6-10)
  narrative_check_claims.csv   one line per claim, to fill in: verdict (right/partly/wrong/unsupported/unsure), note
  narrative_check_cases.csv    one line per case, to fill in: usefulness_1to5, note
  narrative_check_key.csv      line -> company, year, outcome, our code checks (for scoring only)
The tools' returns go to narrative_check_{claims,cases}_{chatgpt,gemini}.csv; scored by
src/score_narrative_checks.py. Won't overwrite sheets that have entries.
Usage: .venv/Scripts/python.exe -m src.narrative_check_sheet --run full
"""
import argparse
import json

import pandas as pd

from src.paths import PROJECT_ROOT, run_paths
from src.write_narratives import MASKED_NOTE, PROMPT, check

SEED = 1710


def filled(f, cols):
    return f.exists() and pd.read_csv(f, dtype=str)[cols].notna().any().any()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    P = run_paths(ap.parse_args().run).processed
    claims_f, cases_f = P / "narrative_check_claims.csv", P / "narrative_check_cases.csv"
    for f, cols in ((claims_f, ["verdict", "note"]), (cases_f, ["usefulness_1to5", "note"])):
        if f.exists() and set(cols) <= set(pd.read_csv(f, nrows=0).columns) and filled(f, cols):
            raise SystemExit(f"{f} has entries; not overwriting.")
    rows = pd.read_csv(P / "narrative_rows.csv")
    rows = rows[rows.masked].copy()
    n = pd.read_csv(P / "narratives.csv")
    rows = rows.merge(n[n.model.eq("sonnet")][["company_id", "year", "narrative", "answer_json"]],
                      on=["company_id", "year"])
    rows = rows.sample(frac=1, random_state=SEED).reset_index(drop=True)
    rows["case"] = [f"Case {i + 1}" for i in range(len(rows))]

    claims, key, blocks = [], [], {}
    line = 0
    for r in rows.itertuples():
        text = (P / "narrative_inputs" / f"{r.company_id}_{r.year}.txt").read_text(encoding="utf-8")
        ans = json.loads(r.answer_json)
        _, _, problems = check(ans, text)
        items = [("bottom line", 1, {"text": ans["bottom_line"], "source": "FACTS TABLE", "quote": ""})]
        items += [(part, k, it) for part in ("raises", "lowers", "watch") for k, it in enumerate(ans[part], 1)]
        listing = []
        for part, k, it in items:
            line += 1
            claims.append({"line": line, "case": r.case, "part": part, "item": k, "claim": it["text"],
                           "source_cited": it["source"], "quote": it["quote"], "verdict": "", "note": ""})
            key.append({"line": line, "case": r.case, "company": r.company, "year": r.year,
                        "outcome": {1: "left", 0: "stayed"}.get(r.label, ""), "code_check": "; ".join(
                            p.split(": ", 1)[1] for p in problems if p.startswith(f"{part} {k}:")) or "ok"})
            listing.append(f"- Line {line} ({part} {k}). Claim: {it['text']}\n  Source cited: {it['source']}"
                           + (f"\n  Quote: \"{it['quote']}\"" if it["quote"] else ""))
        blocks[r.case] = (f"\n\n# {r.case}\n\n## {r.case}: text the writer read\n\n{text}\n\n"
                          f"## {r.case}: explanation as written\n\n{r.narrative}\n\n"
                          f"## {r.case}: claims to check\n\n" + "\n".join(listing) + "\n")
    head = ("## Instructions the writer was given\n\n" + PROMPT + MASKED_NOTE + "\n")
    for part, sel in (("part1", rows.case[:5]), ("part2", rows.case[5:])):
        body = f"# Narrative check packet, {part} ({', '.join(sel)})\n\n" + head + "".join(blocks[c] for c in sel)
        (P / f"narrative_check_packet_{part}.md").write_text(body, encoding="utf-8")
        print(f"narrative_check_packet_{part}.md: {len(body):,} characters (~{len(body) / 2.64 / 1000:.0f}K tokens)")
    pd.DataFrame(claims).to_csv(claims_f, index=False)
    pd.DataFrame({"case": rows.case, "usefulness_1to5": "", "note": ""}).to_csv(cases_f, index=False)
    pd.DataFrame(key).to_csv(P / "narrative_check_key.csv", index=False)
    k = pd.DataFrame(key)
    print(f"{len(claims)} claims in {len(rows)} cases; our code flagged {(k.code_check != 'ok').sum()}")
    print(k.groupby("case", sort=False)[["company", "year", "outcome"]].first().to_string())


if __name__ == "__main__":
    main()
