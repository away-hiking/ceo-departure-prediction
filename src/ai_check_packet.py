"""Module 4: packet for an outside AI (ChatGPT, Gemini) to cross-check the 80 blind AI answers.

User decision (Nov 29): outside AI cross-check instead of the user's hand check. The outside tools can't open
sec.gov, so the packet is self-contained: the scoring rules, and for each company-year the exact masked text
our model read, followed by the answers to judge. Company names stay masked and the answering model stays
hidden; rows are labeled Row 1..10.

Reads processed/ai_hand_check.csv (the blind lines). Writes, in processed/:
  ai_check_packet_part1.md, ai_check_packet_part2.md   (rows 1-5 and 6-10; each well under 150K tokens)
  ai_check_sheet.csv                                   (80 lines to fill in: verdict, note)
Usage: .venv/Scripts/python.exe -m src.ai_check_packet --run full
"""
import argparse

import pandas as pd

from src.paths import PROJECT_ROOT, run_paths

PROMPTS = PROJECT_ROOT / "src" / "prompts"
CALL_NAME = {"A": "Annual report (10-K) excerpts", "B": "Earnings release excerpts", "C": "Governance excerpts"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    p = run_paths(ap.parse_args().run)
    P = p.processed
    lines = pd.read_csv(P / "ai_hand_check.csv")
    rows = lines[["company", "year"]].drop_duplicates().reset_index(drop=True)
    rows["row"] = [f"Row {i + 1}" for i in range(len(rows))]
    lines = lines.merge(rows, on=["company", "year"])
    rules = "\n\n".join((PROMPTS / f).read_text(encoding="utf-8") for f in
                        ["ai_features_A_10k.md", "ai_features_B_releases.md", "ai_features_C_governance.md"])
    common = (PROMPTS / "ai_features_common.md").read_text(encoding="utf-8")
    for part, sel in (("part1", rows.iloc[:5]), ("part2", rows.iloc[5:])):
        out = [f"# AI feature check packet, {part} ({', '.join(sel.row)})\n",
               "## Instructions the scoring model was given\n", common, "\n## Scoring rules for each feature\n",
               rules, "\n"]
        for r in sel.itertuples():
            out.append(f"\n\n# {r.row}\n")
            sub = lines[lines.row.eq(r.row)]
            for call in "ABC":
                cid_file = sub[sub.text_sent.str.endswith(f"_{call}.txt")].text_sent
                if not len(cid_file):
                    continue
                text = (p.root / cid_file.iloc[0]).read_text(encoding="utf-8")
                out.append(f"\n## {r.row}: {CALL_NAME[call]} (exactly what the scoring model read)\n\n{text}\n")
            out.append(f"\n## {r.row}: answers to check\n")
            for x in sub.itertuples():
                out.append(f"- Line {x.line}. {x.feature} = {x.score}. Quote: \"{x.quote}\". Reason: {x.reason}")
        (P / f"ai_check_packet_{part}.md").write_text("\n".join(out), encoding="utf-8")
    sheet = lines[["line", "row", "feature", "score", "quote", "reason"]].copy()
    sheet["verdict"] = ""   # right / wrong / unsure
    sheet["better_score"] = ""
    sheet["note"] = ""
    sheet.to_csv(P / "ai_check_sheet.csv", index=False)
    for part in ("part1", "part2"):
        n = len((P / f"ai_check_packet_{part}.md").read_text(encoding="utf-8"))
        print(f"ai_check_packet_{part}.md: {n:,} characters (~{n / 2.64 / 1000:.0f}K tokens)")
    print(f"ai_check_sheet.csv: {len(sheet)} lines")


if __name__ == "__main__":
    main()
