"""Module 4, full run: outside-AI confirmation packet for the third drop limit (user decisions, Dec 1 and Dec 6).

Limit (Project_Plan.md, Module 4): an AI feature is dropped if over 30% of ~30 sampled values are marked wrong by both
ChatGPT and Gemini. The user runs both tools from this self-contained packet (no API cost), before the single test run.

Sample: 30 labeled training rows (filing years 2012-2019), one per company, seed 1710, among rows with AI features.
Each row carries all 8 Haiku answers, so every feature gets 30 values (240 lines). The packet holds the instructions and
scoring rules Haiku was given (final prompts) and, per row, the exact masked text it read. Companies, people and years
stay masked; rows are labeled Row 1..30; nothing about departures is included.

Writes, in processed/:
  ai_confirm_packet_part1.md ... partN.md   (whole rows, each part under ~110K tokens)
  ai_confirm_sheet.csv                      (240 lines to fill in: verdict, better_score, note)
  ai_confirm_key.csv                        (row -> company_id, year; ours only, not for the outside tools)
Prompt for the tools: src/prompts/ai_confirm_external.md.
Usage: .venv/Scripts/python.exe -m src.ai_confirm_packet --run full
"""
import argparse

import pandas as pd

from src.paths import PROJECT_ROOT, run_paths

PROMPTS = PROJECT_ROOT / "src" / "prompts"
CALL_NAME = {"A": "Annual report (10-K) excerpts", "B": "Earnings release excerpts", "C": "Governance excerpts"}
CALL_FEATURES = {"A": ["new_risks", "strategic_upheaval", "problem_persistence"],
                 "B": ["guidance_cut", "ceo_tone", "blame_attribution"],
                 "C": ["successor_signals", "shareholder_pressure"]}
N_ROWS, SEED, TRAIN_YEARS = 30, 1710, range(2012, 2020)
MAX_CHARS = 290_000          # ~110K tokens at 2.64 characters per token (measured on Module 3's bill)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    p = run_paths(ap.parse_args().run)
    P = p.processed
    ai = pd.read_csv(P / "full_ai_features.csv").drop(columns="status", errors="ignore")
    b = pd.read_csv(P / "full_baseline_features.csv")[["accession", "status"]]
    pool = ai.merge(b, on="accession")
    pool = pool[pool.status.eq("labeled") & pool.year.isin(TRAIN_YEARS) & pool.ai_missing.eq(0)]
    # Random order, one row per company; row numbers follow the random order, so they say nothing about the company.
    pool = pool.sort_values(["company_id", "year"])          # fixed starting order, so the seed gives the same rows
    rows = (pool.sample(frac=1, random_state=SEED).drop_duplicates("company_id").head(N_ROWS)
            [["company_id", "year"]].reset_index(drop=True))
    rows["row"] = [f"Row {i + 1}" for i in range(len(rows))]

    raw = pd.read_csv(P / "full_ai_features_raw.csv")
    raw = raw[raw.status.eq("ok") & raw.model.eq("haiku") & raw.variant.eq("masked")]
    lines = rows.merge(raw, on=["company_id", "year"])
    order = {f: i for i, f in enumerate(sum(CALL_FEATURES.values(), []))}
    lines = lines.assign(o=lines.feature.map(order), r=lines.row.str.extract(r"(\d+)")[0].astype(int))
    lines = lines.sort_values(["r", "o"]).reset_index(drop=True)
    lines["line"] = range(1, len(lines) + 1)
    assert len(lines) == 8 * len(rows), "every sampled row should have 8 answers"

    common = (PROMPTS / "ai_features_common.md").read_text(encoding="utf-8")
    rules = "\n\n".join((PROMPTS / f).read_text(encoding="utf-8") for f in
                        ["ai_features_A_10k.md", "ai_features_B_releases.md", "ai_features_C_governance.md"])
    head = ["## Instructions the scoring model was given\n", common, "\n## Scoring rules for each feature\n", rules, "\n"]
    blocks = []
    for r in rows.itertuples():
        sub = lines[lines.row.eq(r.row)]
        out = [f"\n\n# {r.row}\n"]
        for call, feats in CALL_FEATURES.items():
            text = (P / "full_ai_inputs" / f"{r.company_id}_{r.year}_{call}.txt").read_text(encoding="utf-8")
            out.append(f"\n## {r.row}: {CALL_NAME[call]} (exactly what the scoring model read)\n\n{text}\n")
            out.append(f"\n## {r.row}: answers to check from these excerpts\n")
            for x in sub[sub.feature.isin(feats)].itertuples():
                quote = "" if pd.isna(x.quote) else x.quote
                out.append(f"- Line {x.line}. {x.feature} = {x.score}. Quote: \"{quote}\". Reason: {x.reason}")
        blocks.append((r.row, "\n".join(out)))
    parts, cur = [], []
    for row, text in blocks:
        if cur and sum(len(t) for _, t in cur) + len(text) > MAX_CHARS:
            parts.append(cur)
            cur = []
        cur.append((row, text))
    parts.append(cur)
    for old in P.glob("ai_confirm_packet_part*.md"):
        old.unlink()
    for i, part in enumerate(parts, 1):
        names = [r for r, _ in part]
        doc = [f"# AI feature confirmation packet, part {i} of {len(parts)} ({names[0]} to {names[-1]})\n"] + head + \
              [t for _, t in part]
        f = P / f"ai_confirm_packet_part{i}.md"
        f.write_text("\n".join(doc), encoding="utf-8")
        n = len(f.read_text(encoding="utf-8"))
        print(f"{f.name}: {names[0]} to {names[-1]}, {n:,} characters (~{n / 2.64 / 1000:.0f}K tokens)")
    sheet = lines[["line", "row", "feature", "score", "quote", "reason"]].copy()
    sheet["verdict"] = ""        # right / wrong / unsure
    sheet["better_score"] = ""
    sheet["note"] = ""
    sheet.to_csv(P / "ai_confirm_sheet.csv", index=False)
    rows[["row", "company_id", "year"]].to_csv(P / "ai_confirm_key.csv", index=False)
    print(f"ai_confirm_sheet.csv: {len(sheet)} lines, {len(rows)} rows, {rows.company_id.nunique()} companies, "
          f"years {sorted(rows.year.value_counts().sort_index().to_dict().items())}")
    print("scores in the sample:", {f: g.score.value_counts().to_dict() for f, g in sheet.groupby("feature")})


if __name__ == "__main__":
    main()
