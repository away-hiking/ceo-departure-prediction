"""Module 3: score outside AIs' checks of the label hand-check sheet and pick the user's spot checks.

Inputs: one CSV per AI tool in processed/, each the CSV block the tool returned for
src/prompts/label_check_external.md (columns check_id, verdict, correct_result_if_wrong,
announcement_date_found, source, evidence, notes). Defaults: label_check_chatgpt.csv and
label_check_gemini.csv; tools whose file is missing are skipped.

Prints each tool's verdicts by group (priority / random) and where the tools disagree, and writes
processed/label_spot_check.csv for the user to hand-check: every row any tool marked wrong, unsure or left
out, plus 5 random rows that every tool marked correct (seed 1710). Agreement on the random rows is the figure
to report; priority rows were chosen as likely problems.

Usage: .venv/Scripts/python.exe -m src.score_label_check --run full [--tools chatgpt gemini]
"""
import argparse

import pandas as pd

from src.paths import run_paths

N_AGREE, SEED = 5, 1710
VERDICTS = ["correct", "wrong", "unsure"]


def load(path, sheet, tool):
    ai = pd.read_csv(path)
    ai.columns = [c.strip().lower() for c in ai.columns]
    ai["verdict"] = ai.verdict.astype(str).str.strip().str.lower()
    missing = sorted(set(sheet.check_id) - set(ai.check_id))
    if missing:
        print(f"Warning ({tool}): no line for check_id {missing}")
    bad = ai[~ai.verdict.isin(VERDICTS)]
    if len(bad):
        print(f"Warning ({tool}): unexpected verdicts:\n{bad[['check_id', 'verdict']]}")
    keep = ["verdict", "correct_result_if_wrong", "announcement_date_found", "source", "evidence", "notes"]
    ai = ai.set_index("check_id")[[c for c in keep if c in ai.columns]]
    return ai.reindex(sheet.check_id).fillna({"verdict": "missing"}).add_prefix(f"{tool}_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--tools", nargs="+", default=["chatgpt", "gemini"])
    ap.add_argument("--also", nargs="*", default=[], metavar="ID=REASON",
                    help="extra rows for the spot check, e.g. 13='ChatGPT evidence contradicts its note'")
    a = ap.parse_args()
    p = run_paths(a.run)
    sheet = pd.read_csv(p.processed / "hand_check_labels.csv", encoding="utf-8-sig")
    tools = [t for t in a.tools if (p.processed / f"label_check_{t}.csv").exists()]
    if not tools:
        raise SystemExit("No label_check_<tool>.csv files found in processed/")
    m = sheet.set_index("check_id")
    for t in tools:
        m = m.join(load(p.processed / f"label_check_{t}.csv", sheet, t))
    m = m.reset_index()

    for t in tools:
        v = m[f"{t}_verdict"]
        print(f"Verdicts from {t}:")
        print(pd.crosstab(m.group, v, margins=True).to_string())
        rnd = m[m.group.eq("random")]
        judged = rnd[rnd[f"{t}_verdict"].isin(["correct", "wrong"])]
        print(f"  random rows: {int(judged[f'{t}_verdict'].eq('correct').sum())} of {len(judged)} judged correct, "
              f"{int(rnd[f'{t}_verdict'].eq('unsure').sum())} unsure; sources "
              f"{m.get(f'{t}_source', pd.Series(dtype=str)).value_counts(dropna=False).to_dict()}\n")
    if len(tools) > 1:
        cols = [f"{t}_verdict" for t in tools]
        diff = m[m[cols].nunique(axis=1) > 1]
        print(f"Tools disagree on {len(diff)} rows:")
        print(diff[["check_id", "company", "year", "our_result"] + cols].to_string(index=False), "\n")

    vcols = [f"{t}_verdict" for t in tools]
    problem = m[vcols].isin(["wrong", "unsure", "missing"]).any(axis=1)
    all_ok = m[vcols].eq("correct").all(axis=1)
    flagged = m[problem].copy()
    flagged["spot_reason"] = flagged.apply(
        lambda r: "; ".join(f"{t} marked {r[f'{t}_verdict']}" for t in tools
                            if r[f"{t}_verdict"] != "correct"), axis=1)
    extra = dict(x.split("=", 1) for x in a.also)
    added = m[m.check_id.astype(str).isin(extra) & ~problem].copy()
    added["spot_reason"] = added.check_id.astype(str).map(extra)
    pool = m[all_ok & ~m.check_id.astype(str).isin(extra)]
    sample = pool.sample(min(N_AGREE, len(pool)), random_state=SEED)
    spot = pd.concat([flagged, added, sample.assign(spot_reason="random row every tool marked correct")])
    base = ["check_id", "spot_reason", "group", "company", "year", "tenk_date", "answer_window_ends",
            "our_result", "our_reason", "event_date", "departing_ceo", "quote_from_8k", "event_8k", "tenk",
            "edgar_8k_list"]
    ai_cols = [c for t in tools for c in m.columns if c.startswith(f"{t}_")]
    spot = spot[base + ai_cols].assign(**{"YOUR_VERDICT (correct / wrong / unsure)": "", "YOUR_NOTES": ""})
    out = p.processed / "label_spot_check.csv"
    if out.exists():
        raise SystemExit(f"{out.name} exists; not overwriting (it may hold your answers)")
    spot.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"Wrote {len(spot)} rows for your spot check to {out}")
    print(spot[["check_id", "spot_reason", "company", "year", "our_result"]].to_string(index=False))


if __name__ == "__main__":
    main()
