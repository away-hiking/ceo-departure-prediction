"""Module 4: blind hand-check sheet for the AI features (Project_Plan.md: the user marks AI answers right or
wrong on 10 company-years, with the model hidden).

Rows: the 10 company-years Opus scored (the first 10 of ai_compare_rows.csv), so all three models answered
them. For each row and feature, one answer is drawn at random (seed 1710) from Haiku, Sonnet or Opus; the
sheet never says which. The key is written to a separate file.

Writes processed/ai_hand_check.csv (for the user) and processed/ai_hand_check_key.csv (model per line).
Won't overwrite an existing sheet.
Usage: .venv/Scripts/python.exe -m src.ai_hand_check --run full
"""
import argparse

import numpy as np
import pandas as pd

from src.ai_feature_report import FEATURES
from src.paths import run_paths

SOURCE = {"new_risks": "A", "strategic_upheaval": "A", "problem_persistence": "A", "guidance_cut": "B",
          "ceo_tone": "B", "blame_attribution": "B", "successor_signals": "C", "shareholder_pressure": "C"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    p = run_paths(ap.parse_args().run)
    P = p.processed
    sheet, keyf = P / "ai_hand_check.csv", P / "ai_hand_check_key.csv"
    if sheet.exists():
        raise SystemExit(f"{sheet.name} exists; not overwritten")
    rows = pd.read_csv(P / "ai_compare_rows.csv").head(10)
    d = pd.read_csv(P / "ai_features_raw.csv")
    d = d[d.status.eq("ok") & d.variant.eq("masked") & d.feature.isin(FEATURES)]
    tenk = pd.read_csv(P / "trial_rows.csv")[["company_id", "year", "tenk_date", "url"]]
    rng = np.random.default_rng(1710)
    out, key = [], []
    for r in rows.itertuples():
        for f in FEATURES:
            ans = d[(d.company_id == r.company_id) & (d.year == r.year) & (d.feature == f)]
            if ans.model.nunique() < 3:
                continue
            pick = ans.iloc[rng.integers(len(ans))]
            t = tenk[(tenk.company_id == r.company_id) & (tenk.year == r.year)].iloc[0]
            n = len(out) + 1
            out.append({"line": n, "company": r.company, "year": r.year, "tenk_date": t.tenk_date,
                        "feature": f, "score": pick.score, "quote": pick.quote, "reason": pick.reason,
                        "quote_found_by_code": pick.quote_verified,
                        "text_sent": f"processed/ai_inputs/{r.company_id}_{r.year}_{SOURCE[f]}.txt",
                        "tenk_link": t.url, "your_verdict (right/wrong/unsure)": "", "your_note": ""})
            key.append({"line": n, "model": pick.model})
    pd.DataFrame(out).to_csv(sheet, index=False)
    pd.DataFrame(key).to_csv(keyf, index=False)
    print(f"{len(out)} answers on {rows.shape[0]} company-years -> {sheet.name}; key -> {keyf.name}")
    print(pd.DataFrame(key).model.value_counts().to_string())


if __name__ == "__main__":
    main()
