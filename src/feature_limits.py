"""Module 4/5: the feature drop limits on full-run training rows (user decisions, Dec 1; Project_Plan.md, Module 4).

On labeled rows with filing years 2012-2019, before training and without looking at departures:
  - blank: a feature blank in over 20% of rows is dropped;
  - rare: a feature with fewer than 20 rows differing from its most common value is dropped.
The third limit (AI features: over 30% of ~30 sampled values marked wrong by both ChatGPT and Gemini) comes from the
outside-AI confirmation check and is added later.

"Blank" means truly missing. For AI features "no_information" is an answer, not a blank (Project_Plan.md, Module 4:
"'no information' is its own answer"; user, Dec 6). guidance_cut and problem_persistence code it as 0 plus a flag
(no_guidance, persistence_no_info); with the flag in the model, the fill value doesn't matter. For the other AI scores
it stays blank here and is counted as blank (all under 8%). Derived flags are checked as columns. Rows with no AI
features at all (ai_missing) count as blank. Baseline zeros that mean "not found" are blanked first: total revenue of
exactly 0 and a market-value change of exactly 0 (user, Dec 6).
Writes processed/full_feature_limits.csv. Usage: .venv/Scripts/python.exe -m src.feature_limits --run full
"""
import argparse

import numpy as np
import pandas as pd

from src.paths import run_paths

TRAIN_YEARS = range(2012, 2020)
BLANK_MAX, RARE_MIN = 0.20, 20
BASE_CONT = ["tenure_years", "ceo_age", "total_revenue", "revenue_growth_1y", "revenue_cagr_2y",
             "net_margin_change_pp", "ebitda_margin_change_pp", "net_debt_to_ebitda", "goodwill_writedown",
             "market_value_change_1y", "say_on_pay_pct", "risk_len_change_pct"]
BASE_OTHER = ["net_loss", "restatement_8k", "exec_departures_n", "director_departures_n", "schedule_13d",
              "proxy_fight_dfan14a", "kw_guidance_cut_n", "kw_successor_n", "kw_pressure_n", "ebitda_not_meaningful"]
AI_SCORES = ["new_risks", "guidance_cut", "ceo_tone", "strategic_upheaval", "successor_signals",
             "shareholder_pressure", "problem_persistence"]
AI_OTHER = ["no_guidance", "persistence_no_info", "blame_outside", "blame_mixed_or_owned"]


def training_table(P):
    b = pd.read_csv(P / "full_baseline_features.csv")
    a = pd.read_csv(P / "full_ai_features.csv", dtype={"accession": str}).drop(columns=["tenk_date", "status"], errors="ignore")
    d = b.merge(a, on=["company_id", "year", "accession"], how="left", validate="1:1")
    fl = pd.read_csv(P / "full_baseline_flags.csv")
    nm = fl[(fl.feature == "net_debt_to_ebitda") & fl.note.str.contains("EBITDA missing or negative|financial firm",
                                                                        na=False)]
    d["ebitda_not_meaningful"] = d.accession.isin(set(nm.accession)).astype(int)
    d = d[d.status.eq("labeled") & d.year.isin(TRAIN_YEARS)].copy()
    miss = d.ai_missing.eq(1)
    d["no_guidance"] = np.where(miss, np.nan, (d.guidance_cut == "no_information").astype(float))
    d["persistence_no_info"] = np.where(miss, np.nan, (d.problem_persistence == "no_information").astype(float))
    d["blame_outside"] = np.where(miss, np.nan, (d.blame_attribution == "outside").astype(float))
    d["blame_mixed_or_owned"] = np.where(miss, np.nan, d.blame_attribution.isin(["mixed", "owned"]).astype(float))
    d["guidance_cut"] = d.guidance_cut.replace("no_information", "0")
    d["problem_persistence"] = d.problem_persistence.replace("no_information", "0")
    d.loc[d.total_revenue.eq(0), "total_revenue"] = np.nan                # "revenue not found" (25 rows, all years)
    d.loc[d.market_value_change_1y.eq(0), "market_value_change_1y"] = np.nan   # extraction misses (51 rows)
    for c in AI_SCORES:
        d[c] = pd.to_numeric(d[c].replace("no_information", np.nan))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    P = run_paths(ap.parse_args().run).processed
    d = training_table(P)
    print(f"training rows (labeled, {TRAIN_YEARS.start}-{TRAIN_YEARS.stop - 1}): {len(d)}")
    out = []
    for group, cols in [("baseline", BASE_CONT + BASE_OTHER), ("ai", AI_SCORES + AI_OTHER)]:
        for c in cols:
            v = d[c]
            blank = v.isna().mean()
            top = v.dropna().value_counts()
            differ = int(top.iloc[1:].sum()) if len(top) else 0
            reasons = ([f"blank {blank:.1%} > 20%"] if blank > BLANK_MAX else []) + \
                      ([f"only {differ} rows differ from the most common value"] if differ < RARE_MIN else [])
            out.append({"group": group, "feature": c, "blank_pct": round(100 * blank, 1),
                        "most_common": top.index[0] if len(top) else None, "rows_differing": differ,
                        "drop": bool(reasons), "reason": "; ".join(reasons)})
    t = pd.DataFrame(out)
    t.to_csv(P / "full_feature_limits.csv", index=False)
    pd.set_option("display.width", 200)
    print(t.to_string(index=False))
    print("dropped:", t[t["drop"]].feature.tolist() or "none")


if __name__ == "__main__":
    main()
