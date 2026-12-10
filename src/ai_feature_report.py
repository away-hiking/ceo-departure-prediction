"""Module 4: summary of the AI feature runs (offline): coverage, quote checks, model agreement, hindsight tests.

Reads processed/ai_features_raw.csv and ai_compare_rows.csv. Prints the tables; writes
processed/ai_features.csv (the Haiku masked scores, one row per company-year, for Module 5).
Per Project_Plan.md, nothing here looks at departures vs. stays.
Usage: .venv/Scripts/python.exe -m src.ai_feature_report --run full
       .venv/Scripts/python.exe -m src.ai_feature_report --run full --source full   (full run: full_ai_features.csv)
"""
import argparse
import re

import pandas as pd

from src.paths import PROJECT_ROOT, run_paths

FEATURES = ["new_risks", "strategic_upheaval", "problem_persistence", "guidance_cut", "ceo_tone",
            "blame_attribution", "successor_signals", "shareholder_pressure"]
NUMERIC = [f for f in FEATURES if f != "blame_attribution"]


def agreement(a, b, name_a, name_b):
    m = a.merge(b, on=["company_id", "year", "feature"], suffixes=("_a", "_b"))
    out = []
    for f, g in m.groupby("feature"):
        same = (g.score_a.astype(str) == g.score_b.astype(str)).mean()
        both = g[(g.score_a != "no_information") & (g.score_b != "no_information")]
        near = None
        if f in NUMERIC and len(both):
            near = ((both.score_a.astype(float) - both.score_b.astype(float)).abs() <= 1).mean()
        out.append({"feature": f, "pairs": len(g), "exact": round(same, 2),
                    "within_1": None if near is None else round(near, 2)})
    t = pd.DataFrame(out)
    print(f"\n{name_a} vs {name_b} ({m[['company_id', 'year']].drop_duplicates().shape[0]} rows)")
    print(t.to_string(index=False))
    return t


def main_full(P):
    """Full run (Dec 6): full_ai_features_raw.csv -> full_ai_features.csv, one row per 10-K (company_id, year,
    accession) for every labeled or open row, with the 8 Haiku masked scores and their verified quotes kept apart.
    Two 10-Ks in one filing year (K1375365 2025, K1457543 2013): the scores belong to the later 10-K only (its text
    was the one sent); the earlier row gets blanks and ai_missing = 1, and Module 5 fills it (user decision, option A)."""
    d = pd.read_csv(P / "full_ai_features_raw.csv")
    d = d[d.status.eq("ok") & d.model.eq("haiku") & d.variant.eq("masked") & d.feature.isin(FEATURES)]
    if d.duplicated(["company_id", "year", "feature"]).any():
        raise SystemExit("Duplicate answers in full_ai_features_raw.csv; fix before merging.")
    feats = d.pivot(index=["company_id", "year"], columns="feature", values="score").reset_index()
    rows = pd.read_csv(P / "full_baseline_features.csv", dtype={"accession": str})[
        ["company_id", "year", "tenk_date", "accession", "status"]]
    # Also the dropped merger rows, scored for the mergers-as-stays check only (user, Dec 6); status says which.
    from src.ai_inputs import merger_accessions
    rows = rows[rows.status.isin(["labeled", "open"]) | rows.accession.isin(merger_accessions(P))]
    rows = rows.sort_values(["company_id", "year", "tenk_date"])
    later = ~rows.duplicated(["company_id", "year"], keep="last")
    out = rows[later].merge(feats, on=["company_id", "year"], how="left")
    out = pd.concat([out, rows[~later]]).sort_values(["company_id", "year", "tenk_date"])
    out["ai_missing"] = out[FEATURES].isna().any(axis=1).astype(int)
    out = out[["company_id", "year", "tenk_date", "accession", "status", "ai_missing"] + FEATURES]
    out.to_csv(P / "full_ai_features.csv", index=False)
    extra = feats.merge(rows[["company_id", "year"]].drop_duplicates(), how="left", indicator=True)
    print(f"rows {len(out)} (labeled/open 10-Ks plus dropped merger rows: {int(out.status.eq('dropped').sum())}); scored {int((out.ai_missing == 0).sum())}; "
          f"no AI features {int(out.ai_missing.sum())}: "
          f"{out[out.ai_missing.eq(1)][['company_id', 'year', 'tenk_date']].values.tolist()}")
    print(f"answers for rows no longer labeled/open (left out): {int((extra._merge == 'left_only').sum())}")
    for f in FEATURES:
        print(f"  {f}: {out[f].value_counts(dropna=False).to_dict()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--source", choices=["full", "trial"], default="trial",
                    help="full: write full_ai_features.csv from the full-run answers (no comparisons)")
    a = ap.parse_args()
    p = run_paths(a.run)
    P = p.processed
    if a.source == "full":
        return main_full(P)
    d = pd.read_csv(P / "ai_features_raw.csv")
    d["year"] = d.year.astype(int)
    print("status by run:", d.groupby(["model", "variant"]).status.value_counts().to_dict())
    ok = d[d.status.eq("ok")]

    h = ok[(ok.model == "haiku") & (ok.variant == "masked") & ok.feature.isin(FEATURES)]
    print(f"\nHaiku, masked: {h[['company_id', 'year']].drop_duplicates().shape[0]} rows")
    cov = h.groupby("feature").agg(
        answered=("score", lambda s: (s != "no_information").mean().round(2)),
        quote_verified=("quote_verified", lambda s: s.dropna().astype(bool).mean().round(2)))
    dist = h.groupby("feature").score.value_counts().unstack(fill_value=0)
    print(cov.join(dist).to_string())

    feats = h.pivot_table(index=["company_id", "year"], columns="feature", values="score", aggfunc="first")
    feats.reset_index().to_csv(P / "ai_features.csv", index=False)

    rows = pd.read_csv(P / "ai_compare_rows.csv")
    key = set(zip(rows.company_id, rows.year))
    in_rows = pd.Series([k in key for k in zip(ok.company_id, ok.year)], index=ok.index)
    sub = lambda model, variant: ok[(ok.model == model) & (ok.variant == variant) & ok.feature.isin(FEATURES)
                                    & in_rows]
    hm = sub("haiku", "masked")
    rep = sub("haiku", "repeat")
    if len(rep):   # same model, same inputs, run twice: the noise floor for every other comparison
        agreement(hm, rep, "haiku", "haiku again")
    for other in ["sonnet", "opus"]:
        o = sub(other, "masked")
        if len(o):
            agreement(hm, o, "haiku", other)
    if len(sub("sonnet", "masked")) and len(sub("opus", "masked")):
        agreement(sub("sonnet", "masked"), sub("opus", "masked"), "sonnet", "opus")
    un = sub("haiku", "unmasked")
    if len(un):
        agreement(hm, un, "haiku masked", "haiku unmasked")

    g = ok[ok.variant.eq("guess")].merge(rows, on=["company_id", "year"])
    if len(g):
        names = pd.read_csv(PROJECT_ROOT / "src" / "mask_names.csv")
        def right(r):
            al = names[names.company_id.eq(r.company_id) & names.kind.ne("brand")].alias
            return any(re.search(rf"(?i)\b{re.escape(a)}\b", str(r.score)) for a in al if len(a) > 3) or \
                str(r.company).lower().split()[0] in str(r.score).lower()
        g["correct"] = g.apply(right, axis=1)
        g["confidence"] = g.reason.str.extract(r"confidence (\d+)").astype(float)
        print("\nGuess the company (masked text):")
        print(g.groupby("model").agg(rows=("correct", "size"), correct=("correct", "sum"),
                                     mean_confidence=("confidence", "mean")).to_string())
        print(g[["model", "company", "year", "score", "correct", "reason"]].sort_values(["model", "company"])
              .to_string(index=False))


if __name__ == "__main__":
    main()
