"""Module 6: score the outside-AI cross-check of the 10 past-case narratives (offline).

Expects the completed sheets saved in processed/ as:
  narrative_check_claims_chatgpt.csv, narrative_check_claims_gemini.csv   (from narrative_check_claims.csv)
  narrative_check_cases_chatgpt.csv,  narrative_check_cases_gemini.csv    (from narrative_check_cases.csv)
Either tool can be scored alone. Prints verdict shares overall, by claim part and by case; agreement between
the tools; usefulness ratings per case and by outcome (left / stayed, from narrative_check_key.csv, which the
tools never saw); and how the tools' verdicts line up with our code checks. Writes
processed/narrative_check_review.csv: claims where a tool says anything but right, or the tools disagree, for
the user to look at if time allows.
Usage: .venv/Scripts/python.exe -m src.score_narrative_checks --run full
"""
import argparse

import pandas as pd

from src.paths import run_paths

TOOLS = ["chatgpt", "gemini"]
VERDICTS = r"(right|partly|wrong|unsupported|unsure)"


def load(P, kind, tool):
    f = P / f"narrative_check_{kind}_{tool}.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    d.columns = [c.strip().lower() for c in d.columns]
    if kind == "claims":
        d["verdict"] = d.verdict.astype(str).str.strip().str.lower().str.extract(VERDICTS)[0]
    else:
        d["usefulness_1to5"] = pd.to_numeric(d.usefulness_1to5.astype(str).str.extract(r"([1-5])")[0])
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    P = run_paths(ap.parse_args().run).processed
    key = pd.read_csv(P / "narrative_check_key.csv")
    sheet = pd.read_csv(P / "narrative_check_claims.csv").drop(columns=["verdict", "note"])
    base = sheet.merge(key.drop(columns=["case"]), on="line")

    got = {t: load(P, "claims", t) for t in TOOLS}
    got = {t: d for t, d in got.items() if d is not None}
    if not got:
        raise SystemExit("No returned claim sheets yet (narrative_check_claims_<tool>.csv).")
    for t, d in got.items():
        base = base.merge(d[["line", "verdict", "note"]].rename(columns={"verdict": f"verdict_{t}",
                                                                        "note": f"note_{t}"}), on="line", how="left")
        miss = base[f"verdict_{t}"].isna().sum()
        print(f"{t}: {base[f'verdict_{t}'].value_counts().to_dict()}" + (f"; {miss} unreadable" if miss else ""))
    right = lambda s: round((s == "right").mean(), 2)
    base["part_group"] = base.part.replace({"raises": "factor", "lowers": "factor"})
    print("\nShare marked right, by claim part")
    print(base.groupby("part_group").agg(**{t: (f"verdict_{t}", right) for t in got}, claims=("line", "size"))
          .to_string())
    print("\nShare marked right, by case")
    print(base.groupby(["case", "company", "year", "outcome"], sort=False)
          .agg(**{t: (f"verdict_{t}", right) for t in got}, claims=("line", "size")).to_string())
    print("\nOur code checks vs. the tools (share marked right)")
    print(base.assign(code=base.code_check.ne("ok").map({True: "flagged", False: "ok"}))
          .groupby("code").agg(**{t: (f"verdict_{t}", right) for t in got}, claims=("line", "size")).to_string())
    if len(got) == 2:
        a, b = (base[f"verdict_{t}"] for t in TOOLS)
        print(f"\nThe two tools agree on {(a == b).mean():.0%} of claims; both say right on {((a == 'right') & (b == 'right')).mean():.0%}")
        review = base[(a != b) | a.ne("right") | b.ne("right")]
    else:
        t = next(iter(got))
        review = base[base[f"verdict_{t}"].ne("right")]
    review.to_csv(P / "narrative_check_review.csv", index=False)
    print(f"{len(review)} claims to review -> narrative_check_review.csv")

    cases = key.groupby("case", sort=False)[["company", "year", "outcome"]].first().reset_index()
    for t in TOOLS:
        d = load(P, "cases", t)
        if d is not None:
            cases = cases.merge(d[["case", "usefulness_1to5", "note"]].rename(
                columns={"usefulness_1to5": f"useful_{t}", "note": f"useful_note_{t}"}), on="case", how="left")
    cols = [c for c in cases if c.startswith("useful_") and "note" not in c]
    if cols:
        print("\nUsefulness (1-5)")
        print(cases[["case", "company", "year", "outcome", *cols]].to_string(index=False))
        print(cases.groupby("outcome")[cols].mean().round(2).to_string())
        print("mean:", cases[cols].mean().round(2).to_dict())
        cases.to_csv(P / "narrative_check_usefulness.csv", index=False)


if __name__ == "__main__":
    main()
