"""Module 4: score the outside-AI cross-checks of the AI answers and the baseline facts (offline).

Expects the completed sheets saved in processed/ as:
  ai_check_chatgpt.csv, ai_check_gemini.csv              (from ai_check_sheet.csv)
  baseline_check_chatgpt.csv, baseline_check_gemini.csv  (from baseline_check_sheet.csv)
Either pair can be scored alone. Prints accuracy by feature (and, for AI answers, by the hidden model, using
ai_hand_check_key.csv) and writes processed/feature_check_review.csv: the lines where a tool says wrong or
unsure or the two tools disagree, for the user to look at if time allows.
Usage: .venv/Scripts/python.exe -m src.score_feature_checks --run full

Full run (--confirm, Dec 6): scores ai_confirm_chatgpt.csv and ai_confirm_gemini.csv (returned from
ai_confirm_sheet.csv, built by src/ai_confirm_packet.py) and applies the third drop limit: an AI feature is dropped
if over 30% of its sampled values are marked wrong by both tools. Writes processed/ai_confirm_review.csv (lines where
a tool says wrong or unsure or the tools disagree) and ai_confirm_result.csv (per feature: both-wrong share, drop).
Usage: .venv/Scripts/python.exe -m src.score_feature_checks --run full --confirm
"""
import argparse

import pandas as pd

from src.paths import run_paths

TOOLS = ["chatgpt", "gemini"]


def returned(kind, tool):
    return f"ai_confirm_{tool}.csv" if kind == "confirm" else f"{kind}_check_{tool}.csv"


def combine_parts(P, tool):
    """Confirmation check returned part by part (Dec 6: ChatGPT's single 240-line return was all "unsure", so each
    packet part goes to a fresh conversation with its own sheet): ai_confirm_<tool>_part1..6.csv -> ai_confirm_<tool>.csv
    once every part is back."""
    sheets = sorted(P.glob("ai_confirm_sheet_part*.csv"))
    parts = [P / f"ai_confirm_{tool}_part{s.stem.rsplit('part', 1)[1]}.csv" for s in sheets]
    if not sheets or not all(p.exists() for p in parts):
        got = [p.name for p in parts if p.exists()]
        if got:
            print(f"{tool}: {len(got)} of {len(parts)} parts back ({', '.join(got)})")
        return
    d = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    d.to_csv(P / f"ai_confirm_{tool}.csv", index=False)
    print(f"{tool}: combined {len(parts)} parts, {len(d)} lines")


def load(P, kind, tool):
    if kind == "confirm" and not (P / returned(kind, tool)).exists():
        combine_parts(P, tool)
    f = P / returned(kind, tool)
    if not f.exists():
        return None
    d = pd.read_csv(f)
    d.columns = [c.strip().lower() for c in d.columns]
    d["verdict"] = d.verdict.astype(str).str.strip().str.lower().str.extract(r"(right|wrong|unsure)")[0]
    return d


def score(P, kind, group_col, key=None):
    got = {t: load(P, kind, t) for t in TOOLS}
    got = {t: d for t, d in got.items() if d is not None}
    if not got:
        print(f"\n{kind}: no returned sheets yet")
        return pd.DataFrame()
    sheet = pd.read_csv(P / ("ai_confirm_sheet.csv" if kind == "confirm" else f"{kind}_check_sheet.csv"))
    base = sheet.drop(columns=[c for c in sheet.columns if c in ("verdict", "better_score", "correct_value", "note")])
    for t, d in got.items():
        cols = ["line", "verdict"] + [c for c in ("better_score", "correct_value", "note") if c in d]
        base = base.merge(d[cols].rename(columns={c: f"{c}_{t}" for c in cols if c != "line"}), on="line", how="left")
        missing = base[f"verdict_{t}"].isna().sum()
        if missing:
            print(f"{kind} / {t}: {missing} lines without a readable verdict")
    if key is not None:
        base = base.merge(key, on="line", how="left")
    # Baseline facts carry each row's date in their wording; group by the fact type.
    base["group"] = base[group_col].astype(str).str.replace(r" in the 12 months up to and including \S+", "",
                                                            regex=True)
    print(f"\n{kind}: share marked right, by {group_col}")
    tab = base.groupby("group").agg(**{t: (f"verdict_{t}", lambda s: round((s == "right").mean(), 2)) for t in got})
    print(tab.to_string())
    for t in got:
        print(f"{t}: {base[f'verdict_{t}'].value_counts().to_dict()}")
    if key is not None:
        print(f"\n{kind}: share marked right, by model (hidden from the checkers)")
        print(base.groupby("model").agg(**{t: (f"verdict_{t}", lambda s: round((s == "right").mean(), 2))
                                           for t in got}, lines=("line", "size")).to_string())
    if len(got) == 2:
        a, b = (base[f"verdict_{t}"] for t in TOOLS)
        print(f"\n{kind}: the two tools agree on {(a == b).mean():.0%} of lines")
        review = base[(a != b) | a.isin(["wrong", "unsure"]) | b.isin(["wrong", "unsure"])]
    else:
        t = next(iter(got))
        review = base[base[f"verdict_{t}"].isin(["wrong", "unsure"])]
    return review.assign(check=kind)


WRONG_MAX = 0.30


def main_confirm(P):
    review = score(P, "confirm", "feature")
    got = [t for t in TOOLS if (P / returned("confirm", t)).exists()]
    if len(got) < 2:
        print("\nThe drop limit needs both tools' sheets.")
        return
    sheet = pd.read_csv(P / "ai_confirm_sheet.csv")[["line", "feature"]]
    v = {t: load(P, "confirm", t)[["line", "verdict"]].rename(columns={"verdict": t}) for t in TOOLS}
    d = sheet.merge(v["chatgpt"], on="line", how="left").merge(v["gemini"], on="line", how="left")
    d["both_wrong"] = d.chatgpt.eq("wrong") & d.gemini.eq("wrong")
    d["both_right"] = d.chatgpt.eq("right") & d.gemini.eq("right")
    res = d.groupby("feature").agg(values=("line", "size"), both_wrong=("both_wrong", "sum"),
                                   both_right=("both_right", "sum"))
    res["both_wrong_share"] = (res.both_wrong / res["values"]).round(3)
    res["drop"] = res.both_wrong_share > WRONG_MAX
    res.reset_index().to_csv(P / "ai_confirm_result.csv", index=False)
    print(f"\nThird drop limit (both tools wrong on over {WRONG_MAX:.0%} of sampled values):")
    print(res.to_string())
    print("dropped:", res[res["drop"]].index.tolist() or "none")
    if len(review):
        review.to_csv(P / "ai_confirm_review.csv", index=False)
        print(f"{len(review)} lines to review -> ai_confirm_review.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--confirm", action="store_true", help="full-run confirmation check (third drop limit)")
    a = ap.parse_args()
    P = run_paths(a.run).processed
    if a.confirm:
        return main_confirm(P)
    key = pd.read_csv(P / "ai_hand_check_key.csv")
    r1 = score(P, "ai", "feature", key)
    r2 = score(P, "baseline", "fact")
    review = pd.concat([r1, r2])
    if len(review):
        review.to_csv(P / "feature_check_review.csv", index=False)
        print(f"\n{len(review)} lines to review -> feature_check_review.csv")


if __name__ == "__main__":
    main()
