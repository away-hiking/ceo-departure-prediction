"""Automatic consistency checks on the baseline features (no AI, no hand checks). Replaces hand lookups at full-run
scale (user decision, Nov 29): only rows flagged here need attention.

Checks
  1. age_step: the same CEO's age should rise by about the time between 10-K dates (tolerance 1.5 years).
  2. sop_total: say-on-pay votes cast (for + against + abstain) should be close to the director-election votes cast in
     the same 8-K, since the same shares vote on both (tolerance 5%). Catches reading the auditor vote, whose total
     includes broker votes.
  3. range: values outside plausible bounds (say-on-pay under 20 or over 100; age outside 35-85; tenure under 0 or over
     45 years).

Reads processed/baseline_features.csv, baseline_inputs.csv, filings_manifest.csv and the cached filing text.
Writes processed/baseline_consistency.csv (one line per flag).
Usage: .venv/Scripts/python.exe -m src.check_baseline_consistency --run full
"""
import argparse
import re

import pandas as pd

from src.paths import run_paths
from src.text_cache import cached_text

NUM = r"\d{1,3}(?:,\d{3}){2,4}"
SOP_TOTAL_CHECK = False   # see check 2 below


def director_totals(text):
    """Votes cast in each director row. 'For Against Abstain [Broker]' tables: first three numbers. Plurality
    tables 'For Withheld [Broker]': first two (the third would be broker non-votes)."""
    n_cast = 2 if re.search(r"(?i)withh(?:e|o)ld", text) else 3
    out = []
    for m in re.finditer(rf"[A-Z][a-z]+\.?\s+(?:[A-Z]\.\s+)?(?:\(\w+\)\s+)?[A-Z][A-Za-z'’\-]+\s+({NUM})\s+({NUM})\s+({NUM})",
                         text):
        out.append(sum(int(g.replace(",", "")) for g in m.groups()[:n_cast]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    p = run_paths(ap.parse_args().run)
    P = p.processed
    b = pd.read_csv(P / "baseline_features.csv")
    inp = pd.read_csv(P / "baseline_inputs.csv")
    man = pd.read_csv(P / "filings_manifest.csv")
    man = man[man.status.eq("ok")]
    flags = []

    def add(r, check, note):
        flags.append({"company_id": r.company_id, "company": r.company, "year": r.year, "status": r.status,
                      "check": check, "note": note})

    # 1. Age steps within a CEO
    for (_, ceo), g in b.dropna(subset=["ceo_age"]).sort_values("tenk_date").groupby(["company_id", "ceo"]):
        g = g.reset_index(drop=True)
        for i in range(1, len(g)):
            gap = (pd.Timestamp(g.tenk_date[i]) - pd.Timestamp(g.tenk_date[i - 1])).days / 365.25
            step = g.ceo_age[i] - g.ceo_age[i - 1]
            if abs(step - gap) > 1.5:
                add(g.loc[i], "age_step", f"age {g.ceo_age[i-1]} -> {g.ceo_age[i]} over {gap:.1f} years")

    # 2. Say-on-pay total vs. director votes in the same 8-K. OFF (Nov 29): on the trial it could not read 70 of the
    # 8-Ks' director tables and its flags included correct values (Twitter 2021, United 2023). Say-on-pay accuracy comes
    # from the random sample cross-check instead.
    m = b.iloc[0:0] if not SOP_TOTAL_CHECK else b.merge(inp[["company_id", "year", "sop_for", "sop_against", "sop_abstain", "sop_8k_filed"]],
                on=["company_id", "year"], how="left")
    for r in m.dropna(subset=["say_on_pay_pct"]).itertuples():
        if isinstance(r.sop_for, str) and r.sop_for.endswith("%"):
            continue                                   # percentage table: no totals to compare
        total = float(r.sop_for) + float(r.sop_against) + float(r.sop_abstain)
        files = man[man.company_id.eq(r.company_id) & man.filed.eq(r.sop_8k_filed) & man.kind.str.startswith("8-K")]
        dirs = []
        for f in files.file:
            dirs += director_totals(re.sub(r"\s+", " ", cached_text(p.root, f)))
        if not dirs:
            add(r, "sop_total", "no director-vote rows found to compare (not checked)")
            continue
        med = pd.Series(dirs).median()
        if abs(total / med - 1) > 0.05:
            add(r, "sop_total", f"say-on-pay votes cast {total:,.0f} vs. director median {med:,.0f} "
                                f"({100 * (total / med - 1):+.1f}%)")

    # 3. Plausible ranges
    for r in b.itertuples():
        if pd.notna(r.say_on_pay_pct) and not 20 <= r.say_on_pay_pct <= 100:   # failed votes (30-50%) are real
            add(r, "range", f"say-on-pay {r.say_on_pay_pct}")
        if pd.notna(r.ceo_age) and not 35 <= r.ceo_age <= 85:
            add(r, "range", f"age {r.ceo_age}")
        if pd.notna(r.tenure_years) and not 0 <= r.tenure_years <= 45:
            add(r, "range", f"tenure {r.tenure_years}")

    out = pd.DataFrame(flags, columns=["company_id", "company", "year", "status", "check", "note"])
    out.to_csv(P / "baseline_consistency.csv", index=False)
    print(out.groupby("check").size().to_string() if len(out) else "no flags")
    print(out.to_string())


if __name__ == "__main__":
    main()
