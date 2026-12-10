"""Compare a second classifier model against the Sonnet answers that feed the trial labels (no API call).

Dec 1 test: can Haiku replace Sonnet for 8-K classification in the full run? Both answer files are run
through the same label code (src/build_labels.py), so differences come from the model only.

Reads processed/departure_classifications.csv (Sonnet) and departure_classifications_<model>.csv.
Writes processed/classifier_compare_filings.csv (one row per 8-K where any fact differs) and
processed/classifier_compare_rows.csv (one row per company-year where status or label differs).

Usage: .venv/Scripts/python.exe -m src.compare_classifiers --run full --model haiku
"""
import argparse

import pandas as pd

from src.build_labels import build_events, company_end, label_rows
from src.paths import run_paths

FACTS = ["announces_ceo_exit", "counted", "departing_ceo_was_interim", "temporary_leave", "tied_to_deal",
         "contract_term_only", "previously_announced", "successor_role", "reason"]


def num(s):
    """Labels as numbers, blank = -1 (the saved file stores 1.0, the rebuild 1 or "")."""
    return pd.to_numeric(s, errors="coerce").fillna(-1)


def labels(p, cls):
    rows = pd.read_csv(p.processed / "trial_rows.csv", parse_dates=["tenk_date"])
    sig = pd.read_csv(p.processed / "ceo_signatures.csv")
    ends = company_end(pd.read_csv(p.processed / "company_identifiers.csv"))
    ev, _ = build_events(cls)
    return label_rows(rows, ev, cls, sig, ends), ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", default="haiku")
    a = ap.parse_args()
    p = run_paths(a.run)
    son = pd.read_csv(p.processed / "departure_classifications.csv")
    oth = pd.read_csv(p.processed / f"departure_classifications_{a.model}.csv")
    names = pd.read_csv(p.processed / "companies.csv").set_index("company_id").company

    print(f"answers: sonnet {son.status.eq('ok').sum()} ok of {len(son)}; "
          f"{a.model} {oth.status.eq('ok').sum()} ok of {len(oth)}")
    if not oth.status.eq("ok").all():
        print(oth[~oth.status.eq("ok")][["accession", "company_id", "filed", "status"]].to_string())

    # Filing level: the facts the label rules use.
    m = son.merge(oth, on=["accession", "company_id", "filed"], suffixes=("_sonnet", f"_{a.model}"))
    print(f"\nfilings compared: {len(m)}")
    diff_any = pd.Series(False, index=m.index)
    for c in FACTS:
        x, y = m[f"{c}_sonnet"].astype(str), m[f"{c}_{a.model}"].astype(str)
        d = x.ne(y)
        diff_any |= d if c != "reason" else False      # reason alone doesn't change a label
        print(f"  {c:28s} agree {(~d).sum():3d} of {len(m)}")
    print(f"  evidence verified: sonnet {son.evidence_verified.eq(True).sum()}, "
          f"{a.model} {oth.evidence_verified.eq(True).sum()}")
    cols = ["accession", "company_id", "filed"] + [f"{c}_{s}" for c in FACTS for s in ("sonnet", a.model)] + \
           [f"departing_ceo_sonnet", f"departing_ceo_{a.model}", f"evidence_{a.model}", f"note_{a.model}"]
    fd = m[diff_any][cols].copy()
    fd.insert(1, "company", fd.company_id.map(names))
    fd.to_csv(p.processed / "classifier_compare_filings.csv", index=False)
    print(f"  filings with a rule-relevant difference: {len(fd)}")

    # Company-year level: what the models actually train on.
    saved = pd.read_csv(p.processed / "company_years.csv")
    ls, _ = labels(p, son)
    lo, _ = labels(p, oth)
    key = ["company_id", "year"]
    chk = saved.merge(ls, on=key, suffixes=("_saved", ""))
    same = chk.status_saved.eq(chk.status) & num(chk.label_saved).eq(num(chk.label))
    print(f"\nsanity: Sonnet answers rebuilt reproduce company_years.csv on {same.sum()} of {len(chk)} rows")

    r = ls.merge(lo, on=key, suffixes=("_sonnet", f"_{a.model}"))
    d = r.status_sonnet.ne(r[f"status_{a.model}"]) | num(r.label_sonnet).ne(num(r[f"label_{a.model}"]))
    out = r[d][key + [f"{c}_{s}" for c in ("status", "label", "reason", "event_date") for s in ("sonnet", a.model)]]
    out.insert(1, "company", out.company_id.map(names))
    out.to_csv(p.processed / "classifier_compare_rows.csv", index=False)
    print(f"company-years: {len(r)}; same status and label {(~d).sum()}; different {d.sum()}")
    for s in ("sonnet", a.model):
        print(f"  {s:7s}", r.groupby([f"status_{s}", f"label_{s}"]).size().to_dict())
    if d.any():
        print(out.to_string())


if __name__ == "__main__":
    main()
