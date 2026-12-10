"""Module 3, step 2: compare who signed each company-year's 10-K as CEO (no AI).

Reads the CEO signer of every trial row's 10-K with the signature reader in src/download_tenure.py.
Where the signer changes from one year to the next, lists the keyword-flagged 8-Ks
(processed/departure_screen.csv) filed from 12 months before the earlier 10-K up to the later one,
so a change with no flagged 8-K stands out.

Writes processed/ceo_signatures.csv (one row per company-year) and
processed/signature_changes.csv (one row per change).

Usage: .venv/Scripts/python.exe -m src.signature_check --run full
"""
import argparse
import re

import pandas as pd

from src.download_tenure import ceo_signer, text_of
from src.paths import run_paths

CEO_TITLE = re.compile(r"(?i)chief executive officer")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    p = run_paths(ap.parse_args().run)
    rows = pd.read_csv(p.processed / "trial_rows.csv", parse_dates=["tenk_date"])
    m = pd.read_csv(p.processed / "filings_manifest.csv")
    files = m[m.kind.eq("10-K") & m.part.eq("main")].set_index("accession").file
    screen = pd.read_csv(p.processed / "departure_screen.csv", parse_dates=["filed"])
    flagged = screen[screen.flagged]

    sigs = []
    for r in rows.itertuples():
        text = text_of(p.root / files[r.accession])
        # Prefer a "Chief Executive Officer" title: DXC's 2017 10-K labels its CFO's signature
        # "Principal Executive Officer" while the CEO signs below as Chief Executive Officer.
        who, ctx = ceo_signer(text, CEO_TITLE)
        if who is None:
            who, ctx = ceo_signer(text)
        sigs.append({"company_id": r.company_id, "year": r.year, "tenk_date": r.tenk_date.date(),
                     "accession": r.accession, "signer": who,
                     "interim_title": bool(re.search(r"(?i)\b(interim|acting)\b", ctx)), "context": ctx})
    sigs = pd.DataFrame(sigs)
    sigs.to_csv(p.processed / "ceo_signatures.csv", index=False)

    changes = []
    for cid, g in sigs.groupby("company_id"):
        g = g.sort_values("tenk_date").reset_index(drop=True)
        for a, b in zip(g.itertuples(), g.iloc[1:].itertuples()):
            if a.signer == b.signer:
                continue
            lo, hi = pd.Timestamp(a.tenk_date) - pd.DateOffset(months=12), pd.Timestamp(b.tenk_date)
            f = flagged[flagged.company_id.eq(cid) & flagged.filed.between(lo, hi)]
            changes.append({"company_id": cid, "from_year": a.year, "to_year": b.year,
                            "from_signer": a.signer, "to_signer": b.signer,
                            "flagged_8ks": len(f), "flagged_502": int(f.item_502.sum()),
                            "flagged_dates": " ".join(f.filed.dt.strftime("%Y-%m-%d"))})
    changes = pd.DataFrame(changes)
    changes.to_csv(p.processed / "signature_changes.csv", index=False)
    print(f"{len(sigs)} company-years, {sigs.signer.isna().sum()} unreadable signers, "
          f"{len(changes)} signer changes")


if __name__ == "__main__":
    main()
