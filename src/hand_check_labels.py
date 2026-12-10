"""Module 3: build the user's hand-check sheet for the trial labels (~30 company-years, no AI).

Priority rows first (rule edge cases, deal and stopped-filing drops, unverified quotes, zero labels with
many flagged 8-Ks), then a random sample of labeled rows (seed 1710). Accuracy is reported from the
random rows only (Project_Plan.md, Module 3).

Writes processed/hand_check_labels.csv (UTF-8 with BOM, Excel-friendly; links are HYPERLINK formulas).
Refuses to overwrite an existing sheet, so the user's answers are never lost.

Usage: .venv/Scripts/python.exe -m src.hand_check_labels --run full
"""
import argparse

import pandas as pd

from src.paths import run_paths

PRIORITY = [  # (company_id, year, why)
    ("C0008", 2016, "Rule 2: acting CEO signed the 10-K during the CEO's medical leave"),
    ("C0018", 2026, "Departure announced the same day as the 10-K (dropped as already public)"),
    ("C0007", 2017, "Departure announced 7 days after the 10-K"),
    ("C0017", 2020, "Departure announced 12 days after the 10-K"),
    ("C0016", 2026, "Labeled 1 although the 12 months aren't over"),
    ("C0004", 2022, "Dropped: company stopped filing (acquired); assumes the CEO left at closing"),
    ("C0003", 2019, "Dropped: company stopped filing (acquired); assumes the CEO left at closing"),
    ("C0019", 2016, "Dropped: company stopped filing (acquired); assumes the CEO left at closing"),
    ("C0006", 2014, "Rule 4: retirement tied to the Alliance Boots deal"),
    ("C0006", 2024, "Dropped: CEO resigned when the take-private deal closed"),
    ("C0002", 2016, "Quote from the 8-K didn't verify exactly"),
    ("C0006", 2022, "Quote from the 8-K didn't verify exactly"),
    ("C0018", 2019, "Label 0 but 5 flagged 8-Ks in the window"),
    ("C0009", 2015, "Label 0 but 5 flagged 8-Ks in the window"),
]
N_RANDOM, SEED = 16, 1710


def link(url, text):
    return f'=HYPERLINK("{url}","{text}")' if isinstance(url, str) and url else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    p = run_paths(ap.parse_args().run)
    out_f = p.processed / "hand_check_labels.csv"
    if out_f.exists():
        raise SystemExit(f"{out_f.name} exists; not overwriting (it may hold your answers)")
    lab = pd.read_csv(p.processed / "company_years.csv", parse_dates=["tenk_date"])
    rows = pd.read_csv(p.processed / "trial_rows.csv")
    ev = pd.read_csv(p.processed / "departures.csv").set_index("event_id")
    cls = pd.read_csv(p.processed / "departure_classifications.csv", parse_dates=["filed"])
    man = pd.read_csv(p.processed / "filings_manifest.csv")
    main_url = man[man.part.eq("main")].drop_duplicates("accession").set_index("accession").url
    lab = lab.merge(rows[["company_id", "year", "sec_id", "url"]], on=["company_id", "year"])
    lab = lab.sort_values(["company_id", "tenk_date"])
    lab["next_signer"] = lab.groupby("company_id").ceo_signer.shift(-1)

    pri = pd.DataFrame(PRIORITY, columns=["company_id", "year", "why"]).assign(group="priority")
    chosen = set(zip(pri.company_id, pri.year))
    pool = lab[lab.status.eq("labeled") & ~lab.apply(lambda r: (r.company_id, r.year) in chosen, axis=1)]
    rnd = pool.sample(N_RANDOM, random_state=SEED)[["company_id", "year"]].assign(
        why="random sample", group="random")
    pick = pd.concat([pri, rnd]).merge(lab, on=["company_id", "year"])

    out = []
    for i, r in enumerate(pick.itertuples(), 1):
        d = r.tenk_date
        win = cls[(cls.company_id == r.company_id) & (cls.filed > d) & (cls.filed <= d + pd.DateOffset(months=12))]
        flagged = "; ".join(f"{x.filed:%Y-%m-%d}: {'CEO exit' if x.announces_ceo_exit == 'yes' else 'no exit'}"
                            f"{' (' + str(x.departing_ceo) + ')' if isinstance(x.departing_ceo, str) else ''}"
                            for x in win.sort_values("filed").itertuples())
        e = ev.loc[r.event_id] if isinstance(r.event_id, str) and r.event_id in ev.index else None
        first_acc = e.accessions.split()[0] if e is not None else ""
        quote = ""
        if first_acc:
            c = cls[cls.accession.eq(first_acc)]
            quote = c.evidence.iloc[0] if len(c) else ""
        edgar = (f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={int(r.sec_id)}&type=8-K"
                 f"&dateb={(d + pd.DateOffset(months=12)):%Y%m%d}&owner=include&count=40")
        result = (f"{int(r.label)}" if r.status == "labeled" else r.status) if pd.notna(r.label) or r.status != "labeled" else ""
        out.append({
            "check_id": i, "group": r.group, "why_chosen": r.why, "company": r.company, "year": r.year,
            "tenk_date": f"{d:%Y-%m-%d}", "answer_window_ends": f"{d + pd.DateOffset(months=12):%Y-%m-%d}",
            "ceo_signed_10k": r.ceo_signer, "next_10k_signed_by": r.next_signer if isinstance(r.next_signer, str) else "",
            "our_result": result, "our_reason": r.reason,
            "event_date": r.event_date if isinstance(r.event_date, str) else "",
            "departing_ceo": e.departing_ceo if e is not None else "",
            "successor": e.successor if e is not None and isinstance(e.successor, str) else "",
            "quote_from_8k": quote,
            "event_8k": link(main_url.get(first_acc, ""), "8-K") if first_acc else "",
            "tenk": link(r.url, "10-K"),
            "edgar_8k_list": link(edgar, "8-Ks up to window end"),
            "flagged_8ks_in_window": flagged,
            "YOUR_VERDICT (correct / wrong / unsure)": "", "IF_WRONG_correct_result": "", "YOUR_NOTES": ""})
    pd.DataFrame(out).to_csv(out_f, index=False, encoding="utf-8-sig")
    print(f"Wrote {len(out)} rows to {out_f}: {len(pri)} priority, {len(rnd)} random")
    print(pd.DataFrame(out).groupby(["group", "our_result"]).size().to_string())


if __name__ == "__main__":
    main()
