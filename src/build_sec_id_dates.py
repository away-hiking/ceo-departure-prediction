"""Full-run prep, item 6: which SEC ID applies when, and which company each belongs to (Dec 1, 2026).

One row per ticker index spell (overlapping 2012 on) and SEC ID, with the dates that ID applies and a company key
that joins IDs and tickers of the same company. Replaces the trial's hand-written date ranges (src/trial_filings.py).

Kinds of ticker (Project_Log.md, Full-run preparation, item 6):
  single      one SEC ID: it applies for the whole spell.
  successor   same company, new parent ID (holding company, redomicile, rename). Switch date: the new ID's
              successor registration (8-K12B / 8-K12G3), else the old ID's delisting (25-NSE), else the new ID's
              first 10-K. The old ID often keeps filing its own 10-K as a subsidiary; it no longer counts after.
  different   two companies under one ticker in the membership list: dates set below with their evidence.
  merger      merger into a new company: per the Nov 25 rule the company continues only if one CEO carried on.
              Decided from the 10-K signature pages and executive lists on either side (MERGERS below; read by
              Claude Code, Dec 1, after an automatic signer reader proved unreliable on these filings: it read
              subsidiary 10-Ks, directors' names, and couldn't tell James from Lachlan Murdoch). User review.

Share classes (GOOG/GOOGL, FOX/FOXA) and duplicate list entries (CCE/CCEP) get the same company key; the full-run
row builder keeps one row per company and 10-K accession.

Writes processed/sec_id_dates.csv and processed/sec_id_checks.csv (10-Ks per company-year under the new dates).
Usage: .venv/Scripts/python.exe -m src.build_sec_id_dates --run full
"""
import argparse
import json

import pandas as pd

from src.edgar import get_filings, set_cache_dir
from src.membership import load_spells
from src.paths import run_paths

WINDOW_START = pd.Timestamp("2012-01-01")
TENK = ["10-K", "10-KT"]
SUCCESSION = ["8-K12B", "8-K12G3"]

SUCCESSOR = {"APA", "AVGO", "BLK", "CI", "DIS", "ESRX", "GOOG", "GOOGL", "ICE", "MDT", "MYL", "PRGO",
             "WBA", "WRK", "XRX", "XOM", "DELL"}
MERGER = {"DD", "DOW", "DXC", "FTI", "FOX", "FOXA", "BHGE"}
EXTRA_IDS = {"XOM": [2115436]}   # not in cik_map: ExxonMobil Holdings Corp, new parent from 2026-07-01 (item 5)
# Tickers cik_map left without an ID, matched Dec 1 (SEC ticker file or SEC name). None had a 10-K while in the index
# as of Dec 1; 2026 joiners will, so they need an ID. CPWR, HSH, FCPT, SATS were "unresolved" in Module 1.
NO_MATCH_IDS = {"CIEN": 936395, "ECHO": 1415404, "FERG": 2011641, "FLEX": 866374, "HONA": 2089271,
                "MRVL": 1835632, "RDDT": 1713445, "SOLS": 2064953, "VEEV": 1393052, "VMRK": 906107,
                "VRT": 1674101, "SATS": 1415404, "CPWR": 859014, "HSH": 23666, "FCPT": 1650132}

# Two companies under one ticker: (cik, start, end) per company; None = the spell's own start or end.
DIFFERENT = {
    "AGN": {"evidence": "Wikipedia S&P 500 changes: Actavis (Watson) added 1999-04-12; Allergan Inc removed "
                        "2015-03-23 when acquired by Actavis, which took the Allergan name and AGN ticker. "
                        "Membership list files both under AGN.",
            "companies": [[(850693, None, "2015-03-23")],
                          [(884629, None, "2013-10-02"), (1578845, "2013-10-02", None)]]},
    "IR": {"evidence": "S&P press release 2020-02-27: Gardner Denver (renamed Ingersoll Rand Inc., ticker IR) "
                       "joins 2020-03-03; Ingersoll-Rand plc becomes Trane Technologies (TT).",
           "companies": [[(1466258, None, "2020-03-03")], [(1699150, "2020-03-03", None)]]},
    "CEG": {"evidence": "Constellation Energy Group (acquired by Exelon, delisted 2012-03-13) and Constellation "
                        "Energy Corp (Exelon spin-off, Form 10-12B 2021-12-08): separate index spells.",
            "companies": "by spell"},
    "SNDK": {"evidence": "Old SanDisk (acquired by Western Digital, delisted 2016-05-12) and new Sandisk (Western "
                         "Digital spin-off, Form 10-12B 2024-11-25): separate companies, as in the trial.",
             "companies": "by spell"},
}
# Mergers: does the old company continue into the new ID? (old ID, new ID): (continues, evidence)
MERGERS = {
    (30554, 1666700): (True, "E.I. du Pont 10-K 2017-02-02 signed by E.D. Breen, CEO; DowDuPont 10-K 2018-02-15 "
                             "signed by Edward D. Breen, CEO: DuPont's CEO carried on"),
    (29915, 1751788): (False, "Dow Chemical 10-K 2017-02-09 signed by Andrew N. Liveris, CEO; Dow Inc. 10-K "
                              "2020-02-07 signed by Jim Fitterling, CEO: Dow Inc. was spun off from DowDuPont"),
    (23082, 1688568): (True, "CSC 10-K 2017-05-26 and DXC 10-K 2018-05-29 both signed by J. Michael Lawrie, CEO "
                             "(trial decision Nov 25)"),
    (1135152, 1681459): (True, "TechnipFMC 10-K 2018-04-02 executive list: Douglas J. Pferdehirt, CEO (2017), "
                               "President and CEO of FMC Technologies (2016)"),
    (1308161, 1754301): (False, "21st Century Fox 10-K 2018-08-13: CEO James Murdoch; Fox Corp 10-K 2019-08-09: "
                                "Executive Chairman and CEO Lachlan K. Murdoch: Fox Corp was spun off before "
                                "Disney acquired 21CF"),
    # User decision Nov 25 (trial), restored Dec 1 after the first version of this table listed BHGE as a successor.
    (808362, 1701605): (False, "Baker Hughes/GE Oil & Gas merger: 8-K12B 2017-07-03 calls Martin Craighead "
                               "'the former CEO of Baker Hughes'; Baker Hughes Co 10-K 2018-02-23: Lorenzo "
                               "Simonelli, GE Oil & Gas CEO before July 2017 (trial decision, user Nov 25)"),
}
# DXC: the trial decision (user, Nov 25) uses Computer Sciences' 10-K of 2017-05-26 as DXC's 2017 row.
OVERRIDE_END = {("DXC", 23082): ("2017-06-01", "trial decision Nov 25: CSC 10-K 2017-05-26 is DXC's 2017 row")}


def filings(cik):
    f = get_filings(cik)
    return f if len(f) else pd.DataFrame(columns=["form", "filingDate", "accessionNumber", "url", "company"])


def switch_date(old, new, spell_start):
    """Date the new ID takes over, with the filing that shows it."""
    fn, fo = filings(new), filings(old)
    s = fn[fn.form.isin(SUCCESSION) & (fn.filingDate >= spell_start - pd.DateOffset(years=1))]
    if len(s):
        r = s.sort_values("filingDate").iloc[0]
        return r.filingDate, f"{r.form} {r.filingDate.date()} ({new})"
    k = fn[fn.form.isin(TENK)].sort_values("filingDate")
    first_k = k.filingDate.iloc[0] if len(k) else pd.Timestamp.max
    d = fo[fo.form.eq("25-NSE") & (fo.filingDate <= first_k)].sort_values("filingDate")
    if len(d):
        r = d.iloc[-1]
        return r.filingDate, f"25-NSE {r.filingDate.date()} ({old})"
    return first_k, f"first 10-K {first_k.date()} ({new})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    p = run_paths(ap.parse_args().run)
    set_cache_dir(p.raw_edgar)
    spells = load_spells(p.root.name)
    spells = spells[spells.end_date.isna() | (spells.end_date > WINDOW_START)]
    cmap = pd.read_csv(p.processed / "cik_map.csv", keep_default_na=False).set_index("ticker")

    rows, links, merger_notes = [], [], {}
    for sp in spells.itertuples():
        t, s0, s1 = sp.ticker, sp.start_date, sp.end_date
        base = {"ticker": t, "spell_start": s0.date(), "spell_end": s1.date() if pd.notna(s1) else None}
        ids = [int(x) for x in str(cmap.ciks.get(t, "")).split(";") if x] + EXTRA_IDS.get(t, [])
        if not ids and t in NO_MATCH_IDS:
            rows.append({**base, "cik": NO_MATCH_IDS[t], "start": s0, "end": s1, "kind": "single",
                         "evidence": "matched Dec 1 (not in cik_map); no 10-K while in the index as of Dec 1"})
            continue
        if not ids:
            rows.append({**base, "cik": None, "kind": "no match", "review": cmap.how.get(t, "not in cik_map")})
            continue
        if len(ids) == 1:
            rows.append({**base, "cik": ids[0], "start": s0, "end": s1, "kind": "single"})
            continue
        if t in DIFFERENT:
            d = DIFFERENT[t]
            if d["companies"] == "by spell":   # each spell is one company: keep the ID that filed in it
                k = [(c, filings(c)) for c in ids]
                k = [c for c, f in k if (f.form.isin(TENK) & (f.filingDate >= s0)
                                        & (s1 is pd.NaT or pd.isna(s1) or (f.filingDate < s1))).any()]
                for c in k or ids[:1]:
                    rows.append({**base, "cik": c, "start": s0, "end": s1, "kind": "different",
                                 "evidence": d["evidence"]})
                continue
            for comp in d["companies"]:
                for i, (c, a, b) in enumerate(comp):
                    st = max(s0, pd.Timestamp(a)) if a else s0
                    en = min(s1, pd.Timestamp(b)) if (b and pd.notna(s1)) else (pd.Timestamp(b) if b else s1)
                    if pd.notna(en) and en <= st:
                        continue
                    rows.append({**base, "cik": c, "start": st, "end": en, "kind": "different",
                                 "evidence": d["evidence"]})
                    if i:
                        links.append((comp[i - 1][0], c))
            continue
        # successor or merger: order IDs by first filing, chain switch dates
        ids = sorted(ids, key=lambda c: filings(c).filingDate.min())
        kind = "merger" if t in MERGER else "successor"
        starts, ev = [s0], [""]
        for old, new in zip(ids, ids[1:]):
            d, e = switch_date(old, new, s0)
            starts.append(d)
            ev.append(e)
        ends = starts[1:] + [s1]
        for c, st, en, e in zip(ids, starts, ends, ev):
            st, en = max(st, s0), (min(en, s1) if pd.notna(s1) and pd.notna(en) else (en if pd.notna(en) else s1))
            if pd.notna(en) and en <= st:
                continue   # this ID's period lies outside this spell (e.g. DELL, DD, DOW have two spells)
            ov = OVERRIDE_END.get((t, c))
            rows.append({**base, "cik": c, "start": st, "end": pd.Timestamp(ov[0]) if ov else en, "kind": kind,
                         "evidence": "; ".join(x for x in (e, ov[1] if ov else "") if x)})
        for old, new in zip(ids, ids[1:]):
            if kind == "successor":
                links.append((old, new))
            else:
                merger_notes[(t, old, new)] = None

    for (t, old, new) in merger_notes:
        same, ev = MERGERS[(old, new)]
        merger_notes[(t, old, new)] = same
        for x in rows:
            if x["ticker"] == t and x.get("cik") in (old, new):
                x["evidence"] = "; ".join(v for v in (x.get("evidence"),
                                          f"{'continues' if same else 'new company'}: {ev}") if v)
                x["review"] = "merger rule (user review)"
        if same:
            links.append((old, new))

    out = pd.DataFrame(rows)
    # Company key: IDs linked as one company (successor chains, continuing mergers, AGN/IR chains), plus any
    # tickers sharing an ID. Different companies under one ticker stay apart.
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in links:
        parent[find(b)] = find(a)
    first_filed = {c: filings(c).filingDate.min() for c in out.cik.dropna().astype(int).unique()}
    groups = {}
    for c in first_filed:
        groups.setdefault(find(c), []).append(c)
    key = {c: f"K{min(g, key=lambda x: first_filed[x])}" for g in groups.values() for c in g}
    out["company_key"] = out.cik.map(lambda c: key.get(int(c)) if pd.notna(c) else None)
    out["sec_name"] = out.cik.map(lambda c: filings(int(c)).company.iloc[0] if pd.notna(c) and
                                  len(filings(int(c))) else None)
    for c in ("start", "end"):
        out[c] = pd.to_datetime(out[c]).dt.date
    cols = ["ticker", "spell_start", "spell_end", "cik", "sec_name", "start", "end", "company_key", "kind",
            "evidence", "review"]
    out = out.reindex(columns=cols)
    out.to_csv(p.processed / "sec_id_dates.csv", index=False)

    # Check: 10-Ks per company and filing year under these dates, counted once per accession.
    ks = []
    for r in out.dropna(subset=["cik"]).itertuples():
        f = filings(int(r.cik))
        st, en = pd.Timestamp(r.start), (pd.Timestamp(r.end) if pd.notna(r.end) else pd.Timestamp.max)
        k = f[f.form.isin(TENK) & (f.filingDate >= max(st, WINDOW_START)) & (f.filingDate < en)]
        ks += [{"company_key": r.company_key, "ticker": r.ticker, "cik": int(r.cik), "filed": d.date(),
                "year": d.year, "accession": a} for d, a in zip(k.filingDate, k.accessionNumber)]
    ks = pd.DataFrame(ks)
    per = ks.drop_duplicates(["company_key", "accession"]).groupby(["company_key", "year"]).accession.nunique()
    chk = per[per > 1].reset_index(name="tenks")
    shared = ks.drop_duplicates(["company_key", "accession"]).groupby("accession").company_key.nunique()
    chk.to_csv(p.processed / "sec_id_checks.csv", index=False)
    print(out.kind.value_counts().to_string())
    print(f"\ncompanies: {out.company_key.nunique()}; tickers: {out.ticker.nunique()}; "
          f"company-years with 10-Ks: {len(per)}; with 2+ 10-Ks: {len(chk)}; "
          f"10-Ks under 2+ companies: {(shared > 1).sum()}")
    print("\nmergers:", {f"{t} {o}->{n}": ("continues" if v else "new company") for (t, o, n), v in
                         merger_notes.items()})


if __name__ == "__main__":
    main()
