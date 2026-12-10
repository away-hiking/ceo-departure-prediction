"""Module 3, step 4: departure events and company-year labels (no AI; applies the rules in
Project_Plan.md, Module 3, to the Claude classifications).

Events (processed/departures.csv): filings reporting a CEO exit (announces_ceo_exit == "yes") grouped by
company and departing CEO's surname. A filing more than 18 months after the previous one for the same
person starts a new event (a returning CEO starts a new term, e.g., Iger 2020 and 2026). A filing that
names no one joins the company's latest event within the past 12 months. Each event gets one verdict:
  excluded if any of its filings is tied to a deal or describes an interim CEO's exit;
  counted if not excluded and at least one filing counts. Date = first filing reporting the exit.

Rows (processed/company_years.csv), prediction date d = 10-K filing date, answer window (d, d + 12 months]:
  dropped  interim CEO on d (10-K signed with an interim/acting title), unless a temporary leave was
           reported in the 12 months before d (rule 2: the row stays the absent CEO's)
  dropped  departure already public: a counted event dated in (d - 18 months, d] whose departing CEO
           still signed the 10-K (same-day counts as public)
  dropped  M&A exit: a deal-tied event, or the company stopping filing (its last SEC ID ends), within the
           window, unless a counted event came first
  labeled  1 if a counted event falls in the window, else 0
  open     window not over yet and no counted event so far (label unknown)
Dropped rows stay in the file with their reason.

Full run (--source full, default; Dec 4, 2026): the same rules on full_departure_classifications.csv (hybrid
Haiku/Sonnet answers) and full_rows.csv. Signers and the interim/acting flag are re-read from each row's 10-K
(full_row_signers.csv); acquisition dates come from full_company_ends.csv (see full_company_ends). Writes
full_departures.csv and full_company_years.csv. The trial version is --source trial.

Usage: .venv/Scripts/python.exe -m src.build_labels --run full [--source trial]
"""
import argparse
import re
from datetime import date

import pandas as pd

from src.paths import run_paths

TODAY = pd.Timestamp(date.today())
NEW_TERM_GAP = pd.DateOffset(months=18)
PUBLIC_LOOKBACK = pd.DateOffset(months=18)
YEAR = pd.DateOffset(months=12)
LISTS_CACHED = pd.Timestamp("2026-12-01")    # SEC filing lists used by full_company_ends
DROP_WORDS = {"JR", "SR", "II", "III", "IV", "MR", "MS", "DR"}


def apply_signer_fixes(df, date_col, name_col, surname_col=None, interim_col=None):
    """Hand-checked CEO signers (src/ceo_signer_fixes.csv, Dec 5, 2026) for 10-Ks whose signature page the reader
    misread: titles taken as names ("Chairman of" at AT&T, PG&E, Macy's, Edison), "SEC file number" (Campbell's),
    two names run together (Amcor, Hudson City), the utility's CEO instead of the parent's (PG&E). Matched on
    company and 10-K filing date; each fix quotes its signature page. An empty name means no CEO name is readable."""
    from src.download_tenure import surname as tsurname
    from src.paths import PROJECT_ROOT
    fx = pd.read_csv(PROJECT_ROOT / "src" / "ceo_signer_fixes.csv", keep_default_na=False)
    fx = {(c, d): (n, str(i) == "True") for c, d, n, i in zip(fx.company_id, fx.filed, fx.name, fx.interim)}
    df = df.copy()
    for i, (c, d) in enumerate(zip(df.company_id, df[date_col].astype(str).str[:10])):
        if (c, d) in fx:
            n, interim = fx[(c, d)]
            df.iloc[i, df.columns.get_loc(name_col)] = n
            if surname_col:
                df.iloc[i, df.columns.get_loc(surname_col)] = tsurname(n) if n else ""
            if interim_col:
                df.iloc[i, df.columns.get_loc(interim_col)] = (interim if df[interim_col].dtype == bool
                                                                else str(interim))
    return df


def surname(name):
    words = [w.strip(".,").upper() for w in str(name).split()] if isinstance(name, str) else []
    words = [w for w in words if w and w not in DROP_WORDS]
    return words[-1] if words else ""


def build_events(cls):
    x = cls[cls.status.eq("ok") & cls.announces_ceo_exit.eq("yes")].copy()
    x["filed"] = pd.to_datetime(x.filed)
    x["who"] = x.departing_ceo.map(surname)
    x = x.sort_values(["company_id", "filed"])
    groups, last = [], {}            # last[(cid, who)] = (event number, last filing date)
    for r in x.itertuples():
        who = r.who
        if not who:                  # unnamed: join the company's latest event within 12 months
            prior = [(k, v) for k, v in last.items() if k[0] == r.company_id and r.filed <= v[1] + YEAR]
            who = max(prior, key=lambda kv: kv[1][1])[0][1] if prior else "UNKNOWN"
        key = (r.company_id, who)
        if key in last and r.filed <= last[key][1] + NEW_TERM_GAP:
            n = last[key][0]
        else:
            n = len(groups)
            groups.append(key)
        last[key] = (n, r.filed)
        x.loc[r.Index, ["event", "who"]] = [n, who]
    ev = x.groupby("event").agg(
        company_id=("company_id", "first"), who=("who", "first"), departing_ceo=("departing_ceo", "first"),
        date=("filed", "min"), filings=("filed", "size"), accessions=("accession", " ".join),
        any_counted=("counted", "any"), tied_to_deal=("tied_to_deal", "any"),
        interim=("departing_ceo_was_interim", "any"), successor=("successor", "first"),
        reason=("reason", "first")).reset_index()
    ev["verdict"] = "counted"
    ev.loc[~ev.any_counted, "verdict"] = "not counted"
    ev.loc[ev.interim, "verdict"] = "excluded: interim CEO's exit"
    ev.loc[ev.tied_to_deal, "verdict"] = "excluded: tied to a deal"
    ev["event_id"] = ev.company_id + "-E" + (ev.groupby("company_id").cumcount() + 1).astype(str).str.zfill(2)
    return ev.drop(columns="event"), x


def company_end(ids):
    """Date a company stopped filing: the last SEC ID's end date, if every SEC ID has one."""
    s = ids[ids.kind.eq("sec_id")]
    return s.groupby("company_id").end.apply(
        lambda e: pd.to_datetime(e).max() if e.notna().all() else pd.NaT)


def label_rows(rows, ev, cls, sig, ends):
    leaves = cls[cls.temporary_leave.eq(True)].assign(filed=lambda d: pd.to_datetime(d.filed))
    counted = ev[ev.verdict.eq("counted")]
    deals = ev[ev.verdict.eq("excluded: tied to a deal")]
    out = []
    for r in rows.itertuples():
        d, cid = r.tenk_date, r.company_id
        s = sig[sig.accession == r.accession].iloc[0]      # by 10-K (two keys have two 10-Ks in a year)
        row = {"company_id": cid, "year": r.year, "tenk_date": d.date(), "accession": r.accession,
               "ceo_signer": s.signer,
               "status": "", "label": "", "reason": "", "event_id": "", "event_date": "", "note": ""}
        in_win = lambda e: e[(e.company_id == cid) & (e.date > d) & (e.date <= d + YEAR)]
        first = in_win(counted).sort_values("date").head(1)
        deal = in_win(deals).sort_values("date").head(1)
        end = ends.get(cid, pd.NaT)
        public = counted[(counted.company_id == cid) & (counted.date > d - PUBLIC_LOOKBACK)
                         & (counted.date <= d)]
        # the departing CEO still signed the 10-K. Full run: also the surname inside the signed name with spaces and
        # punctuation removed ("M C CALLISTER", "PETER M c CAUSLAND"). Not the whole signature block: it also holds
        # the former CEO signing as executive chair and the company's own name (tried Dec 4: 29 of 32 extra drops wrong)
        signed = re.sub(r"[^A-Z]", "", str(s["name"]).upper()) if "name" in s.index else ""   # s.name is the row label
        public = public[(public.who == s.signer) | public.who.map(lambda w: len(w) > 2 and w in signed)]
        leave = leaves[(leaves.company_id == cid) & (leaves.filed > d - YEAR) & (leaves.filed <= d)]
        if s.interim_title and leave.empty:
            row.update(status="dropped", reason="interim CEO on 10-K date")
        elif not public.empty:
            e = public.iloc[0]
            row.update(status="dropped", reason="departure already public at 10-K date",
                       event_id=e.event_id, event_date=e.date.date())
        else:
            m_and_a = []
            if not deal.empty:
                m_and_a.append(("deal-tied CEO exit", deal.iloc[0].date, deal.iloc[0].event_id))
            if pd.notna(end) and d < end <= d + YEAR:
                m_and_a.append(("company stopped filing (acquired)", end, ""))
            m_and_a = [m for m in m_and_a if first.empty or m[1] < first.iloc[0].date]
            if m_and_a:
                why, when, eid = min(m_and_a, key=lambda m: m[1])
                row.update(status="dropped", reason=f"M&A exit within 12 months: {why}",
                           event_id=eid, event_date=when.date())
            elif not first.empty:
                e = first.iloc[0]
                row.update(status="labeled", label=1, event_id=e.event_id, event_date=e.date.date(),
                           reason="departure announced within 12 months")
            elif d + YEAR > TODAY:
                row.update(status="open", reason="window not over; no departure announced so far")
            else:
                row.update(status="labeled", label=0, reason="no departure announced within 12 months")
        if s.interim_title and not leave.empty:
            row["note"] = "acting CEO during the CEO's temporary leave; row kept as the CEO's (rule 2)"
        if row["status"] == "labeled" and d + YEAR > TODAY:
            row["note"] = (row["note"] + " window not over").strip()
        out.append(row)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- full run (Dec 4, 2026)

def full_row_signers(p):
    """CEO who signed each row's 10-K, with the interim/acting flag (same test as signature_check.py), read with
    the fixed reader from the text cache. Cached in processed/full_row_signers.csv."""
    import re
    from src.download_tenure import ceo_signer, surname as tsurname   # drops titles and suffixes ("J R .")
    from src.text_cache import cached_text
    out = p.processed / "full_row_signers.csv"
    if out.exists():
        return apply_signer_fixes(pd.read_csv(out, dtype={"signer": str, "name": str}, keep_default_na=False),
                                  "tenk_date", "name", "signer", "interim_title")
    rows = pd.read_csv(p.processed / "full_rows.csv", dtype=str)
    m = pd.read_csv(p.processed / "full_filings_manifest.csv", dtype=str)
    main = m[m.part.eq("main") & m.status.eq("ok") & m.kind.eq("10-K")].drop_duplicates("accession")
    main = main.set_index("accession").file
    got = []
    for r in rows.itertuples():
        name, ctx = (ceo_signer(cached_text(p.root, main[r.accession]), full=True) if r.accession in main
                     else (None, ""))
        got.append({"company_id": r.company_id, "year": int(r.year), "tenk_date": r.tenk_date,
                    "accession": r.accession, "name": name or "", "signer": (tsurname(name) or "") if name else "",
                    "interim_title": bool(re.search(r"(?i)\b(interim|acting)\b", ctx)), "context": ctx})
    df = pd.DataFrame(got)
    df.to_csv(out, index=False)
    print(f"wrote {out.name}: {len(df)} rows, {df.signer.eq('').sum()} without a signer, "
          f"{df.interim_title.sum()} with an interim/acting title")
    return apply_signer_fixes(df, "tenk_date", "name", "signer", "interim_title")


def full_company_ends(p):
    """Date each company key was acquired (or merged into a new company), for the M&A drop rule.

    sec_id_dates.csv's end is when the key's last SEC ID stopped applying: the index exit for most keys (Tenet and
    Whirlpool left the index but kept filing), the merger date for merger keys. A key counts as acquired when its
    last ID stopped filing 10-Ks/10-Qs within 400 days of that date or filed a Form 15 (15-12B/12G/15D) or 25-NSE
    from 30 days before to a year after it (cached SEC filing lists, Dec 1). Date: that end date. Written to
    processed/full_company_ends.csv with the evidence."""
    from src.edgar import get_filings, set_cache_dir
    set_cache_dir(p.raw_edgar)
    s = pd.read_csv(p.processed / "sec_id_dates.csv", dtype=str).dropna(subset=["cik"])
    s["cik"] = s.cik.astype(float).astype(int)
    keys = pd.read_csv(p.processed / "full_rows.csv", dtype=str).company_id.unique()
    out = []
    for k in keys:
        ids = s[s.company_key.eq(k)]
        # Fix (Dec 6): a key still in the index under another ID isn't acquired. Comcast's CMCSK class (latest start)
        # was delisted in Dec 2015 while CMCSA stayed in the index; the old rule took CMCSK's end as Comcast's.
        if ids.end.isna().any():
            continue
        last = ids.sort_values(["start", "end"]).iloc[-1]
        end = pd.Timestamp(last.end)
        f = get_filings(int(last.cik))
        per = f[f.form.isin(["10-K", "10-Q", "10-KT"])].filingDate.max()
        dereg = f[f.form.str.match(r"^15-12[BG]$|^15-15D$|^25-NSE$")
                  & f.filingDate.between(end - pd.Timedelta(days=30), end + pd.Timedelta(days=365))]
        # stopped: last 10-K/10-Q within 400 days of the end and none in the 6 months before the filing lists
        # were cached (Dec 1, 2026); without the second test every recent exit looked stopped (Lamb Weston 2026)
        stopped = pd.notna(per) and per <= end + pd.Timedelta(days=400) and per < LISTS_CACHED - pd.Timedelta(days=183)
        out.append({"company_id": k, "sec_name": last.sec_name, "kind": last.kind, "end": end.date(),
                    "last_10k_10q": per.date() if pd.notna(per) else "", "stopped_filing": stopped,
                    "dereg_form": " ".join(f"{a.form} {a.filingDate:%Y-%m-%d}" for a in dereg.itertuples()),
                    "acquired": stopped or len(dereg) > 0})
    df = pd.DataFrame(out)
    df.to_csv(p.processed / "full_company_ends.csv", index=False)
    print(f"wrote full_company_ends.csv: {len(df)} keys left the index or merged; {df.acquired.sum()} acquired")
    return df[df.acquired].set_index("company_id").end.map(pd.Timestamp)


def full_main(p):
    cls = pd.read_csv(p.processed / "full_departure_classifications.csv")
    rows = pd.read_csv(p.processed / "full_rows.csv", parse_dates=["tenk_date"])
    names = pd.read_csv(p.processed / "full_companies.csv").set_index("company_id").name
    sig = full_row_signers(p)
    ends = full_company_ends(p)

    ev, _ = build_events(cls)
    ev.insert(1, "company", ev.company_id.map(names))
    ev["date"] = ev.date.dt.date
    cols = ["event_id", "company", "company_id", "departing_ceo", "who", "date", "verdict", "filings",
            "successor", "reason", "accessions"]
    ev[cols].to_csv(p.processed / "full_departures.csv", index=False)
    ev["date"] = pd.to_datetime(ev.date)

    lab = label_rows(rows, ev, cls, sig, ends)
    lab.insert(1, "company", lab.company_id.map(names))
    lab.to_csv(p.processed / "full_company_years.csv", index=False)
    print(ev.verdict.value_counts().to_string(), "\n")
    print(lab.groupby(["status", "label"], dropna=False).size().to_string(), "\n")
    print(lab.reason.value_counts().to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--source", choices=["full", "trial"], default="full")
    a = ap.parse_args()
    p = run_paths(a.run)
    if a.source == "full":
        return full_main(p)
    cls = pd.read_csv(p.processed / "departure_classifications.csv")
    rows = pd.read_csv(p.processed / "trial_rows.csv", parse_dates=["tenk_date"])
    sig = pd.read_csv(p.processed / "ceo_signatures.csv")
    names = pd.read_csv(p.processed / "companies.csv").set_index("company_id").company
    ends = company_end(pd.read_csv(p.processed / "company_identifiers.csv"))

    ev, _ = build_events(cls)
    ev.insert(1, "company", ev.company_id.map(names))
    ev["date"] = ev.date.dt.date
    cols = ["event_id", "company", "company_id", "departing_ceo", "who", "date", "verdict", "filings",
            "successor", "reason", "accessions"]
    ev[cols].to_csv(p.processed / "departures.csv", index=False)
    ev["date"] = pd.to_datetime(ev.date)

    lab = label_rows(rows, ev, cls, sig, ends)
    lab.insert(1, "company", lab.company_id.map(names))
    lab.to_csv(p.processed / "company_years.csv", index=False)
    print(ev.verdict.value_counts().to_string(), "\n")
    print(lab.groupby(["status", "label"], dropna=False).size().to_string(), "\n")
    print(lab.reason.value_counts().to_string())


if __name__ == "__main__":
    main()
