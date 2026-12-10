"""Module 3: CEO terms table (no AI). One row per person and company ID: start, end, reason ended.

Built from the departure events (processed/departures.csv and the Claude classifications), the 10-K signer
history (processed/ceo_signatures.csv and tenure_lookback.csv), the mergers table (src/deals.csv) and the
dates each company stopped filing. Rules (Project_Plan.md, Module 3, tenure):
  - First CEO of each company: starts between the last 10-K signed by someone else and the first 10-K
    they signed (midpoint used; accurate to about a year), unless a departure event names them as successor
    (its effective date is used) or the mergers table says their tenure starts at zero (deal date used).
  - Each later CEO starts when the predecessor's exit takes effect: the first date written in the 8-K's
    effective-date answer, or the announcement date if none.
  - A deal-tied event where the mergers table says the same CEO carried on does not end the term.
  - An interim or acting CEO gets a term marked interim; an interim made permanent starts a new term.
  - A term still open when the company stops filing ends then ("company stopped filing").
Checks every trial row: the term covering the 10-K date should belong to the person who signed it.

Writes processed/ceo_terms.csv.

Full run (--source full, default; Dec 4, 2026): see full_main. Writes full_ceo_terms.csv, full_ceo_terms_check.csv
(rows whose signer is not covered by their term) and full_ceo_terms_log.csv. The trial version is --source trial.

Usage: .venv/Scripts/python.exe -m src.build_ceo_terms --run full [--source trial]
"""
import argparse
import re

import pandas as pd

from src.build_labels import apply_signer_fixes, company_end, surname
from src.paths import PROJECT_ROOT, run_paths

MONTHS = {"JANUARY", "FEBRUARY", "MARCH", "APRIL", "MAY", "JUNE", "JULY", "AUGUST", "SEPTEMBER", "OCTOBER",
          "NOVEMBER", "DECEMBER"}
DATE = re.compile(r"(January|February|March|April|May|June|July|August|September|October|November|December)"
                  r"\s+\d{1,2},\s+\d{4}")


def norm(name):
    return surname(str(name).replace("’", "'")).replace("'", "") if isinstance(name, str) else ""


def written_date(texts, floor):
    """First 'Month D, YYYY' in the effective-date answers on or after the announcement date."""
    found = [pd.Timestamp(m.group(0)) for t in texts if isinstance(t, str) for m in DATE.finditer(t)]
    found = [d for d in found if d >= floor]
    return min(found) if found else None


def mode(values):
    """Most common answer. Blanks and "not_named" don't vote; a tie goes to the earliest 8-K (full-run callers pass the
    filings in filing order). Fix (Dec 6): max(set(v)) broke ties by Python's hash order, which changes every run."""
    v = [x for x in values if isinstance(x, str) and x and x != "not_named"]
    return max(v, key=v.count) if v else ""


# ---------------------------------------------------------------- full run (Dec 4, 2026)

def full_main(p):
    """Same rules as the trial, on the full-run files. Differences (no hand deals table since 2012):
    - first CEO's start: the trial's signature midpoint over the 10-K signer timeline; where the earliest 10-K read is
      already theirs, full_tenure_start.csv (proxy "CEO since" year or "at least", both flagged);
    - new companies from the approved merger decisions (sec_id_dates.csv, kind merger, "new company", first ID from
      2012): the CEO starts at zero on the key's first date (Baker Hughes Co, Dow Inc., Fox Corp);
    - a deal-tied exit does not end the term if the same person signs a later 10-K (signature evidence replaces the
      trial's "carried on" column);
    - an open term ends at the acquisition date in full_company_ends.csv."""
    from src.download_tenure import surname as tsur

    def fnorm(name):
        return re.sub(r"[^A-Z]", "", tsur(str(name).replace("’", "'")) or "") if isinstance(name, str) else ""

    names = pd.read_csv(p.processed / "full_companies.csv").set_index("company_id").name
    ev = pd.read_csv(p.processed / "full_departures.csv", parse_dates=["date"])
    cls = pd.read_csv(p.processed / "full_departure_classifications.csv").drop_duplicates("accession").set_index("accession")
    rows = pd.read_csv(p.processed / "full_rows.csv", parse_dates=["tenk_date"])
    # hand-checked signers where the reader misread the signature page (src/ceo_signer_fixes.csv)
    sig = apply_signer_fixes(pd.read_csv(p.processed / "full_row_signers.csv", parse_dates=["tenk_date"],
                                         keep_default_na=False), "tenk_date", "name", "signer", "interim_title")
    look = apply_signer_fixes(pd.read_csv(p.processed / "full_tenure_lookback.csv", parse_dates=["filed"]),
                              "filed", "signer")
    tstart = pd.read_csv(p.processed / "full_tenure_start.csv").set_index("company_id")
    ce = pd.read_csv(p.processed / "full_company_ends.csv")
    ends = ce[ce.acquired].set_index("company_id").end.map(pd.Timestamp)
    sd = pd.read_csv(p.processed / "sec_id_dates.csv", parse_dates=["start"])
    mg = sd[sd.kind.eq("merger") & sd.evidence.str.contains("new company", na=False)]
    first_id = mg.groupby("company_key").start.min()
    zero = first_id[first_id >= pd.Timestamp("2012-01-01")]          # new company formed by the merger

    timeline = pd.concat([sig.rename(columns={"tenk_date": "filed", "interim_title": "interim"})
                          [["company_id", "filed", "signer", "interim"]],
                          look[["company_id", "filed", "signer"]].assign(interim=False)]
                         ).drop_duplicates(["company_id", "filed"])
    timeline["who"] = timeline.signer.map(fnorm)
    timeline = timeline[timeline.who.str.len().gt(1) & ~timeline.who.isin(MONTHS)]
    # one-off readings (a name that signs a single 10-K at the company) are mostly the reader picking up a director,
    # the CFO or a subsidiary officer; drop them unless an 8-K event names that person (departing or successor)
    named_people = set(zip(ev.company_id, ev.who.astype(str).str.replace(r"[^A-Z]", "", regex=True)))
    named_people |= {(c, fnorm(x)) for c, x in zip(ev.company_id, ev.successor) if isinstance(x, str)}
    n_sign = timeline.groupby(["company_id", "who"]).filed.transform("size")
    is_named = pd.Series([k in named_people for k in zip(timeline.company_id, timeline.who)], index=timeline.index)
    n_co = timeline.groupby("company_id").filed.transform("size")
    latest = timeline.filed.eq(timeline.groupby("company_id").filed.transform("max"))   # a new CEO's first 10-K
    keep = (n_sign > 1) | timeline.interim.astype(bool) | is_named | (n_co < 3) | latest
    dropped_once = (~keep).sum()
    timeline = timeline[keep]

    terms, log = [], []
    for cid in rows.company_id.unique():
        t = timeline[timeline.company_id.eq(cid)].sort_values("filed").reset_index(drop=True)
        cev = ev[ev.company_id.eq(cid)]
        first_row = rows[rows.company_id.eq(cid)].tenk_date.min()
        stand_in = ""
        if not t.filed.eq(first_row).any():              # first row's signer unreadable: next readable 10-K
            nxt = t[t.filed > first_row].filed.min()
            if pd.isna(nxt):
                log.append(f"{cid}: no readable CEO signature on any row; no terms")
                continue
            first_row = nxt
        first = t[t.filed.eq(first_row)].iloc[0]
        if first.interim:
            later = t[(t.filed > first_row) & ~t.interim.astype(bool)].filed.min()
            if pd.notna(later):
                stand_in, first_row = first.signer, later
                first = t[t.filed.eq(first_row)].iloc[0]
        i = t.index[t.filed.eq(first_row)][0]
        while i > 0 and t.who[i - 1] == first.who:
            i -= 1
        lo, hi = (t.filed[i - 1] if i > 0 else None), t.filed[i]
        named = []
        for e in cev[cev.date < hi].itertuples():
            fil = sorted((cls.loc[a] for a in e.accessions.split() if a in cls.index), key=lambda f: str(f.filed))
            if fnorm(mode([f.successor for f in fil])) == first.who:
                eff = written_date([f.effective_date for f in fil], e.date)
                named.append((eff or e.date, e.event_id, "8-K effective date" if eff else "announcement date"))
        ts = tstart.loc[cid] if cid in tstart.index else None
        if cid in zero.index:
            start, basis = zero[cid], "starts at zero: new company formed by a merger (sec_id_dates.csv)"
        elif named:
            d, eid, how = max(named)
            start, basis = d, f"predecessor's exit takes effect ({how}, {eid})"
        elif lo is not None:
            start, basis = lo + (hi - lo) / 2, f"midpoint of 10-K signatures {lo:%Y-%m-%d} (other CEO) and {hi:%Y-%m-%d}"
        elif ts is not None and pd.notna(ts.start) and fnorm(ts.ceo) == first.who:
            start, basis = pd.Timestamp(ts.start), f"{ts.start_basis} (full_tenure_start.csv)"
        else:
            start, basis = None, f"not found: earliest 10-K read ({hi:%Y-%m-%d}) already signed by this CEO"
        cur = {"company_id": cid, "who": first.who, "name": first.signer, "role": "permanent", "start": start,
               "start_basis": basis, "end": None, "end_reason": "still serving", "end_event": "",
               "note": f"{stand_in} signed the first 10-K with an interim/acting title;" if stand_in else ""}

        for e in cev.sort_values("date").itertuples():
            fil = sorted((cls.loc[a] for a in e.accessions.split() if a in cls.index), key=lambda f: str(f.filed))
            ewho = re.sub(r"[^A-Z]", "", str(e.who))
            if ewho != cur["who"]:
                if cur["start"] is not None and e.date <= cur["start"]:
                    continue
                theirs = t[(t.who == ewho) & (t.filed <= e.date)
                           & ((t.filed > cur["start"]) if cur["start"] is not None else True)]
                if e.verdict != "counted" or theirs.empty:
                    log.append(f"{cid} {e.event_id}: departing {ewho} is not the current CEO ({cur['who']}); skipped")
                    continue
                mine = t[(t.who == cur["who"]) & (t.filed < theirs.filed.min())]
                mine = mine[mine.filed > cur["start"]] if cur["start"] is not None else mine
                if mine.empty and cur["who"] == first.who and not terms:
                    # the first CEO was a misread: the departing CEO signed from the start
                    log.append(f"{cid} {e.event_id}: first CEO read as {cur['who']}, signatures say {ewho}; renamed")
                    cur.update(who=ewho, name=e.departing_ceo if isinstance(e.departing_ceo, str) else ewho)
                else:
                    # a handover the 8-Ks missed: between the last 10-K signed by the current CEO and the first
                    # signed by the departing one
                    a_, b_ = (mine.filed.max() if len(mine) else cur["start"]), theirs.filed.min()
                    mid = a_ + (b_ - a_) / 2 if pd.notna(a_) else b_
                    log.append(f"{cid} {e.event_id}: handover {cur['who']} -> {ewho} not in the 8-Ks; inserted at {mid:%Y-%m-%d}")
                    cur.update(end=mid, end_reason="departure not found in 8-Ks (10-K signatures)", end_event="")
                    terms.append(cur)
                    cur = {"company_id": cid, "who": ewho,
                           "name": e.departing_ceo if isinstance(e.departing_ceo, str) else ewho, "role": "permanent",
                           "start": mid, "start_basis": f"midpoint of 10-K signatures (handover not found in 8-Ks)",
                           "end": None, "end_reason": "still serving", "end_event": "", "note": ""}
            if e.verdict == "excluded: tied to a deal" and len(t[(t.who == cur["who"]) & (t.filed > e.date)]):
                cur["note"] += f" carried on through deal event {e.event_id} (signed a later 10-K);"
                continue
            eff = written_date([f.effective_date for f in fil], e.date)
            end, how = (eff, "8-K effective date") if eff else (e.date, "announcement date")
            succ, role = mode([f.successor for f in fil]), mode([f.successor_role for f in fil])
            later = t[(t.who == cur["who"]) & (t.filed >= end)]
            if eff is None and len(later):
                after = t[(t.filed > later.filed.max()) & (t.who == fnorm(succ))].filed.min()
                if pd.notna(after):
                    end = later.filed.max() + (after - later.filed.max()) / 2
                    how = f"midpoint of 10-K signatures {later.filed.max():%Y-%m-%d} and {after:%Y-%m-%d}"
            company_gone = pd.notna(ends.get(cid, pd.NaT)) and ends[cid] <= end + pd.Timedelta(days=31)
            if e.verdict == "excluded: tied to a deal" and company_gone:
                succ = ""
            if not succ and company_gone:
                cur.update(end=end, end_event=e.event_id, end_reason="deal exit")
                continue
            if not succ:
                cur["note"] += f" departure announced {e.date:%Y-%m-%d}, successor not named;"
                cur["end_event"] = e.event_id
                continue
            cur.update(end=end, end_event=e.event_id,
                       end_reason={"counted": "departure", "excluded: interim CEO's exit": "interim term ended",
                                   "excluded: tied to a deal": "deal exit"}.get(e.verdict, e.verdict))
            terms.append(cur)
            cur = {"company_id": cid, "who": fnorm(succ), "name": succ,
                   "role": "interim" if role == "interim_or_acting" else "permanent", "start": end,
                   "start_basis": f"predecessor's exit takes effect ({how}, {e.event_id})",
                   "end": None, "end_reason": "still serving", "end_event": "", "note": ""}
        end = ends.get(cid, pd.NaT)
        if pd.notna(end) and cur["end"] is None:
            cur.update(end=end, end_reason="company stopped filing (acquired or merged)")
        terms.append(cur)

    out = pd.DataFrame(terms)
    out.insert(1, "company", out.company_id.map(names))
    out["term_id"] = out.company_id + "-T" + (out.groupby("company_id").cumcount() + 1).astype(str).str.zfill(2)
    for c in ("start", "end"):
        out[c] = pd.to_datetime(out[c]).dt.date
    out["note"] = out.note.str.strip()

    bad = []
    for r in sig.itertuples():
        who = fnorm(r.signer)
        if len(who) < 2:
            continue
        g = out[out.company_id.eq(r.company_id)]
        d = r.tenk_date.date()
        cover = g[(g.start.isna() | (g.start <= d)) & (g.end.isna() | (g.end > d))]
        signed = re.sub(r"[^A-Z]", "", str(r.name).upper())
        stood_in = r.interim_title and cover.note.fillna("").str.upper().str.contains(who).any()
        if not (cover.who.isin([who]).any() or any(w and w in signed for w in cover.who)) and not stood_in:
            bad.append({"company_id": r.company_id, "year": r.year, "tenk_date": d, "signer": who,
                        "signed_name": r.name, "interim_title": r.interim_title, "terms": " ".join(cover.who)})
    cols = ["term_id", "company", "company_id", "name", "who", "role", "start", "start_basis", "end",
            "end_reason", "end_event", "note"]
    out[cols].to_csv(p.processed / "full_ceo_terms.csv", index=False)
    pd.DataFrame(bad).to_csv(p.processed / "full_ceo_terms_check.csv", index=False)
    pd.Series(log, name="note").to_csv(p.processed / "full_ceo_terms_log.csv", index=False)
    rows_signed = (sig.signer.map(fnorm).str.len() >= 2).sum()
    print(f"{len(out)} terms at {out.company_id.nunique()} keys; signer check: {len(bad)} of {rows_signed} "
          f"rows with a readable signer not covered by that person's term; {len(log)} log notes; "
          f"{dropped_once} one-off signer readings dropped")
    print(pd.Series([x.split(": ", 1)[1].split(" ")[0] if ": " in x else x for x in log]).value_counts().head(6).to_string())
    print(out.end_reason.value_counts().to_string())
    print(out.start_basis.str.extract(r"^(midpoint|predecessor|starts at zero|signatures|proxy|at least|not found)")[0]
          .value_counts(dropna=False).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--source", choices=["full", "trial"], default="full")
    a = ap.parse_args()
    p = run_paths(a.run)
    if a.source == "full":
        return full_main(p)
    names = pd.read_csv(p.processed / "companies.csv").set_index("company_id").company
    ev = pd.read_csv(p.processed / "departures.csv", parse_dates=["date"])
    cls = pd.read_csv(p.processed / "departure_classifications.csv").set_index("accession")
    rows = pd.read_csv(p.processed / "trial_rows.csv", parse_dates=["tenk_date"])
    sig = pd.read_csv(p.processed / "ceo_signatures.csv", parse_dates=["tenk_date"])
    look = pd.read_csv(p.processed / "tenure_lookback.csv", parse_dates=["filed"])
    deals = pd.read_csv(PROJECT_ROOT / "src" / "deals.csv", parse_dates=["date"])
    ends = company_end(pd.read_csv(p.processed / "company_identifiers.csv"))

    # trial-row signatures first, so their interim/acting flag wins over the look-back copy of the same 10-K
    timeline = pd.concat([sig.rename(columns={"tenk_date": "filed", "interim_title": "interim"})
                          [["company_id", "filed", "signer", "interim"]],
                          look[["company_id", "filed", "signer"]].assign(interim=False)]
                         ).drop_duplicates(["company_id", "filed"])
    timeline["who"] = timeline.signer.map(norm)
    timeline = timeline[~timeline.who.isin(MONTHS)]     # e.g. Public Storage 2004 misread as "MARCH"

    terms, log = [], []
    for cid in rows.company_id.unique():
        t = timeline[timeline.company_id.eq(cid)].sort_values("filed").reset_index(drop=True)
        first_row = rows[rows.company_id.eq(cid)].tenk_date.min()
        first = t[t.filed.eq(first_row)].iloc[0]
        stand_in = ""
        if first.interim:          # acting CEO signed (United 2016): the first CEO is the next regular signer
            stand_in = first.signer
            first_row = t[(t.filed > first_row) & ~t.interim.astype(bool)].filed.min()
            first = t[t.filed.eq(first_row)].iloc[0]
        # the first CEO's run of signatures, going back from the first row
        i = t.index[t.filed.eq(first_row)][0]
        while i > 0 and t.who[i - 1] == first.who:
            i -= 1
        lo = t.filed[i - 1] if i > 0 else None
        hi = t.filed[i]
        zero = deals[deals.started_company_id.eq(cid) & deals.ceo_tenure.str.contains("starts at zero", na=False)]
        named = []                 # earlier events naming the first CEO as successor
        for e in ev[ev.company_id.eq(cid) & (ev.date < hi)].itertuples():
            fil = [cls.loc[a] for a in e.accessions.split() if a in cls.index]
            if norm(mode([f.successor for f in fil])) == first.who:
                eff = written_date([f.effective_date for f in fil], e.date)
                named.append((eff or e.date, e.event_id, "8-K effective date" if eff else "announcement date"))
        if len(zero):
            start, basis = zero.date.iloc[0], f"starts at zero at {zero.deal_id.iloc[0]} ({zero.type.iloc[0]})"
        elif named:
            d, eid, how = max(named)
            start, basis = d, f"predecessor's exit takes effect ({how}, {eid})"
        elif lo is not None:
            start, basis = lo + (hi - lo) / 2, f"midpoint of 10-K signatures {lo:%Y-%m-%d} (other CEO) and {hi:%Y-%m-%d}"
        else:
            start, basis = None, f"not found: earliest 10-K read ({hi:%Y-%m-%d}) already signed by this CEO"
        cur = {"company_id": cid, "who": first.who, "name": first.signer, "role": "permanent", "start": start,
               "start_basis": basis, "end": None, "end_reason": "still serving", "end_event": "",
               "note": f"{stand_in} signed the first 10-K as acting CEO during this CEO's leave;" if stand_in else ""}

        for e in ev[ev.company_id.eq(cid)].sort_values("date").itertuples():
            fil = [cls.loc[a] for a in e.accessions.split() if a in cls.index]
            if e.who != cur["who"]:
                if start is not None and e.date <= cur["start"]:
                    continue                          # before the first CEO's term (or the event that started it)
                log.append(f"{cid} {e.event_id}: departing {e.who} is not the current CEO ({cur['who']}); skipped")
                continue
            carried = deals[(deals.continuing_company_id.eq(cid) | deals.ended_company_id.eq(cid))
                            & deals.ceo_carried_on.fillna("").str.upper().str.contains(e.who)]
            if e.verdict == "excluded: tied to a deal" and len(carried):
                cur["note"] += f" carried on through {carried.deal_id.iloc[0]};"
                continue
            eff = written_date([f.effective_date for f in fil], e.date)
            end, how = (eff, "8-K effective date") if eff else (e.date, "announcement date")
            succ, role = mode([f.successor for f in fil]), mode([f.successor_role for f in fil])
            later = t[(t.who == cur["who"]) & (t.filed >= end)]
            if eff is None and len(later):   # still signed a 10-K after the announcement: move the change
                after = t[(t.filed > later.filed.max()) & (t.who == norm(succ))].filed.min()
                if pd.notna(after):
                    end = later.filed.max() + (after - later.filed.max()) / 2
                    how = f"midpoint of 10-K signatures {later.filed.max():%Y-%m-%d} and {after:%Y-%m-%d}"
            company_gone = pd.notna(ends.get(cid, pd.NaT)) and ends[cid] <= end + pd.Timedelta(days=31)
            if e.verdict == "excluded: tied to a deal" and company_gone:
                succ = ""                    # company stops filing at the deal: no successor term
            if not succ and company_gone:
                cur.update(end=end, end_event=e.event_id, end_reason="deal exit")
                continue
            if not succ:
                cur["note"] += f" departure announced {e.date:%Y-%m-%d}, successor not named;"
                cur["end_event"] = e.event_id
                continue
            cur.update(end=end, end_event=e.event_id,
                       end_reason={"counted": "departure", "excluded: interim CEO's exit": "interim term ended",
                                   "excluded: tied to a deal": "deal exit"}.get(e.verdict, e.verdict))
            terms.append(cur)
            cur = {"company_id": cid, "who": norm(succ), "name": succ,
                   "role": "interim" if role == "interim_or_acting" else "permanent", "start": end,
                   "start_basis": f"predecessor's exit takes effect ({how}, {e.event_id})",
                   "end": None, "end_reason": "still serving", "end_event": "", "note": ""}
        end = ends.get(cid, pd.NaT)
        if pd.notna(end) and cur["end"] is None:
            cur.update(end=end, end_reason="company stopped filing (acquired or merged)")
        terms.append(cur)

    out = pd.DataFrame(terms)
    out.insert(1, "company", out.company_id.map(names))
    out["term_id"] = out.company_id + "-T" + (out.groupby("company_id").cumcount() + 1).astype(str).str.zfill(2)
    for c in ("start", "end"):
        out[c] = pd.to_datetime(out[c]).dt.date
    out["note"] = out.note.str.strip()

    # check: the term covering each 10-K date belongs to the signer
    bad = []
    for r in sig.itertuples():
        g = out[out.company_id.eq(r.company_id)]
        d = r.tenk_date.date()
        cover = g[(g.start.isna() | (g.start <= d)) & (g.end.isna() | (g.end > d))]
        who = norm(r.signer)
        stood_in = r.interim_title and cover.note.fillna("").str.upper().str.contains(who).any()
        if not (cover.who == who).any() and not stood_in:
            bad.append(f"{r.company_id} {r.year} {d}: signer {who}{' (interim/acting title)' if r.interim_title else ''}"
                       f", term(s) {list(cover.who)}")
    cols = ["term_id", "company", "company_id", "name", "who", "role", "start", "start_basis", "end",
            "end_reason", "end_event", "note"]
    out[cols].to_csv(p.processed / "ceo_terms.csv", index=False)
    print(f"{len(out)} terms; {len(bad)} signer mismatches")
    for x in log + bad:
        print(" ", x)


if __name__ == "__main__":
    main()
