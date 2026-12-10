"""List the filings Module 2 would download, with sizes (offline; downloads nothing).

--source full (default, Dec 1, 2026): rows from processed/full_rows.csv, SEC IDs and dates from
processed/sec_id_dates.csv. Writes processed/full_download_plan.csv; see full_plan() below.
--source trial: the trial version, kept as run on Nov 25 (described below).

Filings come from cached SEC indexes. The index gives each filing's total size (every exhibit),
not the size of one document, so document sizes are estimated from data/sample.

Groups:
  core    the 10-K for each row plus the one before the first row; 8-Ks from 12 months before the
          first row to 12 months after the last; proxies and 13Ds from 15 and 12 months before
          the first row
  tenure  10-Ks filed before the core ones, used only to date CEO tenure

Writes processed/download_plan.csv.

Usage: .venv/Scripts/python.exe -m src.download_plan --run full
"""
import argparse

import pandas as pd

from src.edgar import get_filings, set_cache_dir
from src.paths import PROJECT_ROOT, run_paths

TENK = ["10-K", "10-KT", "10-K405", "10-KT405", "10-K405T"]
PROXY = ["DEF 14A", "DEFC14A", "DEFM14A"]
ITEMS = {"5.02", "2.02", "5.07", "4.02", "1.01", "2.01", "5.01"}
LO, HI = "0000-00-00", "9999-99-99"


def company_filings(cid, ids, raw):
    """All of a company's filings under every SEC ID, within the dates each ID applied."""
    frames = []
    for r in ids[ids.company_id.eq(cid)].itertuples():
        if not (raw / f"CIK{int(r.value):010d}.json").exists():
            print("no index:", cid, r.value)
            continue
        f = get_filings(int(r.value))
        day = f.filingDate.dt.strftime("%Y-%m-%d")
        frames.append(f[(day >= (r.start or LO)) & (day <= (r.end or HI))])
    return pd.concat(frames).drop_duplicates("accessionNumber").sort_values("filingDate")


def trial_plan(p):
    src = pd.read_csv(PROJECT_ROOT / "src" / "company_ids.csv", dtype=str, keep_default_na=False)
    ids = src[src.kind.eq("sec_id")]
    rows = pd.read_csv(p.processed / "trial_rows.csv", parse_dates=["tenk_date"])
    yr = pd.DateOffset(years=1)
    out = []
    for cid, g in rows.groupby("company_id"):
        f = company_filings(cid, ids, p.raw_edgar)
        first, last = g.tenk_date.min(), g.tenk_date.max()
        tenk = f[f.form.isin(TENK)]
        before = tenk[tenk.filingDate < first]
        prior = before.tail(1)
        d = f.filingDate

        def add(sub, group, kind):
            out.append(sub.assign(company_id=cid, group=group, kind=kind))

        add(tenk[tenk.filingDate.between(first, last)], "core", "10-K")
        add(prior, "core", "10-K")
        add(before.iloc[:-1], "tenure", "10-K earlier")
        # Another company where this CEO's tenure began (e.g., the parent before a spin-off).
        for r in src[src.company_id.eq(cid) & src.kind.eq("tenure_source")].itertuples():
            t = get_filings(int(r.value))
            add(t[t.form.isin(TENK) & (t.filingDate <= r.end)], "tenure", "10-K earlier")
        k = f[f.form.isin(["8-K", "8-K/A", "8-K12B", "8-K12B/A"]) & (d >= first - yr) & (d <= last + yr)]
        items = k["items"].fillna("").str.split(",").apply(set)
        is_502 = items.apply(lambda s: "5.02" in s)
        is_202 = items.apply(lambda s: "2.02" in s)
        vote = items.apply(lambda s: bool(s & {"5.07", "4.02"}))
        deal = items.apply(lambda s: bool(s & {"1.01", "2.01", "5.01"}))
        add(k[is_202], "core", "8-K 2.02")
        add(k[is_502 & ~is_202], "core", "8-K 5.02")
        add(k[vote & ~is_202 & ~is_502], "core", "8-K 5.07/4.02")
        add(k[deal & ~vote & ~is_202 & ~is_502], "core", "8-K 1.01/2.01/5.01")
        add(k[~(is_202 | is_502 | vote | deal)], "optional", "8-K other items")
        add(f[f.form.isin(PROXY) & d.between(first - pd.DateOffset(months=15), last)], "core", "Proxy")
        add(f[f.form.isin(["SC 13D", "SC 13D/A", "SCHEDULE 13D", "SCHEDULE 13D/A"])
              & d.between(first - yr, last)], "core", "Schedule 13D")
    o = pd.concat(out)
    keep = ["company_id", "group", "kind", "form", "filingDate", "items", "size", "cik",
            "accessionNumber", "primaryDocument", "url"]
    o = o[keep].drop_duplicates(["accessionNumber", "kind"])
    o.to_csv(p.processed / "download_plan.csv", index=False)
    o["full_mb"] = o["size"].astype(float) / 1e6
    o["no_doc"] = o.primaryDocument.fillna("").eq("")
    print(o.groupby(["group", "kind"]).agg(n=("form", "size"), full_mb=("full_mb", "sum"),
          no_doc=("no_doc", "sum"), first=("filingDate", "min"), last=("filingDate", "max")).to_string())
    print(o.pivot_table(index="company_id", columns="kind", values="form", aggfunc="size",
                        fill_value=0).to_string())



# ---------------------------------------------------------------- full run (Dec 1, 2026)
FORMS_8K = ["8-K", "8-K/A", "8-K12B", "8-K12B/A"]
FORMS_13D = ["SC 13D", "SC 13D/A", "SCHEDULE 13D", "SCHEDULE 13D/A"]
REQ_PER_SEC = 6570 / (27.6 * 60)   # measured in the trial download (Nov 25)


def key_ids(ids):
    """{company key: [(cik, first day, last day)]}: each SEC ID from the day it applies to the day it stops;
    the key's first ID has no start and its last no end, so filings before and after the index spells count."""
    out = {}
    for key, g in ids.groupby("company_key"):
        g = (g.assign(end=g.end.fillna(pd.Timestamp("2100-01-01"))).groupby("cik")
             .agg(start=("start", "min"), end=("end", "max")).sort_values("start").reset_index())
        g.loc[0, "start"] = pd.Timestamp("1900-01-01")
        g.loc[len(g) - 1, "end"] = pd.Timestamp("2100-01-01")
        out[key] = list(g.itertuples(index=False, name=None))
    return out


def within(dates, lo, hi):
    """True where a date falls in any [lo, hi] interval."""
    d = dates.values[:, None]
    return ((d >= lo.values[None, :]) & (d <= hi.values[None, :])).any(axis=1)


def full_plan(p, companies=None):
    """Per company key, around each row's 10-K date d (unions of intervals, so gaps between index spells
    aren't filled):
      10-K       the row's 10-K, plus the 10-K just before each row when that one isn't a row itself
      8-K        filed in [d - 12 months, d + 12 months]: 2.02, 5.02, 5.07/4.02, 1.01/2.01/5.01 (core);
                 other items (optional, main document only, as in the trial)
      Proxy      [d - 15 months, d];  Schedule 13D  [d - 12 months, d]
    Tenure look-back 10-Ks are planned separately (pre-2012 tenure step)."""
    ids = pd.read_csv(p.processed / "sec_id_dates.csv", parse_dates=["start", "end"]).dropna(subset=["cik"])
    ids["cik"] = ids.cik.astype(int)
    kids = key_ids(ids)
    rows = pd.read_csv(p.processed / "full_rows.csv", parse_dates=["tenk_date"])
    if companies:
        rows = rows[rows.company_id.isin(companies)]
    yr, m15 = pd.DateOffset(years=1), pd.DateOffset(months=15)
    out = []
    for cid, g in rows.groupby("company_id"):
        f = pd.concat([get_filings(c).pipe(lambda x: x[(x.filingDate >= a) & (x.filingDate < b)])
                       for c, a, b in kids[cid]]).drop_duplicates("accessionNumber").sort_values("filingDate")
        d, D = f.filingDate, g.tenk_date

        def add(sub, group, kind):
            out.append(sub.assign(company_id=cid, group=group, kind=kind))

        tenk = f[f.form.isin(TENK)]
        add(tenk[tenk.accessionNumber.isin(g.accession)], "core", "10-K")
        prior = {tenk[tenk.filingDate < x].accessionNumber.iloc[-1] for x in D if (tenk.filingDate < x).any()}
        add(tenk[tenk.accessionNumber.isin(prior - set(g.accession))], "core", "10-K prior")
        k = f[f.form.isin(FORMS_8K) & within(d, D - yr, D + yr)]
        items = k["items"].fillna("").str.split(",").apply(set)
        is_502, is_202 = items.apply(lambda s: "5.02" in s), items.apply(lambda s: "2.02" in s)
        vote = items.apply(lambda s: bool(s & {"5.07", "4.02"}))
        deal = items.apply(lambda s: bool(s & {"1.01", "2.01", "5.01"}))
        add(k[is_202], "core", "8-K 2.02")
        add(k[is_502 & ~is_202], "core", "8-K 5.02")
        add(k[vote & ~is_202 & ~is_502], "core", "8-K 5.07/4.02")
        add(k[deal & ~vote & ~is_202 & ~is_502], "core", "8-K 1.01/2.01/5.01")
        add(k[~(is_202 | is_502 | vote | deal)], "optional", "8-K other items")
        add(f[f.form.isin(PROXY) & within(d, D - m15, D)], "core", "Proxy")
        add(f[f.form.isin(FORMS_13D) & within(d, D - yr, D)], "core", "Schedule 13D")
    keep = ["company_id", "group", "kind", "form", "filingDate", "items", "size", "cik",
            "accessionNumber", "primaryDocument", "url"]
    o = pd.concat(out)[keep].drop_duplicates(["company_id", "accessionNumber"])
    xbrl = sorted({c for cid in rows.company_id.unique() for c, _, _ in kids[cid]})
    return o, xbrl


def estimate(p, o, xbrl):
    """Download size, requests and time, scaled per kind from what the trial actually downloaded."""
    m = pd.read_csv(p.processed / "filings_manifest.csv")
    tp = pd.read_csv(p.processed / "download_plan.csv")
    idx = {f.name.replace("-index.htm", "") for f in (p.root / "raw" / "filing_indexes").glob("*-index.htm")}
    m = m[m.kind.ne("XBRL")]
    per = m.groupby("accession").agg(files=("part", "size"), mb=("bytes", lambda x: x.sum() / 1e6))
    per["req"] = per.files + per.index.isin(idx)
    tp["kind2"] = tp.kind.replace({"10-K earlier": "tenure"})
    tp = tp[tp.group.ne("tenure")].drop_duplicates("accessionNumber").join(per, on="accessionNumber")
    # trial's prior-year 10-K was planned as kind "10-K": same rate
    rate = tp.groupby("kind")[["files", "mb", "req"]].mean()
    rate.loc["10-K prior"] = rate.loc["10-K"]
    have = set(m.accession)
    o = o.assign(new=~o.accessionNumber.isin(have))
    e = o.groupby(["group", "kind"]).agg(filings=("form", "size"), new=("new", "sum")).reset_index()
    e = e.join(rate, on="kind")
    e["est_files"] = (e.new * e.files).round()
    e["est_gb"] = e.new * e.mb / 1e3
    e["est_requests"] = (e.new * e.req).round()
    xb_new = sum(not (p.root / "raw" / "xbrl" / f"CIK{c:010d}.json").exists() for c in xbrl)
    xb_mb = 75 / 26   # trial: 26 XBRL files, ~75 MB
    e = pd.concat([e, pd.DataFrame([{"group": "core", "kind": "XBRL", "filings": len(xbrl), "new": xb_new,
                                     "est_files": xb_new, "est_gb": xb_new * xb_mb / 1e3,
                                     "est_requests": xb_new}])], ignore_index=True)
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--source", choices=["full", "trial"], default="full")
    ap.add_argument("--companies", nargs="+", help="company keys (full only); default all rows")
    args = ap.parse_args()
    p = run_paths(args.run)
    set_cache_dir(p.raw_edgar)
    if args.source == "trial":
        return trial_plan(p)
    o, xbrl = full_plan(p, args.companies)
    name = "full_download_plan.csv" if not args.companies else "full_download_plan_sample.csv"
    o.to_csv(p.processed / name, index=False)
    e = estimate(p, o, xbrl)
    pd.set_option("display.width", 200)
    print(e[["group", "kind", "filings", "new", "est_files", "est_gb", "est_requests"]].round(2).to_string(index=False))
    for grp, sub in [("core only", e[e.group.eq("core")]), ("core + optional", e)]:
        r = sub.est_requests.sum()
        print(f"{grp}: {sub.est_files.sum():,.0f} files, {sub.est_gb.sum():.1f} GB, {r:,.0f} requests, "
              f"{r / REQ_PER_SEC / 3600:.1f} h at {REQ_PER_SEC:.1f} req/s")
    print(f"companies: {o.company_id.nunique()}; SEC IDs for XBRL: {len(xbrl)}; written {name}")


if __name__ == "__main__":
    main()
