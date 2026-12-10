"""Check whether downloaded filings contain what each planned feature needs (presence only).

Offline. One line per row (company and 10-K).
  --source trial: the trial's check (trial_rows.csv, named companies); writes processed/input_check.csv.
  --source full (default, Dec 2): every row of full_rows.csv against full_filings_manifest.csv; writes
    processed/full_input_check*.csv. Filing counts and XBRL facts for all rows; with --text, also reads the 10-K
    and proxy text (CEO signer, risk-factor and MD&A length, CEO age near the name) through the text cache
    (src/text_cache.py, which writes processed/filing_text/); --sample N limits it to N random companies.
Usage: .venv/Scripts/python.exe -m src.check_inputs --run full [--text] [--sample 20]
       .venv/Scripts/python.exe -m src.check_inputs --run full --source trial --companies C0001 C0019
"""
import argparse
import json
import re
import time

import pandas as pd

from src.ai_inputs import mdna_section, risk_section
from src.download_tenure import ceo_signer, text_of
from src.paths import run_paths
from src.text_cache import cached_text

TAGS = {
    "revenue": ["Revenues", "SalesRevenueNet", "SalesRevenueGoodsNet",
                "RevenueFromContractWithCustomerExcludingAssessedTax",
                "RevenueFromContractWithCustomerIncludingAssessedTax"],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "op_income": ["OperatingIncomeLoss"],
    "dep_amort": ["DepreciationDepletionAndAmortization", "DepreciationAndAmortization",
                  "DepreciationAmortizationAndAccretionNet"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue",
             "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"],
    "debt": ["LongTermDebtNoncurrent", "LongTermDebt", "DebtCurrent",
             "LongTermDebtAndCapitalLeaseObligations", "ConvertibleNotesPayableNoncurrent",
             "ConvertibleLongTermNotesPayable"],
    "goodwill_loss": ["GoodwillImpairmentLoss", "GoodwillAndIntangibleAssetImpairment"],
}


def section(text, start, end):
    """Longest stretch between an item heading and the next (skips the contents page)."""
    best = 0
    for m in re.finditer(start, text):
        n = re.search(end, text[m.end():])
        if n:
            best = max(best, n.start())
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--source", choices=["full", "trial"], default="full")
    ap.add_argument("--companies", nargs="+")
    ap.add_argument("--text", action="store_true", help="full: also read 10-K and proxy text")
    ap.add_argument("--sample", type=int, help="full: only this many companies (random, fixed seed)")
    args = ap.parse_args()
    p = run_paths(args.run)
    if args.source == "full":
        return full_main(p, args.text, args.sample)
    trial_main(p, args)


YEAR, PROXY_BACK = pd.DateOffset(years=1), pd.DateOffset(months=15)


def full_tags():
    """The baseline builder's own tag lists (src/build_baseline_features.py), so gaps here are its gaps."""
    import src.build_baseline_features as b
    t = {k: v for k, v in b.TAGS.items() if k in ("revenue", "net_income", "op_income", "pretax", "da",
                                                   "goodwill_loss")}
    t["cash"] = b.CASH
    t["debt"] = b.DEBT_TOTAL + b.DEBT_NONCURRENT + b.DEBT_CURRENT + b.DEBT_SHORT
    return t


def xbrl_facts(p, ciks):
    wanted = {t for tags in TAGS.values() for t in tags}
    facts = {}
    for cik in ciks:
        f = p.root / "raw" / "xbrl" / f"CIK{int(cik):010d}.json"
        if f.exists():
            for k, v in json.loads(f.read_text(encoding="utf-8"))["facts"].get("us-gaap", {}).items():
                if k in wanted:
                    facts.setdefault(k, []).extend(x for u in v["units"].values() for x in u)
    return facts


def full_main(p, read_text=False, sample=None):
    global TAGS
    TAGS = full_tags()
    m = pd.read_csv(p.processed / "full_filings_manifest.csv", dtype=str)
    m = m[m.status.eq("ok")].assign(filed=lambda d: pd.to_datetime(d.filed))
    rows = pd.read_csv(p.processed / "full_rows.csv", parse_dates=["tenk_date"])
    comp = pd.read_csv(p.processed / "full_companies.csv", dtype=str)
    keys = sorted(rows.company_id.unique())
    if sample:
        keys = sorted(pd.Series(keys).sample(sample, random_state=1710))
    t0, out = time.time(), []
    for i, key in enumerate(keys):
        g = m[m.company_id.eq(key)]
        main_ = g[g.part.eq("main")]
        facts = xbrl_facts(p, comp.loc[comp.company_id.eq(key), "ciks"].iloc[0].split(";"))
        for r in rows[rows.company_id.eq(key)].itertuples():
            d = r.tenk_date
            o = {"company_id": key, "year": r.year, "tenk": d.date(), "accession": r.accession,
                 "window_open": r.window_open}
            k = g[g.accession.eq(r.accession)]
            o["tenk_main"] = k.part.eq("main").any()
            o["ex13"] = int(k.part.str.startswith("EX-13").sum())
            for name, tags in TAGS.items():
                o[name] = sum(len({x["end"] for x in facts.get(t, []) if x.get("accn") == r.accession})
                              for t in tags)
            pr = main_[main_.kind.eq("Proxy") & main_.form.isin(["DEF 14A", "DEFC14A"])
                       & (main_.filed >= d - PROXY_BACK) & (main_.filed <= d)].sort_values("filed")
            o["proxy"] = pr.filed.iloc[-1].date() if len(pr) else None
            o["proxy_days"] = (d - pr.filed.iloc[-1]).days if len(pr) else None
            yr = g[(g.filed > d - YEAR) & (g.filed <= d)]
            er = yr[yr.kind.eq("8-K 2.02")]
            o["releases"] = er[er.part.eq("main")].accession.nunique()
            o["releases_no_ex99"] = o["releases"] - er[er.part.str.startswith("EX-99")].accession.nunique()
            for col, kind in [("k502", "8-K 5.02"), ("k507_402", "8-K 5.07/4.02"),
                              ("k_deal", "8-K 1.01/2.01/5.01"), ("sc13d", "Schedule 13D")]:
                o[col] = yr[yr.kind.eq(kind)].accession.nunique()
            if read_text:
                t = cached_text(p.root, k[k.part.eq("main")].file.iloc[0])
                o["signer"] = ceo_signer(t)[0]
                # The AI input builder's own section finders (with their fallbacks; under 2,000 chars -> 0).
                o["risk_chars"] = len(risk_section(t))
                o["mda_chars"] = len(mdna_section(t))
                who = (o["signer"] or "~").title()
                if len(pr):
                    pt = cached_text(p.root, pr.file.iloc[-1])
                    near = [pt[max(0, x.start() - 250):x.end() + 250] for x in re.finditer(re.escape(who), pt, re.I)]
                    o["age_in_proxy"] = any(re.search(r"(?i)\bage[sd]?:?\s*\d\d\b|,\s*[4-8]\d,", s) for s in near)
                o["age_in_10k"] = any(re.search(r"\b[4-8]\d\b", t[x.end():x.end() + 60])
                                      for x in re.finditer(re.escape(who), t, re.I))
            out.append(o)
        if (i + 1) % 50 == 0 or i + 1 == len(keys):
            print(f"{i + 1}/{len(keys)} companies, {time.time() - t0:.0f} s", flush=True)
    d = pd.DataFrame(out)
    name = "full_input_check" + (f"_sample{sample}" if sample else "") + ("_text" if read_text else "") + ".csv"
    d.to_csv(p.processed / name, index=False)
    summary(d, name)


def summary(d, name):
    pct = lambda s: f"{int(s.sum())} ({100 * s.mean():.1f}%)"
    print(f"\nwrote processed/{name}: {len(d)} rows, {d.company_id.nunique()} companies")
    print("10-K main missing:", pct(~d.tenk_main))
    print("no proxy in the 15 months before:", pct(d.proxy.isna()))
    for c in TAGS:
        print(f"XBRL {c} missing for the 10-K:", pct(d[c].eq(0)))
    print("no earnings 8-K in the year before:", pct(d.releases.eq(0)))
    print("earnings 8-Ks without Exhibit 99:", int(d.releases_no_ex99.sum()), "of", int(d.releases.sum()))
    print("earnings 8-Ks per row: median", d.releases.median(), "| 5.02 8-Ks per row: mean", round(d.k502.mean(), 2))
    if "signer" in d:
        print("no CEO signer found:", pct(d.signer.isna()))
        print("risk factors < 5,000 chars:", pct(d.risk_chars.lt(5000)),
              "| MD&A < 5,000 chars:", pct(d.mda_chars.lt(5000)))
        if "age_in_proxy" in d:
            print("age near CEO name in proxy (rows with a proxy):",
                  pct(d.age_in_proxy[d.proxy.notna()].fillna(False).astype(bool)))
        print("age near CEO name in 10-K:", pct(d.age_in_10k))
    by = d.groupby("year").agg(rows=("tenk", "size"), no_proxy=("proxy", lambda s: s.isna().sum()),
                               no_revenue=("revenue", lambda s: s.eq(0).sum()),
                               no_net_income=("net_income", lambda s: s.eq(0).sum()),
                               no_release=("releases", lambda s: s.eq(0).sum()))
    print("\nby filing year:\n" + by.to_string())


def trial_main(p, args):
    m = pd.read_csv(p.processed / "filings_manifest.csv")
    m = m[m.status.eq("ok")]
    rows = pd.read_csv(p.processed / "trial_rows.csv")
    ids = pd.read_csv(p.processed / "company_identifiers.csv", dtype=str, keep_default_na=False)
    out = []
    cache = {}

    def text(f):
        if f not in cache:
            cache[f] = text_of(p.root / f)
        return cache[f]

    for r in rows[rows.company_id.isin(args.companies)].itertuples():
        g = m[m.company_id.eq(r.company_id)]
        day, prev = r.tenk_date, str((pd.Timestamp(r.tenk_date) - pd.DateOffset(years=1)).date())
        o = {"company_id": r.company_id, "year": r.year, "tenk": day}
        t = text(g[g.accession.eq(r.accession) & g.part.eq("main")].file.iloc[0])
        o["signer"] = ceo_signer(t)[0]
        o["risk_chars"] = section(t, r"(?i)item\s*1a\.?", r"(?i)item\s*1b\.?")
        o["mda_chars"] = section(t, r"(?i)item\s*7\.?\s", r"(?i)item\s*7a\.?\s|item\s*8\.?\s")
        o["tsr_table"] = bool(re.search(r"(?i)(performance graph|total (share|stock)holder return|cumulative total)", t))
        o["market_value"] = bool(re.search(r"(?i)aggregate market value", t))
        facts = {}
        for cik in ids[ids.company_id.eq(r.company_id) & ids.kind.eq("sec_id")].value:
            f = p.root / "raw" / "xbrl" / f"CIK{int(cik):010d}.json"
            if f.exists():
                for k, v in json.loads(f.read_text(encoding="utf-8"))["facts"].get("us-gaap", {}).items():
                    facts.setdefault(k, []).extend(x for u in v["units"].values() for x in u)
        for name, tags in TAGS.items():
            o[name] = sum(len({x["end"] for x in facts.get(k, []) if x.get("accn") == r.accession})
                          for k in tags)
        pr = g[g.kind.eq("Proxy") & g.form.eq("DEF 14A") & (g.filed < day)].sort_values("filed")
        if len(pr):
            pt = text(pr.file.iloc[-1])
            o["proxy"] = pr.filed.iloc[-1]
            o["proxy_days"] = (pd.Timestamp(day) - pd.Timestamp(o["proxy"])).days
            who = (o["signer"] or "~").title().replace("’A", "’A")
            near = [pt[max(0, x.start() - 250):x.end() + 250] for x in re.finditer(re.escape(who), pt, re.I)]
            o["age_in_proxy"] = any(re.search(r"(?i)\bage[sd]?:?\s*\d\d\b|,\s*[4-8]\d,", s) for s in near)
            o["age_in_10k"] = any(re.search(r"\b[4-8]\d\b", t[x.end():x.end() + 60])
                                  for x in re.finditer(re.escape(who), t, re.I))
        yr = g[(g.filed > prev) & (g.filed <= day)]
        er = yr[yr.kind.eq("8-K 2.02") & yr.part.ne("main")]
        o["releases"] = len(er)
        o["ceo_quoted"] = sum(bool(re.search(r"(?i)" + re.escape(o["signer"] or "~"), text(f)))
                              and bool(re.search(r"(?i)\bsaid\b|\bstated\b|\bcommented\b", text(f))) for f in er.file)
        o["guidance"] = sum(bool(re.search(r"(?i)outlook|guidance|expects|forecast", text(f))) for f in er.file)
        o["vote_8k"] = sum("say-on-pay" in x or "advisory" in x.lower() for x in
                           [text(f) for f in yr[yr.part.eq("main") & yr.kind.str.startswith("8-K")].file]
                           if "5.07" in x)
        o["k502"] = yr[yr.kind.eq("8-K 5.02")].accession.nunique()
        out.append(o)
    d = pd.DataFrame(out)
    path = p.processed / "input_check.csv"
    d.to_csv(path, index=False)
    print(d.drop(columns=["tenk"]).to_string(index=False))


if __name__ == "__main__":
    main()
