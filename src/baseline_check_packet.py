"""Module 4: sheet for an outside AI (ChatGPT, Gemini) to cross-check baseline facts against public sources.

User decision (Nov 29): outside AI cross-check instead of the user's hand check. 10 labeled company-years drawn at
random (seed 1710), excluding the 10 used for the AI-answer check. For each, the facts behind the baseline features,
with how we got them, the evidence our code read (where there is text) and links to the source filings.
Mechanical keyword counts (risk-section length, keyword hits) are not included: they can't be checked without the
full documents and are deterministic code.

Writes processed/baseline_check_sheet.csv (one line per fact; columns to fill: verdict, correct_value, note).
Won't overwrite an existing sheet.
Usage: .venv/Scripts/python.exe -m src.baseline_check_packet --run full
"""
import argparse

import pandas as pd

from src.paths import run_paths


def money(x):
    return "" if pd.isna(x) else f"${x / 1e6:,.1f} million"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    p = run_paths(ap.parse_args().run)
    P = p.processed
    out_f = P / "baseline_check_sheet.csv"
    if out_f.exists():
        raise SystemExit(f"{out_f.name} exists; not overwritten")
    feats = pd.read_csv(P / "baseline_features.csv")
    raw = pd.read_csv(P / "baseline_inputs.csv")
    ai_rows = pd.read_csv(P / "ai_compare_rows.csv").head(10)
    used = set(zip(ai_rows.company_id, ai_rows.year))
    pool = feats[feats.status.eq("labeled") & ~pd.Series([k in used for k in zip(feats.company_id, feats.year)],
                                                         index=feats.index)]
    rows = pool.sample(10, random_state=1710).sort_values(["company", "year"])
    tr = pd.read_csv(P / "trial_rows.csv")[["company_id", "year", "url"]]
    terms = pd.read_csv(P / "ceo_terms.csv")
    sig = pd.read_csv(P / "ceo_signatures.csv")[["company_id", "year", "context"]]
    age = pd.read_csv(P / "baseline_check_age.csv")
    sop = pd.read_csv(P / "baseline_check_say_on_pay.csv")
    flags = pd.read_csv(P / "baseline_flags.csv")
    m = pd.read_csv(P / "filings_manifest.csv")
    url_of = dict(zip(m[m.part.eq("main")].accession, m[m.part.eq("main")].url))
    file_url = dict(zip(m.file, m.url))
    lines = []

    def add(r, fact, value, how, evidence="", link=""):
        lines.append({"line": len(lines) + 1, "company": r.company, "year": r.year, "tenk_date": r.tenk_date,
                      "fact": fact, "our_value": value, "how_we_got_it": how, "evidence_our_code_read": evidence,
                      "source_link": link, "verdict": "", "correct_value": "", "note": ""})

    for r in rows.itertuples():
        x = raw[(raw.company_id == r.company_id) & (raw.year == r.year)].iloc[0]
        tenk = tr[(tr.company_id == r.company_id) & (tr.year == r.year)].url.iloc[0]
        fl = flags[(flags.company_id == r.company_id) & (flags.year == r.year)]
        note_of = lambda feat: "; ".join(fl[fl.feature.eq(feat)].note)
        day = pd.Timestamp(r.tenk_date)
        t = terms[terms.company_id.eq(r.company_id)].copy()
        t["s"], t["e"] = pd.to_datetime(t.start), pd.to_datetime(t.end)
        cur = t[(t.s <= day) & (t.e.isna() | (t.e > day)) & t.role.eq("permanent")].iloc[-1]
        s = sig[(sig.company_id == r.company_id) & (sig.year == r.year)].context
        add(r, "CEO on the 10-K filing date", str(cur["name"]).title() if str(cur["name"]).isupper() else cur["name"],
            "who signed the 10-K as CEO, matched to our CEO terms table", s.iloc[0] if len(s) else "", tenk)
        add(r, "date this person became CEO (permanent)", cur.start, f"{cur.start_basis}. Tenure = years from this "
            f"date to the 10-K date = {r.tenure_years}. {note_of('tenure_years')}", "", tenk)
        a = age[(age.company_id == r.company_id) & (age.year == r.year)]
        add(r, "CEO age", r.ceo_age, (f"printed next to the name in the {a.source.iloc[0]}" if len(a) else
                                      note_of("ceo_age")) + ("; proxy age plus time elapsed" if
                                                             "proxy" in str(a.source.iloc[0] if len(a) else "") else ""),
            a.context.iloc[0] if len(a) else "", tenk)
        add(r, "fiscal year covered by the 10-K (end date)", x.fy0_end, "SEC XBRL data filed with this 10-K", "", tenk)
        for k, lab in (("revenue_fy0", "this fiscal year"), ("revenue_fy1", "prior fiscal year"),
                       ("revenue_fy2", "two fiscal years back")):
            add(r, f"total revenue, {lab}", money(x[k]), f"XBRL tag {x.revenue_tag}, as reported in this 10-K "
                f"(not later restated figures)", "", tenk)
        for k, lab in (("net_income_fy0", "this fiscal year"), ("net_income_fy1", "prior fiscal year")):
            add(r, f"net income, {lab}", money(x[k]), "XBRL net income as reported in this 10-K", "", tenk)
        add(r, "EBITDA, this fiscal year", money(x.ebitda_fy0),
            f"{x.ebitda_basis} + depreciation and amortization (XBRL). {note_of('ebitda_margin_change_pp')}", "", tenk)
        add(r, "total debt at fiscal year end", money(x.total_debt),
            f"XBRL long-term debt incl. current portion, plus short-term borrowings. {note_of('net_debt_to_ebitda')}",
            "", tenk)
        add(r, "cash and cash equivalents at fiscal year end", money(x.cash), "XBRL", "", tenk)
        add(r, "goodwill impairment in the fiscal year", money(x.goodwill_impairment),
            "XBRL; 0 when the 10-K reports none" + (f". {note_of('goodwill_writedown')}" if note_of('goodwill_writedown') else ""),
            "", tenk)
        add(r, "market value held by non-affiliates (public float), this 10-K cover", money(x.public_float_this_10k),
            "10-K cover page (XBRL dei:EntityPublicFloat)", "", tenk)
        add(r, "public float on the prior year's 10-K cover", money(x.public_float_prior_10k),
            f"prior 10-K cover page. Change used as the stock-performance feature = {r.market_value_change_1y}", "", "")
        v = sop[(sop.company_id == r.company_id) & (sop.year == r.year)]
        add(r, "say-on-pay support (% For of For+Against+Abstain), latest vote within 15 months before the 10-K",
            r.say_on_pay_pct, (f"8-K Item 5.07 filed {x.sop_8k_filed}: For {x.sop_for:,.0f}, Against "
                               f"{x.sop_against:,.0f}, Abstain {x.sop_abstain:,.0f}") if pd.notna(x.sop_for)
            else note_of("say_on_pay_pct"), v.sop_ctx.iloc[0] if len(v) and pd.notna(v.sop_ctx.iloc[0]) else "", "")
        win = f"in the 12 months up to and including {r.tenk_date}"
        add(r, f"restatement announced in an 8-K Item 4.02 {win}", "yes" if r.restatement_8k else "no",
            "8-K item numbers in the SEC filing index", "",
            " ".join(url_of.get(a, a) for a in str(x.restatement_8ks).split()) if pd.notna(x.restatement_8ks) else "")
        add(r, f"new Schedule 13D (more than 5% holder) about this company {win}", "yes" if r.schedule_13d else "no",
            "initial 13D filings (not amendments) whose issuer is this company", "",
            " ".join(file_url.get(f, f) for f in str(x.new_13d_files).split()) if pd.notna(x.new_13d_files) else "")
        add(r, f"proxy materials filed by someone other than management (form DFAN14A) {win}",
            "yes" if r.proxy_fight_dfan14a else "no", f"SEC filing index; {int(x.dfan14a_count)} filings", "", "")
        for k, lab, n in (("exec_departure_8ks", "executive officers (other than the CEO)", r.exec_departures_n),
                          ("director_departure_8ks", "directors", r.director_departures_n)):
            lst = str(x[k]) if pd.notna(x[k]) else ""
            add(r, f"number of Item 5.02 8-Ks {win} announcing a departure of {lab}", n,
                "keyword rule on each 5.02 8-K (departure word in the same sentence as an officer title, or as "
                "'director' without an officer title); counts 8-Ks, not people", "",
                " ".join(url_of.get(e.split()[-1], e) for e in lst.split("; ")) if lst else "")
    pd.DataFrame(lines).to_csv(out_f, index=False)
    print(f"{len(lines)} facts on {len(rows)} company-years -> {out_f.name}")
    print(rows[["company", "year"]].to_string(index=False))


if __name__ == "__main__":
    main()
