"""Baseline features (no AI) for every company-year: code, table numbers and keyword rules only.

Offline. Inputs (all already downloaded or built):
  processed/trial_rows.csv, company_years.csv, ceo_terms.csv, ceo_signatures.csv,
  filings_manifest.csv, download_plan.csv (8-K item numbers), raw/xbrl/ (SEC company facts),
  raw/edgar/ (SEC filing indexes, for DFAN14A), filing text via src.text_cache.
Rules: Project_Plan.md, Module 4, plus the user decisions recorded in Project_Log.md.

Every input is dated on or before the row's 10-K filing date ("the prediction date"). Windows are the
12 months up to and including that date. Financial figures are the ones reported in the row's own 10-K
(current and prior-year columns), so later restatements never leak in.

Blank values are left blank and explained in processed/baseline_flags.csv (one line per row and
feature); estimated values are kept and also explained there.

Writes processed/baseline_features.csv, baseline_flags.csv and baseline_inputs.csv (the numbers behind the features).

--source full (default, Dec 4): every row of full_rows.csv, with labels from full_company_years.csv, CEO terms from
full_ceo_terms.csv, filings from full_filings_manifest.csv and SEC IDs from sec_id_dates.csv. Writes the same files
with a full_ prefix. Full-run additions (user decisions, Dec 4):
  - revenue: more total-revenue tags used by older filers (REV_EXTRA); banks and other financial firms with no
    total tag get net interest income + noninterest income, the figure banks like JPMorgan tag as total revenue;
  - financial firms (EBITDA and net debt / EBITDA blank) are found by SEC industry code (FINANCIAL_SIC);
  - tenure_start_estimated = 1 where the CEO's start is the proxy "CEO since" year, the "at least" date (first 10-K
    signed) or not found (full_tenure_start.csv).
--companies limits the run to some company keys (for tests).
Usage: .venv/Scripts/python.exe -m src.build_baseline_features --run full [--source trial] [--companies K...]
"""
import argparse
import json
import math
import re
import time

import pandas as pd

from src.download_plan import company_filings
from src.edgar import set_cache_dir
from src.paths import PROJECT_ROOT, run_paths
from src.text_cache import cached_text

# ---- Settings that follow user decisions (see Project_Log.md, Module 4) ----
TENURE_INCLUDES_INTERIM = True   # time as interim/acting CEO right before becoming permanent counts
FINANCIAL_FIRMS = {"C0012"}      # Apollo: net debt / EBITDA left blank, like banks
GOODWILL_ZERO_IF_NO_TAG = True   # no goodwill impairment reported in the 10-K's XBRL -> 0 (flagged)
INITIAL_13D_ONLY = True          # count new 13D stakes, not amendments (user decision, Nov 29)
ADD_CEO_IS_CHAIR = False         # cut by the user (not one of the 21)

YEAR = pd.DateOffset(years=1)

TAGS = {
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueGoodsNet",
                "RevenuesNetOfInterestExpense"],
    "net_income": ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"],
    "op_income": ["OperatingIncomeLoss"],
    "pretax": ["IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
               "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
               "IncomeLossFromContinuingOperationsBeforeIncomeTaxesDomestic"],
    "interest": ["InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt", "InterestPaidNet"],
    "da": ["DepreciationDepletionAndAmortization", "DepreciationAndAmortization",
           "DepreciationAmortizationAndAccretionNet", "DepreciationAmortizationAndOther",
           "UtilitiesOperatingExpenseDepreciationAndAmortization", "Depreciation"],
    "goodwill_loss": ["GoodwillImpairmentLoss"],
}
# Full run (Dec 4): total-revenue tags older filers use, tried after the standard ones. Checked against the rows that
# had no revenue (Project_Log.md, Step 10). ElectricUtilityRevenue can be one segment of a multi-utility (flagged).
REV_EXTRA = ["SalesRevenueServicesNet", "RegulatedAndUnregulatedOperatingRevenue", "HealthCareOrganizationRevenue",
             "HealthCareOrganizationPatientServiceRevenueLessProvisionForBadDebts", "RealEstateRevenueNet",
             "RevenuesExcludingInterestAndDividends", "SalesRevenueServicesGross", "FoodAndBeverageRevenue",
             "RevenueMineralSales", "OilAndGasRevenue", "RevenueOilAndGasServices", "SalesRevenueEnergyServices",
             "RefiningAndMarketingRevenue", "ElectricUtilityRevenue"]
TAGS["revenue"] = TAGS["revenue"] + REV_EXTRA
BANK_NII = ["InterestIncomeExpenseNet", "InterestRevenueExpenseNet"]
BANK_NONII = ["NoninterestIncome"]
BANK_REV = "net interest income + noninterest income"
GOODS_SERVICES = "SalesRevenueGoodsNet + SalesRevenueServicesNet"
# Financial firms by SEC industry code: banks, savings institutions, credit, brokers, investment advisers, insurers.
# Not: exchanges (6200), health insurers (6324), insurance brokers (6411), real estate. Trial: Apollo only.
FINANCIAL_SIC = set(range(6020, 6200)) | set(range(6201, 6324)) | set(range(6325, 6400))
CASH = ["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
        "CashCashEquivalentsAndShortTermInvestments", "Cash"]
DEBT_TOTAL = ["LongTermDebt", "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities",
              "DebtLongtermAndShorttermCombinedAmount", "DebtInstrumentCarryingAmount"]
DEBT_NONCURRENT = ["LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations",
                   "ConvertibleNotesPayableNoncurrent", "ConvertibleDebtNoncurrent", "UnsecuredLongTermDebt",
                   "LongTermNotesPayable", "SeniorNotes", "NotesPayable"]
DEBT_CURRENT = ["LongTermDebtCurrent", "DebtCurrent", "LongTermDebtAndCapitalLeaseObligationsCurrent",
                "ConvertibleNotesPayableCurrent", "ConvertibleDebtCurrent"]
DEBT_SHORT = ["ShortTermBorrowings", "CommercialPaper"]

# ---- Keyword rules (baseline text features) ----
DEPART = re.compile(r"(?i)\b(resign\w*|retire\w*|step(?:s|ped|ping)? down|depart\w*|terminat\w*|"
                    r"will leave|left the company|separat(?:e|ed|ion) from|not (?:to )?stand for re-?election|"
                    r"not (?:to )?seek re-?election|decided not to (?:stand|seek))")
OFFICER = re.compile(r"(?i)\b(chief \w+(?: \w+)? officer|president|executive vice president|senior vice president|"
                     r"general counsel|treasurer|controller|corporate secretary|principal (?:financial|accounting) officer)")
CEO = re.compile(r"(?i)chief executive officer|\bCEO\b")
DIRECTOR = re.compile(r"(?i)\b(director|board of directors|the board)\b")
GUIDANCE_CUT = re.compile(
    r"(?i)\b(lower(?:s|ed|ing)?|reduc(?:es|ed|ing|e)|cut(?:s|ting)?|revis(?:es|ed|ing) (?:down|downward)|"
    r"withdr(?:aw|ew|awn|awing|aws)|suspend(?:s|ed|ing)?)\b[^.]{0,60}\b(guidance|outlook|forecast|"
    r"full[- ]year (?:expectations|targets))\b|\b(guidance|outlook|forecast)\b[^.]{0,40}\b(lowered|reduced|cut|"
    r"withdrawn|suspended|revised (?:down|downward))\b")
SUCCESSOR = re.compile(
    r"(?i)\b(appoint\w*|nam(?:e|ed|es|ing)|elect\w*|promot\w*)\b[^.]{0,120}\b(president|chief operating officer|"
    r"\bCOO\b)|\bsuccession plan(?:ning)?\b[^.]{0,80}\b(announc|transition)")
PRESSURE = re.compile(
    r"(?i)\b(activist|proxy contest|proxy fight|cooperation agreement|nomination agreement|"
    r"(?<!exchange offer and )(?<!exchange offers and )consent solicitations?"
    r"(?![^.]{0,120}(?:notes|indenture|debentures|bonds|exchange offer|offering memorandum))|nominat\w+ (?:a slate|director candidates|\w+ (?:candidates|nominees)) for election|"
    r"(?:special|annual) meeting[^.]{0,40}requested by (?:a )?(?:shareholder|stockholder))\b")
SAY_ON_PAY = re.compile(
    r"(?i)(say[- ]on[- ]pay|advisory (?:vote|resolution|approval|basis|proposal)[^.]{0,160}?compensation|"
    r"(?:advisory|non-binding)[^.]{0,40}?compensation of|"
    r"compensation (?:of|paid to) (?:the |our )?(?:[\w.’']+ )?named executive officers|"
    r"approv\w+[^.]{0,40}executive compensation)")


def sentences(t):
    return re.split(r"(?<=[.;])\s+(?=[A-Z(•])", t)


# ---- XBRL ----
def load_facts(root, ciks):
    out = {}
    for cik in ciks:
        f = root / "raw" / "xbrl" / f"CIK{int(cik):010d}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text(encoding="utf-8"))["facts"]
        for ns in ("us-gaap", "dei"):
            for k, v in d.get(ns, {}).items():
                out.setdefault(k, []).extend(x for u, xs in v["units"].items() if u == "USD" for x in xs)
    return out


def days(a, b):
    return (pd.Timestamp(b) - pd.Timestamp(a)).days


def annual(F, tags, accns):
    """(tag, {fiscal-year end: value}) for the first tag with annual figures in these filings, in order."""
    for accn in accns:
        for t in tags:
            xs = [x for x in F.get(t, []) if x.get("accn") == accn and x.get("start")
                  and 330 <= days(x["start"], x["end"]) <= 380]
            if xs:
                return t, {x["end"]: x["val"] for x in xs}
    return None, {}


def annual_at(F, tags, accns, end):
    """Value for the fiscal year ending at `end`, first from the row's 10-K, then from the prior one."""
    for accn in accns:
        for t in tags:
            xs = [x for x in F.get(t, []) if x.get("accn") == accn and x.get("start")
                  and 330 <= days(x["start"], x["end"]) <= 380 and abs(days(x["end"], end)) <= 7]
            if xs:
                return t, xs[-1]["val"]
    return None, None


def revenue_annual(F, accn, financial):
    """(tag, {fiscal-year end: revenue}) from this 10-K. Goods-only revenue gets services added when both are
    tagged without a total; a financial firm with no total tag gets net interest + noninterest income."""
    t, rev = annual(F, TAGS["revenue"], [accn])
    if t == "SalesRevenueGoodsNet":
        _, sv = annual(F, ["SalesRevenueServicesNet"], [accn])
        if sv and set(sv) >= set(rev):
            return GOODS_SERVICES, {e: v + sv[e] for e, v in rev.items()}
    if not rev and financial:
        _, nii = annual(F, BANK_NII, [accn])
        _, non = annual(F, BANK_NONII, [accn])
        if set(nii) & set(non):
            return BANK_REV, {e: nii[e] + non[e] for e in set(nii) & set(non)}
    return t, rev


def revenue_from_later(F, accn, day, financial):
    """User decision (Dec 5): when the SEC company-facts file lists no revenue under this 10-K (it often files a
    figure only under a later 10-K that repeats it), take the same fiscal years' revenue from the next 10-K that
    reports this 10-K's fiscal year. Same periods, already public on `day`; a later 10-K can restate them slightly.
    Returns (tag, {fiscal-year end: revenue}, later accession)."""
    ends = [x["end"] for xs in F.values() for x in xs if x.get("accn") == accn and x.get("start")
            and 330 <= days(x["start"], x["end"]) <= 380]
    if not ends:
        return None, {}, None
    e0 = max(ends)
    later = sorted({(x["filed"], x["accn"]) for xs in F.values() for x in xs
                    if str(x.get("form", "")).startswith("10-K") and x.get("filed", "") > day})
    for _, a in later[:3]:
        t, rev = revenue_annual(F, a, financial)
        rev = {e: v for e, v in rev.items() if days(e, e0) >= -7}
        if any(abs(days(e, e0)) <= 7 for e in rev):
            return t, rev, a
    return None, {}, None


def revenue_at(F, rtag, accns, end, financial=False, row_accn=None):
    """Revenue for the fiscal year ending at `end` from these filings, built the same way as `rtag`. A financial
    firm whose total tag is missing for that year falls back to the bank sum, first from the row's own 10-K."""
    def summed(parts, acs):
        a, b = (annual_at(F, x, acs, end)[1] for x in parts)
        return None if a is None or b is None else a + b
    parts = {BANK_REV: (BANK_NII, BANK_NONII),
             GOODS_SERVICES: (["SalesRevenueGoodsNet"], ["SalesRevenueServicesNet"])}.get(rtag)
    if parts:
        return summed(parts, accns)
    v = annual_at(F, [rtag] + TAGS["revenue"], accns, end)[1]
    if v is None and financial:
        v = summed((BANK_NII, BANK_NONII), ([row_accn] if row_accn else []) + list(accns))
    return v


def instant_at(F, tags, accn, end):
    for t in tags:
        xs = [x for x in F.get(t, []) if x.get("accn") == accn and not x.get("start")
              and abs(days(x["end"], end)) <= 7]
        if xs:
            return t, xs[-1]["val"]
    return None, None


# ---- Text helpers ----
def cover_float(t):
    """Market value held by non-affiliates as printed on the 10-K cover, or None if not read
    (values under $100 million are treated as misreads, e.g. a par value)."""
    mm = re.search(r"(?i)aggregate market value[^$]{0,400}?\$\s?([\d,]+(?:\.\d+)?)\s*(billion|million|thousand)?",
                   t[:60000])
    if not mm:
        return None
    v = float(mm.group(1).replace(",", "")) * {"billion": 1e9, "million": 1e6, "thousand": 1e3}.get(
        (mm.group(2) or "").lower(), 1)
    return v if v >= 1e8 else None


def risk_len(t):
    """Characters in the risk factor section: longest stretch from an 'Item 1A' (or 'Risk Factors') heading
    to the next heading ('Item 1B/1C/2' or 'Unresolved Staff Comments'). Under 2,000 characters = not found."""
    best = 0
    for start, end in ((r"(?i)item\s*1a\.?", r"(?i)item\s*1b\.?|item\s*1c\.?|item\s*2\.?\s*properties"),
                       (r"Risk Factors|RISK FACTORS", r"(?i)unresolved staff comments")):
        for m in re.finditer(start, t):
            n = re.search(end, t[m.end():])
            if n:
                best = max(best, n.start())
    return best if best >= 2000 else 0


MONTH_BEFORE = re.compile(r"(?i)\b(?:January|February|March|April|May|June|July|August|September|October|"
                          r"November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?\s*$")


def consensus_ages(f, flags):
    """Fix (Dec 6, user decision): an age is a fixed fact, so each CEO term's readings are turned into birth years and
    the median is taken (half the readings or more must lie within 2 years of it). A reading more than 2 years off is
    replaced, and a blank age is filled, from that birth year; both flagged. Catches dates and relatives read as ages
    (Hess "December 31", Tisch, Murdoch). Uses the term's other years' filings, later ones included (as Nov 29)."""
    when = pd.to_datetime(f.tenk_date)
    yr = when.dt.year + (when.dt.day_of_year - 1) / 365.25
    birth = yr - pd.to_numeric(f.ceo_age, errors="coerce")
    notes = {}
    for term, idx in f.groupby("_term").groups.items():
        b = birth[idx].dropna()
        if len(b) < 2:
            continue
        med = b.median()
        if (b.sub(med).abs() <= 2).mean() < 0.5:
            continue
        for i in idx:
            exp = round(yr[i] - med, 1)
            if pd.isna(birth[i]):
                f.at[i, "ceo_age"] = exp
                notes[i] = f"filled from this CEO term's median birth year (other years' readings): {exp}"
            elif abs(birth[i] - med) > 2:
                notes[i] = f"reading {f.at[i, 'ceo_age']} replaced by the term's median birth year: {exp}"
                f.at[i, "ceo_age"] = exp
    keys = {(f.at[i, "company_id"], f.at[i, "year"], f.at[i, "accession"]): n for i, n in notes.items()}
    flags = [x for x in flags if not (x["feature"] == "ceo_age" and x["note"].startswith("blank")
                                      and (x["company_id"], x["year"], x["accession"]) in keys)]
    for (c, y, a), n in keys.items():
        flags.append({"company_id": c, "company": f.loc[f.company_id.eq(c)].company.iloc[0], "year": y,
                      "accession": a, "feature": "ceo_age", "note": n})
    print(f"ages: {sum(n.startswith('reading') for n in notes.values())} corrected, "
          f"{sum(n.startswith('filled') for n in notes.values())} filled from the CEO term's birth year")
    return f, flags


def find_age(text, surname):
    """CEO's age printed next to the name. Formats seen: 'Brian C. Cornell, 60, Chairman', 'Lip-Bu Tan 58 Chief',
    'J. Scott Kirby Chief Executive Officer 56', 'Richard P. Wallace Director since: 2006 Age : 56'.
    Every match is a vote; the most common value wins. Returns (age, number of votes, context)."""
    names = list(dict.fromkeys([surname, surname.upper()]))   # fixed order (Dec 6: a set's order changed every run)
    votes = []
    for nm in names:
        n = re.escape(nm)
        pats = [
            rf"\b{n}\b(?:,?\s*(?:Jr|Sr|II|III)\s*\.?)?(?:\s*\(\w\))?\s*(?:,|–|-)?\s*(?:age:?\s*)?([3-8]\d)\b(?!\d|[.,]\d|%|\s*(?:years|year|million|percent))",
            rf"\b{n}\b[^.]{{0,160}}?\bAge\s*:?\s*([3-8]\d)\b",
            rf"\b{n}\b(?:,?\s*(?:Jr|Sr|II|III))?\s*\.?\s*Age\s*:?\s*([3-8]\d)\b",
            rf"\b{n}\b(?:,?\s*(?:Jr|Sr|II|III)\s*\.?)?(?:\s*\(\w\))?\s+(?:[A-Z][A-Za-z,&\-]*\s+|of\s+|and\s+|the\s+){{1,14}}([3-8]\d)\b(?!\d|[.,]\d|%|\s*(?:years|year|million|percent))",
        ]
        for pat in pats:
            for m in re.finditer(pat, text):
                if MONTH_BEFORE.search(text[max(0, m.start(1) - 12):m.start(1)]):
                    continue        # Fix (Dec 6): "RALPH LAUREN CORPORATION ... March 31" is a date, not an age
                votes.append((int(m.group(1)), text[max(0, m.start() - 40):m.end() + 40]))
    if not votes:
        return None, 0, None
    ages = [v for v, _ in votes]
    age = max(ages, key=ages.count)        # a tie goes to the first match (name as printed first)
    return age, ages.count(age), next(c for v, c in votes if v == age)


def tsr_from_table(t):
    """1-year TSR of the company and the S&P 500 from the 10-K's five-year return table ($100 base)."""
    runs = []
    for m in re.finditer(r"\$?\s?100(?:\.0{1,2})?\s+(?:\$?\s?\d{1,4}(?:\.\d{1,2})?\s+){2,9}", t):
        nums = [float(x) for x in re.findall(r"\d{1,4}(?:\.\d{1,2})?", m.group(0))]
        runs.append((t[max(0, m.start() - 100):m.start()], nums))
    sp = [n for lab, n in runs if re.search(r"(?:S&P 500|Standard (?:&|and) Poor.s 500)(?: Index| Composite"
                                            r"| Total Return)?\s*(?:Index)?\s*(?:\(\w\))?\s*\$?\s*$", lab)]
    co = [n for lab, n in runs if not re.search(r"S&P|Index|Peer|Dow|NASDAQ|Nasdaq|Russell|Standard|Group|"
                                                r"Composite|NYSE|Arca|Select", lab[-70:])]
    if not sp or not co:
        return None, None, None
    c, s = co[0], sp[0]
    if len(c) != len(s) or len(c) < 2 or c[-2] <= 0 or s[-2] <= 0:
        return None, None, None
    return c[-1] / c[-2] - 1, s[-1] / s[-2] - 1, (c, s)


def surname_of(term):
    """Surname as printed (e.g. "D'Amaro"), from the term's full name when there is one."""
    words = [w.strip(".,") for w in str(term["name"]).split() if w.strip(".,") not in {"Jr", "Sr", "II", "III"}]
    if len(words) > 1:
        return words[-1]
    return str(term.who).title()


def name_tokens(names):
    toks = set()
    for n in names:
        w = [x for x in re.findall(r"[a-z]+", n.lower()) if x not in {"the", "inc", "co", "corp", "corporation",
                                                                       "company", "holdings", "a", "of", "ltd", "group"}]
        if w:
            toks.add(w[0])
    return toks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--source", choices=["full", "trial"], default="full")
    ap.add_argument("--companies", nargs="+", help="only these company keys (test runs)")
    a = ap.parse_args()
    p = run_paths(a.run)
    set_cache_dir(p.raw_edgar)
    ctx = full_context(p) if a.source == "full" else trial_context(p)
    if a.companies:
        ctx["rows"] = ctx["rows"][ctx["rows"].company_id.isin(a.companies)]
        ctx["prefix"] += "test_"
    build(p, ctx)


def trial_context(p):
    P = p.processed
    rows = pd.read_csv(P / "trial_rows.csv").merge(
        pd.read_csv(P / "company_years.csv")[["company_id", "year", "company", "status", "label"]],
        on=["company_id", "year"])
    sig = pd.read_csv(P / "ceo_signatures.csv")[["company_id", "year", "signer", "context"]]
    rows = rows.merge(sig, on=["company_id", "year"], how="left")
    plan = pd.read_csv(P / "download_plan.csv")[["accessionNumber", "items"]].drop_duplicates("accessionNumber")
    ids = pd.read_csv(P / "company_identifiers.csv", dtype=str, keep_default_na=False)
    src_ids = pd.read_csv(PROJECT_ROOT / "src" / "company_ids.csv", dtype=str, keep_default_na=False)

    def dfan(cid):
        index = company_filings(cid, src_ids[src_ids.kind.eq("sec_id")], p.raw_edgar)
        return index[index.form.str.startswith("DFAN14A")]

    return {"rows": rows, "terms": pd.read_csv(P / "ceo_terms.csv"),
            "manifest": pd.read_csv(P / "filings_manifest.csv"),
            "items": dict(zip(plan.accessionNumber, plan["items"].fillna(""))),
            "ciks": lambda cid: ids[ids.company_id.eq(cid) & ids.kind.eq("sec_id")].value,
            "names": lambda cid: ids[ids.company_id.eq(cid) & ids.kind.eq("name")].value.tolist(),
            "dfan": dfan, "financial": {"C0012"}, "prefix": ""}


def full_context(p):
    from src.download_plan import key_ids
    from src.edgar import get_filings
    P = p.processed
    rows = pd.read_csv(P / "full_rows.csv")[["company_id", "year", "tenk_date", "accession"]].merge(
        pd.read_csv(P / "full_company_years.csv")[["company_id", "accession", "company", "status", "label"]],
        on=["company_id", "accession"], how="left")
    plan = pd.read_csv(P / "full_download_plan.csv", usecols=["accessionNumber", "items"]).drop_duplicates(
        "accessionNumber")
    ids = pd.read_csv(P / "sec_id_dates.csv", parse_dates=["start", "end"]).dropna(subset=["cik"])
    ids["cik"] = ids.cik.astype(int)
    kids = key_ids(ids)

    def edgar(cik):
        f = p.raw_edgar / f"CIK{int(cik):010d}.json"
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}

    def names(cid):
        out = ids[ids.company_key.eq(cid)].sec_name.dropna().tolist()
        for c, _, _ in kids[cid]:
            out += [x["name"] for x in edgar(c).get("formerNames", [])]
        return sorted(set(out))

    def dfan(cid):
        f = pd.concat([get_filings(c).pipe(lambda x: x[(x.filingDate >= a) & (x.filingDate < b)])
                       for c, a, b in kids[cid]])
        return f[f.form.str.startswith("DFAN14A")].drop_duplicates("accessionNumber")

    # Industry code of each key's latest SEC ID (current SEC record).
    sic = {cid: pd.to_numeric(edgar(kids[cid][-1][0]).get("sic"), errors="coerce") for cid in rows.company_id.unique()}
    financial = {cid for cid, s in sic.items() if s == s and int(s) in FINANCIAL_SIC}
    print(f"{len(financial)} financial firms by SEC industry code (EBITDA ratios blank; bank revenue rule)")
    return {"rows": rows, "terms": pd.read_csv(P / "full_ceo_terms.csv"),
            "manifest": pd.read_csv(P / "full_filings_manifest.csv", dtype={"accession": str}),
            "items": dict(zip(plan.accessionNumber, plan["items"].fillna(""))),
            "ciks": lambda cid: [c for c, _, _ in kids[cid]], "names": names, "dfan": dfan,
            "financial": financial, "prefix": "full_"}


def build(p, C):
    P = p.processed
    rows, terms, items = C["rows"], C["terms"], C["items"]
    m = C["manifest"]
    m = m[m.status.eq("ok")]

    def text(f):
        return re.sub(r"\s+", " ", cached_text(p.root, f).replace("​", " "))  # zero-width spaces

    feats, flags, age_ctx, raws = [], [], [], []
    t0 = time.time()

    for cid, g in rows.groupby("company_id"):
        F = load_facts(p.root, C["ciks"](cid))
        financial = cid in C["financial"]
        names = C["names"](cid) + [g.company.iloc[0]]
        toks = name_tokens(names)
        cm = m[m.company_id.eq(cid)].copy()
        cm["day"] = pd.to_datetime(cm.filed)
        tenks = cm[cm.kind.str.startswith("10-K") & cm.part.eq("main")].sort_values("day")
        dfan = C["dfan"](cid)
        ct = terms[terms.company_id.eq(cid)].copy()
        ct["s"] = pd.to_datetime(ct.start)
        ct["e"] = pd.to_datetime(ct.end)

        for r in g.itertuples():
            day = pd.Timestamp(r.tenk_date)
            lo = day - YEAR
            o = {"company_id": cid, "company": r.company, "year": r.year, "tenk_date": r.tenk_date,
                 "accession": r.accession, "status": r.status, "label": r.label}
            raw = {"company_id": cid, "year": r.year, "accession": r.accession}   # numbers behind the features

            def flag(feature, note):
                flags.append({"company_id": cid, "company": r.company, "year": r.year, "accession": r.accession,
                              "feature": feature,
                              "note": note})

            tenk_file = cm[cm.accession.eq(r.accession) & cm.part.eq("main")].file.iloc[0]
            t10 = text(tenk_file)
            prior = tenks[tenks.day < day]
            prior_acc = prior.accession.iloc[-1] if len(prior) else None
            accns = [r.accession] + ([prior_acc] if prior_acc else [])

            # ---------------- CEO ----------------
            # A term whose start wasn't found (full run) still covers dates before its end.
            cover = ct[(ct.s.isna() | (ct.s <= day)) & (ct.e.isna() | (ct.e > day))]
            perm = cover[cover.role.eq("permanent")]
            term = perm.iloc[-1] if len(perm) else (cover.iloc[-1] if len(cover) else None)
            o["_term"] = None if term is None else term.term_id
            # User decision (Dec 4): mark tenures whose start is only approximate or unknown.
            o["tenure_start_estimated"] = int(term is None or pd.isna(term.s) or bool(
                re.match(r"(proxy|at least|not found)", str(term.start_basis))))
            if term is None:
                o["ceo"], o["tenure_years"] = None, None
                flag("tenure_years", "no CEO term covers the 10-K date")
            elif pd.isna(term.s):
                o["ceo"], o["tenure_years"] = term.who, None
                flag("tenure_years", "blank: CEO's start date not found")
            else:
                o["ceo"] = term.who
                start, basis = term.s, term.start_basis
                if TENURE_INCLUDES_INTERIM:
                    before = ct[(ct.who == term.who) & (ct.role == "interim") & ct.e.notna()
                                & ((ct.e - start).abs() <= pd.Timedelta(days=7))]
                    if len(before):
                        start, basis = before.s.iloc[0], "interim start (made permanent later)"
                        flag("tenure_years", f"includes interim/acting time from {start.date()}")
                o["tenure_years"] = round((day - start).days / 365.25, 2)
                if "midpoint" in str(basis):
                    flag("tenure_years", "estimate: start is the midpoint between 10-K signatures (about ±0.5 yr)")
                elif o["tenure_start_estimated"]:
                    flag("tenure_years", f"estimate: {basis}")
                if term.role == "interim":
                    flag("tenure_years", "interim CEO on the 10-K date (row dropped in labels)")

            # Age: the 10-K's executive officer list first, else the latest proxy plus time elapsed.
            o["ceo_age"] = None
            if o["ceo"]:
                sn = surname_of(term)
                age, n, ctx = find_age(t10, sn)
                if age:
                    o["ceo_age"] = age
                    age_ctx.append((cid, r.year, sn, "10-K", age, n, ctx))
                else:
                    px = cm[cm.kind.eq("Proxy") & cm.form.eq("DEF 14A") & (cm.day <= day)
                            & (cm.day > day - pd.DateOffset(months=27))].sort_values("day")
                    for pr in px[::-1].itertuples():
                        age, n, ctx = find_age(text(pr.file), sn)
                        if age:
                            o["ceo_age"] = round(age + (day - pr.day).days / 365.25, 1)
                            age_ctx.append((cid, r.year, sn, f"proxy {pr.filed}", age, n, ctx))
                            flag("ceo_age", f"from proxy filed {pr.filed} plus time elapsed")
                            break
                if o["ceo_age"] is None:
                    # Fix (Nov 29): the 8-K announcing the CEO's appointment usually prints the age
                    # ("Mr. Cornell, 55,"). Item 5.02 8-Ks from 120 days before the term start up to the 10-K date.
                    ap8 = cm[cm.kind.str.startswith("8-K") & (cm.day <= day)
                             & (cm.day >= term.s - pd.Timedelta(days=120))].sort_values("day")
                    ap8 = ap8[ap8.accession.map(lambda a: "5.02" in items.get(a, "")).astype(bool)]
                    for acc, fs in ap8.groupby("accession", sort=False):
                        age, n, ctx = find_age(" ".join(text(f) for f in fs.file), sn)
                        if age:
                            f8 = fs.iloc[0]
                            o["ceo_age"] = round(age + (day - f8.day).days / 365.25, 1)
                            age_ctx.append((cid, r.year, sn, f"8-K {f8.filed}", age, n, ctx))
                            flag("ceo_age", f"from appointment 8-K filed {f8.filed} plus time elapsed")
                            break
                if o["ceo_age"] is None:
                    # User decision (Nov 29): last resort, the earliest later proxy that prints this CEO's age,
                    # minus the time elapsed (KLA 2012-13). Uses a filing from after the 10-K date; age is a fixed
                    # fact, so it carries no outcome information. Flagged.
                    later = cm[cm.kind.eq("Proxy") & cm.form.eq("DEF 14A") & (cm.day > day)
                               & (cm.day <= day + pd.DateOffset(months=27))].sort_values("day")
                    for pr in later.itertuples():
                        age, n, ctx = find_age(text(pr.file), sn)
                        if age:
                            o["ceo_age"] = round(age - (pr.day - day).days / 365.25, 1)
                            age_ctx.append((cid, r.year, sn, f"later proxy {pr.filed}", age, n, ctx))
                            flag("ceo_age", f"from LATER proxy filed {pr.filed} minus time elapsed (filed after the 10-K)")
                            break
                if o["ceo_age"] is None:
                    flag("ceo_age", "blank: age not found next to the CEO's name in the 10-K or recent proxies")

            if ADD_CEO_IS_CHAIR:
                ctx = str(r.context) if isinstance(r.context, str) else ""
                o["ceo_is_chair"] = int(bool(re.search(r"(?i)\bchair", ctx))) if ctx else None
                if not ctx:
                    flag("ceo_is_chair", "blank: no signature line")

            # ---------------- Performance (XBRL, as reported in this 10-K) ----------------
            rtag, rev = revenue_annual(F, r.accession, financial)
            rev_later = None
            if not rev:
                rtag, rev, rev_later = revenue_from_later(F, r.accession, str(r.tenk_date)[:10], financial)
                if rev:
                    flag("total_revenue", f"revenue as repeated in the later 10-K {rev_later} (not listed under this "
                         "10-K in the SEC company-facts file; may be slightly restated)")
            if not rev:
                for k in ["revenue_growth_1y", "revenue_cagr_2y", "total_revenue", "net_margin_change_pp",
                          "ebitda_margin_change_pp", "net_loss", "net_debt_to_ebitda", "goodwill_writedown"]:
                    o[k] = None
                    flag(k, "blank: no annual revenue in this 10-K's XBRL data")
            else:
                ends = sorted(rev, reverse=True)
                e0 = ends[0]
                e1 = next((e for e in ends if 330 <= days(e, e0) <= 380), None)
                e2 = next((e for e in ends if 700 <= days(e, e0) <= 750), None)
                r0 = rev[e0]
                r1 = rev.get(e1) if e1 else None
                r2 = rev.get(e2) if e2 else None
                # Full run (Dec 4): year 1 is filled before year 2 is looked up (the trial order skipped year 2
                # whenever year 1 also came from the prior 10-K).
                if e1 is None:
                    e1 = str((pd.Timestamp(e0) - YEAR).date())
                    r1 = revenue_at(F, rtag, accns[1:], e1, financial, r.accession)
                    if r1 is not None:
                        flag("revenue_growth_1y", "prior-year revenue taken from the prior 10-K")
                if r1 is not None and r2 is None:
                    e2 = str((pd.Timestamp(e1) - YEAR).date())
                    r2 = revenue_at(F, rtag, accns[1:], e2, financial, r.accession)
                    if r2 is not None:
                        flag("revenue_cagr_2y", "year-2 revenue taken from the prior 10-K")
                o["fiscal_year_end"] = e0
                o["total_revenue"] = r0
                if rtag in (BANK_REV, GOODS_SERVICES) or rtag in REV_EXTRA:
                    flag("total_revenue", f"revenue from {rtag}" + (
                        " (may be one segment of a multi-utility)" if rtag == "ElectricUtilityRevenue" else ""))
                raw.update(fy0_end=e0, fy1_end=e1, revenue_tag=rtag, revenue_from_later_10k=rev_later, revenue_fy0=r0, revenue_fy1=r1, revenue_fy2=r2)
                o["revenue_growth_1y"] = round(r0 / r1 - 1, 4) if r1 else None
                o["revenue_cagr_2y"] = round((r0 / r2) ** 0.5 - 1, 4) if r2 and r2 > 0 and r0 > 0 else None
                if o["revenue_growth_1y"] is None:
                    flag("revenue_growth_1y", "blank: prior-year revenue not found")
                if o["revenue_cagr_2y"] is None:
                    flag("revenue_cagr_2y", "blank: revenue two years back not found")

                def year_vals(key):
                    t0, v0 = annual_at(F, TAGS[key], accns, e0)
                    t1, v1 = annual_at(F, TAGS[key], accns, e1)
                    return v0, v1, t0 or t1

                ni0, ni1, _ = year_vals("net_income")
                raw.update(net_income_fy0=ni0, net_income_fy1=ni1)
                o["net_loss"] = int(ni0 < 0) if ni0 is not None else None
                if ni0 is None:
                    flag("net_loss", "blank: net income not found")
                o["net_margin_change_pp"] = (round(100 * (ni0 / r0 - ni1 / r1), 2)
                                             if None not in (ni0, ni1, r1) and r0 and r1 else None)
                if o["net_margin_change_pp"] is None:
                    flag("net_margin_change_pp", "blank: net income or revenue missing for one of the two years")

                def ebitda(end):
                    _, op = annual_at(F, TAGS["op_income"], accns, end)
                    basis = "operating income"
                    if op is None:
                        _, pt = annual_at(F, TAGS["pretax"], accns, end)
                        _, ie = annual_at(F, TAGS["interest"], accns, end)
                        if pt is not None:
                            op, basis = pt + (ie or 0), "pre-tax income + interest expense" + (
                                "" if ie is not None else " (interest not found)")
                        else:
                            _, ni = annual_at(F, TAGS["net_income"], accns, end)
                            if ni is not None and ie is not None:
                                op, basis = ni + ie, "net income + interest expense (no pre-tax line)"
                    _, da = annual_at(F, TAGS["da"], accns, end)
                    if op is None or da is None:
                        return None, basis
                    return op + da, basis

                eb0, b0 = ebitda(e0)
                eb1, _ = ebitda(e1)
                raw.update(ebitda_fy0=eb0, ebitda_fy1=eb1, ebitda_basis=b0)
                if financial:
                    o["ebitda_margin_change_pp"] = None
                    flag("ebitda_margin_change_pp", "blank: financial firm (EBITDA not meaningful)")
                else:
                    o["ebitda_margin_change_pp"] = (round(100 * (eb0 / r0 - eb1 / r1), 2)
                                                    if None not in (eb0, eb1, r1) and r0 and r1 else None)
                    if o["ebitda_margin_change_pp"] is None:
                        flag("ebitda_margin_change_pp", "blank: operating income or D&A missing for a year")
                    elif b0 != "operating income":
                        flag("ebitda_margin_change_pp", f"EBITDA built from {b0}")

                # Net debt / EBITDA
                if financial:
                    o["net_debt_to_ebitda"] = None
                    flag("net_debt_to_ebitda", "blank: financial firm")
                else:
                    _, cash = instant_at(F, CASH, r.accession, e0)
                    dtag, debt = instant_at(F, DEBT_TOTAL, r.accession, e0)
                    parts = []
                    if debt is None:
                        _, nc = instant_at(F, DEBT_NONCURRENT, r.accession, e0)
                        _, cu = instant_at(F, DEBT_CURRENT, r.accession, e0)
                        if nc is not None or cu is not None:
                            debt = (nc or 0) + (cu or 0)
                            parts.append("non-current + current debt" + ("" if nc is not None and cu is not None
                                                                         else " (one part missing)"))
                    _, st = instant_at(F, DEBT_SHORT, r.accession, e0)
                    if debt is not None and st:
                        debt += st
                    if debt is None:
                        debt = 0
                        parts.append("no debt tag found; debt taken as 0")
                    raw.update(total_debt=debt, cash=cash)
                    if cash is None:
                        o["net_debt_to_ebitda"] = None
                        flag("net_debt_to_ebitda", "blank: cash not found")
                    elif eb0 is None or eb0 <= 0:
                        o["net_debt_to_ebitda"] = None
                        flag("net_debt_to_ebitda", "blank: EBITDA missing or negative")
                    else:
                        o["net_debt_to_ebitda"] = round((debt - cash) / eb0, 3)
                        for x in parts:
                            flag("net_debt_to_ebitda", x)

                gt, gw = annual_at(F, TAGS["goodwill_loss"], [r.accession], e0)
                if gw is None and GOODWILL_ZERO_IF_NO_TAG:
                    o["goodwill_writedown"] = 0
                    flag("goodwill_writedown", "0: no goodwill impairment reported in this 10-K's XBRL")
                else:
                    o["goodwill_writedown"] = gw
                raw["goodwill_impairment"] = o["goodwill_writedown"]

            # Stock performance (user decision, Nov 29): one definition for every row, the 1-year change in the
            # market value printed on the 10-K cover (public float), not market-adjusted. The 10-K's return
            # table, where it exists, is kept only as a check column (check_tsr_table_minus_sp500), not a feature.
            ctsr, stsr, _ = tsr_from_table(t10)
            o["check_tsr_table_minus_sp500"] = round(ctsr - stsr, 4) if ctsr is not None else None
            def public_float(acc, tx):
                """Cover-page market value: the XBRL tag, unless the printed cover differs by more than 2% (the
                printed figure wins; e.g. Walgreens' 2017 XBRL repeats the prior year's $73.0B, cover says $80.7B)."""
                xv = next((x["val"] for x in F.get("EntityPublicFloat", []) if x.get("accn") == acc), None)
                cv = cover_float(tx) if tx else None
                if cv and xv and abs(xv / cv - 1) > 0.02:
                    flag("market_value_change_1y", f"cover text ${cv / 1e9:,.2f}B used; XBRL said ${xv / 1e9:,.2f}B")
                    return cv
                return xv or cv

            f0 = public_float(r.accession, t10)
            f1 = public_float(prior_acc, text(tenks[tenks.accession.eq(prior_acc)].file.iloc[0])) if prior_acc else None
            o["market_value_change_1y"] = round(f0 / f1 - 1, 4) if f0 and f1 else None
            raw.update(public_float_this_10k=f0, public_float_prior_10k=f1)
            if o["market_value_change_1y"] is None:
                flag("market_value_change_1y", "blank: public float missing on this or the prior 10-K cover")

            # ---------------- Governance (12 months to the 10-K date) ----------------
            win = cm[(cm.day > lo) & (cm.day <= day)]
            k8 = win[win.kind.str.startswith("8-K")]
            accs = k8.accession.unique()

            def k8_text(acc, parts=("main",), exhibits=True):
                fs = k8[k8.accession.eq(acc) & (k8.part.eq("main") | (exhibits & k8.part.str.startswith("EX")))]
                return " ".join(text(f) for f in fs.file)

            o["restatement_8k"] = int(any("4.02" in items.get(a, "") for a in accs))
            raw["restatement_8ks"] = " ".join(a for a in accs if "4.02" in items.get(a, ""))
            ex_list, dir_list = [], []

            ex_n = dir_n = succ_n = 0
            for a in accs:
                if "5.02" not in items.get(a, ""):
                    continue
                ss = sentences(k8_text(a))
                ex = dr = False
                for s in ss:
                    if not DEPART.search(s):
                        continue
                    if OFFICER.search(s) and not CEO.search(s):
                        ex = True
                    elif DIRECTOR.search(s) and not OFFICER.search(s):
                        dr = True
                ex_n += ex
                dir_n += dr
                filed = k8[k8.accession.eq(a)].filed.iloc[0]
                if ex:
                    ex_list.append(f"{filed} {a}")
                if dr:
                    dir_list.append(f"{filed} {a}")
                succ_n += any(SUCCESSOR.search(s) and not CEO.search(s) for s in ss)
            o["exec_departures_n"] = ex_n
            o["director_departures_n"] = dir_n
            raw.update(exec_departure_8ks="; ".join(ex_list), director_departure_8ks="; ".join(dir_list))

            # Say-on-pay: latest vote result in an 8-K within 15 months.
            # Fixes (Nov 29): Item 5.07 8-Ks are read first, then other 8-Ks (Gap 2016's results 8-K is tagged
            # only 9.01); exhibits are read (Target 2012); the table may start up to 450 characters after the
            # wording (United 2023); prose "a vote of N for, N against" (Walgreens 2012-13); percentage tables
            # "Percent For 92.2 Against 7.8" (Target 2012, flagged).
            o["say_on_pay_pct"] = None
            v = cm[(cm.day > day - pd.DateOffset(months=15)) & (cm.day <= day) & cm.kind.str.startswith("8-K")
                   & (cm.part.eq("main") | cm.part.str.startswith("EX"))].copy()
            v["tagged"] = v.accession.map(lambda a: "5.07" in items.get(a, "")).astype(bool)
            n507 = v[v.tagged].accession.nunique()
            v = pd.concat([v[v.tagged].sort_values("day", ascending=False),
                           v[~v.tagged].sort_values("day", ascending=False)])
            for vr in v.itertuples():
                t = text(vr.file)
                for mm in SAY_ON_PAY.finditer(t):
                    after = t[mm.end():mm.end() + 600]
                    first = re.search(r"\b\d{1,3}(?:,\d{3}){1,4}\b", after)
                    pct = re.search(r"(?i)\bPercent\s+For\s+(\d{1,3}\.\d)\s+Against\s+(\d{1,3}\.\d)"
                                    r"(?:\s+Abstain\s+(\d{1,3}\.\d))?", after[:200])
                    if pct and not (first and first.start() < pct.start()):
                        if re.search(r"(?i)frequency|one year|1 year|every (?:one|two|three)",
                                     t[mm.start():mm.end() + pct.start()]):
                            continue
                        f_, a_, b_ = (float(x) if x else 0.0 for x in pct.groups())
                        o["say_on_pay_pct"] = round(100 * f_ / (f_ + a_ + b_), 2)
                        o["_sop_ctx"] = t[mm.start():mm.end() + pct.end()]
                        raw.update(sop_for=f"{f_}%", sop_against=f"{a_}%", sop_abstain=f"{b_}%", sop_8k_filed=vr.filed)
                        flag("say_on_pay_pct", f"from a percentage table (8-K filed {vr.filed}), not share counts")
                        break
                    if not first or first.start() > 450:
                        continue          # narrative mention, not the results table
                    if first.start() > 260 and re.search(
                            r"(?i)nominee|director|ratif|proposal (?:no\.?\s*)?\d|\b[1-9]\.\s+[A-Z]",
                            after[:first.start()]):
                        continue          # far table belongs to another proposal (agenda list, then director votes)
                    if not re.search(r"(?i)\bFor\b\W+(?:Votes\W+)?Against|\bVotes For\b|in favor|\bFor:\s*Shares|\bFor\b:?\s*[\d,]+\s+Against"
                                     r"|\bvote of [\d,]+ for,?\s+[\d,]+ against",
                                     t[max(0, mm.start() - 150):mm.end() + first.start() + 60]):
                        continue          # numbers without a For/Against header (e.g. shares outstanding)
                    if re.search(r"(?i)frequency|one year|1 year|every (?:one|two|three)",
                                 t[mm.start():mm.end() + first.start()]):
                        continue
                    nums = [int(x.replace(",", "")) for x in
                            re.findall(r"\b\d{1,3}(?:,\d{3}){1,4}\b", after[first.start():first.start() + 160])]
                    if len(nums) >= 2 and nums[0] >= 1_000_000:   # smaller = misread number
                        ab = nums[2] if len(nums) >= 3 and nums[2] < nums[0] else 0
                        o["say_on_pay_pct"] = round(100 * nums[0] / (nums[0] + nums[1] + ab), 2)
                        o["_sop_ctx"] = t[mm.start():mm.end() + first.start() + 160]
                        raw.update(sop_for=nums[0], sop_against=nums[1], sop_abstain=ab, sop_8k_filed=vr.filed)
                        if not vr.tagged:
                            flag("say_on_pay_pct", f"8-K filed {vr.filed} not tagged Item 5.07")
                        break
                if o["say_on_pay_pct"] is not None:
                    if vr.filed < str((day - YEAR).date()):
                        flag("say_on_pay_pct", f"vote reported {vr.filed} (12-15 months before)")
                    break
            if o["say_on_pay_pct"] is None:
                flag("say_on_pay_pct", f"blank: no say-on-pay result found ({n507} Item 5.07 8-Ks in 15 months)")

            # Schedule 13D about this company (issuer name checked), filed in the window.
            d13 = win[win.kind.eq("Schedule 13D")]
            if INITIAL_13D_ONLY:
                d13 = d13[~d13.form.str.endswith("/A")]
            n13 = 0
            for f in d13.file:
                head = text(f)[:5000]
                mm = re.search(r"(?i)([A-Za-z][\w.,&'’\- ]{2,80}?)\s*\(\s*Name of (?:the )?Issuer\s*\)", head)
                if mm and name_tokens([mm.group(1)[-60:]]) & toks:
                    n13 += 1
                    raw["new_13d_files"] = (raw.get("new_13d_files", "") + " " + f).strip()
                elif not mm:
                    flag("schedule_13d", f"issuer name not read in {f}; not counted")
            o["schedule_13d"] = int(n13 > 0)

            o["proxy_fight_dfan14a"] = int(((dfan.filingDate > lo) & (dfan.filingDate <= day)).any())
            raw["dfan14a_count"] = int(((dfan.filingDate > lo) & (dfan.filingDate <= day)).sum())

            # ---------------- Text by code ----------------
            rl = risk_len(t10)
            if prior_acc is not None:
                pf = tenks[tenks.accession.eq(prior_acc)].file.iloc[0]
                rl0 = risk_len(text(pf))
            else:
                rl0 = 0
            o["risk_chars"] = rl
            if rl and rl0:
                o["risk_len_change_pct"] = round(rl / rl0 - 1, 4)
            else:
                o["risk_len_change_pct"] = None
                flag("risk_len_change_pct", "blank: Item 1A not found in this or the prior 10-K"
                     if prior_acc else "blank: no prior 10-K downloaded")

            rel = k8[k8.kind.eq("8-K 2.02") & k8.part.str.startswith("EX")]
            o["kw_guidance_cut_n"] = int(sum(bool(GUIDANCE_CUT.search(text(f))) for f in rel.file))
            if len(rel) == 0:
                flag("kw_guidance_cut_n", "no earnings releases in the window (counted as 0)")
            o["kw_successor_n"] = succ_n
            docs = [k8_text(a) for a in accs] + [t10]
            o["kw_pressure_n"] = int(sum(bool(PRESSURE.search(d)) for d in docs))
            feats.append(o)
            raws.append(raw)
        done = len(feats)
        print(f"{cid} {len(g)} rows ({done}/{len(rows)}, {time.time() - t0:.0f} s)", flush=True)

    x = C["prefix"]
    f = pd.DataFrame(feats)
    ctx = f.pop("_sop_ctx") if "_sop_ctx" in f else None
    f, flags = consensus_ages(f, flags)
    f = f.drop(columns="_term")
    f.to_csv(P / f"{x}baseline_features.csv", index=False)
    pd.DataFrame(flags).to_csv(P / f"{x}baseline_flags.csv", index=False)
    if ctx is not None:
        f.assign(sop_ctx=ctx)[["company_id", "year", "accession", "say_on_pay_pct", "sop_ctx"]].to_csv(
            P / f"{x}baseline_check_say_on_pay.csv", index=False)
    pd.DataFrame(age_ctx, columns=["company_id", "year", "surname", "source", "age", "votes", "context"]).to_csv(
        P / f"{x}baseline_check_age.csv", index=False)
    pd.DataFrame(raws).to_csv(P / f"{x}baseline_inputs.csv", index=False)
    print("rows", len(f), "->", f"processed/{x}baseline_features.csv")


if __name__ == "__main__":
    main()
