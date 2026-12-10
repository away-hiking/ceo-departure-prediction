"""Module 4: assemble and mask the text each AI feature will read (offline; no API call).

Three calls per company-year, grouped by source so a document is sent once:
  A  10-K         new risks, strategic upheaval, problem persistence
                  (risk-factor sentences new since the prior 10-K; MD&A overview this year and last;
                  8-K Items 2.01/2.05 in the window)
  B  releases     guidance cut, CEO tone, blame attribution
                  (each earnings release in the window: summary, CEO quote passages, outlook passages)
  C  governance   successor signals, shareholder pressure
                  (Item 5.02 8-Ks, new Schedule 13Ds' Item 4, shareholder-pressure passages in 8-Ks,
                  succession passages in the latest proxy)
Window: the 12 months up to and including the 10-K date, as in the baseline.

Hindsight masking (Project_Plan.md, Module 4): company names and tickers -> [Company], listed brands ->
[Brand A], [Brand B]... (src/mask_names.csv), every CEO of the company (the CEO on the 10-K date -> [CEO],
earlier CEOs -> [Former CEO], people who become CEO only later -> [Name], so nothing hints at the future),
"Mr./Ms. Surname" -> "Mr./Ms. [Name]", first names left before a masked surname, and calendar years ->
years relative to the row's fiscal year ([FY], [FY-1], [FY+1]). Brands not listed and other people's full
names stay.

Writes processed/ai_inputs/<company_id>_<year>_<call>.txt and processed/ai_input_sizes.csv.
Usage: .venv/Scripts/python.exe -m src.ai_inputs --run full [--rows C0002:2017 C0001:2022]
"""
import argparse
import re

import pandas as pd

from src.build_baseline_features import PRESSURE, name_tokens, surname_of
from src.paths import PROJECT_ROOT, run_paths
from src.text_cache import cached_text

YEAR = pd.DateOffset(years=1)
# CEO "surnames" that are parsing errors in full_ceo_terms.csv ("Chairman of", "SEC file number", run-together
# signature text at Amcor and Hudson City); never masked on their own. To fix in Module 3.
NOT_A_SURNAME = {"of", "number", "direct", "jam"}
MONTHS = {"january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december"}
CAP = {"risk_new": 40_000, "mdna": 8_000, "deal_8k": 3_000, "release": 5_000, "k502": 3_000,
       "13d": 3_000, "pressure": 3_000, "proxy": 3_000}
NOT_NAME = {"United": r"(?! States| Kingdom| Nations| Arab)", "Continental": r"(?! Europe| United States)"}


def sents(t):
    return [s for s in re.split(r"(?<=[.!?;])\s+(?=[A-Z“\"(•])", t) if s.strip()]


def norm(s):
    return re.sub(r"\d", "#", re.sub(r"\W+", " ", s.lower())).strip()


def longest_section(t, start, end, min_len=2000):
    best = (0, 0)
    for m in re.finditer(start, t):
        n = re.search(end, t[m.end():])
        if n and n.start() > best[1] - best[0]:
            best = (m.end(), m.end() + n.start())
    return t[best[0]:best[1]] if best[1] - best[0] >= min_len else ""


def risk_section(t):
    return longest_section(t, r"(?i)item\s*1a\.?", r"(?i)item\s*1b\.?|item\s*1c\.?|item\s*2\.?\s*properties") or \
        longest_section(t, r"Risk Factors|RISK FACTORS", r"(?i)unresolved staff comments")


def mdna_section(t):
    return longest_section(t, r"(?i)item\s*7\.?\s", r"(?i)item\s*7a\.?\s|item\s*8\.?\s") or \
        longest_section(t, r"(?i)management.s discussion and analysis of financial condition",
                        r"(?i)quantitative and qualitative disclosures? about market risk")


def shingles(s, k=5):
    w = norm(s).split()
    return {" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}


def new_sentences(cur, prior):
    """Sentences of `cur` mostly absent from `prior`: under half of their 5-word sequences appear last year
    (so small edits, renumbering and date updates don't count as new)."""
    seen = set().union(*(shingles(s) for s in sents(prior))) if prior else set()
    out = []
    for s in sents(cur):
        if len(s) <= 40:
            continue
        sh = shingles(s)
        out.append((s, len(sh & seen) / len(sh) < 0.5))
    return out


def capped(text, cap, label, notes):
    if len(text) > cap:
        notes.append(f"{label} cut to {cap:,} of {len(text):,} characters")
        return text[:cap] + " [...]"
    return text


def passages(ss, keep, before=1, after=1):
    """Sentences matching `keep` plus neighbours, joined into passages separated by [...]."""
    idx = sorted({j for i, s in enumerate(ss) if keep(s) for j in range(i - before, i + after + 1)
                  if 0 <= j < len(ss)})
    out, last = [], -2
    for i in idx:
        out.append(("" if i == last + 1 else " [...] ") + ss[i])
        last = i
    return " ".join(out).strip()


TITLE_WORDS = {"Chairman", "Chair", "Chief", "President", "Executive", "Officer", "Director", "Former", "Our",
               "The", "Vice", "Senior", "Interim", "Acting", "Mr", "Ms", "Mrs", "Dr", "And", "By", "Said", "Founder",
               "Lead", "Independent", "Group", "Global", "Company", "Board", "Name", "CEO", "Brand"}


def person_pattern(full):
    """Full name with any middle names or initials in between: "Robert A. Iger" also matches "Robert Iger" and
    "Robert Allen Iger"."""
    w = [x.strip(".,") for x in full.split() if x.strip(".,")
         and x.strip(".,") not in {"Jr", "Sr", "II", "III", "IV", "JR", "SR"}]
    w = [x for x in w if len(x) > 1] or w
    if len(w) < 2:
        return None
    # Middle parts are case-sensitive (an initial, a capitalized name or a quoted nickname), so ordinary words in
    # between ("Thomas said Wilson") don't match even though the name itself is matched in any case.
    mid = r"(?-i:\s+(?:[A-Z]\.|[A-Z][a-z][\w'’\-]*|\(?[“\"][A-Z][a-z]+[”\"]\)?))"
    return rf"\b{re.escape(w[0])}\b{mid}{{0,2}}\s+{re.escape(w[-1])}\b"


class Masker:
    def __init__(self, aliases, people, fy, patterns=None, others=()):
        """aliases: (alias, kind) pairs; company names and tickers -> [Company], each brand -> [Brand A], [Brand B]...
        (brands get their own label so a brand's president isn't read as the company's).
        people: (name, tag) pairs.
        Full run: patterns = (regex, replacement) pairs for company names and tickers (src/build_mask_names.py),
        used instead of the aliases; others = full names of other 10-K signers (executives, directors) -> [Name]."""
        self.subs = []
        if patterns is not None:
            # Web addresses first (they spell the company name: "www.jpmorganchase.com").
            self.subs.append((re.compile(r"(?i)\b(?:https?://)?(?:www\.)?[a-z0-9\-]+(?:\.[a-z0-9\-]+)*"
                                         r"\.(?:com|net|org|gov|io|co)\b(?:/[^\s)\]]*)?"), "[website]"))
            self.subs += [(re.compile(rx), rep) for rx, rep in patterns]
        else:
            letters = {}
            for a, kind in aliases:
                if kind == "brand" and a not in letters:
                    letters[a] = f"[Brand {chr(65 + len(letters))}]"
            for a, kind in sorted(aliases, key=lambda x: len(x[0]), reverse=True):
                look = NOT_NAME.get(a, "")
                self.subs.append((re.compile(rf"(?<!\w){re.escape(a)}(?:’s|'s)?(?!\w){look}"),
                                  letters.get(a, "[Company]") if kind == "brand" else "[Company]"))
        for name, tag in sorted(people, key=lambda x: len(x[0]), reverse=True):
            if not name.strip():
                continue                     # an empty name would match between every word
            if patterns is not None and len(name.split()) > 1:
                rx = person_pattern(name)
                if rx:
                    self.subs.append((re.compile(rx, re.I), tag))
            if patterns is not None and len(name.split()) == 1:
                # Full run, a surname on its own: as printed or in capitals only, so lowercase "will", "good" or
                # "case" stay (a case-blind match turned them into [CEO]); a month-name surname not before a day
                # ("May 19"). Capitalized ordinary words ("Will expects") are masked too: a leaked name costs more.
                if name.lower() in NOT_A_SURNAME:
                    continue
                # Fix (Dec 6): capital first letter, rest in any case. Names printed in capitals are stored
                # title-cased ("MCMULLEN" -> "Mcmullen"), so the exact-case match missed "McMullen" in the text.
                rx = rf"\b{re.escape(name[0])}(?i:{re.escape(name[1:])})\b"
                if name.lower() in MONTHS:
                    rx += r"(?![ \t]*\d)"
                self.subs.append((re.compile(rx), tag))
                continue
            self.subs.append((re.compile(rf"\b{re.escape(name)}\b", re.I), tag))
        for name in sorted(set(others), key=len, reverse=True):
            rx = person_pattern(name)
            if rx:
                self.subs.append((re.compile(rx, re.I), "[Name]"))
        # A first name or initials left in front of a masked surname ("Kevin [Name]", "Kevin R. [Name]").
        self.first = re.compile(r"\b([A-Z][a-z]+|[A-Z]\.)\s+(?:[A-Z]\.\s+)?(?:\(“?\"?[A-Z][a-z]+”?\"?\)\s+)?"
                                r"(\[(?:CEO|Former CEO|Name)\])")
        self.subs.append((re.compile(r"\b(Mr|Ms|Mrs|Dr)\.\s+[A-Z][\w'’\-]+"), r"\1. [Name]"))
        self.fy = fy

    def drop_first_names(self, t):
        """Repeats so middle names go too ("Rosalind Gates [CEO]" -> "Rosalind [CEO]" -> "[CEO]")."""
        for _ in range(4):
            t2 = self.first.sub(lambda m: m.group(2) if m.group(1).rstrip(".") not in TITLE_WORDS else m.group(0), t)
            if t2 == t:
                break
            t = t2
        return t

    def __call__(self, t):
        for pat, rep in self.subs:
            t = pat.sub(rep, t)
        t = self.drop_first_names(t)

        def yr(m):
            d = int(m.group(0)) - self.fy
            return "[FY]" if d == 0 else f"[FY{d:+d}]"
        t = re.sub(r"\S+\.(?:htm|html|txt)\b", "", t)          # exhibit file names carry tickers and dates
        t = re.sub(r"\b(?:19[89]\d|20[0-3]\d)\b", yr, t)

        def yr2(m):                                          # "FY17", "Q1 FY17", "fiscal '17"
            d = 2000 + int(m.group(2)) - self.fy
            return m.group(1) + ("[FY]" if d == 0 else f"[FY{d:+d}]")
        return re.sub(r"\b(FY\s?'?|fiscal\s')(\d\d)\b", yr2, t)


def build_row(r, p, m, terms, aliases, items, masked=True, company="", patterns=None, others=()):
    day = pd.Timestamp(r.tenk_date)
    lo = day - YEAR
    cm = m[m.company_id.eq(r.company_id)].copy()
    cm["day"] = pd.to_datetime(cm.filed)
    text = lambda f: re.sub(r"\s+", " ", cached_text(p.root, f).replace("​", " "))
    notes = {"A": [], "B": [], "C": []}

    # Whose name maps to which tag: CEO on the 10-K date vs. everyone else who held the job.
    ct = terms[terms.company_id.eq(r.company_id)].copy()
    ct["s"], ct["e"] = pd.to_datetime(ct.start), pd.to_datetime(ct.end)
    # Fix (Dec 6): a blank start is a company's first term, held since before our filings begin; it was read as
    # "not started", so a sitting CEO (e.g. Northrop's Bush) got [Former CEO], wrongly hinting at a departure.
    cur = ct[(ct.s.isna() | (ct.s <= day)) & (ct.e.isna() | (ct.e > day))]
    cur_who = cur[cur.role.eq("permanent")].who.iloc[-1] if cur.role.eq("permanent").any() else (
        cur.who.iloc[-1] if len(cur) else None)
    # One tag per person: the CEO on the 10-K date, then anyone who held the job before. Someone who becomes
    # CEO only later gets the neutral [Name] like any other person: a special tag would reveal the future.
    tags = ["[CEO]", "[Former CEO]", "[Name]"]
    rank = {}
    for _, t in ct.iterrows():
        tag = "[CEO]" if t.who == cur_who else ("[Name]" if t.s > day else "[Former CEO]")
        rank[t.who] = min(rank.get(t.who, 9), tags.index(tag))
    people = []
    for _, t in ct.iterrows():
        tag = tags[rank[t.who]]
        if patterns is not None:
            # Full run: trailing commas ("J. Patrick Gallagher ,") left an empty surname, which masked every gap.
            t = t.copy()
            t["name"] = clean_full_name(t["name"])
        sn = surname_of(t) or str(t.who).title()
        full = str(t["name"])
        if len(full.split()) > 1:
            people.append((full, tag))
        people.append((sn, tag))
    tenk = cm[cm.accession.eq(r.accession) & cm.part.eq("main")]
    fy = int(str(r.fiscal_year_end)[:4]) if isinstance(r.fiscal_year_end, str) else day.year
    mask = Masker(aliases, people, fy, patterns, others)
    win = cm[(cm.day > lo) & (cm.day <= day)]

    # ---- A: 10-K ----
    t10 = text(tenk.file.iloc[0])
    prior = cm[cm.kind.str.startswith("10-K") & cm.part.eq("main") & (cm.day < day)].sort_values("day")  # incl. "10-K prior"
    t0 = text(prior.file.iloc[-1]) if len(prior) else ""
    r1, r0 = risk_section(t10), risk_section(t0)
    if r1 and r0:
        flagged = new_sentences(r1, r0)
        is_new = {s for s, n in flagged if n}
        new = passages([s for s, _ in flagged], lambda s: s in is_new, before=0, after=0)
        share = len(new) / max(1, len(r1))
        risk_txt = (f"(Sentences in this year's risk factors that do not appear in last year's; "
                    f"{share:.0%} of the section.) " + capped(new, CAP["risk_new"], "new risk text", notes["A"]))
    else:
        risk_txt = "NOT AVAILABLE: risk factor section missing in this or the prior 10-K."
        notes["A"].append("no risk comparison")
    md1, md0 = mdna_section(t10)[:CAP["mdna"]], mdna_section(t0)[:CAP["mdna"]] if t0 else ""
    if not md1:
        ex13 = cm[cm.accession.eq(r.accession) & cm.part.eq("EX-13")]
        if len(ex13):
            md1 = longest_section(text(ex13.file.iloc[0]), r"(?i)management.s discussion and analysis",
                                  r"(?i)quantitative and qualitative disclosures")[:CAP["mdna"]]
    deal = win[win.kind.str.startswith("8-K") & win.part.eq("main")]
    deal = deal[deal.accession.map(lambda a: bool({"2.01", "2.05", "2.06"} & set(items.get(a, "").split(","))))]
    deal_txt = " || ".join(f"[8-K filed {d.filed}, items {items.get(d.accession)}] "
                           + capped(text(d.file)[:CAP["deal_8k"]], CAP["deal_8k"], "8-K", [])
                           for d in deal.itertuples()) or "none"
    A = (f"=== RISK FACTORS: NEW OR CHANGED SENTENCES ===\n{risk_txt}\n\n"
         f"=== MD&A OVERVIEW, THIS YEAR'S 10-K (first {CAP['mdna']:,} characters) ===\n{md1 or 'NOT FOUND'}\n\n"
         f"=== MD&A OVERVIEW, LAST YEAR'S 10-K ===\n{md0 or 'NOT AVAILABLE'}\n\n"
         f"=== 8-Ks ON ACQUISITIONS, DISPOSALS, RESTRUCTURING OR IMPAIRMENT (Items 2.01/2.05/2.06) ===\n{deal_txt}")

    # ---- B: earnings releases (one exhibit per 8-K: the lowest-numbered Exhibit 99) ----
    rel = win[win.kind.eq("8-K 2.02") & win.part.str.startswith("EX")].sort_values(["day", "part"])
    rel = rel.drop_duplicates("accession")
    blocks = []
    for x in rel.itertuples():
        t = text(x.file)
        ss = sents(t)
        names = [n for n, tag in people]
        quote = passages(ss, lambda s: any(re.search(rf"\b{re.escape(n)}\b", s) for n in names)
                         or re.search(r"\b(said|commented|stated)\b", s), before=0, after=1)
        outlook = passages(ss, lambda s: re.search(r"(?i)outlook|guidance|expects?|forecast|full[- ]year|"
                                                   r"reaffirm|now anticipat", s), before=0, after=0)
        body = (f"SUMMARY: {t[:1500]} [...]\nQUOTES: {quote[:2000] or 'none found'}\n"
                f"OUTLOOK: {outlook[:2000] or 'none found'}")
        blocks.append(f"--- Earnings release filed {x.filed} ---\n" + capped(body, CAP["release"], "release", notes["B"]))
    B = "\n\n".join(blocks) or "NO EARNINGS RELEASES IN THE WINDOW"

    # ---- C: governance ----
    parts = []
    for a in win[win.kind.str.startswith("8-K")].accession.unique():
        if "5.02" not in items.get(a, ""):
            continue
        f = win[win.accession.eq(a) & win.part.eq("main")]
        t = text(f.file.iloc[0])
        sec = re.search(r"(?i)item\s*5\.02(.*?)(?=item\s*\d\.\d\d|signatures?\b)", t)
        body = sec.group(1) if sec else t
        parts.append(f"[8-K Item 5.02 filed {f.filed.iloc[0]}] " + capped(body.strip(), CAP["k502"], "5.02", notes["C"]))
    # New 13Ds about this company only (issuer name checked as in the baseline); the company's own 13Ds
    # about other companies (e.g. Disney on Fox) are not shareholder pressure on it.
    toks = name_tokens([a for a, k in aliases if k == "company"])
    for f in win[win.kind.eq("Schedule 13D") & ~win.form.str.endswith("/A")].itertuples():
        t = text(f.file)
        iss = re.search(r"(?i)([A-Za-z][\w.,&'’\- ]{2,80}?)\s*\(\s*Name of (?:the )?Issuer\s*\)", t[:5000])
        if not (iss and name_tokens([iss.group(1)[-60:]]) & toks):
            continue
        sec = re.search(r"(?i)item\s*4\.?\s*purpose of (the )?transaction(.*?)(?=item\s*5\.?)", t)
        if sec:
            parts.append(f"[Schedule 13D filed {f.filed}, Item 4] " + capped(sec.group(2).strip(), CAP["13d"], "13D", notes["C"]))
    pr = []
    for f in win[win.kind.str.startswith("8-K") & win.part.eq("main")].itertuples():
        x = passages(sents(text(f.file)), lambda s: PRESSURE.search(s), 1, 1)
        if x:
            pr.append(f"[8-K filed {f.filed}] {x}")
    if pr:
        parts.append(capped(" || ".join(pr), CAP["pressure"], "pressure passages", notes["C"]))
    px = cm[cm.kind.eq("Proxy") & cm.form.eq("DEF 14A") & (cm.day <= day) & (cm.day > day - pd.DateOffset(months=15))]
    if len(px):
        f = px.sort_values("day").iloc[-1]
        x = passages(sents(text(f.file)), lambda s: re.search(r"(?i)succession", s), 1, 1)
        parts.append(f"[Proxy statement filed {f.filed}, passages on succession] "
                     + (capped(x, CAP["proxy"], "proxy", notes["C"]) if x else "none found"))
    else:
        notes["C"].append("no proxy in 15 months")
    C = "\n\n".join(parts) or "NO GOVERNANCE FILINGS IN THE WINDOW"
    texts = {"A": A, "B": B, "C": C}
    if not masked:   # hindsight test: same excerpts, real names, with the CEO named up front
        cur_name = next((str(t["name"]) for _, t in ct.iterrows() if t.who == cur_who), str(cur_who))
        cur_name = cur_name.title() if cur_name.isupper() else cur_name   # older terms store only "IGER"
        head = (f"Company: {company}. CEO on the annual report's filing date: {cur_name}. "
                f"Fiscal year of the annual report ends {r.fiscal_year_end}.\n\n")
        return {k: head + v for k, v in texts.items()}, notes
    return {k: mask(v) for k, v in texts.items()}, notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--rows", nargs="*")
    ap.add_argument("--unmasked", action="store_true", help="hindsight test copy in processed/ai_inputs_unmasked/")
    ap.add_argument("--source", choices=["full", "trial"], default="full")
    ap.add_argument("--companies", nargs="*", help="full run: only these company keys (test)")
    ap.add_argument("--merger-rows", action="store_true",
                    help="full run: only the dropped merger rows (mergers-as-stays check), into the main folder")
    ap.add_argument("--into-main", action="store_true",
                    help="with --companies: rebuild those companies in the main full_ai_inputs/ folder")
    a = ap.parse_args()
    p = run_paths(a.run)
    P = p.processed
    if a.source == "full":
        return main_full(a, p, P)
    rows = pd.read_csv(P / "trial_rows.csv").merge(
        pd.read_csv(P / "baseline_features.csv")[["company_id", "year", "status", "fiscal_year_end"]],
        on=["company_id", "year"])
    if a.rows:
        keep = {tuple(x.split(":")) for x in a.rows}
        rows = rows[[(c, str(y)) in keep for c, y in zip(rows.company_id, rows.year)]]
    m = pd.read_csv(P / "filings_manifest.csv")
    m = m[m.status.eq("ok")]
    plan = pd.read_csv(P / "download_plan.csv")[["accessionNumber", "items"]].drop_duplicates("accessionNumber")
    items = dict(zip(plan.accessionNumber, plan["items"].fillna("")))
    terms = pd.read_csv(P / "ceo_terms.csv")
    names = pd.read_csv(PROJECT_ROOT / "src" / "mask_names.csv")
    out = P / ("ai_inputs_unmasked" if a.unmasked else "ai_inputs")
    out.mkdir(exist_ok=True)
    companies = pd.read_csv(P / "companies.csv").set_index("company_id").company
    sizes = []
    for r in rows.itertuples():
        al = list(names[names.company_id.eq(r.company_id)][["alias", "kind"]].itertuples(index=False, name=None))
        texts, notes = build_row(r, p, m, terms, al, items, masked=not a.unmasked,
                                 company=companies[r.company_id])
        for k, v in texts.items():
            (out / f"{r.company_id}_{r.year}_{k}.txt").write_text(v, encoding="utf-8")
            sizes.append({"company_id": r.company_id, "year": r.year, "status": r.status, "call": k,
                          "chars": len(v), "notes": "; ".join(notes[k])})
    s = pd.DataFrame(sizes)
    if not a.unmasked:
        s.to_csv(P / "ai_input_sizes.csv", index=False)
    print(s.groupby("call").chars.describe().round(0).to_string())


def clean_full_name(name):
    """Drop trailing commas and suffixes so the last word is the surname: "J. Patrick Gallagher ," and
    "Glen F. Post, III" -> "... Gallagher", "... Post"."""
    return re.sub(r"(?:[\s,;]+(?i:Jr|Sr|II|III|IV)\.?)*[\s,;.]*$", "", str(name))


def merger_accessions(P):
    """Dropped rows where a merger or acquisition ends the CEO's tenure (Module 5, decision 11: the check that counts
    them as stays). User, Dec 6: score their AI features too (191 rows)."""
    cy = pd.read_csv(P / "full_company_years.csv", dtype={"accession": str})
    return set(cy[cy.status.eq("dropped") & cy.reason.astype(str).str.startswith("M&A exit")].accession)


def main_full(a, p, P):
    """Full run: rows from full_rows.csv; masking from src/build_mask_names.py (user decision Dec 1, option A:
    company names, tickers, CEO and other 10-K signers' names, dates; no brand list). Writes
    processed/full_ai_inputs[_unmasked]/ and full_ai_input_sizes.csv (a --companies test writes full_test_*)."""
    from src.build_mask_names import alias_pattern, ticker_pattern
    rows = pd.read_csv(P / "full_rows.csv")[["company_id", "year", "tenk_date", "accession"]].merge(
        pd.read_csv(P / "full_baseline_features.csv")[["accession", "status", "fiscal_year_end"]], on="accession")
    if a.merger_rows:                                   # decision 11 check only (user, Dec 6)
        rows = rows[rows.accession.astype(str).isin(merger_accessions(P))]
    else:
        rows = rows[rows.status.isin(["labeled", "open"])]          # dropped rows are never scored
    if a.companies:
        rows = rows[rows.company_id.isin(a.companies)]
    if a.rows:
        keep = {tuple(x.split(":")) for x in a.rows}
        rows = rows[[(c, str(y)) in keep for c, y in zip(rows.company_id, rows.year)]]
    m = pd.read_csv(P / "full_filings_manifest.csv", dtype={"accession": str})
    m = m[m.status.eq("ok")]
    plan = pd.read_csv(P / "full_download_plan.csv")[["accessionNumber", "items"]].drop_duplicates("accessionNumber")
    items = dict(zip(plan.accessionNumber, plan["items"].fillna("")))
    # CEO terms with full names (Item 10): "name" becomes the full name so surname_of() and the masks use it.
    terms = pd.read_csv(P / "full_ceo_terms.csv").drop(columns="name").merge(
        pd.read_csv(P / "full_ceo_names.csv")[["term_id", "full_name"]], on="term_id").rename(
        columns={"full_name": "name"})
    al = pd.read_csv(P / "full_mask_names.csv")
    sig = pd.read_csv(P / "full_signers_10k.csv")
    companies = pd.read_csv(P / "full_companies.csv").set_index("company_id").name
    test = "test_" if a.companies and not a.into_main else ""
    out = P / f"full_{test}ai_inputs{'_unmasked' if a.unmasked else ''}"
    out.mkdir(exist_ok=True)
    sizes = []
    for i, r in enumerate(rows.itertuples()):
        ca = al[al.company_id.eq(r.company_id)]
        aliases = [(x, "company") for x in ca[ca.kind.eq("company")].alias]
        pats = []
        for x in ca[ca.kind.eq("company")].sort_values("alias", key=lambda s: s.str.len(), ascending=False).itertuples():
            pats.append((alias_pattern(x.alias, bool(x.context_only)), "[Company]"))
        for x in ca[ca.kind.eq("ticker")].itertuples():
            pats.append(ticker_pattern(x.alias, bool(x.context_only)))
        others = sig[sig.company_id.eq(r.company_id)].name.dropna().unique()
        texts, notes = build_row(r, p, m, terms, aliases, items, masked=not a.unmasked,
                                 company=str(companies.get(r.company_id, "")).title(), patterns=pats, others=others)
        for k, v in texts.items():
            (out / f"{r.company_id}_{r.year}_{k}.txt").write_text(v, encoding="utf-8")
            sizes.append({"company_id": r.company_id, "year": r.year, "status": r.status, "call": k,
                          "chars": len(v), "notes": "; ".join(notes[k])})
        if i % 250 == 0:
            print(f"{i}/{len(rows)} rows", flush=True)
    s = pd.DataFrame(sizes)
    if not a.unmasked:
        f = P / f"full_{test}ai_input_sizes.csv"
        if (a.into_main or a.merger_rows) and f.exists():      # rebuilt rows replace their old size lines
            old = pd.read_csv(f)
            old = old[~(old.company_id + "_" + old.year.astype(str)).isin(set(s.company_id + "_" + s.year.astype(str)))]
            s = pd.concat([old, s]).sort_values(["company_id", "year", "call"], kind="stable")
        s.to_csv(f, index=False)
    print(s.groupby("call").chars.describe().round(0).to_string())


if __name__ == "__main__":
    main()
