"""Full run, Module 4 prep: names for hindsight masking and CEO full names (offline; no API call).

User decision (Dec 1, option A): mask only what code can find: company names (current and former SEC names),
CEO and executive names (10-K signature pages), tickers and dates. No hand brand list. Dates are masked by
src/ai_inputs.py itself; this script builds the name lists it reads.

Writes (data/<run>/processed/):
  full_mask_names.csv   company_id, alias, kind (company | ticker), context_only (ticker masked only after
                        "NYSE:", "Nasdaq:", "symbol" etc. because it is also a common word or abbreviation), source
  full_signers_10k.csv  company_id, year, accession, name: every "/s/" name on each 10-K's signature page
  full_ceo_names.csv    term_id, company_id, who, full_name, source: each CEO term's full name (Item 10, Dec 1),
                        from the 10-K signatures, else the departure 8-K names, else the stored surname

Company names are matched with the first letter case-sensitive and the rest case-insensitive, so "SANDISK",
"SanDisk" and "Sandisk" are masked but the word "target" is not; spaces may also be hyphens ("Bristol-Myers") and a
final S may carry an apostrophe ("MCDONALDS" -> "McDonald's"). See alias_pattern().

Usage: .venv/Scripts/python.exe -m src.build_mask_names --run full
"""
import argparse
import json
import re
from collections import Counter, defaultdict

import pandas as pd

from src.build_labels import surname
from src.paths import run_paths
from src.text_cache import cached_text

LEGAL = {"INC", "INCORPORATED", "CORP", "CORPORATION", "CO", "COMPANY", "LTD", "LIMITED", "PLC", "NV", "N.V",
         "SA", "S.A", "LLC", "LP", "L.P", "AG", "SE", "THE", "CL", "DEL", "NEW", "OLD"}
GENERIC_TAIL = {"HOLDINGS", "HOLDING", "GROUP", "COMPANIES", "INTERNATIONAL", "INDUSTRIES", "ENTERPRISES",
                "TRUST", "BANCORP", "FINANCIAL", "CORPORATION"}
# Cores that are too general to mask on their own (they would hit other companies or ordinary text).
GENERIC_CORE = {"GENERAL", "AMERICAN", "UNITED", "FIRST", "NATIONAL", "INTERNATIONAL", "SOUTHERN", "PUBLIC",
                "CONTINENTAL", "GLOBAL", "STATE", "CAPITAL", "ENERGY", "HEALTH", "DATA", "SERVICE", "SERVICES",
                "TECHNOLOGIES", "SYSTEMS", "RESOURCES", "PROPERTIES", "BANK", "PACIFIC", "WESTERN", "EASTERN",
                "NORTHERN", "CENTRAL", "UNIVERSAL", "STANDARD", "SECURITY", "MARKET", "POWER", "FUTURE"}
# Business words inside company names that must not be masked on their own.
NOT_NAME_WORD = {"NYSE", "NASDAQ", "REIT", "REALTY", "SONS", "BROS", "BREWING", "CRUISES", "JEWELERS", "OUTFITTERS",
                 "LIFESCIENCES", "BANCSHARES", "BANCORPORATION", "MERCANTILE", "FRAGRANCE", "SALON", "GRILL", "SOUP",
                 "PIZZA", "TRACTOR", "DEPOT", "CASTPARTS", "SCRIPTS", "AMERICA", "TEXAS", "COMMUNICATIONS",
                 # places: masking them would garble the company's own text ("Wisconsin regulators")
                 "YORK", "BOSTON", "CHICAGO", "COLUMBIA", "MOUNTAIN", "CREEK", "VEGAS", "TOLEDO", "CLEVELAND",
                 "DENVER", "HOUSTON", "DALLAS", "ATLANTA", "PITTSBURGH", "PHILADELPHIA", "SWITZERLAND", "EUROPEAN",
                 "ALABAMA", "ALASKA", "ARIZONA", "ARKANSAS", "CALIFORNIA", "COLORADO", "CONNECTICUT", "DELAWARE",
                 "FLORIDA", "GEORGIA", "HAWAII", "IDAHO", "ILLINOIS", "INDIANA", "IOWA", "KANSAS", "KENTUCKY",
                 "LOUISIANA", "MAINE", "MARYLAND", "MASSACHUSETTS", "MICHIGAN", "MINNESOTA", "MISSISSIPPI",
                 "MISSOURI", "MONTANA", "NEBRASKA", "NEVADA", "HAMPSHIRE", "JERSEY", "MEXICO", "CAROLINA", "DAKOTA",
                 "OHIO", "OKLAHOMA", "OREGON", "PENNSYLVANIA", "RHODE", "ISLAND", "TENNESSEE", "UTAH", "VERMONT",
                 "VIRGINIA", "WASHINGTON", "WISCONSIN", "WYOMING", "PACIFIC", "ATLANTIC"}
TITLE_STOP = {"Chief", "President", "Director", "Chairman", "Chair", "Executive", "Vice", "Senior", "Principal",
              "Officer", "Treasurer", "Controller", "Secretary", "General", "Lead", "Independent", "Attorney",
              "Trustee", "Member", "Date", "Signature", "Title", "Corporate", "Interim", "Acting", "Group",
              "Managing", "Co", "Global", "Financial", "Accounting", "Operating", "Non", "By", "Name", "And",
              "January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
              "November", "December", "Dated", "Pursuant", "Individually", "As", "On", "For", "In", "The", "Its", "LLP", "LLC", "Llp"}
NAME_SUFFIX = re.compile(r"^(?:Jr|Sr|II|III|IV|M\.?D|Ph\.?D|CPA|Esq)\.?$", re.I)
HONORIFIC = {"Dr", "Mr", "Ms", "Mrs", "DR", "MR", "MS", "MRS"}
SMALL_CAPS = re.compile(r"\b([A-Z]) ([A-Z]{2,})\b")
TOKEN = re.compile(r"[A-ZÀ-Þ][A-Za-zÀ-ÿ'’\-]*\.?|[A-Z]\.")


def clean_name(n):
    n = re.sub(r"/[A-Z]{2,3}/?", " ", str(n).upper()).replace("/", " ")   # "/DE/", "/NEW/", "CO/"
    n = re.sub(r"\(.*?\)", " ", n).replace(",", " ")
    return [w.strip(".") for w in n.split() if w.strip(".")]


def company_aliases(names):
    """Cleaned company names: with legal words dropped, and again with generic tails ("GROUP") dropped."""
    out = set()
    for n in names:
        w = [x for x in clean_name(n) if x not in LEGAL]
        while w and w[-1] in LEGAL | {"&", "AND"}:
            w.pop()
        if w:
            out.add(" ".join(w))
        core = list(w)
        while len(core) > 1 and core[-1] in GENERIC_TAIL | LEGAL | {"&", "AND"}:
            core.pop()
        if core:
            out.add(" ".join(core))
    keep = {}
    for a in out:
        letters = re.sub(r"[^A-Z0-9]", "", a)
        if len(letters) < 2 or a in GENERIC_TAIL:
            continue
        # General words ("SOUTHERN") and two-letter names ("V F") are masked only before a legal suffix
        # ("Southern Company", "VF Corporation"); see alias_pattern().
        keep[a] = a in GENERIC_CORE or (len(letters) < 3 and not re.search(r"\d", a))
    return sorted(keep.items())


SUFFIX_AHEAD = r"(?=[\s,]+(?:Corporation|Corp\b|Inc\b|Incorporated|Company|Co\b|Holdings|Group|plc|PLC|Ltd|N\.V))"


def alias_pattern(alias, context_only=False):
    """Regex for a cleaned company name: first letter case-sensitive, rest case-insensitive; space or hyphen
    between words; "&" or "and"; optional apostrophe before a final S; optional possessive."""
    parts = []
    for i, tok in enumerate(alias.split()):
        if tok == "&":
            parts.append(r"(?:&|and)")
            continue
        body = re.escape(tok)
        if len(tok) > 3 and tok.endswith("S"):
            body = re.escape(tok[:-1]) + r"['’]?S"
        if i == 0:
            first, rest = body[0], body[1:]
            body = f"(?-i:{first})" + (f"(?i:{rest})" if rest else "")
        else:
            body = f"(?i:{body})"
        parts.append(body)
    toks = alias.split()
    out = parts[0]
    for i in range(1, len(parts)):                       # "J P MORGAN" also matches "J.P. Morgan", "JP Morgan"
        single = len(toks[i - 1]) == 1 or len(toks[i]) == 1
        out += (r"[\s\-\.]*" if single else r"[\s\-\.]+") + parts[i]    # "Amazon.com", "Bristol-Myers"
    if toks and len(toks[-1]) == 1:
        out += r"\.?"
    # General-word names are also masked in the possessive ("Progressive’s insurance businesses").
    return r"(?<![\w&])" + out + (rf"(?:{SUFFIX_AHEAD}|['’]s\b)" if context_only else r"(?:['’]s)?(?![\w&])")


TICKER_CONTEXT = r"(?:NYSE|NASDAQ|Nasdaq|NasdaqGS|NYSE American|symbol|ticker)\W{1,4}"


def ticker_pattern(ticker, context_only):
    """(regex, replacement). Context-only tickers keep the exchange word: "NYSE: [Company]"."""
    t = re.escape(ticker)
    if context_only:
        return rf"({TICKER_CONTEXT}){t}\b", r"\1[Company]"
    return rf"(?<![\w.\-]){t}(?![\w\-])", "[Company]"


def signature_names(t):
    """Every name after "/s/" on the signature page."""
    s = t                                             # every "/s/" in the 10-K (signature page,
                                                      # auditor reports: firms are dropped as non-names)
    s = SMALL_CAPS.sub(r"\1\2", s)                        # "R ICHARD J. K RAMER" (small capitals)
    names = []
    for m in re.finditer(r"/s/\s*", s):
        toks = []
        for tm in TOKEN.finditer(s, m.end(), m.end() + 80):
            tok = tm.group(0)
            gap = s[(toks[-1][1] if toks else m.end()):tm.start()]
            if toks and not re.fullmatch(r"[\s,]*", gap):
                break
            core = tok.rstrip(".")
            if core.title() in TITLE_STOP or core in TITLE_STOP:
                break
            ref = next((w for w, _ in toks if len(w.rstrip(".")) > 1), None)
            if ref and ref.isupper() != tok.isupper() and len(core) > 1:
                break                                     # "GIOVANNI CAFORIO Giovanni Caforio": stop at the repeat
            if toks and len(toks) >= 2 and tok == toks[0][0]:
                break                                     # "Elon Musk Elon Musk"
            toks.append((tok, tm.end()))
            if len(toks) >= 5:
                break
        words = [w for w, _ in toks if not NAME_SUFFIX.match(w)]
        while words and words[0].rstrip(".") in HONORIFIC:
            words = words[1:]
        if len(words) >= 2 and len(words[-1].rstrip(".")) >= 2:
            n = " ".join(words).rstrip(",")
            n = n.title() if words[0].isupper() and len(words[0]) > 2 else n
            names.append(n)
            full = [w for w in n.split() if len(w.rstrip(".")) > 1]
            if len(full) >= 3 and len(full) == len(n.split()):   # table layouts run two names together
                names += [f"{x} {y}" for x, y in zip(full, full[1:])]   # ("Thomas McFall Greg Henslee")
    return names


def letters(s):
    return re.sub(r"[^A-Z]", "", str(s).upper())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--names-only", action="store_true",
                    help="redo only full_ceo_names.csv (after CEO terms change), from the saved full_signers_10k.csv")
    a = ap.parse_args()
    p = run_paths(a.run)
    P = p.processed
    if a.names_only:
        names = ceo_full_names(P, pd.read_csv(P / "full_signers_10k.csv"))
        print(f"CEO full names: {names.source.value_counts().to_dict()}")
        return

    rows = pd.read_csv(P / "full_rows.csv")
    ids = pd.read_csv(P / "sec_id_dates.csv")
    comp = pd.read_csv(P / "full_companies.csv")
    m = pd.read_csv(P / "full_filings_manifest.csv", dtype={"accession": str})
    m = m[m.status.eq("ok") & m.kind.eq("10-K") & m.part.eq("main")].drop_duplicates("accession")

    def edgar(cik):
        f = p.raw_edgar / f"CIK{int(cik):010d}.json"
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}

    # ---- company names and tickers ----
    alias_rows = []
    tick_owner = defaultdict(set)
    for cid in rows.company_id.unique():
        k = ids[ids.company_key.eq(cid)]
        names = set(k.sec_name.dropna()) | set(comp[comp.company_id.eq(cid)].name)
        ticks = set(k.ticker.dropna()) | set(str(comp[comp.company_id.eq(cid)].tickers.iloc[0]).split()
                                             if comp.company_id.eq(cid).any() else [])
        for c in k.cik.dropna().unique():
            e = edgar(c)
            names |= {x["name"] for x in e.get("formerNames", [])} | ({e["name"]} if e.get("name") else set())
            ticks |= {t for t in e.get("tickers", []) if re.fullmatch(r"[A-Z]{1,5}(?:[.\-][A-Z])?", t)}
        for al, ctx in company_aliases(names):
            alias_rows.append({"company_id": cid, "alias": al, "kind": "company", "context_only": ctx,
                               "source": "SEC names" + ("; general word or two letters" if ctx else "")})
        for t in ticks:
            if t and t != "nan":
                tick_owner[t].add(cid)

    # ---- 10-K signature pages; uppercase-word counts across companies (to spot tickers that are common words) ----
    kx = rows.merge(m[["accession", "file"]], on="accession", how="left")
    sig_rows, upper_seen = [], defaultdict(set)
    single = defaultdict(set)              # single-word company name -> owners
    for x in alias_rows:
        if " " not in x["alias"] and not x["context_only"]:
            single[x["alias"]].add(x["company_id"])
    # Distinctive words of longer names ("DISNEY" in "WALT DISNEY", "CHASE" in "J P MORGAN CHASE"): candidates
    # here, kept below if frequent in the company's own 10-Ks and rare in other companies' 10-Ks.
    cand = defaultdict(set)                # word -> companies whose name contains it
    for x in alias_rows:
        if x["kind"] == "company" and " " in x["alias"] and not x["context_only"]:
            for w in x["alias"].split():
                if len(w) >= 4 and w.isalpha() and w not in GENERIC_CORE | GENERIC_TAIL | LEGAL | set(single):
                    cand[w].add(x["company_id"])
    forms = {f: a for a in set(single) | set(cand) for f in (a, a.title())}
    lower = {a.lower(): a for a in set(single) | set(cand)}
    lower_seen = defaultdict(set)          # name word -> companies whose 10-K uses it as an ordinary lowercase word
    cap_seen = defaultdict(set)            # name word -> companies whose 10-K has it capitalized
    own_hits, own_docs = Counter(), Counter()
    # Word counts on up to 3 10-Ks per company (first, middle, last), first 300K characters (speed).
    counted = set()
    for cid, g in kx.dropna(subset=["file"]).sort_values("year").groupby("company_id"):
        counted |= {g.accession.iloc[0], g.accession.iloc[len(g) // 2], g.accession.iloc[-1]}
    for i, r in enumerate(kx.itertuples()):
        if not isinstance(r.file, str):
            continue
        t = re.sub(r"\s+", " ", cached_text(p.root, r.file).replace("​", " "))
        for n in dict.fromkeys(signature_names(t)):
            sig_rows.append({"company_id": r.company_id, "year": r.year, "accession": r.accession, "name": n})
        if i % 500 == 0:
            print(f"{i}/{len(kx)} 10-Ks read", flush=True)
        if r.accession not in counted:
            continue
        head = t[:300_000]
        for w in set(re.findall(r"\b[A-Z]{1,5}\b", head)):
            if w in tick_owner:
                upper_seen[w].add(r.company_id)
        for w in set(re.findall(r"\b[a-z][a-z\-&']+\b", head)):
            if w in lower:
                lower_seen[lower[w]].add(r.company_id)
        for w in set(re.findall(r"\b[A-Z][A-Za-z\-&']+\b", head)):
            if w in forms:
                cap_seen[forms[w]].add(r.company_id)
        own_docs[r.company_id] += 1
        for w, owners in cand.items():
            if r.company_id in owners:
                own_hits[(r.company_id, w)] += len(re.findall(rf"\b(?:{w}|{w.title()})\b", head))
    sig = pd.DataFrame(sig_rows)
    sig.to_csv(P / "full_signers_10k.csv", index=False)

    n_keys = rows.company_id.nunique()
    for t, owners in tick_owner.items():
        others = len(upper_seen[t] - owners)
        common = len(t) <= 2 or others >= 0.02 * n_keys
        for cid in owners:
            alias_rows.append({"company_id": cid, "alias": t, "kind": "ticker", "context_only": common,
                               "source": f"SEC tickers; in other companies' 10-Ks: {others}"})
    # A one-word company name that is also an ordinary word (used in lowercase in 2% or more of other companies'
    # 10-Ks: "Ball", "Block", "Copper") is masked only before a legal suffix, like the general words. Brand names
    # other companies mention as customers or rivals ("Walmart", "Nvidia") stay fully masked: they are capitalized.
    for x in alias_rows:
        if x["kind"] == "company" and x["alias"] in single:
            others = len(lower_seen[x["alias"]] - single[x["alias"]])
            if others >= 0.02 * n_keys:
                x["context_only"] = True
                x["source"] += f"; ordinary lowercase word in {others} other companies' 10-Ks"
    # Distinctive name words: at least 5 uses per 10-K of the company on average; not an ordinary lowercase word
    # (under 2% of other companies' 10-Ks) and not a place or first name (capitalized in under 10% of other
    # companies' 10-Ks: drops "Texas", "Delaware", "Boston", "Henry", "James", "Realty").
    # A word the company uses 50+ times per 10-K is kept even if others mention it often ("Amazon", "Chase").
    stats = []
    for w, owners in cand.items():
        low, cap = len(lower_seen[w] - owners), len(cap_seen[w] - owners)
        for cid in owners:
            per_doc = own_hits[(cid, w)] / max(1, own_docs[cid])
            keep = (per_doc >= 5 and low < 0.02 * n_keys and (cap < 0.10 * n_keys or per_doc >= 50)
                    and w not in NOT_NAME_WORD)
            stats.append({"company_id": cid, "word": w, "uses_per_10k": round(per_doc, 1),
                          "others_lowercase": low, "others_capitalized": cap, "kept": keep})
            if keep:
                alias_rows.append({"company_id": cid, "alias": w, "kind": "company", "context_only": False,
                                   "source": f"word of the SEC name; {per_doc:.0f} uses per 10-K; other companies' "
                                             f"10-Ks: lowercase {low}, capitalized {cap}"})
    pd.DataFrame(stats).to_csv(P / "full_mask_name_words.csv", index=False)
    al = pd.DataFrame(alias_rows).drop_duplicates(["company_id", "alias", "kind"])
    al.to_csv(P / "full_mask_names.csv", index=False)

    names = ceo_full_names(P, sig)
    print(f"aliases: {al.kind.value_counts().to_dict()}, tickers context-only: {int(al[al.kind.eq('ticker')].context_only.sum())}")
    print(f"signature names: {len(sig)} on {sig.accession.nunique()} of {len(kx)} 10-Ks")
    print(f"CEO full names: {names.source.value_counts().to_dict()}")


def ceo_full_names(P, sig):
    """CEO full names per term -> full_ceo_names.csv (sig: every "/s/" name on each 10-K, full_signers_10k.csv)."""
    from src.build_labels import apply_signer_fixes     # hand-checked signers (src/ceo_signer_fixes.csv)
    terms = pd.read_csv(P / "full_ceo_terms.csv")
    rs = apply_signer_fixes(pd.read_csv(P / "full_row_signers.csv"), "tenk_date", "name")
    cs = apply_signer_fixes(pd.read_csv(P / "full_ceo_signers.csv"), "filed", "signer")
    dc = pd.read_csv(P / "full_departure_classifications.csv")
    pool = defaultdict(Counter)       # (company, surname letters) -> Counter of full names
    for cid, n in list(zip(rs.company_id, rs.name)) + list(zip(cs.company_id, cs.signer)) + \
            list(zip(sig.company_id, sig.name)):
        if isinstance(n, str) and len(n.split()) > 1:
            n = n.title() if n.isupper() else n
            pool[(cid, letters(surname(n)))][n] += 1
    for cid, n in list(zip(dc.company_id, dc.departing_ceo)) + list(zip(dc.company_id, dc.successor)):
        if isinstance(n, str) and len(n.split()) > 1:
            pool[(cid, letters(surname(n)))][n] += 0.5      # 8-K names count less than signatures
    out = []
    for t in terms.itertuples():
        c = pool.get((t.company_id, letters(t.who))) or pool.get((t.company_id, letters(surname(str(t.name)))))
        if c:
            full, src = c.most_common(1)[0][0], "10-K signatures / departure 8-Ks"
        elif isinstance(t.name, str) and len(t.name.split()) > 1:
            full, src = t.name, "CEO terms table"
        else:
            full, src = str(t.name).title(), "surname only (no full name found)"
        out.append({"term_id": t.term_id, "company_id": t.company_id, "who": t.who, "full_name": full, "source": src})
    names = pd.DataFrame(out)
    names.to_csv(P / "full_ceo_names.csv", index=False)
    return names


if __name__ == "__main__":
    main()
