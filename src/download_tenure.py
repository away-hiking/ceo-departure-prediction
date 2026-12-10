"""Download earlier 10-Ks, one at a time going back, until a different CEO signs (option A).

Dates CEO tenure only; these 10-Ks are never rows. Saved in raw/filings_tenure/<company_id>/.
The signer is read by code from the signature page (no AI). If two filings in a row can't be
read, the search stops and the company is flagged, not guessed.
Writes processed/tenure_lookback.csv (every 10-K read, with the signer found).

Full run (--source full, default; Dec 3, 2026): the CEO who signed each company key's first row is followed back
through every earlier 10-K (10-K, 10-K405, 10-KT; no amendments) filed under the key's SEC IDs while they applied
(src.download_plan.key_ids: the first ID is open at the start). 10-Ks already downloaded (rows, "10-K prior") are
reused from the manifest; others go to raw/filings_tenure/<company key>/. Text is read through the text cache.
Same stop rules as the trial. Where the start isn't found (first signer unreadable, two unreadable in a row, or
the oldest 10-K reached with the same signer), the first-row proxy's "CEO since" year is read (text pattern, no
AI) and the start is flagged; with no year either, tenure is "at least" (Project_Plan.md, Module 3).
Writes processed/full_tenure_lookback.csv (every 10-K read) and processed/full_tenure_start.csv (one per key).

Usage: .venv/Scripts/python.exe -m src.download_tenure --run full --companies K1067983 K18230 [--rate 9]
       .venv/Scripts/python.exe -m src.download_tenure --run full --source trial --companies C0001 C0019
"""
import argparse
import re
import time
import warnings

import pandas as pd
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

from src import edgar
from src.download_filings import main_doc, save, stats
from src.paths import run_paths

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
TITLE = re.compile(r"(?i)(?:chief|principal) executive officer")
# Letters include accented ones and the replacement character (Moderna: "St�phane Bancel", Dec 3).
L = "A-Za-zÀ-ÖØ-öø-ÿ�"
NAME = re.compile(r"/s/\s*([A-ZÀ-Þ][" + L + r".,'’ \-]{3,40})")
# Some filings have no "/s/": the name then follows "By:" or is printed in parentheses.
PRINTED = re.compile(r"(?:By:\s*|\(|\*\s*|\d{4}\s)([A-Z][" + L + r".'’ \-]{3,40})")
# Last resort (Dec 3): a Title Case name printed just before the title, no "/s/" (NextEra: "Lewis Hay, III
# Chairman and Chief Executive Officer"). Used only when the two patterns above find nothing.
TITLED = re.compile(r"([A-Z][a-z" + L[6:] + r"']+(?: [A-Z]\.)*(?: [A-Z][a-z" + L[6:] + r"'\-]+)+"
                    r"(?:,? (?:Jr\.|Sr\.|III|II|IV))?)[ ,]+(?:(?:Chairman|President|Vice|of|the|Board|and|Director)"
                    r"[ ,]+)*$")
STOP = {"PRESIDENT", "CHAIRMAN", "CHAIR", "CHIEF", "PRINCIPAL", "VICE", "DIRECTOR", "AND", "TITLE", "EXECUTIVE",
        "OFFICER", "NAME", "THE", "BOARD", "DATE", "DATED", "TRUSTEE", "FORMER", "ACTING", "INTERIM"}
# A signature followed by its date ("/s/ W. CRAIG JELINEK October 19, 2012", Costco): cut at the month (Dec 3).
STOP |= {"JANUARY", "FEBRUARY", "MARCH", "APRIL", "MAY", "JUNE", "JULY", "AUGUST", "SEPTEMBER", "OCTOBER",
         "NOVEMBER", "DECEMBER"}
# Words that follow a name in the signature block: "Steven E. Bernstein By", "Aneel Bhusri Co-Chief..." (Dec 3).
STOP |= {"BY", "CO"}
SUFFIX = {"JR", "SR", "II", "III", "IV", "PH.D", "PHD", "M.D", "MD", "ESQ", "CPA"}


def text_of(path):
    soup = BeautifulSoup(path.read_bytes(), "lxml")
    return re.sub(r"\s+", " ", soup.get_text(" "))


def tidy(block):
    """Undo small-capital spacing in signatures: "/ S / R OBERT A. I GER" -> "/s/ ROBERT A. IGER"."""
    if re.search(r"/ ?[Ss] ?/ ?[A-Z] [A-Z]{2,}", block):
        block = re.sub(r"\b([A-Z]) ([A-Z]{2,})\b", r"\1\2", block)
    return re.sub(r"/ ?[Ss] ?/", "/s/", block)


def surname(name):
    words = [w.strip(".,").upper() for w in re.split(r"[ ]", name) if w.strip(".,")]
    words = [w for w in words if w not in SUFFIX]
    # Drop trailing letters and marks: "KRAEMER , J R ." (spaced Jr.), "Dekker s", "LEONARD -" (Dec 3).
    while words and len(re.sub(r"[^A-ZÀ-Þ�]", "", words[-1])) <= 1:
        words.pop()
    return words[-1] if words else ""


def ceo_signer(text, title=TITLE, full=False):
    """(surname, context) of whoever signed as chief executive officer, or (None, context).
    full=True returns the whole signed name instead of the surname."""
    starts = [m.start() for m in re.finditer(
        r"SIGNATURES?\b|(?i:pursuant to the requirements of section 13|registrant has duly caused)", text)]
    # Signed names first, front to back (a filing with several registrants lists the parent first);
    # printed names only if none is found, back to front.
    for pattern, order in ((NAME, starts), (PRINTED, starts[::-1]), (TITLED, starts)):
        for s in order:
            block = tidy(text[s:s + 9000])
            for m in title.finditer(block):
                sigs = list(pattern.finditer(block[max(0, m.start() - 220):m.start()]))
                if not sigs:
                    continue
                words = sigs[-1].group(1).split()
                # Cut at a title, a rule of dashes, or the printed name repeating the signed one.
                first = words[0].strip(".,").upper()
                for i, w in enumerate(words[1:], 1):
                    u = w.strip(".,").upper()
                    if u == first or u.split("-")[0] in STOP or w.startswith("--"):
                        words = words[:i]
                        break
                name = " ".join(words)
                if surname(name) in STOP | {""}:   # a title read as a name ("/s/ Director"): try the next match
                    continue
                return (name if full else surname(name)), block[max(0, m.start() - 110):m.end()]
    return None, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--source", choices=["full", "trial"], default="full")
    ap.add_argument("--companies", nargs="+", required=True, help="company keys, or 'all' (full only)")
    ap.add_argument("--rate", type=float, default=5, help="max requests per second (under the SEC's 10)")
    ap.add_argument("--max-minutes", type=float, help="full only: stop after the current company once this much "
                                                       "time has passed; the next run carries on")
    ap.add_argument("--redo", action="store_true", help="full only: with 'all', also redo keys already done")
    args = ap.parse_args()
    if not 0 < args.rate < 10:
        raise SystemExit("--rate must stay under the SEC's 10 requests per second")
    edgar.MIN_SECONDS_BETWEEN_REQUESTS = 1 / args.rate
    p = run_paths(args.run)
    if args.source == "full":
        return full_main(p, args.companies, args.max_minutes, args.redo)
    trial_main(p, args)


TENK_FORMS = ["10-K", "10-K405", "10-KT"]
MONTH = r"(?:january|february|march|april|may|june|july|august|september|october|november|december)"
CEO = r"(?:chief executive officer|\bCEO\b)"
SINCE = [re.compile(CEO + r"[^.;]{0,120}?\bsince\s+(?:" + MONTH + r"\s+(?:\d{1,2},\s+)?)?((?:19|20)\d\d)", re.I),
         re.compile(r"\b(?:became|appointed|named|elected)\b[^.;]{0,60}" + CEO + r"[^.;]{0,40}?\bin\s+(?:" + MONTH
                    + r"\s+)?((?:19|20)\d\d)", re.I),
         re.compile(CEO + r"\s*\(?\s*((?:19|20)\d\d)\s*[-–]\s*(?:present|current|date)", re.I)]


def given(name):
    """Given names other than initials: "Gary W. Rollins" -> {"GARY"}."""
    words = [w.strip(".,").upper() for w in name.split()]
    return {w for w in words[:-1] if len(w) > 1 and w not in SUFFIX}


def same_person(a, b):
    """Same surname, and not two different given names (Gary vs. Randall Rollins, Dec 3). Initials only: same."""
    if surname(a) != surname(b):
        return False
    ga, gb = given(a), given(b)
    return not (ga and gb and not ga & gb)


def proxy_since(text, who, year):
    """Most frequent "CEO since <year>" (or similar) within 600 characters after the CEO's surname, or None."""
    yrs = [int(y) for x in re.finditer(re.escape(who), text, re.I)
           for pat in SINCE for y in pat.findall(text[x.start():x.end() + 600]) if int(y) <= year]
    return max(set(yrs), key=yrs.count) if yrs else None


def full_main(p, companies, max_minutes=None, redo=False):
    from src.download_plan import key_ids
    from src.text_cache import cached_text
    edgar.set_cache_dir(p.raw_edgar)
    rows = pd.read_csv(p.processed / "full_rows.csv", parse_dates=["tenk_date"])
    m = pd.read_csv(p.processed / "full_filings_manifest.csv", dtype=str)
    m = m[m.status.eq("ok") & m.part.eq("main")]
    have = dict(zip(m.accession, m.file))
    trial = p.processed / "tenure_lookback.csv"   # the trial's earlier 10-Ks (raw/filings_tenure/C00xx/): reused
    if trial.exists():
        t = pd.read_csv(trial).dropna(subset=["file"])
        have.update({a: f for a, f in zip(t.accession, t.file) if a not in have and (p.root / f).exists()})
    ids = pd.read_csv(p.processed / "sec_id_dates.csv", parse_dates=["start", "end"]).dropna(subset=["cik"])
    ids = key_ids(ids.assign(cik=ids.cik.astype(int)))
    keys = sorted(rows.company_id.unique()) if companies == ["all"] else companies
    look_path, start_path = p.processed / "full_tenure_lookback.csv", p.processed / "full_tenure_start.csv"
    old_look = pd.read_csv(look_path) if look_path.exists() else pd.DataFrame(columns=["company_id"])
    old_start = pd.read_csv(start_path) if start_path.exists() else pd.DataFrame(columns=["company_id"])
    if companies == ["all"] and not redo:
        keys = [k for k in keys if k not in set(old_start.company_id)]
    t0 = time.time()
    look, starts = [], []
    for i, key in enumerate(keys):
        if max_minutes and time.time() - t0 > max_minutes * 60:
            print(f"time limit reached: stopped before company {i + 1} of {len(keys)}; run again to continue")
            break
        first = rows[rows.company_id.eq(key)].sort_values("tenk_date").iloc[0]
        tk = pd.concat([edgar.get_filings(cik).loc[lambda f: f.form.isin(TENK_FORMS)
                                                   & (f.filingDate >= lo) & (f.filingDate <= hi)]
                        for cik, lo, hi in ids[key]])
        tk = tk[tk.filingDate <= first.tenk_date].drop_duplicates("accessionNumber")
        tk = tk.sort_values("filingDate", ascending=False)
        target, unread, result, signed, other = None, 0, "reached the oldest 10-K: start not found", None, None
        for r in tk.itertuples():
            if r.accessionNumber in have:
                f, size, src = have[r.accessionNumber], 1, "manifest"
            else:
                url, dest, _, _ = main_doc(r, p.root / "raw" / "filings_tenure" / key)
                size, src = save(url, dest), "downloaded"
                f = dest.relative_to(p.root).as_posix()
            full, ctx = ceo_signer(cached_text(p.root, f), full=True) if size else (None, "")
            who = surname(full) if full else None
            look.append({"company_id": key, "filed": r.filingDate.date(), "form": r.form, "cik": r.cik,
                         "accession": r.accessionNumber, "signer": full, "context": ctx[:300], "source": src,
                         "file": f if size else None})
            if target is None:
                if who is None:
                    result = "first row's signer unreadable"
                    break
                target, target_full, signed = who, full, r.filingDate
            elif who is None:
                unread += 1
                if unread == 2:
                    result = "two unreadable 10-Ks in a row"
                    break
                continue
            # A different person: another surname (unless the CEO's surname is in the signature context, i.e. a
            # misread), or the same surname with a different given name (Gary vs. Randall Rollins).
            elif not same_person(full, target_full) and (who == target or target not in ctx.upper().replace(" ", "")):
                result, other = "found", r.filingDate
                break
            else:
                signed = r.filingDate
            unread = 0
        s = {"company_id": key, "first_row": first.tenk_date.date(), "ceo": target, "result": result,
             "last_other_signed": other.date() if other is not None else None,
             "first_signed": signed.date() if signed is not None else None,
             "tenks_read": sum(o["company_id"] == key for o in look)}
        if result == "found":
            s["start"] = (other + (signed - other) / 2).date()
            s["start_basis"] = "midpoint of 10-K signatures"
        else:
            pr = m[m.company_id.eq(key) & m.kind.eq("Proxy") & m.form.isin(["DEF 14A", "DEFC14A"])
                   & (pd.to_datetime(m.filed) <= first.tenk_date)].sort_values("filed")
            yr = proxy_since(cached_text(p.root, pr.file.iloc[-1]), target, first.tenk_date.year) \
                if len(pr) and target else None
            s["proxy_since"] = yr
            if yr:
                s["start"], s["start_basis"] = f"{yr}-07-01", "proxy 'CEO since' year (flagged; mid-year)"
            else:
                s["start"] = s["first_signed"]
                s["start_basis"] = "at least: earliest 10-K signed (flagged)" if signed is not None else \
                    "unknown (flagged)"
        starts.append(s)
        print(f"[{i + 1}/{len(keys)}] {key} {target} | {result} | start {s.get('start')} | "
              f"{s['tenks_read']} 10-Ks | {stats['requests']} requests, {time.time() - t0:.0f} s", flush=True)
    new_look, new_start = pd.DataFrame(look), pd.DataFrame(starts)
    pd.concat([old_look[~old_look.company_id.isin(new_start.company_id)], new_look]).to_csv(look_path, index=False)
    pd.concat([old_start[~old_start.company_id.isin(new_start.company_id)], new_start]).to_csv(start_path,
                                                                                                index=False)
    print(new_start.drop(columns=["first_row"]).to_string(index=False))
    print(stats)


def trial_main(p, args):
    plan =pd.read_csv(p.processed / "download_plan.csv", parse_dates=["filingDate"])
    rows = pd.read_csv(p.processed / "trial_rows.csv", parse_dates=["tenk_date"])
    out = []
    for cid in args.companies:
        g = plan[plan.company_id.eq(cid)]
        first = rows[rows.company_id.eq(cid)].tenk_date.min()
        core = g[g.kind.eq("10-K") & (g.filingDate <= first)].sort_values("filingDate", ascending=False)
        back = g[g.group.eq("tenure")].sort_values("filingDate", ascending=False)
        target, unread, result = None, 0, "reached the oldest filing: start not found"
        for r in pd.concat([core, back]).itertuples():
            sub = "filings_tenure" if r.group == "tenure" else "filings"
            url, dest, _, _ = main_doc(r, p.root / "raw" / sub / cid)
            size = save(url, dest)
            who, ctx = ceo_signer(text_of(dest)) if size else (None, "")
            out.append({"company_id": cid, "filed": str(r.filingDate)[:10], "group": r.group,
                        "accession": r.accessionNumber, "signer": who, "context": ctx,
                        "bytes": size, "file": dest.relative_to(p.root).as_posix()})
            if target is None:
                if who is None:
                    result = "first row's signer unreadable"
                    break
                target = who
            elif who is None:
                unread += 1
                if unread == 2:
                    result = "two unreadable filings in a row: check by hand"
                    break
                continue
            elif who != target and target not in ctx.upper().replace(" ", ""):
                result = f"different signer: {who}"
                break
            unread = 0
        n = sum(o["company_id"] == cid and o["group"] == "tenure" for o in out)
        print(cid, target, "|", result, "|", n, "earlier 10-Ks")
    new = pd.DataFrame(out)
    path = p.processed / "tenure_lookback.csv"
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[~old.company_id.isin(args.companies)], new])
    new.to_csv(path, index=False)
    print(new[new.company_id.isin(args.companies)][
        ["company_id", "filed", "group", "signer", "bytes", "context"]].to_string())
    print(stats)


if __name__ == "__main__":
    main()
