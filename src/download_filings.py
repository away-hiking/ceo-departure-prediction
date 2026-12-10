"""Download the filings listed in processed/download_plan.csv, for chosen companies.

Main filings go to raw/filings/<company_id>/, XBRL data to raw/xbrl/. Earlier 10-Ks (tenure) are
handled by src/download_tenure.py. Exhibits: 10-K -> Exhibit 13; 8-K 2.02 -> first Exhibit 99;
8-K 5.02 -> every Exhibit 99. Other filings: main document only.

At most --rate requests per second (default 5; must be under the SEC's 10), one at a time. Stops if the SEC refuses a request (403 or 429). Files already on
disk are skipped, so a stopped run can simply be started again.

Full run (default --source full): processed/full_download_plan.csv, core group, folders by company key; see
full_main(). Trial: --source trial.

Usage: .venv/Scripts/python.exe -m src.download_filings --run full --companies K1001039 K23082   (or: all)
Batches: --companies all --max-minutes 60, run repeatedly until it reports 0 to go.
"""
import argparse
import re
import time
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup

from src import edgar
from src.paths import PROJECT_ROOT, run_paths

edgar.MIN_SECONDS_BETWEEN_REQUESTS = 0.2
stats = {"requests": 0, "bytes": 0}
ERRORS = set()   # URLs that still failed after the retries (server errors, timeouts): recorded, not fatal


def fetch(url):
    """GET with retries for temporary failures; None if not found; stop if the SEC refuses."""
    for attempt in range(4):
        try:
            stats["requests"] += 1
            return edgar._get(url).content
        except requests.HTTPError as e:
            code = e.response.status_code
            if code == 404:
                return None
            if code in (403, 429):
                raise SystemExit(f"SEC refused the request ({code}). Stopping: {url}")
            if attempt == 3:
                raise
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 3:
                raise
        time.sleep(5 * (attempt + 1))


def save(url, dest):
    """Download to dest unless already there; a partial file is never left under its final name."""
    if dest.exists():
        return dest.stat().st_size
    try:
        content = fetch(url)
    except (requests.HTTPError, requests.ConnectionError, requests.Timeout) as e:
        # Persistent server error (e.g. one page answering 504 on every try, batch 4, Dec 1): record it and go on;
        # the company stays "not done", so the next run tries again. Refusals (403/429) still stop the run.
        print(f"  error, skipped: {url} ({str(e)[:60]})", flush=True)
        ERRORS.add(url)
        return None
    if not content:
        return None
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    tmp.write_bytes(content)
    tmp.replace(dest)
    stats["bytes"] += len(content)
    return len(content)


def main_doc(r, folder):
    """(url, destination) of a filing's main document; old filings exist only as one text file."""
    base = f"https://www.sec.gov/Archives/edgar/data/{r.cik}/{r.accessionNumber.replace('-', '')}/"
    stem = f"{str(r.filingDate)[:10]}_{r.form.replace('/', '-').replace(' ', '')}_{r.accessionNumber}"
    if not isinstance(r.primaryDocument, str) or not r.primaryDocument:
        return base + r.accessionNumber + ".txt", folder / f"{stem}.txt", base, stem
    ext = r.primaryDocument.rsplit(".", 1)[-1].lower()
    return base + r.primaryDocument, folder / f"{stem}.{ext}", base, stem


def exhibits(base, accession, cache):
    """[(type, url)] of every document in a filing, from its index page."""
    path = cache / f"{accession}-index.htm"
    save(base + accession + "-index.htm", path)
    if not path.exists():
        return None
    out = []
    for tr in BeautifulSoup(path.read_bytes(), "html.parser").select("table.tableFile tr"):
        td = tr.find_all("td")
        a = td[2].find("a") if len(td) >= 4 else None
        if a and a.get("href"):
            href = a["href"].replace("/ix?doc=", "")
            out.append((td[3].get_text(strip=True).upper(), urljoin("https://www.sec.gov", href)))
    return out


def wanted(kind, docs):
    if kind == "10-K":
        return [d for d in docs if re.match(r"EX-13(\.|$)", d[0])]
    ex = [d for d in docs if re.match(r"EX-99(\.|$)", d[0])
          and d[1].lower().endswith((".htm", ".html", ".txt"))]
    return ex[:1] if kind == "8-K 2.02" else ex


def download(p, plan, record):
    """Main document plus wanted exhibits for each planned filing, into raw/filings/<company_id>/."""
    for r in plan.itertuples():
        folder = p.raw_filings / r.company_id
        url, dest, base, stem = main_doc(r, folder)
        record(r, "main", url, dest, save(url, dest))
        # The SEC's item list sometimes omits 9.01 (exhibits), so also look in the document itself.
        has_ex = "9.01" in str(r.items) or (
            r.kind in ("8-K 2.02", "8-K 5.02") and dest.exists()
            and re.search(rb"(?i)exhibit|99\.0?1", dest.read_bytes()) is not None)
        tenk = r.kind in ("10-K", "10-K prior")
        if tenk or (r.kind in ("8-K 2.02", "8-K 5.02") and has_ex):
            docs = exhibits(base, r.accessionNumber, p.root / "raw" / "filing_indexes")
            if docs is None:
                record(r, "index page", base + r.accessionNumber + "-index.htm", folder / stem, None)
                continue
            for i, (typ, u) in enumerate(wanted("10-K" if tenk else r.kind, docs)):
                ext = u.rsplit(".", 1)[-1].lower()
                d = folder / f"{stem}_{typ.replace('.', '-')}_{i + 1}.{ext}"
                record(r, typ, u, d, save(u, d))


def xbrl(p, cid, ciks, log):
    for cik in ciks:
        url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json"
        d = p.root / "raw" / "xbrl" / f"CIK{int(cik):010d}.json"
        size = save(url, d)
        log.append({"company_id": cid, "kind": "XBRL", "form": "XBRL", "part": "main",
                    "url": url, "file": d.relative_to(p.root).as_posix(), "bytes": size,
                    "status": "ok" if size else "not found", "source": "downloaded"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--source", choices=["full", "trial"], default="full")
    ap.add_argument("--companies", nargs="+", required=True, help="company IDs, or 'all' (full only)")
    ap.add_argument("--rate", type=float, default=5, help="max requests per second (SEC cap 10; trial used 5)")
    ap.add_argument("--max-minutes", type=float, help="full only: stop after the current company once this much "
                                                       "time has passed (batches); the next run carries on")
    ap.add_argument("--redo", action="store_true", help="full only: also rerun companies already done")
    args = ap.parse_args()
    if not 0 < args.rate < 10:
        raise SystemExit("--rate must stay under the SEC's 10 requests per second")
    edgar.MIN_SECONDS_BETWEEN_REQUESTS = 1 / args.rate
    p = run_paths(args.run)
    if args.source == "trial":
        return trial_main(p, args.companies)
    full_main(p, args.companies, args.max_minutes, args.redo)


def full_main(p, companies, max_minutes=None, redo=False):
    """Full run (Dec 1, 2026): processed/full_download_plan.csv, core group only (user decision: other-item 8-Ks
    dropped). Folders by company key. Filings the trial already downloaded are not fetched again: the manifest
    points at the trial's files (raw/filings/C00xx/), so nothing under raw/ is copied or moved. XBRL for every SEC
    ID of the company key (sec_id_dates.csv). The manifest, processed/full_filings_manifest.csv, is saved after
    each company, so a stopped run loses nothing and can simply be started again.
    Batches (user decision, Dec 1): with --max-minutes, the run stops after the company in progress once that much
    time has passed. A company counts as done when the manifest has every one of its planned filings with status
    ok and no part with status "error" (a page still failing after the retries: recorded, and the run goes on); done companies are skipped (unless --redo), so each run picks up where the last one stopped. A company cut
    off mid-way is not in the manifest and is redone; its files already on disk are not fetched again."""
    plan = pd.read_csv(p.processed / "full_download_plan.csv", parse_dates=["filingDate"])
    plan = plan[plan.group.eq("core")]
    if companies != ["all"]:
        plan = plan[plan.company_id.isin(companies)]
    ids = pd.read_csv(p.processed / "sec_id_dates.csv").dropna(subset=["cik"])
    trial = pd.read_csv(p.processed / "filings_manifest.csv")
    trial = trial[trial.kind.ne("XBRL") & trial.status.eq("ok")]
    have = set(trial.accession)
    path = p.processed / "full_filings_manifest.csv"
    start = time.monotonic()
    order = list(dict.fromkeys(plan.company_id))
    if path.exists() and not redo:
        prev = pd.read_csv(path)
        ok = prev[prev.part.eq("main") & prev.status.eq("ok")].groupby("company_id").accession.apply(set)
        need = plan.groupby("company_id").accessionNumber.apply(set)
        err = set(prev[prev.status.eq("error")].company_id)
        done = {c for c in order if c in ok.index and need[c] <= ok[c] and c not in err}
        order = [c for c in order if c not in done]
        print(f"{len(done)} companies already done; {len(order)} to go", flush=True)
    for n, cid in enumerate(order, 1):
        if max_minutes and (time.monotonic() - start) / 60 >= max_minutes:
            print(f"Time limit reached: stopped before company {n} of {len(order)}; run again to continue.")
            break
        g = plan[plan.company_id.eq(cid)]
        log = []

        def record(r, part, url, dest, size):
            log.append({"company_id": r.company_id, "kind": r.kind, "form": r.form,
                        "filed": str(r.filingDate)[:10], "accession": r.accessionNumber, "part": part,
                        "url": url, "file": dest.relative_to(p.root).as_posix(),
                        "bytes": size, "source": "downloaded",
                        "status": "ok" if size else ("error" if url in ERRORS else "not found")})

        reuse = g[g.accessionNumber.isin(have)]
        old = trial[trial.accession.isin(reuse.accessionNumber)].drop(columns="kind").merge(
            reuse[["accessionNumber", "kind"]], left_on="accession", right_on="accessionNumber")
        log += old.drop(columns="accessionNumber").assign(company_id=cid, source="trial").to_dict("records")
        download(p, g[~g.accessionNumber.isin(have)], record)
        xbrl(p, cid, sorted({int(c) for c in ids[ids.company_key.eq(cid)].cik}), log)
        new = pd.DataFrame(log)
        if path.exists():
            prev = pd.read_csv(path)
            new = pd.concat([prev[prev.company_id.ne(cid)], new])
        new.to_csv(path, index=False)
        mins = (time.monotonic() - start) / 60
        print(f"[{n}/{len(order)}] {cid}: {len(g)} filings ({len(reuse)} from trial) | total "
              f"{stats['requests']} requests, {stats['bytes'] / 1e6:.0f} MB, {mins:.1f} min, "
              f"{stats['requests'] / max(mins * 60, 1):.1f} req/s", flush=True)


def trial_main(p, companies):
    """Trial version (Nov 25), kept as run: processed/download_plan.csv and src/company_ids.csv."""
    plan = pd.read_csv(p.processed / "download_plan.csv", parse_dates=["filingDate"])
    plan = plan[plan.company_id.isin(companies) & plan.group.ne("tenure")]
    ids = pd.read_csv(PROJECT_ROOT / "src" / "company_ids.csv", dtype=str, keep_default_na=False)
    start, log = time.monotonic(), []

    def record(r, part, url, dest, size):
        log.append({"company_id": r.company_id, "kind": r.kind, "form": r.form,
                    "filed": str(r.filingDate)[:10], "accession": r.accessionNumber, "part": part,
                    "url": url, "file": dest.relative_to(p.root).as_posix(),
                    "bytes": size, "status": "ok" if size else "not found"})

    download(p, plan, record)
    for cid in companies:
        xbrl(p, cid, ids[ids.company_id.eq(cid) & ids.kind.eq("sec_id")].value, log)
    new = pd.DataFrame(log)
    path = p.processed / "filings_manifest.csv"
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[~old.company_id.isin(companies)], new])
    new.to_csv(path, index=False)
    print(f"{stats['requests']} requests, {stats['bytes'] / 1e6:.1f} MB, "
          f"{(time.monotonic() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
