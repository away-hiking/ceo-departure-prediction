"""Module 6: assemble what Claude reads to write each narrative (offline; no API call).

Plan (Project_Plan.md, Module 6): about 200 words (bottom line, what raises the risk, what lowers it,
what to watch). Code picks the top factors; Claude explains them from the supplied filings with citations;
code checks quotes and numbers (src/write_narratives.py).

Factor choice (code, not Claude): for the AI-augmented model, each feature's contribution to the row's
log-odds = weight per SD x the row's standardized value, i.e. its push relative to an average training
company. The 3 largest positive and 3 largest negative contributions are passed on, however small
(each carries a strength label); no cutoff, so the structure does not depend on one model's scale.
Values that were median-filled (blank in our data) are never passed as factors (Module 5, decision 2),
and neither is persistence_no_info (it partly measures extraction gaps).

Model explained (user decision, Dec 1):
  today's rows (open, 2026): the app fit, retrained on labeled years 2012-2025
    (processed/model_results/app_models.json). These are the only narratives the app shows.
  historical rows (the 10 fact-check cases): the test fit, trained on 2012-2019 only
    (processed/model_results/results.json), so their probabilities are out of sample. Used only for the
    narrative check (Project_Plan.md, Module 6), never shown in the app.

Rows: --today (the open 2026 rows; real names, unmasked sources), --historical (10 labeled test-year rows,
5 departures and 5 stays, seed 1710, one per company; masked), or --rows C0002:2026 ...

Sources: the three Module 4 inputs per row (A 10-K sections, B earnings releases, C governance), masked for
historical rows (processed/ai_inputs/) and unmasked for today's rows (processed/ai_inputs_unmasked/, built
by `src.ai_inputs --unmasked --rows ...`).

Writes processed/narrative_inputs/<company_id>_<year>.txt and processed/narrative_rows.csv.
Usage: .venv/Scripts/python.exe -m src.narrative_inputs --run full --today --historical

Full run (--source full, the default; Dec 6): rows from train_models.load_full with the full model's columns
(columns_full); today's rows get the hand-checked input fixes (src/app_input_fixes.csv, as in the app stage,
including the corrected CEO's full name); the app fit (C from full_model_results/app_models.json) explains today's
rows and the test fit (C from full_model_results/results.json) the historical ones. Sources from
full_ai_inputs[_unmasked]/, AI reasons from full_ai_features_raw.csv, data notes from full_baseline_flags.csv
(by accession). Missing-value flags (*_missing) and persistence_no_info are never cited as factors: they describe
gaps in our data, not the company. Writes full_narrative_inputs/ and full_narrative_rows.csv.
"""
import argparse
import json
import re

import numpy as np
import pandas as pd

import src.train_models as T
from src.paths import run_paths

SEED = 1710
MIN_PUSH = 0.0           # any nonzero push qualifies; see docstring
TOP_N = 3
NOT_CITED = {"persistence_no_info"}
FULL = True              # set from --source
AI_COLS = []             # the explained model's columns (columns_full or columns_trial), set in main()


HAND_FIXED = set()       # (accession, feature) corrected in src/app_input_fixes.csv; their old data notes don't apply


def not_cited(f):
    return f in NOT_CITED or f.endswith("_missing")

pct = lambda v: f"{v * 100:+.1f}%"
FEATURES = {   # label, formatter for the raw value, where the value comes from
    "tenure_years": ("CEO tenure", lambda v: f"{v:.1f} years", "CEO terms table (10-K signatures and 8-Ks)"),
    "ceo_age": ("CEO age", lambda v: f"{v:.0f}", "latest proxy statement before the 10-K"),
    "total_revenue": ("Total revenue, latest fiscal year", lambda v: f"${v / 1e9:,.1f} billion", "10-K XBRL data"),
    "revenue_growth_1y": ("Revenue growth, 1 year", pct, "10-K XBRL data"),
    "revenue_cagr_2y": ("Revenue growth, 2-year annual rate", pct, "10-K XBRL data"),
    "net_margin_change_pp": ("Change in net margin vs. prior year", lambda v: f"{v:+.1f} percentage points",
                             "10-K XBRL data"),
    "ebitda_margin_change_pp": ("Change in EBITDA margin vs. prior year", lambda v: f"{v:+.1f} percentage points",
                                "10-K XBRL data"),
    "net_debt_to_ebitda": ("Net debt / EBITDA", lambda v: f"{v:.1f}x", "10-K XBRL data"),
    "goodwill_writedown": ("Goodwill write-down in the year", lambda v: f"${v / 1e9:,.2f} billion" if v else "none",
                           "10-K XBRL data"),
    "market_value_change_1y": ("Change in public-float market value since the prior 10-K", pct,
                               "10-K cover pages"),
    "say_on_pay_pct": ("Say-on-pay support at the last annual meeting", lambda v: f"{v:.1f}%",
                       "8-K Item 5.07 vote results"),
    "risk_len_change_pct": ("Change in length of the risk-factor section", pct, "10-K Item 1A"),
    "net_loss": ("Net loss in the latest year", lambda v: "yes" if v else "no", "10-K XBRL data"),
    "exec_departures_n": ("8-Ks reporting other executive departures, past 12 months", lambda v: f"{v:.0f}",
                          "8-K Item 5.02"),
    "director_departures_n": ("8-Ks reporting director departures, past 12 months", lambda v: f"{v:.0f}",
                              "8-K Item 5.02"),
    "schedule_13d": ("New Schedule 13D about the company, past 12 months", lambda v: "yes" if v else "no",
                     "Schedule 13D filings"),
    "proxy_fight_dfan14a": ("Proxy materials filed by someone other than management, past 12 months",
                            lambda v: "yes" if v else "no", "DFAN14A filings"),
    "kw_guidance_cut_n": ("Keyword count: guidance-cut wording in earnings releases", lambda v: f"{v:.0f}",
                          "8-K Item 2.02 releases"),
    "kw_successor_n": ("Keyword count: successor wording", lambda v: f"{v:.0f}", "8-Ks and proxy"),
    "kw_pressure_n": ("Keyword count: shareholder-pressure wording", lambda v: f"{v:.0f}", "8-Ks"),
    "ebitda_not_meaningful": ("Net debt / EBITDA not meaningful (negative EBITDA or financial firm)",
                              lambda v: "yes" if v else "no", "10-K XBRL data"),
    "new_risks": ("AI reading: substantively new risks (0-3)", None, "10-K risk factors"),
    "guidance_cut": ("AI reading: guidance cut (0-2)", None, "earnings releases"),
    "ceo_tone": ("AI reading: CEO tone in earnings releases (-2 to +2)", None, "earnings releases"),
    "strategic_upheaval": ("AI reading: strategic upheaval (0-3)", None, "10-K MD&A and 8-Ks"),
    "successor_signals": ("AI reading: successor signals (0-2)", None, "8-Ks and proxy"),
    "shareholder_pressure": ("AI reading: shareholder pressure (0-2)", None, "8-Ks and Schedule 13Ds"),
    "problem_persistence": ("AI reading: problem persistence (0-3)", None, "10-K MD&A"),
    "no_guidance": ("No financial outlook given in earnings releases", lambda v: "yes" if v else "no",
                    "earnings releases"),
    "blame_outside": ("AI reading: poor results blamed on outside factors", lambda v: "yes" if v else "no",
                      "earnings releases"),
    "blame_mixed_or_owned": ("AI reading: poor results owned (fully or partly) by management",
                             lambda v: "yes" if v else "no", "earnings releases"),
    "blame_mixed": ("AI reading: poor results blamed partly on management, partly on outside factors",
                    lambda v: "yes" if v else "no", "earnings releases"),
    "blame_owned": ("AI reading: poor results owned by management", lambda v: "yes" if v else "no",
                    "earnings releases"),
}
YES_NO = {"net_loss", "schedule_13d", "proxy_fight_dfan14a", "ebitda_not_meaningful", "no_guidance",
          "blame_outside", "blame_mixed_or_owned", "blame_mixed", "blame_owned"}
AI_REASON_FEATURE = {"no_guidance": "guidance_cut", "blame_outside": "blame_attribution",
                     "blame_mixed_or_owned": "blame_attribution", "blame_mixed": "blame_attribution",
                     "blame_owned": "blame_attribution"}


def strength(c):
    a = abs(c)
    return "strong" if a >= 0.2 else "moderate" if a >= 0.08 else "slight"


def fitted(d, which, P):
    lab = d[d.status.eq("labeled")].copy()
    lab["label"] = lab.label.astype(int)
    res = P / ("full_model_results" if FULL else "model_results")
    if which == "app":
        train = lab[lab.year.between(2012, 2025)]
        C = json.loads((res / "app_models.json").read_text())["models"]["ai"]["C"]
    else:
        train = lab[lab.year.isin(T.TRAIN_YEARS)]
        C = json.loads((res / "results.json").read_text())["chosen_C"]["ai"]
    prep, m = T.fit_model(train, AI_COLS, C)
    return prep, m, float(train.label.mean()), len(train), int(train.label.sum())


def historical_rows(d):
    """10 labeled test-year rows: 5 departures, 5 stays, one per company, seed 1710."""
    lab = d[d.status.eq("labeled") & d.year.isin(T.TEST_YEARS)]
    out, used = [], set()
    for label in (1, 0):
        g = lab[lab.label.eq(label)].sample(frac=1, random_state=SEED)
        n = 0
        for r in g.itertuples():
            if r.company_id in used or n == 5:
                continue
            out.append((r.company_id, r.year))
            used.add(r.company_id)
            n += 1
    return out


def mask_date(date, fy_end):
    y = pd.Timestamp(date).year - pd.Timestamp(fy_end).year
    return f"[FY{y:+d}]".replace("+0", "") + pd.Timestamp(date).strftime("-%m-%d")


def build(r, contrib, weights, prep, m, base_rate, ntrain, ndep, which, raw_ai, flags, P, masked):
    p_row = float(m.predict_proba(prep.transform(pd.DataFrame([r[AI_COLS]])))[0, 1])
    c = contrib.drop(labels=[k for k in contrib.index if not_cited(k) or pd.isna(r[k])], errors="ignore")
    up = c[c > MIN_PUSH].sort_values(ascending=False).head(TOP_N)
    down = c[c < -MIN_PUSH].sort_values().head(TOP_N)
    fy = r.fiscal_year_end
    tenk = mask_date(r.tenk_date, fy) if masked else r.tenk_date
    name = "[Company]" if masked else r.company
    folder = P / (("full_" if FULL else "") + ("ai_inputs" if masked else "ai_inputs_unmasked"))
    src = {k: (folder / f"{r.company_id}_{r.year}_{k}.txt").read_text(encoding="utf-8") for k in "ABC"}
    head = re.search(r"CEO on the annual report's filing date: (.+?)\. Fiscal year", src["A"])
    fixed = getattr(r, "ceo_name", None)
    if not masked and isinstance(fixed, str) and fixed:      # CEO corrected by hand (src/app_input_fixes.csv)
        if head:                                             # every section header names the CEO
            old = f"CEO on the annual report's filing date: {head.group(1)}."
            src = {k: v.replace(old, f"CEO on the annual report's filing date: {fixed}.") for k, v in src.items()}
        ceo = fixed
    else:
        ceo = "[CEO]" if masked else (head.group(1) if head else str(r.ceo).title())   # header keeps "D'Amaro"

    def raw_value(f):
        if f in ("total_revenue", "goodwill_writedown"):
            return np.expm1(r[f])                       # load() logged these
        return r[f]

    def line(f, cval):
        label, fmt, src = FEATURES[f]
        if fmt is None:
            v = r[f]
            val = f"{v:.0f}" if pd.notna(v) else "no information"
        else:
            val = fmt(raw_value(f))
        w = weights[f]
        direction = "higher" if w > 0 else "lower"
        pattern = (f"In the model, 'yes' goes with a {direction} estimate" if f in YES_NO
                   else f"In the model, higher values go with a {direction} estimate")
        side = "above" if (cval > 0) == (w > 0) else "below"     # sign of the standardized value
        s = (f"- {label}: {val}, {side} the training average. Push on this company: {strength(cval)} "
             f"({cval:+.2f} log-odds vs. an average company). {pattern}. Source: {src}.")
        fl = flags.get((r.accession, f) if FULL else (r.company_id, r.year, f))
        if (r.accession, f) in HAND_FIXED:
            fl = "checked by hand against the company's filings"
        if fl:
            if masked:   # data notes can carry dates (e.g. "from proxy filed 2023-04-06")
                base = pd.Timestamp(fy).year
                fl = re.sub(r"\b(?:19|20)\d\d\b",
                            lambda x: "[FY]" if int(x.group()) == base else f"[FY{int(x.group()) - base:+d}]", str(fl))
            s += f" Data note: {fl}."
        aif = AI_REASON_FEATURE.get(f, f)
        a = raw_ai.get((r.company_id, r.year, aif))
        if a is not None:
            s += f" AI reader's reason: {a}"
        return s

    facts = [
        f"Company: {name}. CEO on the 10-K date: {ceo}. 10-K filing date (prediction date): {tenk}.",
        f"Estimated probability that a departure of this CEO is announced within 12 months: {p_row * 100:.0f}%.",
        f"Average rate in the model's training data: {base_rate * 100:.0f}% ({ndep} departures in {ntrain} "
        f"company-years). Model: logistic regression on {N_BASE} baseline and {len(AI_COLS) - N_BASE} AI-derived inputs "
        f"({'trained on 2012-2025' if which == 'app' else 'trained on 2012-2019'}).",
        "",
        "FACTORS THAT RAISE THE ESTIMATE (largest first):",
        *([line(f, v) for f, v in up.items()] or ["- none above the threshold"]),
        "",
        "FACTORS THAT LOWER THE ESTIMATE (largest first):",
        *([line(f, v) for f, v in down.items()] or ["- none above the threshold"]),
    ]
    text = ("=== FACTS TABLE (from our data; cite as FACTS TABLE) ===\n" + "\n".join(facts) + "\n\n"
            "=== SOURCE GROUP A: ANNUAL REPORT (10-K) SECTIONS AND DEAL/RESTRUCTURING 8-Ks ===\n" + src["A"] + "\n\n"
            "=== SOURCE GROUP B: EARNINGS RELEASES (8-K Item 2.02) ===\n" + src["B"] + "\n\n"
            "=== SOURCE GROUP C: GOVERNANCE (8-K Item 5.02, Schedule 13D, shareholder pressure, proxy) ===\n"
            + src["C"])
    meta = {"company_id": r.company_id, "company": r.company, "year": r.year, "tenk_date": r.tenk_date,
            "status": r.status, "label": r.label, "masked": masked, "explain": which, "p_ai": round(p_row, 4),
            "base_rate": round(base_rate, 4), "factors_up": "; ".join(f"{f} {v:+.3f}" for f, v in up.items()),
            "factors_down": "; ".join(f"{f} {v:+.3f}" for f, v in down.items()), "chars": len(text)}
    return text, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--today", action="store_true")
    ap.add_argument("--historical", action="store_true")
    ap.add_argument("--rows", nargs="*", default=[])
    ap.add_argument("--source", choices=["full", "trial"], default="full")
    a = ap.parse_args()
    global FULL, AI_COLS, N_BASE
    FULL = a.source == "full"
    P = run_paths(a.run).processed
    pre = "full_" if FULL else ""
    if FULL:
        d = T.load_full(P)
        lab = d[d.status.eq("labeled")]
        base, groups, _ = T.columns_full(d, lab[lab.year.isin(T.TRAIN_YEARS)], lab[lab.year.isin(T.TEST_YEARS)], P)
        AI_COLS, N_BASE = base + sum(groups.values(), []), len(base)
        op = d.status.eq("open")
        d["ceo_name"] = None
        d = pd.concat([d[~op], T.apply_input_fixes(d[op])]).sort_index()
        fx = pd.read_csv(T.Path(T.__file__).parent / "app_input_fixes.csv", dtype=str)
        HAND_FIXED.update(zip(fx.accession, fx.feature))
        HAND_FIXED.update((x, "tenure_years") for x in fx[fx.feature.eq("ceo")].accession)
    else:
        d = T.load_trial(P)
        base, groups, _ = T.columns_trial()
        AI_COLS, N_BASE = base + sum(groups.values(), []), len(base)
    keys = [tuple(x.split(":")) for x in a.rows]
    keys = [(c, int(y)) for c, y in keys]
    if a.today:
        keys += [(r.company_id, r.year) for r in d[d.status.eq("open")].itertuples()]
    if a.historical:
        keys += historical_rows(d)
    fits = {w: fitted(d, w, P) for w in ("app", "test")}
    raw = pd.read_csv(P / f"{pre}ai_features_raw.csv")
    raw = raw[raw.model.eq("haiku") & raw.variant.eq("masked") & raw.status.eq("ok")]
    raw_ai = {(x.company_id, x.year, x.feature): x.reason for x in raw.itertuples()}
    fl = pd.read_csv(P / f"{pre}baseline_flags.csv", dtype={"accession": str})
    flags = {((x.accession, x.feature) if FULL else (x.company_id, x.year, x.feature)): x.note for x in fl.itertuples()
             if not str(x.note).startswith("0: no goodwill")}
    out = P / f"{pre}narrative_inputs"
    out.mkdir(exist_ok=True)
    metas = []
    for cid, yr in keys:
        r = d[(d.company_id == cid) & (d.year == yr)].sort_values("tenk_date").iloc[-1]   # a double-filing year: the later 10-K
        masked = r.status != "open"         # historical rows masked; today's rows use real names
        which = "app" if r.status == "open" else "test"
        prep, m, base_rate, ntrain, ndep = fits[which]
        z = prep.transform(pd.DataFrame([r[AI_COLS]])).iloc[0]
        contrib = z * m.coef_[0]
        text, meta = build(r, contrib, dict(zip(AI_COLS, m.coef_[0])), prep, m, base_rate, ntrain, ndep,
                           which, raw_ai, flags, P, masked)
        (out / f"{cid}_{yr}.txt").write_text(text, encoding="utf-8")
        metas.append(meta)
    md = pd.DataFrame(metas)
    f = P / f"{pre}narrative_rows.csv"
    if f.exists():
        old = pd.read_csv(f)
        md = pd.concat([old[~(old.company_id + "_" + old.year.astype(str)).isin(
            set(md.company_id + "_" + md.year.astype(str)))], md])
    md.to_csv(f, index=False)
    print(pd.DataFrame(metas)[["company", "year", "status", "label", "p_ai", "factors_up", "factors_down",
                               "chars"]].to_string(index=False))


if __name__ == "__main__":
    main()
