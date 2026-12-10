"""Module 5: baseline vs. baseline + AI logistic regressions, trained 2012-2019 and tested 2021-2025.

Decisions: Project_Log.md, Module 5 (user, Nov 29) and Project_Plan.md, Module 5 (full-run changes 1-7).
  - Rows: status "labeled"; train = filing years 2012-2019, test = 2021-2025 (2020 is the gap). Open rows are
    today's predictions (app stage only).
  - Preprocessing, fitted on training rows only: log of dollar amounts; clip continuous features at the training
    1st/99th percentiles (binary, count and AI-score columns are never clipped); training-median fill; standardize.
  - L2 logistic regression, no class weights; C chosen by leave-one-year-out CV on training years (pooled log loss);
    each model tuned separately; a warning if the chosen C is at the edge of the grid.
  - Main test: AUC(AI) - AUC(baseline), 95% company-level paired bootstrap range (2,000 draws), DeLong alongside.
    All of the range above zero = AI helped; all below = AI hurt; otherwise unclear.
  - Secondary: AI without successor signals (with the pre-set reading), test without 2021-2022, refit without rows
    that had filled values, dropped merger rows counted as stays; drop-one-AI-feature models (exploratory).
  - Calibration: equal-count groups, Brier and log loss against a constant prediction of the training rate;
    unshifted, plus a version shifted so the average prediction on 2017-2019 matches their departure rate.

Full run (--source full, the default; Dec 6):
  - Inputs: full_company_years.csv, full_baseline_features.csv, full_ai_features.csv, joined on the 10-K accession.
  - Drop limits: features marked "drop" in full_feature_limits.csv (src/feature_limits.py: say-on-pay, restatement)
    and in ai_confirm_result.csv if present (the outside-AI confirmation was skipped: user decision, Dec 6).
  - Zeros that mean "not found" are blank: total revenue of exactly 0, a market-value change of exactly 0.
  - "no_information" (user, Dec 6: an answer, not a blank): guidance cut and problem persistence -> 0 plus a flag;
    the other AI scores -> training median, no flag (Nov 29, decision 4).
  - Count rule (decisions 2, 4, 5): a flag or category gets its own column only with at least 20 training rows and
    10 test rows. Applies to missing-value flags of continuous baseline features, the two "no information" flags,
    and "owned" blame (else merged with "mixed").
  - Outputs in processed/full_model_results/ (the trial's stay in model_results/).

Stages, so the test set is looked at once:
  --stage train     tuning and training-set diagnostics only (no test labels touched)
  --stage evaluate  the one test evaluation; refuses to run twice unless --force-retest
  --stage app       after evaluate: retrain on labeled 2012-2025 and score today's open rows

Usage: .venv/Scripts/python.exe -m src.train_models --run full --stage train
       .venv/Scripts/python.exe -m src.train_models --run full --source trial --stage train   (the trial's setup)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from src.paths import run_paths

SEED = 1710
TRAIN_YEARS, TEST_YEARS = range(2012, 2020), range(2021, 2026)
SHIFT_YEARS, APP_SHIFT_YEARS = range(2017, 2020), range(2023, 2026)
COUNT_TRAIN, COUNT_TEST = 20, 10
SETTINGS = {"trial": {"grid": np.logspace(-3, 2, 13), "groups": 4, "out": "model_results"},
            "full": {"grid": np.logspace(-5, 3, 17), "groups": 10, "out": "full_model_results"}}
GRID = SETTINGS["full"]["grid"]

BASE_CONT = ["tenure_years", "ceo_age", "total_revenue", "revenue_growth_1y", "revenue_cagr_2y",
             "net_margin_change_pp", "ebitda_margin_change_pp", "net_debt_to_ebitda", "goodwill_writedown",
             "market_value_change_1y", "say_on_pay_pct", "risk_len_change_pct"]
BASE_OTHER = ["net_loss", "restatement_8k", "exec_departures_n", "director_departures_n", "schedule_13d",
              "proxy_fight_dfan14a", "kw_guidance_cut_n", "kw_successor_n", "kw_pressure_n", "ebitda_not_meaningful"]
LOGGED = ["total_revenue", "goodwill_writedown"]
AI_FEATURES = ["new_risks", "strategic_upheaval", "problem_persistence", "guidance_cut", "ceo_tone",
               "blame_attribution", "successor_signals", "shareholder_pressure"]
AI_SCORES = [f for f in AI_FEATURES if f != "blame_attribution"]
NI_FLAG = {"guidance_cut": "no_guidance", "problem_persistence": "persistence_no_info"}


# ---------------------------------------------------------------- data
def as_of_ages(d, fl, P):
    """CEO age for the model, using only 10-Ks filed up to each row's own 10-K date (user, Dec 6, option A).

    full_baseline_features.csv reconciles each CEO term's ages using all its years, later ones included. Which rows
    that fills depends on whether the CEO stayed (2012-2019: filled rows 1.8% departures, rows left blank 17.8%), which
    breaks the rule that model inputs use only what was public on the prediction date. Here each 10-K's own reading is
    restored (fills undone, replaced readings put back from the flag notes), rows get the same CEO term as in the
    baseline build, and the same reconciliation (2+ readings, half within 2 years of the median birth year; fill a
    blank, replace a reading more than 2 years off) uses only that term's readings filed on or before the row's date.
    The app and narratives keep the baseline file's ages (stated as facts, not used as predictors)."""
    ages = d.ceo_age.copy()
    a = fl[fl.feature.eq("ceo_age")]
    filled = set(a[a.note.str.startswith("filled from this CEO term", na=False)].accession)
    ages[d.accession.isin(filled)] = np.nan
    rep = a.note.str.extract(r"^reading ([\d.]+) replaced by the term")[0].dropna()
    orig = dict(zip(a.loc[rep.index, "accession"], rep.astype(float)))
    ages = pd.Series(np.where(d.accession.isin(orig), d.accession.map(orig), ages), index=d.index)
    terms = pd.read_csv(P / "full_ceo_terms.csv")
    terms["s"], terms["e"] = pd.to_datetime(terms.start), pd.to_datetime(terms.end)
    day = pd.to_datetime(d.tenk_date)
    term = pd.Series(None, index=d.index, dtype=object)
    for cid, g in d.groupby("company_id"):
        ct = terms[terms.company_id.eq(cid)]
        for i in g.index:
            cover = ct[(ct.s.isna() | (ct.s <= day[i])) & (ct.e.isna() | (ct.e > day[i]))]
            perm = cover[cover.role.eq("permanent")]
            t = perm.iloc[-1] if len(perm) else (cover.iloc[-1] if len(cover) else None)
            term[i] = None if t is None else t.term_id
    yr = day.dt.year + (day.dt.day_of_year - 1) / 365.25
    birth = yr - ages
    out = ages.copy()
    n_fill = n_fix = 0
    for _, idx in term.dropna().groupby(term.dropna()).groups.items():
        for i in idx:
            b = birth[[j for j in idx if day[j] <= day[i]]].dropna()
            if len(b) < 2:
                continue
            med = b.median()
            if (b.sub(med).abs() <= 2).mean() < 0.5:
                continue
            if pd.isna(birth[i]):
                out[i], n_fill = round(yr[i] - med, 1), n_fill + 1
            elif abs(birth[i] - med) > 2:
                out[i], n_fix = round(yr[i] - med, 1), n_fix + 1
    print(f"ages as of each 10-K date: {len(filled)} later-filing fills undone, {len(orig)} readings restored; "
          f"{n_fix} corrected and {n_fill} filled from earlier readings only")
    return out


def load_full(P):
    cy = pd.read_csv(P / "full_company_years.csv", dtype={"accession": str})
    b = pd.read_csv(P / "full_baseline_features.csv", dtype={"accession": str}).drop(
        columns=["company_id", "company", "year", "tenk_date", "status", "label"])
    a = pd.read_csv(P / "full_ai_features.csv", dtype={"accession": str}).drop(
        columns=["company_id", "year", "tenk_date", "status"], errors="ignore")
    d = cy.merge(b, on="accession", how="left", validate="1:1").merge(a, on="accession", how="left", validate="1:1")
    d["ai_missing"] = d.ai_missing.fillna(1).astype(int)      # dropped rows were never scored
    fl = pd.read_csv(P / "full_baseline_flags.csv", dtype={"accession": str})
    nm = fl[(fl.feature == "net_debt_to_ebitda") & fl.note.str.contains("EBITDA missing or negative|financial firm",
                                                                        na=False)]
    d["ebitda_not_meaningful"] = d.accession.isin(set(nm.accession)).astype(int)
    d["ceo_age"] = as_of_ages(d, fl, P)
    d.loc[d.total_revenue.eq(0), "total_revenue"] = np.nan                      # "revenue not found"
    d.loc[d.market_value_change_1y.eq(0), "market_value_change_1y"] = np.nan    # extraction misses
    for c in LOGGED:
        d[c] = np.log1p(d[c].clip(lower=0))
    for f, flag in NI_FLAG.items():          # user, Dec 6: "no information" is an answer -> 0 plus a flag
        d[flag] = np.where(d.ai_missing.eq(1), np.nan, (d[f] == "no_information").astype(float))
        d[f] = d[f].replace("no_information", "0")
    for c in AI_SCORES:
        d[c] = pd.to_numeric(d[c].replace("no_information", np.nan))
    for k in ["outside", "mixed", "owned"]:
        d[f"blame_{k}"] = np.where(d.ai_missing.eq(1), np.nan, (d.blame_attribution == k).astype(float))
    d["blame_mixed_or_owned"] = np.where(d.ai_missing.eq(1), np.nan,
                                         d.blame_attribution.isin(["mixed", "owned"]).astype(float))
    d["label"] = pd.to_numeric(d.label, errors="coerce").astype("Int64")
    d["merger_drop"] = d.status.eq("dropped") & d.reason.astype(str).str.startswith("M&A exit")
    return d


def load_trial(P):
    cy = pd.read_csv(P / "company_years.csv")
    b = pd.read_csv(P / "baseline_features.csv").drop(columns=["label", "status", "company", "tenk_date"])
    a = pd.read_csv(P / "ai_features.csv")
    fl = pd.read_csv(P / "baseline_flags.csv")
    nm = fl[(fl.feature == "net_debt_to_ebitda") & fl.note.str.contains("EBITDA missing or negative|financial firm")]
    d = cy[cy.status.isin(["labeled", "open"])].merge(b, on=["company_id", "year"]).merge(a, on=["company_id", "year"])
    d["ebitda_not_meaningful"] = d.set_index(["company_id", "year"]).index.isin(
        nm.set_index(["company_id", "year"]).index).astype(int)
    for c in LOGGED:
        d[c] = np.log1p(d[c].clip(lower=0))
    d["no_guidance"] = (d.guidance_cut == "no_information").astype(int)
    d["guidance_cut"] = d.guidance_cut.replace("no_information", "0")
    d["persistence_no_info"] = (d.problem_persistence == "no_information").astype(int)
    for c in AI_SCORES:
        d[c] = pd.to_numeric(d[c].replace("no_information", np.nan))
    d["blame_outside"] = (d.blame_attribution == "outside").astype(int)
    d["blame_mixed_or_owned"] = d.blame_attribution.isin(["mixed", "owned"]).astype(int)
    d["label"] = d.label.astype("Int64")
    d["merger_drop"] = False
    return d


def columns_trial():
    base = [c for c in BASE_CONT + BASE_OTHER if c != "restatement_8k"]
    groups = {f: [f] for f in AI_SCORES}
    groups["guidance_cut"].append("no_guidance")
    groups["problem_persistence"].append("persistence_no_info")
    groups["blame_attribution"] = ["blame_outside", "blame_mixed_or_owned"]
    return base, groups, []


def columns_full(d, train, test, P):
    """Model columns after the drop limits and the count rule. Returns baseline columns, AI feature -> columns, and
    notes on every choice. Uses feature values only (never labels)."""
    notes = []
    lim = pd.read_csv(P / "full_feature_limits.csv")
    dropped = set(lim[lim["drop"]].feature)
    notes.append(f"drop limits (full_feature_limits.csv): {sorted(dropped)}")
    conf = P / "ai_confirm_result.csv"
    if conf.exists():
        c = pd.read_csv(conf)
        cd = set(c[c["drop"]].feature)
        notes.append(f"outside-AI confirmation drops: {sorted(cd) or 'none'}")
        dropped |= cd
    else:
        notes.append("outside-AI confirmation skipped (user decision, Dec 6, for time): third drop limit not applied")
    base = [c for c in BASE_CONT + BASE_OTHER if c not in dropped]
    # Missing-value flags for continuous baseline features (count rule). Net debt / EBITDA blanks already covered
    # by ebitda_not_meaningful don't count as missing.
    for c in [c for c in BASE_CONT if c in base]:
        covered = d.ebitda_not_meaningful.eq(1) if c == "net_debt_to_ebitda" else pd.Series(False, index=d.index)
        miss = d[c].isna() & ~covered
        d[f"{c}_missing"] = miss.astype(int)
        n_tr, n_te = int(miss[train.index].sum()), int(miss[test.index].sum())
        if n_tr >= COUNT_TRAIN and n_te >= COUNT_TEST:
            base.append(f"{c}_missing")
            notes.append(f"{c}_missing flag: {n_tr} train / {n_te} test blanks")
        elif n_tr or n_te:
            notes.append(f"{c}: {n_tr} train / {n_te} test blanks, median fill without a flag (count rule)")
    groups = {}
    for f in [f for f in AI_FEATURES if f not in dropped]:
        if f == "blame_attribution":
            n_tr = int((d.blame_owned[train.index] == 1).sum())
            n_te = int((d.blame_owned[test.index] == 1).sum())
            if n_tr >= COUNT_TRAIN and n_te >= COUNT_TEST:
                groups[f] = ["blame_outside", "blame_mixed", "blame_owned"]
            else:
                groups[f] = ["blame_outside", "blame_mixed_or_owned"]
            notes.append(f"blame 'owned': {n_tr} train / {n_te} test rows -> columns {groups[f]}")
            continue
        groups[f] = [f]
        if f in NI_FLAG:
            flag = NI_FLAG[f]
            n_tr, n_te = int((d[flag][train.index] == 1).sum()), int((d[flag][test.index] == 1).sum())
            if n_tr >= COUNT_TRAIN and n_te >= COUNT_TEST:
                groups[f].append(flag)
            notes.append(f"{flag}: {n_tr} train / {n_te} test rows -> "
                         f"{'own column' if flag in groups[f] else 'no column (count rule)'}")
    return base, groups, notes


# ---------------------------------------------------------------- models
class Prep:
    """Clip (continuous only), median-fill and standardize, all fitted on the rows passed to fit()."""

    def fit(self, X):
        cont = [c for c in X.columns if c in BASE_CONT]
        self.lo, self.hi = X[cont].quantile(0.01), X[cont].quantile(0.99)
        Z = self._clip(X)
        self.med = Z.median()
        Z = Z.fillna(self.med)
        self.mu, self.sd = Z.mean(), Z.std(ddof=0).replace(0, 1)
        return self

    def _clip(self, X):
        Z = X.copy()
        for c in self.lo.index:
            Z[c] = Z[c].clip(self.lo[c], self.hi[c])
        return Z

    def transform(self, X):
        return (self._clip(X).fillna(self.med) - self.mu) / self.sd


def fit_model(train, cols, C):
    prep = Prep().fit(train[cols])
    m = LogisticRegression(C=C, max_iter=10000).fit(prep.transform(train[cols]), train.label.astype(int))
    return prep, m


def predict(prep, m, rows, cols):
    return m.predict_proba(prep.transform(rows[cols]))[:, 1]


def tune(train, cols, years):
    """Leave-one-year-out CV over the given years. C chosen on pooled out-of-fold log loss; also reports AUC per
    held-out year and its average (plan change 2), and the same log loss and Brier for a constant prediction of
    each fold's training rate (change 3)."""
    y = train.label.astype(int)
    const = pd.Series(index=train.index, dtype=float)
    for yr in years:
        ho = train.year == yr
        const[ho] = y[~ho].mean()
    out = []
    for C in GRID:
        oof = pd.Series(index=train.index, dtype=float)
        for yr in years:
            ho = train.year == yr
            if not ho.any():
                continue
            prep, m = fit_model(train[~ho], cols, C)
            oof[ho] = predict(prep, m, train[ho], cols)
        per_year = [roc_auc_score(y[train.year == yr], oof[train.year == yr]) for yr in years
                    if y[train.year == yr].nunique() == 2]
        out.append({"C": C, "log_loss": log_loss(y, oof), "brier": brier_score_loss(y, oof),
                    "auc_year_mean": float(np.mean(per_year)), "auc_year_min": float(np.min(per_year)),
                    "auc_year_max": float(np.max(per_year)), "auc_pooled": roc_auc_score(y, oof),
                    "const_log_loss": log_loss(y, const), "const_brier": brier_score_loss(y, const)})
    cv = pd.DataFrame(out)
    C = cv.loc[cv.log_loss.idxmin(), "C"]
    return cv, C


def edge(C):
    return bool(np.isclose(C, GRID[0]) or np.isclose(C, GRID[-1]))


def rate_shift(p, y):
    """Logit shift so the average prediction equals the observed rate (plan change 4; AUC unchanged)."""
    z, target = logit(np.clip(p, 1e-9, 1 - 1e-9)), float(np.mean(y))
    return brentq(lambda s: expit(z + s).mean() - target, -20, 20)


def shifted(p, s):
    return expit(logit(np.clip(p, 1e-9, 1 - 1e-9)) + s)


def delong(y, p1, p2):
    """DeLong test for two correlated AUCs (rows treated as independent). Returns diff, se, 95% range, p."""
    y = np.asarray(y)
    pos, neg = y == 1, y == 0

    def comps(p):
        x, z = p[pos], p[neg]
        order = np.sort(z)
        v10 = (np.searchsorted(order, x, "left") + np.searchsorted(order, x, "right")) / (2 * len(z))
        order = np.sort(x)
        v01 = 1 - (np.searchsorted(order, z, "left") + np.searchsorted(order, z, "right")) / (2 * len(x))
        return v10.mean(), v10, v01

    a1, v10a, v01a = comps(np.asarray(p1))
    a2, v10b, v01b = comps(np.asarray(p2))
    s10 = np.cov(np.vstack([v10a, v10b]))
    s01 = np.cov(np.vstack([v01a, v01b]))
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / pos.sum() + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / neg.sum()
    se = np.sqrt(var)
    diff = a2 - a1
    return {"diff": diff, "se": se, "lo": diff - 1.96 * se, "hi": diff + 1.96 * se,
            "p": 2 * (1 - stats.norm.cdf(abs(diff) / se)) if se > 0 else np.nan}


def company_bootstrap(t, pa, pb, n=2000):
    """95% range for AUC(b) - AUC(a), resampling whole companies."""
    rng = np.random.default_rng(SEED)
    comp = t.company_id.values
    ids = np.unique(comp)
    idx = {c: np.where(comp == c)[0] for c in ids}
    y = t.label.astype(int).values
    diffs = []
    for _ in range(n):
        rows = np.concatenate([idx[c] for c in rng.choice(ids, len(ids), replace=True)])
        if y[rows].min() == y[rows].max():
            continue
        diffs.append(roc_auc_score(y[rows], pb[rows]) - roc_auc_score(y[rows], pa[rows]))
    diffs = np.array(diffs)
    return {"lo": float(np.percentile(diffs, 2.5)), "hi": float(np.percentile(diffs, 97.5)),
            "draws_used": int(len(diffs)), "share_above_zero": float((diffs > 0).mean())}


def calibration(y, p, groups):
    q = pd.qcut(pd.Series(p).rank(method="first"), groups, labels=False)
    g = pd.DataFrame({"y": y, "p": p, "g": q.values}).groupby("g").agg(n=("y", "size"), mean_pred=("p", "mean"),
                                                                       observed=("y", "mean"))
    return g.reset_index()


def scores(y, p, train_rate):
    y = np.asarray(y).astype(int)
    c = np.full(len(y), train_rate)
    return {"auc": roc_auc_score(y, p), "log_loss": log_loss(y, p), "brier": brier_score_loss(y, p),
            "mean_pred": float(np.mean(p)), "observed": float(y.mean()),
            "const_log_loss": log_loss(y, c), "const_brier": brier_score_loss(y, c)}


def successor_reading(gain, part, rng):
    """Plan change 7: the pre-set reading of the successor check."""
    a = gain > 0 and part > gain / 2
    b = rng["lo"] > 0
    share = part / gain if gain != 0 else None
    text = {(True, True): "Most of the gain depends on successor signals, the feature most exposed to hindsight; it "
                          "can't be separated from hindsight.",
            (False, True): f"Part of the gain ({share:.0%}) depends on successor signals; the rest doesn't."
            if share is not None else "The successor part is clearly above zero, but there is no gain to share.",
            (True, False): "Most of the gain appears to depend on successor signals, but that part isn't clearly "
                           "different from zero; hindsight can't be ruled out.",
            (False, False): "The gain doesn't rest specifically on successor signals."}[(a, b)]
    return {"gain": gain, "successor_part": part, "share": share, "A_share_over_half": a, "B_range_above_zero": b,
            "reading": text + " (The check can't tell hindsight from a genuinely useful feature.)"}


# ---------------------------------------------------------------- stages
TEXT_FIXES = {"ceo", "ceo_name"}     # ceo_name: the full name narratives use when the CEO itself was corrected


def apply_input_fixes(rows):
    """Hand-checked values for today's rows (src/app_input_fixes.csv, one line per value with its filing evidence).
    Used by the app stage and by src/narrative_inputs.py; training and test rows are never changed."""
    rows = rows.copy()
    fx = pd.read_csv(Path(__file__).parent / "app_input_fixes.csv", dtype={"accession": str, "value": str})
    applied = 0
    for x in fx.itertuples():
        i = rows.index[rows.accession.eq(x.accession)]
        if not len(i):
            continue
        rows.loc[i, x.feature] = x.value if x.feature in TEXT_FIXES else float(x.value)
        if f"{x.feature}_missing" in rows:
            rows.loc[i, f"{x.feature}_missing"] = 0     # a filled blank (e.g. Caterpillar's age) is no longer missing
        applied += 1
    print(f"input fixes applied: {applied} of {len(fx)} values, {rows.accession.isin(fx.accession).sum()} rows")
    return rows


def app_models(d, P, specs, out, groups_n):
    """After the one test evaluation: retrain on every labeled filing year 2012-2025 (gap year included) with the
    same preprocessing and tuning, then score the open rows. The shift is fitted on 2023-2025; the app shows the
    shifted probability only if the shifted version beat the unshifted one on test-year Brier score."""
    lab = d[d.status.eq("labeled") & d.year.between(2012, 2025)].copy()
    openr = d[d.status.eq("open")].copy()
    # User, Dec 6: hand-checked inputs for today's rows where the reader took a relative's age, a page number or a
    # former CEO (src/app_input_fixes.csv: one line per value, each quoting its filing). Today's predictions only;
    # training and test rows are unchanged.
    openr = apply_input_fixes(openr)
    # Key inputs for the app's "what the model saw" panel (Dec 6): raw values, plus which were estimated or
    # checked by hand. The app reads this file only; it fits nothing.
    fx = pd.read_csv(Path(__file__).parent / "app_input_fixes.csv", dtype=str)
    keep = ["company_id", "year", "tenk_date", "accession", "ceo", "ceo_name", "ceo_age", "tenure_years",
            "tenure_start_estimated", "total_revenue", "revenue_growth_1y", "net_margin_change_pp",
            "market_value_change_1y", "net_loss", "goodwill_writedown", "schedule_13d", "proxy_fight_dfan14a",
            "exec_departures_n", "ai_missing"]
    inp = openr[[c for c in keep if c in openr]].copy()
    for c in LOGGED:
        inp[c] = np.expm1(inp[c])
    inp["hand_checked"] = inp.accession.map(fx.groupby("accession").feature.apply(
        lambda s: ", ".join(sorted(set(s) - {"ceo_name"})))).fillna("")
    inp.to_csv(out / "app_inputs.csv", index=False)
    res = json.loads((out / "results.json").read_text(encoding="utf-8")) if (out / "results.json").exists() else {}
    print(f"app training rows {len(lab)} / {int(lab.label.sum())} departures; open rows {len(openr)}")
    pred = openr[["company_id", "company", "year", "tenk_date"]].copy()
    info = {}
    for name in ["baseline", "ai"]:
        cols = specs[name]
        cv, C = tune(lab, cols, range(2012, 2026))
        prep, m = fit_model(lab, cols, C)
        p = predict(prep, m, openr, cols)
        recent = lab.year.isin(APP_SHIFT_YEARS)
        s = rate_shift(predict(prep, m, lab[recent], cols), lab.label[recent].astype(int))
        use_shift = bool(res.get("shift", {}).get(name, {}).get("shifted_beats_unshifted_brier", False))
        pred[f"p_{name}_unshifted"] = p
        pred[f"p_{name}_shifted"] = shifted(p, s)
        pred[f"p_{name}"] = pred[f"p_{name}_shifted"] if use_shift else p
        info[name] = {"C": float(C), "edge_of_grid": edge(C), "shift": float(s), "app_shows_shifted": use_shift}
        pd.DataFrame({"feature": cols, "weight_per_sd": m.coef_[0]}).to_csv(out / f"app_coefficients_{name}.csv",
                                                                             index=False)
    pred["note"] = "model retrained on labeled years 2012-2025 after the test evaluation"
    ann = d[d.status.eq("labeled") & (d.year >= 2026)][["company_id", "company", "year", "tenk_date"]].copy()
    ann["note"] = "departure already announced; no prediction shown"
    allp = pd.concat([pred, ann], ignore_index=True)
    allp.to_csv(out / "app_predictions.csv", index=False)
    (out / "app_models.json").write_text(json.dumps({"train_rows": int(len(lab)), "departures": int(lab.label.sum()),
                                                     "models": info}, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


def main():
    global GRID
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--source", choices=["full", "trial"], default="full")
    ap.add_argument("--stage", choices=["train", "evaluate", "app"], required=True)
    ap.add_argument("--force-retest", action="store_true", help="evaluate again although results exist (logged)")
    args = ap.parse_args()
    S = SETTINGS[args.source]
    GRID = S["grid"]
    P = run_paths(args.run).processed
    out = P / S["out"]
    out.mkdir(exist_ok=True)
    full = args.source == "full"
    d = load_full(P) if full else load_trial(P)
    lab = d[d.status.eq("labeled")].copy()
    train = lab[lab.year.isin(TRAIN_YEARS)].copy()
    test = lab[lab.year.isin(TEST_YEARS)].copy()
    base, groups, notes = columns_full(d, train, test, P) if full else columns_trial()
    for t in (lab, train, test):         # flags made by columns_full live on d
        for c in d.columns.difference(t.columns):
            t[c] = d.loc[t.index, c]
    ai_cols = base + sum(groups.values(), [])
    specs = {"baseline": base, "ai": ai_cols,
             "ai_no_successor": [c for c in ai_cols if c not in groups.get("successor_signals", [])]}
    drop_one = {f"ai_minus_{f}": [c for c in ai_cols if c not in cols] for f, cols in groups.items()}
    model_cols = [c for c in ai_cols if c in BASE_CONT + BASE_OTHER + AI_SCORES]
    for t in (train, test):
        t["filled"] = t[model_cols].isna().any(axis=1)

    print(f"source {args.source}: train {len(train)} rows / {int(train.label.sum())} departures "
          f"({train.label.mean():.1%}); test {len(test)} / {int(test.label.sum())}")
    for n in notes:
        print("  " + n)
    print(f"columns: baseline {len(base)}, AI model {len(ai_cols)}, AI without successor "
          f"{len(specs['ai_no_successor'])}; AI features: {list(groups)}")
    if args.stage == "app":
        return app_models(d, P, specs, out, S["groups"])

    models, cvs, chosen = {}, [], {}
    for name, cols in specs.items():
        cv, C = tune(train, cols, TRAIN_YEARS)
        cv["model"] = name
        cvs.append(cv)
        chosen[name] = float(C)
        models[name] = fit_model(train, cols, C)
        b = cv.loc[np.isclose(cv.C, C)].iloc[0]
        print(f"{name:16s} C={C:.3g}{'  (EDGE OF GRID)' if edge(C) else ''}  CV log loss {b.log_loss:.4f} "
              f"(constant {b.const_log_loss:.4f})  Brier {b.brier:.4f} (constant {b.const_brier:.4f})  "
              f"AUC per year: mean {b.auc_year_mean:.3f}, range {b.auc_year_min:.3f}-{b.auc_year_max:.3f}")
    pd.concat(cvs).to_csv(out / "cv_tuning.csv", index=False)

    coefs = pd.concat([pd.DataFrame({"model": n, "feature": specs[n], "weight_per_sd": models[n][1].coef_[0]})
                       for n in specs])
    coefs.to_csv(out / "coefficients.csv", index=False)
    print("\nlargest weights (per SD, trained 2012-2019):")
    for name in specs:
        c = coefs[coefs.model == name]
        c = c.reindex(c.weight_per_sd.abs().sort_values(ascending=False).index).head(10)
        print(f"  {name}: " + "; ".join(f"{f} {w:+.3f}" for f, w in zip(c.feature, c.weight_per_sd)))
    tr_rate = train.label.mean()
    shifts = {}
    recent = train.year.isin(SHIFT_YEARS)
    for name, cols in specs.items():
        shifts[name] = rate_shift(predict(*models[name], train[recent], cols), train.label[recent].astype(int))
    print(f"\nrate shift (logit) fitted on {SHIFT_YEARS.start}-{SHIFT_YEARS.stop - 1} training rows "
          f"({train.label[recent].mean():.1%} departures): " + ", ".join(f"{k} {v:+.3f}" for k, v in shifts.items()))

    if args.stage == "train":
        print("\nstage train: no test labels used.")
        return

    # ---------------- the one test evaluation ----------------
    if (out / "results.json").exists() and not args.force_retest:
        raise SystemExit("Test results already exist: the test set is looked at once. Use --force-retest only "
                         "with the user's approval, and log why.")
    # The outside-AI confirmation (third drop limit) was skipped by user decision (Dec 6, for time); columns_full
    # records that in the notes, which go into results.json.
    res = {"source": args.source, "chosen_C": chosen, "edge_of_grid": {k: edge(v) for k, v in chosen.items()},
           "columns": specs, "notes": notes,
           "train": {"rows": int(len(train)), "departures": int(train.label.sum())},
           "test": {"rows": int(len(test)), "departures": int(test.label.sum()),
                    "companies": int(test.company_id.nunique())}}
    preds = test[["company_id", "company", "year", "label"]].copy()
    for name, cols in specs.items():
        preds[name] = predict(*models[name], test, cols)
        preds[f"{name}_shifted"] = shifted(preds[name].values, shifts[name])
    y = preds.label.astype(int).values

    def compare(t, a, b):
        pa, pb = t[a].values, t[b].values
        yy = t.label.astype(int).values
        r = {"rows": int(len(t)), "departures": int(yy.sum()), "companies": int(t.company_id.nunique()),
             f"auc_{a}": roc_auc_score(yy, pa), f"auc_{b}": roc_auc_score(yy, pb)}
        r["auc_diff"] = r[f"auc_{b}"] - r[f"auc_{a}"]
        r["bootstrap_company"] = company_bootstrap(t, pa, pb)
        r["delong"] = delong(yy, pa, pb)
        rg = r["bootstrap_company"]
        r["reading"] = "helped" if rg["lo"] > 0 else ("hurt" if rg["hi"] < 0 else "unclear")
        return r

    res["scores"] = {n: scores(y, preds[n].values, tr_rate) for n in specs}
    res["main"] = compare(preds, "baseline", "ai")
    res["check_no_successor"] = compare(preds, "baseline", "ai_no_successor")
    res["check_ai_vs_no_successor"] = compare(preds, "ai_no_successor", "ai")
    res["successor_reading"] = successor_reading(res["main"]["auc_diff"], res["check_ai_vs_no_successor"]["auc_diff"],
                                                 res["check_ai_vs_no_successor"]["bootstrap_company"])
    res["side_without_2021_2022"] = compare(preds[preds.year >= 2023], "baseline", "ai")

    # Sensitivity: refit and test without rows that had any filled value
    tr2, te2 = train[~train.filled], test[~test.filled]
    p2 = te2[["company_id", "company", "year", "label"]].copy()
    for name in ["baseline", "ai"]:
        _, C = tune(tr2, specs[name], TRAIN_YEARS)
        p2[name] = predict(*fit_model(tr2, specs[name], C), te2, specs[name])
    res["sensitivity_no_filled_rows"] = {**compare(p2, "baseline", "ai"),
                                         "train_rows": int(len(tr2)), "train_departures": int(tr2.label.sum())}

    # Decision 11: dropped merger rows counted as stays (needs AI features for those rows for the AI model)
    if full:
        mg = d[d.merger_drop].copy()
        mg["label"] = 0
        mg["filled"] = mg[model_cols].isna().any(axis=1)
        tr3 = pd.concat([train, mg[mg.year.isin(TRAIN_YEARS)]])
        te3 = pd.concat([test, mg[mg.year.isin(TEST_YEARS)]])
        names = ["baseline", "ai"] if mg.ai_missing.eq(0).all() else ["baseline"]
        p3 = te3[["company_id", "company", "year", "label"]].copy()
        for name in names:
            _, C = tune(tr3, specs[name], TRAIN_YEARS)
            p3[name] = predict(*fit_model(tr3, specs[name], C), te3, specs[name])
        r = {"merger_rows_train": int(mg.year.isin(TRAIN_YEARS).sum()),
             "merger_rows_test": int(mg.year.isin(TEST_YEARS).sum())}
        if names == ["baseline", "ai"]:
            r.update(compare(p3, "baseline", "ai"))
        else:
            r.update({"auc_baseline": roc_auc_score(p3.label.astype(int), p3.baseline),
                      "note": "AI model not run: merger rows have no AI features (never scored)"})
        res["mergers_as_stays"] = r

    # Exploratory: drop one AI feature at a time
    res["drop_one_exploratory"] = {}
    for name, cols in drop_one.items():
        _, C = tune(train, cols, TRAIN_YEARS)
        preds[name] = predict(*fit_model(train, cols, C), test, cols)
        c = compare(preds, name, "ai")
        res["drop_one_exploratory"][name] = {"C": float(C), "auc": c[f"auc_{name}"],
                                             "ai_minus_this": c["auc_diff"], "range": c["bootstrap_company"]}
    preds.to_csv(out / "test_predictions.csv", index=False)

    # Calibration, unshifted and shifted (plan change 4)
    cal, res["shift"] = [], {}
    for name in specs:
        for kind, col in [("unshifted", name), ("shifted", f"{name}_shifted")]:
            g = calibration(y, preds[col].values, S["groups"])
            g["model"], g["version"] = name, kind
            cal.append(g)
        su, ss = scores(y, preds[name].values, tr_rate), scores(y, preds[f"{name}_shifted"].values, tr_rate)
        res["shift"][name] = {"logit_shift": float(shifts[name]), "brier_unshifted": su["brier"],
                              "brier_shifted": ss["brier"], "log_loss_unshifted": su["log_loss"],
                              "log_loss_shifted": ss["log_loss"], "mean_pred_shifted": ss["mean_pred"],
                              "shifted_beats_unshifted_brier": bool(ss["brier"] < su["brier"])}
    cal = pd.concat(cal)
    cal.to_csv(out / "calibration.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
    top = float(max(cal.mean_pred.max(), cal.observed.max())) * 1.1
    for ax, kind in zip(axes, ["unshifted", "shifted"]):
        ax.plot([0, top], [0, top], color="#999", lw=1, ls="--", label="perfect calibration")
        for name, color in [("baseline", "#4C72B0"), ("ai", "#DD8452")]:
            g = cal[(cal.model == name) & (cal.version == kind)]
            ax.plot(g.mean_pred, g.observed, marker="o", color=color, label=name)
        ax.set_xlabel(f"mean predicted probability ({S['groups']} equal-size groups)")
        ax.set_title(f"{kind}, test {TEST_YEARS.start}-{TEST_YEARS.stop - 1} ({len(test)} rows)")
        ax.legend(loc="upper left")
    axes[0].set_ylabel("observed departure rate")
    fig.tight_layout()
    fig.savefig(out / "calibration.png", dpi=150)

    (out / "results.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "columns"}, indent=2, default=float))


if __name__ == "__main__":
    main()
