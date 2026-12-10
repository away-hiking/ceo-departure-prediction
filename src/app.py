"""Module 7: Streamlit app. Full run (Dec 6).

Reads prepared files only: no model fitting, no API calls.

    .venv/Scripts/streamlit.exe run src/app.py -- --run full

Inputs (data/<run>/processed/):
    full_model_results/app_predictions.csv   today's rows: both probabilities; "departure already announced" rows
    full_model_results/app_inputs.csv        key inputs per row, with estimated / hand-checked marks
    full_model_results/app_models.json       training rows and departures for the app models
    full_model_results/results.json          the one test evaluation (2021-2025)
    full_model_results/calibration.png       test-set calibration chart
    full_narratives_display.csv              narratives after the display rule (src/narrative_display.py)
    full_narrative_rows.csv                  training average (base_rate) per row
    full_narrative_inputs/<id>_<year>.txt    CEO full name (facts-table header line)
    full_company_years.csv                   announcement dates for departures already announced
"""

import argparse
import json
import re
import sys
from pathlib import Path

import altair as alt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.paths import run_paths  # noqa: E402

FLAG_NOTE = {"inexact": "Quote not exact: the passage is in the filing, but not copied character for character.",
             "replaced": "Written by our code from the model's data: the AI explanation lacked a supporting quote."}


def load(run: str) -> dict:
    p = run_paths(run).processed
    res = p / "full_model_results"
    preds = pd.read_csv(res / "app_predictions.csv")
    inputs = pd.read_csv(res / "app_inputs.csv", dtype={"hand_checked": str})
    narr = pd.read_csv(p / "full_narratives_display.csv")
    narr = narr[~narr.masked.astype(bool)]
    rows = pd.read_csv(p / "full_narrative_rows.csv")
    cy = pd.read_csv(p / "full_company_years.csv")
    out, problems = [], []
    for r in preds.itertuples():
        rec = {"company_id": r.company_id, "company": r.company, "year": int(r.year), "tenk_date": r.tenk_date,
               "p_baseline": r.p_baseline, "p_ai": r.p_ai, "ceo": None, "bullets": None, "bottom_line": None,
               "base_rate": None, "event_date": None, "inputs": None}
        if pd.isna(r.p_ai):                                   # departure already announced
            ev = cy[(cy.company_id == r.company_id) & (cy.year == r.year) & (cy.tenk_date == r.tenk_date)]
            rec["event_date"] = ev.event_date.iloc[0] if len(ev) else None
            rec["ceo"] = str(ev.ceo_signer.iloc[0]).title() if len(ev) else None
            out.append(rec)
            continue
        inp = p / "full_narrative_inputs" / f"{r.company_id}_{r.year}.txt"
        if inp.exists():
            m = re.search(r"CEO on the 10-K date: (.+?)\. 10-K filing date", inp.read_text(encoding="utf-8"))
            rec["ceo"] = m.group(1) if m else None
            if rec["ceo"]:     # a small-caps signature split a first name ("A Ndrés Gluski"): rejoin it
                rec["ceo"] = re.sub(r"^([A-Z]) ([A-Z])(\w+)", lambda x: x[1] + x[2].lower() + x[3], rec["ceo"])
        n = narr[(narr.company_id == r.company_id) & (narr.year == r.year)]
        if len(n) != 1:
            problems.append(f"{r.company} {r.year}: {len(n)} narratives (expected 1)")
        else:
            bl = n.narrative.iloc[0].split("\n\n")[0]
            rec["bottom_line"], rec["bullets"] = bl, json.loads(n.bullets_json.iloc[0])
            pct = re.search(r"(\d+)%", bl)
            if not pct or int(pct.group(1)) != round(100 * r.p_ai):
                problems.append(f"{r.company}: narrative probability doesn't match the model")
        br = rows[(rows.company_id == r.company_id) & (rows.year == r.year)]
        rec["base_rate"] = float(br.base_rate.iloc[0]) if len(br) else None
        i = inputs[(inputs.company_id == r.company_id) & (inputs.tenk_date == r.tenk_date)]
        rec["inputs"] = i.iloc[0].to_dict() if len(i) else None
        out.append(rec)
    return {"rows": out, "problems": problems, "models": json.loads((res / "app_models.json").read_text()),
            "results": json.loads((res / "results.json").read_text()), "calibration": res / "calibration.png"}


def pct(x):
    return "n/a" if x is None or pd.isna(x) else f"{x:.0%}"


def input_table(i: dict) -> pd.DataFrame:
    checked = set(str(i.get("hand_checked") or "").replace("nan", "").split(", ")) - {""}
    note = lambda f, extra="": "; ".join(x for x in [extra, "checked by hand against the filings" if f in checked
                                                    or (f == "tenure_years" and "ceo" in checked) else ""] if x)
    age = i.get("ceo_age")
    rows = [
        ("CEO age", "not found in the filings" if pd.isna(age) else f"{age:.0f}",
         note("ceo_age", "blank: the model used the training median" if pd.isna(age) else "")),
        ("CEO tenure", "n/a" if pd.isna(i.get("tenure_years")) else f"{i['tenure_years']:.1f} years",
         note("tenure_years", "start date estimated" if i.get("tenure_start_estimated") == 1 else "")),
        ("Revenue, latest year", "n/a" if pd.isna(i.get("total_revenue")) else f"${i['total_revenue'] / 1e9:,.1f} billion",
         ""),
        ("Revenue growth, 1 year", "n/a" if pd.isna(i.get("revenue_growth_1y")) else f"{i['revenue_growth_1y']:+.1%}", ""),
        ("Change in net margin", "n/a" if pd.isna(i.get("net_margin_change_pp"))
         else f"{i['net_margin_change_pp']:+.1f} points", ""),
        ("Change in market value since prior 10-K", "n/a" if pd.isna(i.get("market_value_change_1y"))
         else f"{i['market_value_change_1y']:+.1%}", ""),
        ("Other executive departures (8-Ks, 12 months)", "n/a" if pd.isna(i.get("exec_departures_n"))
         else f"{i['exec_departures_n']:.0f}", ""),
        ("New activist filing (Schedule 13D)", "yes" if i.get("schedule_13d") == 1 else "no", ""),
        ("Proxy fight materials (DFAN14A)", "yes" if i.get("proxy_fight_dfan14a") == 1 else "no", ""),
    ]
    return pd.DataFrame(rows, columns=["Input", "Value", "Note"])


def show_bullets(bullets: list, section: str, title: str) -> None:
    items = [b for b in bullets if b["section"] == section and b["flag"] != "dropped"]
    st.markdown(f"**{title}**")
    if not items:
        st.markdown("- None stood out.")
    for b in items:
        st.markdown(f"- {b['text']}")
        meta = "Source: " + "; ".join(b["sources"])
        if b["flag"] in FLAG_NOTE:
            meta += f" · _{FLAG_NOTE[b['flag']]}_"
        st.caption(meta)
        if b["quotes"]:
            with st.expander("Quote" + ("s" if len(b["quotes"]) > 1 else "") + " from the filing"):
                for q in b["quotes"]:
                    st.markdown(f"> {q}")


def rank_chart(scored: pd.DataFrame, r: dict):
    base = alt.Chart(scored).mark_bar(color="#9db4c0").encode(
        x=alt.X("p_ai:Q", bin=alt.Bin(step=0.02), title="AI-augmented estimate (all S&P 500 companies today)",
                axis=alt.Axis(format="%")),
        y=alt.Y("count():Q", title="Companies"))
    rule = alt.Chart(pd.DataFrame({"p": [r["p_ai"]]})).mark_rule(color="#c0392b", size=3).encode(x="p:Q")
    return (base + rule).properties(height=180)


def company_page(data: dict, r: dict, scored: pd.DataFrame) -> None:
    st.header(r["company"])
    ceo = r["ceo"] or "unknown"
    st.caption(f"CEO: {ceo} · Based on SEC filings up to {r['tenk_date']} (annual report filing date) · "
               f"Question: will a departure of this CEO be announced within the following 12 months?")
    if r["event_date"] is not None or pd.isna(r["p_ai"]):
        st.info(f"A departure of this CEO has already been announced (8-K filed {r['event_date']}), so no "
                f"prediction is shown.")
        return
    rank = int((scored.p_ai > r["p_ai"]).sum()) + 1
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("AI-augmented model", pct(r["p_ai"]))
    c2.metric("Baseline model", pct(r["p_baseline"]))
    c3.metric("Training average", pct(r["base_rate"]), help="Share of company-years with a CEO departure announced in the training data (2012-2025).")
    c4.metric(f"Rank today (of {len(scored)})", f"{rank}", help="Rank by the AI-augmented estimate among all companies scored today.")
    st.altair_chart(rank_chart(scored, r), use_container_width=True)

    st.subheader("Why: the AI-augmented model's main factors")
    if r["bullets"] is None:
        st.warning("No narrative is available for this company.")
    else:
        st.write(r["bottom_line"])
        show_bullets(r["bullets"], "raises", "What raises the risk")
        show_bullets(r["bullets"], "lowers", "What lowers the risk")
        show_bullets(r["bullets"], "watch", "What to watch")
        st.caption("Written by Claude Sonnet from the model's top factors and the company's filings; each point's "
                   "quotes and numbers were checked by code. The model, not Claude, makes the estimate.")
    if r["inputs"]:
        with st.expander("What the models saw (key inputs)"):
            st.dataframe(input_table(r["inputs"]), hide_index=True, use_container_width=True)
            if r["inputs"].get("ai_missing") == 1:
                st.caption("The AI reading was missing for this filing; the AI model used training medians.")


def all_page(data: dict) -> None:
    st.header("All S&P 500 companies today")
    t = pd.DataFrame([{"Company": r["company"], "AI-augmented": r["p_ai"], "Baseline": r["p_baseline"],
                       "CEO": r["ceo"], "Annual report filed": r["tenk_date"]}
                      for r in data["rows"] if not pd.isna(r["p_ai"])]).sort_values("AI-augmented", ascending=False)
    st.dataframe(t, hide_index=True, use_container_width=True, height=560, column_config={
        "AI-augmented": st.column_config.ProgressColumn("AI-augmented", format="percent", min_value=0, max_value=0.5),
        "Baseline": st.column_config.ProgressColumn("Baseline", format="percent", min_value=0, max_value=0.5)})
    ann = pd.DataFrame([{"Company": r["company"], "CEO": r["ceo"], "Departure announced (8-K)": r["event_date"]}
                        for r in data["rows"] if pd.isna(r["p_ai"])])
    with st.expander(f"Departures already announced since the latest annual report ({len(ann)}): no prediction"):
        st.dataframe(ann.sort_values("Departure announced (8-K)"), hide_index=True, use_container_width=True)


def how_page(data: dict) -> None:
    m, res = data["models"], data["results"]
    s = res["main"]
    st.header("How the estimates are made")
    st.markdown(f"""
Each estimate answers one question: **will an 8-K announcing this CEO's departure be filed within 12 months of
the company's latest annual report (10-K)?** Only public SEC filings made up to that date are used. Departures
counted are retirements, planned successions, forced exits and other performance or personal reasons; exits
caused by mergers or acquisitions and interim CEOs are not.

**Baseline model.** A logistic regression on {len(res['columns']['baseline'])} inputs that simple code computes
from filings: CEO age and tenure, revenue, growth, margins, debt and write-downs, change in market value, other
executive and director departures, activist and proxy-fight filings, and keyword counts.

**AI-augmented model.** The same model plus {len(res['columns']['ai']) - len(res['columns']['baseline'])} inputs
from Claude Haiku reading each company's filings: new risks, strategic upheaval, persistence of problems, guidance
cuts, CEO tone, where blame for weak results is placed, signs of a successor being positioned, and shareholder
pressure.

Both models shown here were trained on {m['train_rows']:,} company-years (2012-2025) with {m['departures']}
departures (about {m['departures'] / m['train_rows']:.0%} of company-years).
""")
    st.subheader("How well it worked on years it hadn't seen")
    c1, c2, c3 = st.columns(3)
    c1.metric("Baseline ranking accuracy (AUC)", f"{s['auc_baseline']:.3f}")
    c2.metric("AI-augmented (AUC)", f"{s['auc_ai']:.3f}", f"{s['auc_diff']:+.3f}")
    c3.metric("Test set", f"{s['rows']:,} company-years", f"{s['departures']} departures", delta_color="off")
    lo, hi = s["bootstrap_company"]["lo"], s["bootstrap_company"]["hi"]
    st.markdown(f"""
Trained on 2012-2019, tested once on 2021-2025. AUC is the chance that a CEO who left got a higher estimate
than one who stayed (0.5 is a coin flip, 1.0 perfect). The AI inputs raised it by {s['auc_diff']:+.3f}; the
uncertainty range is {lo:+.3f} to {hi:+.3f}, so the gain is **not clearly different from zero** (the reading set
in advance: "unclear"). Both models beat a constant guess, and their estimates match observed rates well.
""")
    if data["calibration"].exists():
        st.image(str(data["calibration"]), caption="Calibration on the test years: estimated vs. observed rates.",
                 width=520)
    st.subheader("Limits")
    st.markdown("""
- **An estimate, not a forecast of a specific event.** Most companies sit near the average; the models rank
  companies modestly well and cannot see private information.
- **Hindsight.** Claude may know how past CEO stories ended. Company names, people and dates were masked in the
  filings it read for past years, but in a 20-company trial it still named all 20.
- **Data limits.** Some inputs were read by code from filings and can be wrong. Today's CEO ages and CEOs were
  checked for implausible values and the top estimates, and corrections are marked; past years were not
  corrected. A check found a few departures missing from the training labels.
- **Narratives** are written by AI from the filings and checked by code for exact quotes and numbers; points that
  failed are marked or replaced with a line from the model's data.
- Not investment advice.
""")
    st.caption("AI attribution: Claude Haiku scored the AI inputs and classified 8-K departures; Claude Sonnet wrote "
               "the narratives and re-read uncertain 8-Ks; Claude Code (Claude Opus) wrote the code. ChatGPT and "
               "Gemini cross-checked the trial's labels, features and narratives.")


def main(run: str) -> None:
    st.set_page_config(page_title="CEO departure risk", layout="wide")
    data = load_cached(run)
    scored = pd.DataFrame([r for r in data["rows"] if not pd.isna(r["p_ai"])])
    rows = {r["company"]: r for r in sorted(data["rows"], key=lambda r: r["company"].lower())}
    st.sidebar.title("CEO departure risk")
    st.sidebar.caption("S&P 500 companies. Estimates from public SEC filings only.")
    top = scored.sort_values("p_ai").iloc[-1]["company"]
    names = list(rows)
    choice = st.sidebar.selectbox("Company (type to search)", names, index=names.index(top))
    # ?view=all or ?view=how in the address opens that view (for links and screenshots)
    start = {"all": 1, "how": 2}.get(st.query_params.get("view", ""), 0)
    page = st.sidebar.radio("View", ["Company", "All companies", "How it works"], index=start)
    if data["problems"]:
        with st.sidebar.expander(f"Data checks: {len(data['problems'])} issue(s)"):
            for msg in data["problems"]:
                st.write(msg)
    if page == "Company":
        company_page(data, rows[choice], scored)
    elif page == "All companies":
        all_page(data)
    else:
        how_page(data)


if __name__ == "__main__":
    import streamlit as st

    @st.cache_data
    def load_cached(run):
        return load(run)

    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="full")
    main(ap.parse_args().run)
