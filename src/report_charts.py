"""Figures for the Showcase Report, drawn from the full run's saved model results.

Reads data/<run>/processed/full_model_results/{results.json, coefficients.csv, calibration.csv}
and writes PNGs to report/figures/ (the private report folder, not part of the repository).
Makes no API calls and fits no model.

Run: .venv/Scripts/python.exe -m src.report_charts --run full
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.paths import run_paths  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "report" / "figures"

INK, SLATE, GRID = "#1B2A38", "#5B7083", "#D9DEE3"
CODE_C, AI_C = "#7D8FA0", "#C8553D"

LABELS = {
    "ceo_age": "CEO age",
    "tenure_years": "CEO tenure",
    "kw_successor_n": "Successor wording (keyword count)",
    "successor_signals": "Successor signals (AI)",
    "market_value_change_1y": "Market value change, 1 year",
    "no_guidance": "No guidance given (AI)",
    "blame_mixed": "Blame for results: mixed (AI)",
    "kw_guidance_cut_n": "Guidance-cut wording (keyword count)",
    "revenue_cagr_2y": "Revenue growth, 2 years",
    "ceo_tone": "CEO tone (AI)",
    "shareholder_pressure": "Shareholder pressure (AI)",
    "guidance_cut": "Guidance cut (AI)",
    "revenue_growth_1y": "Revenue growth, 1 year",
    "schedule_13d": "New activist stake (13D)",
    "blame_outside": "Blame for results: outside (AI)",
    "problem_persistence": "Problems persisting (AI)",
    "ebitda_margin_change_pp": "EBITDA margin change",
    "director_departures_n": "Director departures",
    "exec_departures_n": "Other executive departures",
    "revenue_cagr_2y_missing": "Revenue growth, 2 years: missing",
}
AI_FEATURES = {"successor_signals", "no_guidance", "blame_mixed", "ceo_tone", "shareholder_pressure", "guidance_cut",
               "blame_outside", "blame_owned", "problem_persistence", "persistence_no_info", "new_risks",
               "strategic_upheaval"}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(SLATE)
    ax.tick_params(colors=INK, labelsize=10)
    ax.title.set_color(INK)


def interval_chart(rows, title, xlabel, path, note):
    """rows: list of (label, value, lo, hi). Dot with a 95% range per row, zero line."""
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(rows) + 1.6))
    for i, (lab, v, lo, hi) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([lo, hi], [y, y], color=SLATE, lw=2.5, solid_capstyle="round")
        ax.plot(v, y, "o", color=AI_C, ms=8, zorder=3)
        ax.text(hi + 0.0008, y, f"{v:+.3f}", va="center", fontsize=9, color=INK)
    ax.axvline(0, color=INK, lw=1, ls="--")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in reversed(rows)])
    ax.set_xlabel(xlabel, color=INK)
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    style(ax)
    fig.text(0.01, 0.01, note, fontsize=8, color=SLATE)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def pipeline_figure(path):
    """The pipeline as a row of boxes with arrows; the last two steps branch from the models."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    steps = [("Download", "94,160 SEC filings,\n2012-2026"),
             ("Label outcomes", "Claude reads 7,104\nkeyword-flagged 8-Ks"),
             ("Build inputs", "30 by code;\n12 by Claude from\nmasked filings"),
             ("Train two models", "baseline vs.\nbaseline + AI,\n2012-2019"),
             ("Test once", "2021-2025:\n2,360 company-years"),
             ("Explain today", "Claude writes, code\nchecks quotes;\nlocal app")]
    fig, ax = plt.subplots(figsize=(12, 2.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 2.6)
    ax.axis("off")
    w, h, gap, y = 1.75, 1.9, 0.27, 0.35
    for i, (head, body) in enumerate(steps):
        x = 0.1 + i * (w + gap)
        ai = head in ("Label outcomes", "Build inputs", "Explain today")
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="#FBEFEC" if ai else "#EEF1F4", ec=AI_C if ai else SLATE, lw=1.4))
        ax.text(x + w / 2, y + h - 0.32, head, ha="center", va="center", fontsize=10.5, fontweight="bold",
                color=INK)
        ax.text(x + w / 2, y + h / 2 - 0.2, body, ha="center", va="center", fontsize=9, color=INK, linespacing=1.3)
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.02, y + h / 2), (x + w + gap - 0.02, y + h / 2),
                                         arrowstyle="-|>", mutation_scale=12, color=SLATE, lw=1.2))
    ax.text(0.1, 0.05, "Shaded red: steps where Claude reads or writes text. The prediction itself comes from the "
            "statistical model, not from the AI.", fontsize=8.5, color=SLATE)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="full")
    args = ap.parse_args()
    res_dir = run_paths(args.run).processed / "full_model_results"
    OUT.mkdir(parents=True, exist_ok=True)
    r = json.loads((res_dir / "results.json").read_text(encoding="utf-8"))
    pipeline_figure(OUT / "pipeline.png")

    # 1. AUC gain from the AI inputs: main test and side checks
    def row(lab, k):
        b = r[k]["bootstrap_company"]
        return lab, r[k]["auc_diff"], b["lo"], b["hi"]
    interval_chart(
        [row("Main test, 2021-2025", "main"),
         row("Without 2021-2022", "side_without_2021_2022"),
         row("Only rows with no filled-in values", "sensitivity_no_filled_rows"),
         row("Merger exits counted as stays", "mergers_as_stays")],
        "AUC gain from adding the AI inputs, with 95% range",
        "AI-augmented AUC minus baseline AUC",
        OUT / "auc_gain.png",
        "Range: 2,000 resamples of whole companies. The gain is about +0.015 in every check; every range touches zero.")

    # 2. Which AI features carried the gain: AUC lost when each is dropped
    names = {"successor_signals": "Successor signals", "ceo_tone": "CEO tone", "guidance_cut": "Guidance cut",
             "shareholder_pressure": "Shareholder pressure", "problem_persistence": "Problems persisting",
             "blame_attribution": "Blame for weak results", "new_risks": "New risks",
             "strategic_upheaval": "Strategic upheaval"}
    d1 = r["drop_one_exploratory"]
    rows = sorted(((names[k.replace("ai_minus_", "")], v["ai_minus_this"], v["range"]["lo"], v["range"]["hi"])
                   for k, v in d1.items()), key=lambda x: -x[1])
    interval_chart(rows, "AUC lost when each AI feature is removed", "AI-augmented AUC minus AUC without the feature",
                   OUT / "ai_feature_drop_one.png",
                   "Exploratory (not a pre-set test). Range: 2,000 company resamples. Above zero = the feature helped.")

    # 3. Feature weights in the AI-augmented model (trained 2012-2019)
    c = pd.read_csv(res_dir / "coefficients.csv")
    c = c[(c.model == "ai") & ~c.feature.str.endswith("_missing")].assign(a=lambda x: x.weight_per_sd.abs()).sort_values("a", ascending=False).head(12)
    c = c.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5.2))
    colors = [AI_C if f in AI_FEATURES else CODE_C for f in c.feature]
    ax.barh([LABELS.get(f, f) for f in c.feature], c.weight_per_sd, color=colors)
    ax.axvline(0, color=INK, lw=1)
    ax.set_xlabel("Weight per standard deviation (log-odds); right = higher departure risk", color=INK)
    ax.set_title("What the AI-augmented model leans on", loc="left", fontsize=12,
                 fontweight="bold")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    style(ax)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=CODE_C, label="Computed by code"), Patch(color=AI_C, label="Read by Claude")],
              loc="lower right", frameon=False, fontsize=9)
    fig.text(0.01, 0.01, "12 largest weights, trained on 2012-2019; missing-value flags not shown. Associations, not causes.\n"
             "Example: +0.31 on CEO age means one standard deviation older raises the odds about 36%.", fontsize=8, color=SLATE)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "feature_weights.png", dpi=150)
    plt.close(fig)

    # 4. Calibration on the test years (unshifted)
    cal = pd.read_csv(res_dir / "calibration.csv")
    cal = cal[cal.version == "unshifted"]
    fig, ax = plt.subplots(figsize=(6, 5))
    m = max(cal.mean_pred.max(), cal.observed.max()) * 1.08
    ax.plot([0, m], [0, m], ls="--", color=SLATE, lw=1, label="Perfect calibration")
    for mod, col, lab in (("baseline", CODE_C, "Baseline"), ("ai", AI_C, "AI-augmented")):
        s = cal[cal.model == mod]
        ax.plot(s.mean_pred, s.observed, "o-", color=col, label=lab, ms=6)
    ax.set_xlabel("Predicted chance (10 equal-size groups)", color=INK)
    ax.set_ylabel("Share that actually departed", color=INK)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_title("Calibration on the test years, 2021-2025", loc="left", fontsize=12, fontweight="bold")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    style(ax)
    fig.text(0.01, 0.01, "2,360 company-years, 272 departures. Average predicted 11.8-11.9%; observed 11.5%.",
             fontsize=8, color=SLATE)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "calibration.png", dpi=150)
    plt.close(fig)
    print("written:", ", ".join(sorted(p.name for p in OUT.glob("*.png"))))


if __name__ == "__main__":
    main()
