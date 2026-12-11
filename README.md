# Will the CEO leave? Predicting S&P 500 CEO departures from public filings

Course project for CPSC 1710 (Intro to AI Applications), Yale, Fall 2026.

For each S&P 500 company, the code estimates the chance that an 8-K announcing the CEO's departure is filed within
12 months of the company's annual report (10-K), using only public SEC filings. It compares a baseline logistic
regression on inputs computed by code with the same model plus inputs that Claude reads from the filings, and a
local Streamlit app shows the estimates with AI-written explanations.

This is a course experiment, not a decision tool, and not investment advice. The estimates describe statistical
patterns in public filings, not facts about any company or person, and the narratives are AI-written.

## Setup

Built with Python 3.14.

```
py -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

On macOS or Linux, use `python3 -m venv .venv` and `.venv/bin/` instead of `.venv/Scripts/`.

## What is included

The repository includes the code, the derived data, the test results
(`data/full/processed/full_model_results/`), today's estimates and the AI-written narratives. The app reads these
files directly (no downloads or API key needed):

```
.venv/Scripts/streamlit.exe run src/app.py -- --run full
```

## Check the results without downloads or API keys

```
.venv/Scripts/python.exe -m src.report_charts --run full              # redraw the report's figures
.venv/Scripts/python.exe -m src.train_models --run full --stage train # refit both models (2012-2019)
.venv/Scripts/python.exe -m src.train_models --run full --stage app   # refit on 2012-2025, today's estimates
```

The one-time test (`--stage evaluate`) refuses to run again; its results are in
`data/full/processed/full_model_results/results.json`. Figures are written to `report/figures/`.

## Reproduce the full run

Every script runs as `.venv/Scripts/python.exe -m src.<script> --run full` and writes to `data/full/processed/`.
Copy `.env.example` to `.env` first and fill in `SEC_USER_AGENT` (name and email, required by the SEC) and the API
keys for the Claude steps: `OPENROUTER_API_KEY` for the 8-K labels and `ANTHROPIC_API_KEY` for the AI features and
narratives (each step's `--provider` option can switch between them). Spend is capped in code.

1. **Universe:** `membership`, `download_indexes`, `build_sec_id_dates`, `build_rows`.
2. **Download** (about 80 GB, not in this repository): `download_plan`, `download_filings --companies all`,
   `download_tenure`, `text_cache`.
3. **Labels:** `screen_departures`; `classify_departures --submit --all`, then `--submit --reread`, then `--merge`;
   `build_labels`; `build_ceo_terms`.
4. **Features:** `build_baseline_features`; `build_mask_names`; `ai_inputs`;
   `extract_ai_features --all --submit --key-budget N`; `ai_feature_report --source full`; `feature_limits`.
5. **Models:** `train_models --stage train`, then `--stage evaluate` (the one test run), then `--stage app`.
6. **Narratives:** `ai_inputs --unmasked --rows ...`; `narrative_inputs --today --historical`;
   `write_narratives --all --submit --key-budget N`; `narrative_display`.
7. **App:** `src/app.py`.

Hand-made inputs, each with filing evidence, are in `src/*.csv`. Prompts are in `src/prompts/`.

## Layout

- `src/`: code, hand-made inputs and prompts.
- `data/full/processed/`: derived data and results (`full_*` files are the full run; the rest are a 20-company
  trial). Raw filings and large text caches are excluded and can be rebuilt by the scripts.

Some code comments cite the project's planning documents (`Project_Plan.md`, `Project_Log.md` and others), which
are not included in this repository.

## Data sources

SEC EDGAR (8-Ks, 10-Ks, proxy statements, Schedule 13D, DFAN14A, XBRL financial data) and S&P 500 membership history
from github.com/fja05680/sp500.

## AI attribution

Claude Haiku classified 8-K departures and scored the AI features. Claude Sonnet re-read uncertain classifications
and wrote the narratives. Claude Code (Claude Opus) wrote the code and ran the pipeline under the author's
direction. ChatGPT and Gemini cross-checked a trial sample. The author set the question, rules and decisions and
checked and interpreted the results.
