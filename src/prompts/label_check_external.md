I am checking labels in a research dataset about CEO departures at S&P 500 companies. The attached
CSV (hand_check_labels.csv) has 30 rows. Each row is one company-year, and each needs a verdict from you on
whether our label is correct. Please check each row independently and carefully. Being accurate matters
more than being fast. Saying "unsure" is better than guessing.

## What each row is asking

Each row is anchored on the date the company filed its annual report (10-K), shown in `tenk_date`. The
question is: **was a departure of the company's CEO announced in an SEC Form 8-K filed after `tenk_date` and
on or before `answer_window_ends` (12 months later)?** The date that counts is the date the departure was
first announced, not the date it took effect.

`our_result` is our answer:
- `1`: a counted departure was announced in that window.
- `0`: no counted departure was announced in that window.
- `dropped`: we left the row out on purpose; `our_reason` says why.
- `open`: the window isn't over yet and no departure has been announced so far. None of the 30 rows is
  open. A row can be labeled `1` before its window ends if the departure has already been announced
  (Otis 2026).

## Our rules (please judge against these, not against your own definition)

1. **What counts as a departure:** the company's permanent CEO leaving the CEO role for performance or
   personal reasons. That includes retirement, planned succession, resignation, being forced out, health,
   death, and moving to executive chair. The CEO of a division or subsidiary doesn't count, and neither
   does someone who is only chair or another officer.
2. **What doesn't count:**
   - a CEO exit caused by a merger or acquisition (including a retirement tied to a deal)
   - a CEO leaving to run a spun-off company
   - the exit of an interim or acting CEO
   - a temporary leave (for example, a medical leave where the CEO is expected back and someone acts
     meanwhile)
3. **A contract end date isn't an announcement.** Announcing or extending the end date of the CEO's
   employment agreement doesn't count. Only an announced departure or a named successor does.
4. **No date or successor is needed.** An announced departure counts even if no effective date or
   successor has been given yet.
5. **Rows are dropped when:**
   - an interim or acting CEO was in office on `tenk_date`, unless the regular CEO was on a temporary
     leave (then the row stays and belongs to the absent CEO);
   - the departure had already been announced on or before `tenk_date` and the departing CEO was still in
     office (an 8-K filed the same day as the 10-K counts as already announced);
   - within the window, a merger or acquisition ended the CEO's tenure, or the company was acquired and
     stopped filing, unless a counted departure was announced first.
6. **A returning CEO starts a new term.** If the departure was already announced and the successor was
   already in office on `tenk_date`, the row is about the successor.

## Columns you will see

- `ceo_signed_10k`: the surname of the person who signed that 10-K as CEO.
- `next_10k_signed_by`: who signed the following year's 10-K.
- `event_date`, `departing_ceo`, `successor`, `quote_from_8k`: the announcement our label relies on.
- `flagged_8ks_in_window`: 8-Ks in the window that our keyword screen flagged, with our classifier's verdict
  on each.
- `event_8k`, `tenk`, `edgar_8k_list`: links written as Excel formulas, `=HYPERLINK("url","text")`. The URL
  is the first argument. `edgar_8k_list` is the SEC's list of the company's 8-Ks filed up to the window's
  end; use it to look for an announcement we missed.
- `why_chosen` and `group` say why the row was picked. Please don't let them change your verdict.

## How to check

- Base your verdict on the SEC filings wherever you can: open the links, read the 8-K, and for a `0`, look
  through the company's 8-Ks filed inside the window.
- **If you can't open a link,** say so for that row. Some tools are blocked by sec.gov. In that case,
  either judge from the filing text given in the row, or mark the row "unsure".
- **You may also use what you already know** about these companies' CEO changes. If you do, mark the source
  as "memory" so it can be told apart from filing evidence. Flag any row where your memory disagrees with
  the filing.
- **Check the date as well as the event.** A departure announced one day after `answer_window_ends` falls
  outside the window, and so does one announced on or before `tenk_date`.
- Don't change our rules, even if you'd define a departure differently. If you think a rule gives an odd
  result for a row, say so in the notes.

## Output

Return one CSV block with exactly these columns, one line per `check_id`, in order:

`check_id,verdict,correct_result_if_wrong,announcement_date_found,source,evidence,notes`

- `verdict`: `correct`, `wrong` or `unsure`.
- `correct_result_if_wrong`: `1`, `0` or `dropped`, with the reason if dropped. Leave it empty if the
  verdict is correct.
- `announcement_date_found`: the 8-K filing date you relied on, if any (YYYY-MM-DD).
- `source`: `filing`, `memory`, or `filing+memory`.
- `evidence`: the 8-K URL and a short quote (under 30 words) from it, or a one-line reason.
- `notes`: anything unusual, including any disagreement between memory and filings.

After the CSV, give a short summary: how many rows are correct, wrong and unsure, and which rows you
couldn't verify from filings.
