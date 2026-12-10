I am checking answers produced by an AI model for a research project on CEO departures at S&P 500 companies. The model read excerpts from a company's SEC filings and scored eight features. I need your independent verdict on each answer. Being accurate matters more than being fast, and "unsure" is better than guessing, but only when the text or rule genuinely leaves doubt.

## What you have

- **ai_confirm_packet_partN.md**: the instructions and scoring rules the model was given, then, for each company-year in this part, the exact text the model read and the model's answers, grouped by the excerpt they were based on.
- **ai_confirm_sheet_partN.csv**: the answers for this part only, one per line.

**Before judging anything, please show that you can read the packet:** copy the first full sentence of the "Earnings release excerpts" for the first row in this part. If you cannot see the excerpt text, tell me instead of filling in the sheet.

Company names, people and years are masked on purpose ([Company], [CEO], [FY] and so on). A few company names may have slipped through the masking. Please do not try to work out which company it is, and do not use outside knowledge about the company or later events. Judge only whether the answer follows from the text shown and the scoring rules.

## For each line, decide

1. Does the score match the scoring rules, given that row's excerpts? Use the rules in the packet, not your own definition of the feature.
2. Is the quote actually in the excerpts (small differences in spacing or punctuation are fine), and does it support the score? A correct score with an empty or weak quote is still `right`; say so in the note.
3. If the answer is "no_information", is that fair, or do the excerpts in fact contain what the feature needs?

## How to fill in the sheet

- **verdict**: `right` if the score fits the rules and text; `wrong` if it doesn't; `unsure` if the text or the rule leaves real doubt.
- **better_score**: if `wrong`, the score you would give (or `no_information`); otherwise leave blank.
- **note**: one sentence on why, specific to that line. Point to the passage you relied on.

A score one level away from yours is still `wrong` if you think the rule clearly points to the other level; use `unsure` when the rule could reasonably be read either way.

Please return the completed CSV for this part with the same columns and lines. Keep any commas inside your notes quoted so the file stays valid.
