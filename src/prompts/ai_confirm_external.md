I am checking answers produced by an AI model for a research project on CEO departures at S&P 500 companies. The model read excerpts from a company's SEC filings and scored eight features. I need your independent verdict on each answer. Being accurate matters more than being fast, and "unsure" is better than guessing.

## What you have

- **ai_confirm_packet_part1.md to ai_confirm_packet_part6.md.** Each part starts with the instructions and scoring rules the model was given. Then, for each company-year (Row 1 to Row 30), it has the exact text the model read and the model's answers, grouped by the excerpt they were based on. I will send the parts one at a time; please wait for each part before judging its rows.
- **ai_confirm_sheet.csv**: the 240 answers, one per line (8 per row). For each line, fill in three columns, using only the rows in the parts you have received so far.

Company names, people and years are masked on purpose ([Company], [CEO], [FY] and so on). A few company names may have slipped through the masking. Please do not try to work out which company it is, and do not use outside knowledge about the company or later events. Judge only whether the answer follows from the text shown and the scoring rules.

## For each line, decide

1. Does the score match the scoring rules, given that row's excerpts? Use the rules in the packet, not your own definition of the feature.
2. Is the quote actually in the excerpts (small differences in spacing or punctuation are fine), and does it support the score? A correct score with an empty or weak quote is still `right`; say so in the note.
3. If the answer is "no_information", is that fair, or do the excerpts in fact contain what the feature needs?

## How to fill in the sheet

- **verdict**: `right` if the score fits the rules and text; `wrong` if it doesn't; `unsure` if the text or the rule leaves real doubt.
- **better_score**: if `wrong`, the score you would give (or `no_information`); otherwise leave blank.
- **note**: one sentence on why, especially for `wrong` and `unsure`. Point to the passage you relied on.

A score one level away from yours is still `wrong` if you think the rule clearly points to the other level; use `unsure` when the rule could reasonably be read either way.

After the last part, please return the completed CSV with all 240 lines and the same columns. Keep any commas inside your notes quoted so the file stays valid.
