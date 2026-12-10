I am checking answers produced by an AI model for a research project on CEO departures at S&P 500 companies. The model read excerpts from a company's SEC filings and scored eight features. I need your independent verdict on each answer. Being accurate matters more than being fast, and "unsure" is better than guessing.

## What you have

- **ai_check_packet_part1.md** and **ai_check_packet_part2.md**. Each starts with the instructions and scoring rules the model was given. Then, for each company-year (Row 1 to Row 10), it has the exact text the model read and the model's answers. I will send part 2 after you finish part 1.
- **ai_check_sheet.csv**: the 80 answers, one per line. Fill in three columns for each line.

Company names, people and years are masked on purpose ([Company], [CEO], [FY] and so on). Please do not try to work out which company it is, and do not use outside knowledge about the company or later events. Judge only whether the answer follows from the text shown and the scoring rules.

## For each line, decide

1. Does the score match the scoring rules, given the text for that row? Use the rules in the packet, not your own definition of the feature.
2. Is the quote actually in the text (small differences in spacing or punctuation are fine), and does it support the score?
3. If the answer is "no_information", is that fair, or does the text in fact contain what the feature needs?

## How to fill in the sheet

- **verdict**: `right` if the score fits the rules and text; `wrong` if it doesn't; `unsure` if the text or the rule leaves real doubt.
- **better_score**: if `wrong`, the score you would give (or `no_information`); otherwise leave blank.
- **note**: one sentence on why, especially for `wrong` and `unsure`. Point to the passage you relied on.

A score one level away from yours is still `wrong` if you think the rule clearly points to the other level; use `unsure` when the rule could reasonably be read either way.

Please return the completed CSV with the same columns and lines, and keep any commas inside your notes quoted so the file stays valid.
