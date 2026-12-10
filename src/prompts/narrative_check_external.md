I am checking short explanations written by an AI model for a research project on CEO departures at S&P 500 companies. A statistical model estimated the probability that a company's CEO will have a departure announced within 12 months; the AI writer then explained that estimate from a facts table and excerpts of the company's SEC filings. I need your independent verdict on each claim and a usefulness rating for each explanation. Being accurate matters more than being fast, and "unsure" is better than guessing.

## What you have

- **narrative_check_packet_part1.md** and **narrative_check_packet_part2.md**. Each starts with the instructions the writer was given. Then, for each case (Case 1 to Case 10), it has the exact text the writer read (a FACTS TABLE produced by our code, followed by filing excerpts), the explanation it wrote, and its claims, numbered by line. I will send part 2 after you finish part 1.
- **narrative_check_claims.csv**: every claim, one per line. Fill in `verdict` and `note`.
- **narrative_check_cases.csv**: one line per case. Fill in `usefulness_1to5` and `note`.

Company names, people and years are masked on purpose ([Company], [CEO], [FY] and so on). Please do not try to work out which company it is, and do not use outside knowledge about the company or later events, including whether the CEO left. Judge only against the text shown for that case.

## For each claim, decide

1. Is everything the claim says supported by the source it cites? For a filing source, read the cited excerpt (the passage under that label in the case's text), not only the quote. For "FACTS TABLE", compare the claim with the FACTS TABLE at the top of the case.
2. Does the claim describe the factor correctly: its value, whether it is above or below the training average, and the direction the model learned ("higher values go with a higher/lower estimate")?
3. Is the quote word for word in the cited excerpt (small differences in spacing or punctuation are fine), and does it back the claim?
4. Does the claim overstate, for example by presenting a statistical association as a cause, or a keyword count as a confirmed event?

## How to fill in the claims sheet

- **verdict**: `right` if the whole claim is supported and accurate; `partly` if the core is right but a detail is off, overstated or unsupported; `wrong` if the main point is incorrect; `unsupported` if the cited source doesn't back the main point (even if it might be true); `unsure` if the text leaves real doubt.
- **note**: one sentence on why, especially for anything other than `right`. Point to the passage you relied on.

## How to fill in the cases sheet

Rate how useful each explanation would be to its intended readers (outside investors, employees, customers and leadership advisors, with no inside information and no statistics training):

- **5**: clear, specific and accurate; a reader understands what drives the estimate and gets concrete things to watch.
- **4**: useful, with minor gaps, repetition or vague spots.
- **3**: partly useful; generic in places, or some points hard to follow.
- **2**: mostly generic, confusing or partly misleading.
- **1**: not useful or misleading.

Judge the writing and its grounding, not whether you agree with the model's estimate. In `note`, give the main reason for the rating in one or two sentences.

Please return both completed CSVs with the same columns and lines, and keep any commas inside your notes quoted so the files stay valid.
