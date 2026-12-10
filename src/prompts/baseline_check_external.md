I am checking facts in a research dataset about S&P 500 companies. The attached CSV (baseline_check_sheet.csv) has 210 lines: about 21 facts for each of 10 company-years. Each fact was extracted by code from the company's SEC filings. I need your independent verdict on each. Being accurate matters more than being fast, and "unsure" is better than guessing.

## What each line is

Each company-year is anchored on the date the company filed its annual report (10-K), shown in `tenk_date`. `our_value` is what our code found. `how_we_got_it` says which filing and which rule. `evidence_our_code_read` has the text our code read, where there is text. `source_link` points to the filing on sec.gov.

## How to check

- Use the filing itself where you can open it. If you can't open sec.gov, use other reliable public sources: the company's investor-relations site or annual report, its press releases, or a reputable financial data site. Say in the note which source you used.
- Financial figures must be **as reported in that year's 10-K**, not later restated or adjusted figures. Revenue is total revenue (net sales); EBITDA is operating income plus depreciation and amortization; debt is long-term debt including the current portion plus short-term borrowings and commercial paper (not leases). Small differences from rounding (under 1%) count as right.
- Public float is the "aggregate market value held by non-affiliates" printed on the 10-K cover page. Some companies print it rounded (for example "approximately $21 billion"); that is right if it matches the cover.
- Say-on-pay support is For votes divided by (For + Against + Abstain), from the shareholder meeting results the company filed in an 8-K (Item 5.07). Broker non-votes are excluded.
- For the yes/no and count lines, the window is the 12 months up to and including `tenk_date`. Count 8-K filings, not people. An executive departure means an officer other than the CEO leaving; a director departure means a board member leaving who isn't also an officer.
- CEO age may be the age printed in the 10-K or in the latest proxy statement plus the time since; within one year counts as right. The CEO start date may be marked as an estimate; it is right if the true start is within about six months.

## How to fill in the sheet

- **verdict**: `right`, `wrong` or `unsure`.
- **correct_value**: if `wrong`, the value you believe is correct.
- **note**: one sentence: the source you used, and for `wrong` or `unsure`, why.

Please return the completed CSV with the same columns and lines, and keep any commas inside your notes quoted so the file stays valid.
