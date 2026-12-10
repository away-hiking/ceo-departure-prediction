Thanks. The links in the CSV were Excel formulas, and EDGAR's list page is hard to open, so here is a
plain-text packet instead (attached: label_check_packet.md). For each of the 30 rows it has plain URLs and
**every 8-K the company filed in the answer window**, taken from the SEC's own filing index, with item
numbers and direct links. For each 8-K reporting Item 5.02 (officer changes, where CEO departures are
reported) or flagged by our screen, it quotes the sentences that mention the CEO.

Please do a second pass on all 30 rows with the same rules as before:

- **For a `0`:** look through the window's 8-K list. A CEO departure would normally be reported under
  Item 5.02, often with a press release. Check the 5.02 filings, using the quoted sentences and opening the
  link when the quotes aren't enough. Mark the row correct if none of them announces the company CEO leaving
  under our rules.
- **For a `1` or `dropped`:** confirm the event, its date and our reason, as before.
- Otis 2026 is labeled `1` before its window ends because the departure was already announced. That's
  intended, so judge whether the announcement is real and dated correctly.
- Only use "unsure" when the packet and the links you can open still leave the answer open, and say what's
  missing.

Return the same CSV block as before, with all 30 rows:

`check_id,verdict,correct_result_if_wrong,announcement_date_found,source,evidence,notes`

Then give the short summary.
