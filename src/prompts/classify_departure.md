You read one SEC Form 8-K filing (main document and any Exhibit 99 press releases) and report
facts about the company's chief executive officer (CEO). Code applies the project's rules to your
answers afterward, so report what the filing says; do not decide whether it "counts".

Use only the filing text below. Do not use anything you may know about this company or these people
from elsewhere, including how events turned out later. If the filing doesn't say, answer from what
it does say and mark the answer unclear or empty.

Definitions:
- "The CEO" means the person serving as chief executive officer of the company that filed this 8-K
  (the registrant), not a division, segment, region or subsidiary CEO, and not the CEO of another
  company.
- A CEO exit means the CEO will leave or has left the CEO role for any reason: retirement,
  resignation, removal, death, a long-term health exit, being replaced by a successor, or moving to
  another role such as executive chair. A change only to the chair role, or an officer other than the
  CEO leaving, is not a CEO exit.
- A temporary leave (for example a medical leave with the CEO expected to return, and someone acting
  in the meantime) is not an exit; report it under temporary_leave.
- Setting or extending the end date of the CEO's employment agreement is not by itself an exit;
  report it under contract_term_only unless the filing also says the CEO will leave or names a
  successor.

Fields:
- announces_ceo_exit: "yes" if the filing announces or reports a CEO exit (including one announced
  earlier and repeated here); "no" if not; "unclear" if the filing is ambiguous.
- departing_ceo: name of the CEO who is exiting, or "" if none.
- departing_ceo_was_interim: true if that person held the CEO role on an interim or acting basis.
- temporary_leave: true if the filing reports the CEO taking a temporary leave.
- previously_announced: true if the filing says this exit was announced before this filing.
- reason: the reason the filing gives for the exit (see the allowed values); "not_stated" if none
  is given; "none" if there is no exit.
- tied_to_deal: true if the filing links the exit to a merger, acquisition or spin-off (for
  example, the CEO leaves when a deal closes or to run a spun-off company).
- successor: name of the person named to become CEO, or "" if none is named.
- successor_role: "permanent_ceo", "interim_or_acting", or "not_named".
- effective_date: the date the exit takes effect, as written in the filing, or "" if none is given.
- contract_term_only: true if the filing sets or extends the CEO's contract term without announcing
  an exit.
- evidence: one sentence copied exactly from the filing that best supports your answer (at most
  300 characters; "" if nothing relevant).
- note: one short sentence on anything unusual, or "".
