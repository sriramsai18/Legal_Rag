# Golden set v2: changes

Results are comparable only within one revision. Reports name the hash of the set they used.

## Revision 2 (2026-12-25, `0e4edb07981c7500`, 341 questions)

The project author (not a lawyer) checked 30 dev and gate questions and marked all 30 OK
(`HUMAN_REVIEW_30.md`), describing #26 (`h189`) as a partial match first. Claude then searched the
contract texts for clauses that contradict the labels, and found three problems:

| problem | change |
|---|---|
| "Do the parties share ownership of any IP?" was labelled unanswerable although the contract gives one party the ownership, which answers "no". | Dropped by rule (`ONE_OWNER`): `h189` (gate), `h311` (test). |
| "Must a party buy, sell or pay at least a certain amount?" also fits a fixed fee. | Reworded to "Does the contract set a minimum quantity or amount that a party must buy or sell?": `h014`, `h080`, `h096`, `h107` (dev), `h190`, `h207` (gate). |
| For one contract (`pfhospitalitygroupinc`) the PDF has 23 times more text than CUAD labelled, so neither its labels nor its absences can be trusted. The other 99 match. | Its questions dropped: `h168`, `h208`, `h234` (gate). |

All other questions and ids are unchanged. 28 questions are now marked `human_reviewed`: the 30 minus
`h189` (dropped) and `h207` (reworded after the review).

**Timing, for honesty:** the wording problem was noticed because `h096` was the extra false answer that
got the `complete-quotes` trial rejected. The recorded rejection stands for revision 1. Baseline and
trial have to be scored again on revision 2, and an answer that still quotes the fixed fee still counts
as false.

## Revision 1 (2026-12-25, `68cf8f7c4cd61bb0`, 346 questions)

First version. Used by `reports/verified-dev-v2.md` and by the first `reports/experiments/clause*.md`.
