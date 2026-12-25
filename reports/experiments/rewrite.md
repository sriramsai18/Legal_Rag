# Experiment group: rewrite

Dev split, 131 questions (83 answerable, 48 to refuse), golden set `0e4edb07981c7500`.

| trial | right | risky shown | false answers | off-label | cut quotes | clause retrieved | LLM s/question | verdict |
|---|---|---|---|---|---|---|---|---|
| baseline | 35/83 | 16/51 shown | 1/48 | 15 | 0 | 67/83 | 4.3 | reference |
| rewrite-query | 33/83 | 20/53 shown | 3/48 | 17 | 1 | 65/83 | 4.3 | REJECT: more false answers |

* **right**: delivered, every citation on a CUAD-labelled clause, no condition cut off.
* **risky shown**: every other delivered answer: a false answer, an off-label citation (CUAD labels are not complete, so some of these are fine) or a cut-off condition.
* p-values are exact and paired. They are not corrected for the number of trials, so the more trials, the likelier a lucky win. The gate split decides.
* LLM seconds include replayed replies at their original speed.

## rewrite-query: REJECT: more false answers

Also search in the wording a contract would use. Changes: `{"answer": {"rewrite_query": true}}`

- right answers gained: `h052`, `h059`, `h123`; lost: `h016`, `h062`, `h069`, `h115`, `h120` (p = 0.727)
- risky answers added: `h040`, `h069`, `h087`, `h100`, `h112`, `h117`, `h118`, `h120`; removed: `h018`, `h031`, `h044`, `h052` (p = 0.388)
