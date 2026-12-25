# Experiment group: clause

Dev split, 131 questions (83 answerable, 48 to refuse), golden set `0e4edb07981c7500`.

| trial | right | risky shown | false answers | off-label | cut quotes | clause retrieved | LLM s/question | verdict |
|---|---|---|---|---|---|---|---|---|
| baseline | 29/83 | 22/51 shown | 1/48 | 14 | 13 | 67/83 | 4.1 | reference |
| complete-quotes | 35/83 | 16/51 shown | 1/48 | 15 | 0 | 67/83 | 4.3 | WIN on dev: try it on the gate split |

* **right**: delivered, every citation on a CUAD-labelled clause, no condition cut off.
* **risky shown**: every other delivered answer: a false answer, an off-label citation (CUAD labels are not complete, so some of these are fine) or a cut-off condition.
* p-values are exact and paired. They are not corrected for the number of trials, so the more trials, the likelier a lucky win. The gate split decides.
* LLM seconds include replayed replies at their original speed.

## complete-quotes: WIN on dev: try it on the gate split

Quotes that stop before "provided that" or skip "except for" are misleading. Changes: `{"answer": {"complete_quotes": true}}`

- right answers gained: `h008`, `h028`, `h033`, `h034`, `h048`, `h120`; lost: none (p = 0.031)
- risky answers added: `h065`; removed: `h008`, `h028`, `h033`, `h034`, `h048`, `h049`, `h120` (p = 0.070)
