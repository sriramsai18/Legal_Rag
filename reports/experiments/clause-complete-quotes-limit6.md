# Experiment group: clause

Dev split, 6 questions (5 answerable, 1 to refuse), golden set `68cf8f7c4cd61bb0`.

| trial | right | risky shown | false answers | off-label | cut quotes | clause retrieved | LLM s/question | verdict |
|---|---|---|---|---|---|---|---|---|
| baseline | 2/5 | 1/3 shown | 0/1 | 1 | 0 | 4/5 | 3.7 | reference |
| complete-quotes | 2/5 | 1/3 shown | 0/1 | 1 | 0 | 4/5 | 3.7 | NO GAIN |

* **right**: delivered, every citation on a CUAD-labelled clause, no condition cut off.
* **risky shown**: every other delivered answer: a false answer, an off-label citation (CUAD labels are not complete, so some of these are fine) or a cut-off condition.
* p-values are exact and paired. They are not corrected for the number of trials, so the more trials, the likelier a lucky win. The gate split decides.
* LLM seconds include replayed replies at their original speed.

## complete-quotes: NO GAIN

Quotes that stop before "provided that" or skip "except for" are misleading. Changes: `{"answer": {"complete_quotes": true}}`

- right answers gained: none; lost: none (p = 1.000)
- risky answers added: none; removed: none (p = 1.000)
