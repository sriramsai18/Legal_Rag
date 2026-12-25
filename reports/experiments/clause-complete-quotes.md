# Experiment group: clause

Dev split, 131 questions (83 answerable, 48 to refuse), golden set `68cf8f7c4cd61bb0`.

| trial | right | risky shown | false answers | off-label | cut quotes | clause retrieved | LLM s/question | verdict |
|---|---|---|---|---|---|---|---|---|
| baseline | 28/83 | 23/51 shown | 1/48 | 15 | 13 | 66/83 | 4.1 | reference |
| complete-quotes | 34/83 | 18/52 shown | 2/48 | 16 | 0 | 66/83 | 4.3 | REJECT: more false answers |

* **right**: delivered, every citation on a CUAD-labelled clause, no condition cut off.
* **risky shown**: every other delivered answer: a false answer, an off-label citation (CUAD labels are not complete, so some of these are fine) or a cut-off condition.
* p-values are exact and paired. They are not corrected for the number of trials, so the more trials, the likelier a lucky win. The gate split decides.
* LLM seconds include replayed replies at their original speed.

## complete-quotes: REJECT: more false answers

Quotes that stop before "provided that" or skip "except for" are misleading. Changes: `{"answer": {"complete_quotes": true}}`

- right answers gained: `h008`, `h028`, `h033`, `h034`, `h048`, `h120`; lost: none (p = 0.031)
- risky answers added: `h065`, `h096`; removed: `h008`, `h028`, `h033`, `h034`, `h048`, `h049`, `h120` (p = 0.180)
