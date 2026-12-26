# Experiment group: label

Dev split, 40 questions (30 answerable, 10 to refuse), golden set `99d2f8fb0bc5f929`.

| trial | right | risky shown | false answers | off-label | cut quotes | clause retrieved | LLM s/question | verdict |
|---|---|---|---|---|---|---|---|---|
| baseline | 18/30 | 4/22 shown | 1/10 | 3 | 0 | 28/30 | 3.1 | reference |
| not-sure | 18/30 | 4/22 shown | 1/10 | 3 | 0 | 28/30 | 3.1 | WIN on dev for the warning: try it on the gate split |

* **right**: delivered, every citation on a CUAD-labelled clause, no condition cut off.
* **risky shown**: every other delivered answer: a false answer, an off-label citation (CUAD labels are not complete, so some of these are fine) or a cut-off condition.
* p-values are exact and paired. They are not corrected for the number of trials, so the more trials, the likelier a lucky win. The gate split decides.
* LLM seconds include replayed replies at their original speed.

## not-sure: WIN on dev for the warning: try it on the gate split

An answer the trained judge doubts is still shown, but marked "Not sure, please check this yourself". Changes: `{"verifier": {"judge_model": "checker/judge@4e6077c3", "judge_min": 0.5, "judge_warns": true}}`

- right answers gained: none; lost: none (p = 1.000)
- risky answers added: none; removed: none (p = 1.000)
- with the warning: 5 answers, 2 of them right; without it: 17 answers, 16 right (p = 0.024)
