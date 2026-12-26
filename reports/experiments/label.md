# Experiment group: label

Dev split, 131 questions (83 answerable, 48 to refuse), golden set `0e4edb07981c7500`.

| trial | right | risky shown | false answers | off-label | cut quotes | clause retrieved | LLM s/question | verdict |
|---|---|---|---|---|---|---|---|---|
| baseline | 37/83 | 7/44 shown | 0/48 | 7 | 0 | 70/83 | 3.6 | reference |
| not-sure | 37/83 | 7/44 shown | 0/48 | 7 | 0 | 70/83 | 3.6 | WIN on dev for the warning: try it on the gate split |

* **right**: delivered, every citation on a CUAD-labelled clause, no condition cut off.
* **risky shown**: every other delivered answer: a false answer, an off-label citation (CUAD labels are not complete, so some of these are fine) or a cut-off condition.
* p-values are exact and paired. They are not corrected for the number of trials, so the more trials, the likelier a lucky win. The gate split decides.
* LLM seconds include replayed replies at their original speed.

## not-sure: WIN on dev for the warning: try it on the gate split

An answer the trained judge doubts is still shown, but marked "Not sure, please check this yourself". Changes: `{"verifier": {"judge_model": "checker/judge@4e6077c3", "judge_min": 0.5, "judge_warns": true}}`

- right answers gained: none; lost: none (p = 1.000)
- risky answers added: none; removed: none (p = 1.000)
- with the warning: 5 answers, 3 of them right; without it: 39 answers, 34 right (p = 0.173)
