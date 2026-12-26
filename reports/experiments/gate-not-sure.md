# Gate: not-sure: PASS

Gate split, 261 questions, golden set `6a9ceddd5183a3af`. Run once per candidate.

**Rule, fixed before the run:** Exactly as many right, risky and false answers as the baseline, because a warning changes no answer. Answers with the warning are not right at least 2 times as often as the others (p < 0.05), and at most 15% of the right answers carry it.

| | right | risky shown | false answers | off-label | cut quotes | clause retrieved | LLM errors |
|---|---|---|---|---|---|---|---|
| baseline | 60/152 | 26/86 shown | 9/109 | 17 | 0 | 119/152 | 0 |
| not-sure | 60/152 | 26/86 shown | 9/109 | 17 | 0 | 119/152 | 0 |

- right answers: 0 gained, 0 lost (p = 1.000)
- risky answers: 0 added, 0 removed (p = 1.000)
- with the warning: 23 answers, 3 of them right; without it: 63 answers, 57 right (p = 0.000)

The rule needs p < 0.05 here, because on dev it asks for the direction only.
