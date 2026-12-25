# Gate: complete-quotes: PASS

Gate split, 101 questions, golden set `0e4edb07981c7500`. Run once per candidate.

**Rule, fixed before the run:** No more false answers, no more risky answers, no more LLM errors and no fewer right answers than the baseline, and strictly better on right or risky answers.

| | right | risky shown | false answers | off-label | cut quotes | clause retrieved | LLM errors |
|---|---|---|---|---|---|---|---|
| baseline | 18/66 | 25/43 shown | 5/35 | 13 | 10 | 47/66 | 0 |
| complete-quotes | 27/66 | 16/43 shown | 4/35 | 12 | 0 | 47/66 | 0 |

- right answers: 9 gained, 0 lost (p = 0.004)
- risky answers: 0 added, 9 removed (p = 0.004)

The rule asks for the same direction as on dev, not for significance: with this few questions a real but modest gain often has p > 0.05.
