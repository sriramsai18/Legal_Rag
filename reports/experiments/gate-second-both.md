# Gate: second-both: FAIL: too few risky answers removed

Gate split, 101 questions, golden set `0e4edb07981c7500`. Run once per candidate.

**Rule, fixed before the run:** No more false answers and no more LLM errors than the baseline, fewer risky answers, and at least 2 risky answers removed for every right answer lost.

| | right | risky shown | false answers | off-label | cut quotes | clause retrieved | LLM errors |
|---|---|---|---|---|---|---|---|
| baseline | 27/66 | 16/43 shown | 4/35 | 12 | 0 | 47/66 | 0 |
| second-both | 22/66 | 9/31 shown | 1/35 | 8 | 0 | 47/66 | 0 |

- right answers: 0 gained, 5 lost (p = 0.062)
- risky answers: 0 added, 7 removed (p = 0.016)

The rule asks for the same direction as on dev, not for significance: with this few questions a real but modest gain often has p > 0.05.
