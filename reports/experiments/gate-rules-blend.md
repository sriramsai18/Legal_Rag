# Gate: rules-blend: PASS

Gate split, 101 questions, golden set `0e4edb07981c7500`. Run once per candidate.

**Rule, fixed before the run:** No more false answers, no more risky answers, no more LLM errors and no fewer right answers than the baseline, and strictly better on right or risky answers.

| | right | risky shown | false answers | off-label | cut quotes | clause retrieved | LLM errors |
|---|---|---|---|---|---|---|---|
| baseline | 27/66 | 16/43 shown | 4/35 | 12 | 0 | 47/66 | 0 |
| rules-blend | 27/66 | 14/41 shown | 3/35 | 11 | 0 | 49/66 | 0 |

- right answers: 4 gained, 4 lost (p = 1.000)
- risky answers: 2 added, 4 removed (p = 0.688)

The rule asks for the same direction as on dev, not for significance: with this few questions a real but modest gain often has p > 0.05.
