# Experiment group: relevance

Dev split, 131 questions (83 answerable, 48 to refuse), golden set `0e4edb07981c7500`.

| trial | right | risky shown | false answers | off-label | cut quotes | clause retrieved | LLM s/question | verdict |
|---|---|---|---|---|---|---|---|---|
| baseline | 35/83 | 16/51 shown | 1/48 | 15 | 0 | 67/83 | 4.3 | reference |
| relevance-v2 | 34/83 | 24/58 shown | 7/48 | 17 | 0 | 67/83 | 4.8 | REJECT: more false answers |

* **right**: delivered, every citation on a CUAD-labelled clause, no condition cut off.
* **risky shown**: every other delivered answer: a false answer, an off-label citation (CUAD labels are not complete, so some of these are fine) or a cut-off condition.
* p-values are exact and paired. They are not corrected for the number of trials, so the more trials, the likelier a lucky win. The gate split decides.
* LLM seconds include replayed replies at their original speed.

## relevance-v2: REJECT: more false answers

Make the checker state the answer the clause gives before it judges. Changes: `{"verifier": {"relevance_prompt": "relevance-v2"}}`

- right answers gained: `h002`, `h049`, `h118`; lost: `h009`, `h038`, `h068`, `h120` (p = 1.000)
- risky answers added: `h009`, `h030`, `h035`, `h068`, `h072`, `h074`, `h083`, `h094`, `h102`, `h108`, `h120`; removed: `h010`, `h019`, `h031` (p = 0.057)
