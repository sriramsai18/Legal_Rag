# Experiment group: rank

Dev split, 131 questions (83 answerable, 48 to refuse), golden set `0e4edb07981c7500`.

| trial | right | risky shown | false answers | off-label | cut quotes | clause retrieved | LLM s/question | verdict |
|---|---|---|---|---|---|---|---|---|
| baseline | 35/83 | 16/51 shown | 1/48 | 15 | 0 | 67/83 | 4.3 | reference |
| blend | 38/83 | 16/54 shown | 3/48 | 13 | 0 | 70/83 | 4.0 | REJECT: more false answers |

* **right**: delivered, every citation on a CUAD-labelled clause, no condition cut off.
* **risky shown**: every other delivered answer: a false answer, an off-label citation (CUAD labels are not complete, so some of these are fine) or a cut-off condition.
* p-values are exact and paired. They are not corrected for the number of trials, so the more trials, the likelier a lucky win. The gate split decides.
* LLM seconds include replayed replies at their original speed.

## blend: REJECT: more false answers

Rank by search and reranker together, so neither can bury the right clause alone. Changes: `{"rerank": {"blend": true}}`

- right answers gained: `h004`, `h017`, `h030`, `h037`, `h053`, `h059`, `h066`, `h110`; lost: `h008`, `h034`, `h038`, `h045`, `h051` (p = 0.581)
- risky answers added: `h008`, `h035`, `h040`, `h045`, `h083`, `h087`, `h100`; removed: `h004`, `h017`, `h018`, `h019`, `h037`, `h053`, `h104` (p = 1.000)
