# Experiment group: checker

Dev split, 131 questions (83 answerable, 48 to refuse), golden set `0e4edb07981c7500`.

| trial | right | risky shown | false answers | off-label | cut quotes | clause retrieved | LLM s/question | verdict |
|---|---|---|---|---|---|---|---|---|
| baseline | 37/83 | 7/44 shown | 0/48 | 7 | 0 | 70/83 | 3.6 | reference |
| judge-extra | 35/83 | 5/40 shown | 0/48 | 5 | 0 | 70/83 | 3.6 | TRADE-OFF: safer, but fewer right answers |
| judge-instead | 39/83 | 4/43 shown | 0/48 | 4 | 0 | 70/83 | 3.1 | PROMISING: better, but could be luck |
| rank-trained | 35/83 | 13/48 shown | 1/48 | 11 | 1 | 78/83 | 3.1 | REJECT: more false answers |
| rank-and-judge | 39/83 | 3/42 shown | 0/48 | 3 | 0 | 78/83 | 3.0 | PROMISING: better, but could be luck |
| rank-and-judge-alone | 42/83 | 2/44 shown | 0/48 | 2 | 0 | 78/83 | 2.6 | PROMISING: better, but could be luck |

* **right**: delivered, every citation on a CUAD-labelled clause, no condition cut off.
* **risky shown**: every other delivered answer: a false answer, an off-label citation (CUAD labels are not complete, so some of these are fine) or a cut-off condition.
* p-values are exact and paired. They are not corrected for the number of trials, so the more trials, the likelier a lucky win. The gate split decides.
* LLM seconds include replayed replies at their original speed.

## judge-extra: TRADE-OFF: safer, but fewer right answers

The trained judge must agree with the LLM's own check, so it can only withhold answers. Changes: `{"verifier": {"judge_model": "checker/judge@4e6077c3", "judge_min": 0.5}}`

- right answers gained: `h035`; lost: `h030`, `h053`, `h110` (p = 0.625)
- risky answers added: none; removed: `h035`, `h063` (p = 0.500)

## judge-instead: PROMISING: better, but could be luck

The trained judge replaces the LLM's check, which refuses many right answers. Changes: `{"verifier": {"judge_model": "checker/judge@4e6077c3", "judge_min": 0.9, "check_relevance": false}}`

- right answers gained: `h002`, `h003`, `h034`, `h035`, `h049`, `h115`, `h118`; lost: `h030`, `h050`, `h053`, `h066`, `h122` (p = 0.774)
- risky answers added: `h027`; removed: `h015`, `h035`, `h061`, `h063` (p = 0.375)

## rank-trained: REJECT: more false answers

The trained reranker, still blended with the search order, finds the right clause more often. Changes: `{"rerank": {"model_name": "checker/rerank@d8944f4d"}}`

- right answers gained: `h008`, `h020`, `h065`, `h068`, `h112`, `h116`; lost: `h016`, `h030`, `h048`, `h053`, `h069`, `h110`, `h120`, `h122` (p = 0.791)
- risky answers added: `h004`, `h018`, `h030`, `h053`, `h078`, `h110`, `h120`, `h122`; removed: `h035`, `h068` (p = 0.109)

## rank-and-judge: PROMISING: better, but could be luck

Better ranking brings more clauses, right and wrong; the judge may stop the wrong ones. Changes: `{"rerank": {"model_name": "checker/rerank@d8944f4d"}, "verifier": {"judge_model": "checker/judge@4e6077c3", "judge_min": 0.5}}`

- right answers gained: `h008`, `h020`, `h052`, `h065`, `h068`, `h112`, `h116`; lost: `h016`, `h030`, `h048`, `h069`, `h110` (p = 0.774)
- risky answers added: none; removed: `h035`, `h052`, `h063`, `h068` (p = 0.125)

## rank-and-judge-alone: PROMISING: better, but could be luck

Better ranking, and the trained judge decides alone, because the LLM's check loses right answers. Changes: `{"rerank": {"model_name": "checker/rerank@d8944f4d"}, "verifier": {"judge_model": "checker/judge@4e6077c3", "judge_min": 0.9, "check_relevance": false}}`

- right answers gained: `h003`, `h008`, `h020`, `h034`, `h049`, `h052`, `h065`, `h068`, `h115`, `h116`, `h118`; lost: `h016`, `h030`, `h050`, `h053`, `h066`, `h069` (p = 0.332)
- risky answers added: `h027`; removed: `h015`, `h035`, `h052`, `h061`, `h063`, `h068` (p = 0.125)
