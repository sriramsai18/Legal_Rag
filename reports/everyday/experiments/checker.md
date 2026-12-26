# Experiment group: checker

Dev split, 40 questions (30 answerable, 10 to refuse), golden set `99d2f8fb0bc5f929`.

| trial | right | risky shown | false answers | off-label | cut quotes | clause retrieved | LLM s/question | verdict |
|---|---|---|---|---|---|---|---|---|
| baseline | 18/30 | 4/22 shown | 1/10 | 3 | 0 | 28/30 | 3.1 | reference |
| judge-extra | 17/30 | 1/18 shown | 1/10 | 0 | 0 | 28/30 | 2.8 | PROMISING: safer, but could be luck |
| judge-instead | 11/30 | 1/12 shown | 1/10 | 0 | 0 | 28/30 | 2.4 | TRADE-OFF: safer, but fewer right answers |
| rank-trained | 17/30 | 6/23 shown | 1/10 | 5 | 0 | 28/30 | 3.2 | REJECT: more risky answers shown |
| rank-and-judge | 15/30 | 3/18 shown | 1/10 | 2 | 0 | 28/30 | 2.7 | TRADE-OFF: safer, but fewer right answers |
| rank-and-judge-alone | 13/30 | 2/15 shown | 1/10 | 1 | 0 | 28/30 | 2.4 | TRADE-OFF: safer, but fewer right answers |

* **right**: delivered, every citation on a CUAD-labelled clause, no condition cut off.
* **risky shown**: every other delivered answer: a false answer, an off-label citation (CUAD labels are not complete, so some of these are fine) or a cut-off condition.
* p-values are exact and paired. They are not corrected for the number of trials, so the more trials, the likelier a lucky win. The gate split decides.
* LLM seconds include replayed replies at their original speed.

## judge-extra: PROMISING: safer, but could be luck

The trained judge must agree with the LLM's own check, so it can only withhold answers. Changes: `{"verifier": {"judge_model": "checker/judge@4e6077c3", "judge_min": 0.5}}`

- right answers gained: none; lost: `e06` (p = 1.000)
- risky answers added: none; removed: `e09`, `e18`, `e19` (p = 0.250)

## judge-instead: TRADE-OFF: safer, but fewer right answers

The trained judge replaces the LLM's check, which refuses many right answers. Changes: `{"verifier": {"judge_model": "checker/judge@4e6077c3", "judge_min": 0.9, "check_relevance": false}}`

- right answers gained: `e11`; lost: `e06`, `e08`, `e12`, `e13`, `e14`, `e25`, `e26`, `e30` (p = 0.039)
- risky answers added: `e36`; removed: `e09`, `e18`, `e19`, `e37` (p = 0.375)

## rank-trained: REJECT: more risky answers shown

The trained reranker, still blended with the search order, finds the right clause more often. Changes: `{"rerank": {"model_name": "checker/rerank@d8944f4d"}}`

- right answers gained: `e07`, `e11`, `e16`; lost: `e13`, `e25`, `e26`, `e30` (p = 1.000)
- risky answers added: `e26`, `e30`; removed: none (p = 0.500)

## rank-and-judge: TRADE-OFF: safer, but fewer right answers

Better ranking brings more clauses, right and wrong; the judge may stop the wrong ones. Changes: `{"rerank": {"model_name": "checker/rerank@d8944f4d"}, "verifier": {"judge_model": "checker/judge@4e6077c3", "judge_min": 0.5}}`

- right answers gained: `e07`, `e11`; lost: `e06`, `e12`, `e13`, `e25`, `e26` (p = 0.453)
- risky answers added: `e26`; removed: `e09`, `e18` (p = 1.000)

## rank-and-judge-alone: TRADE-OFF: safer, but fewer right answers

Better ranking, and the trained judge decides alone, because the LLM's check loses right answers. Changes: `{"rerank": {"model_name": "checker/rerank@d8944f4d"}, "verifier": {"judge_model": "checker/judge@4e6077c3", "judge_min": 0.9, "check_relevance": false}}`

- right answers gained: `e07`, `e11`; lost: `e06`, `e08`, `e12`, `e13`, `e14`, `e26`, `e30` (p = 0.180)
- risky answers added: `e26`, `e36`; removed: `e09`, `e18`, `e19`, `e37` (p = 0.688)
