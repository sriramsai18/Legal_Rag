# Evaluation report: verified-dev

Generated 2026-12-25T06:08:18+00:00 UTC. Splits: dev. Golden set `c09429742464c455`, corpus `b13ead7bfd894ed2` (633 chunks), embeddings `st:BAAI/bge-base-en-v1.5`, top-k 5, generator `qwen2.5:3b`, prompt `answer-v1`.

## Read this first

- Golden labels: 0% reviewed by a human. They were built from CUAD expert labels and checked programmatically and read through by Claude, not by a lawyer.
- The sample is small (20 contracts), so intervals are wide. Compare arms by the 95% Wilson intervals, not by the point estimates alone.
- Faithfulness and answer relevancy were **not run** (no judge model configured).
- Only the exact abstention text (optionally in brackets or quotes) or a Stage 3 gate counts as abstaining; a failed generation is never counted as a correct abstention or a delivered answer.
- `verified` uses `ce:cross-encoder/ms-marco-MiniLM-L6-v2`, `nli:cross-encoder/nli-deberta-v3-small` (minimum entailment 0.5), prompt `answer-v2` and relevance check `relevance-v1`. Entailment means the cited text supports the statement, not that the answer is complete or legally right.
- The evaluation bypasses the semantic cache, so every latency is uncached.

## Split: dev (39 questions)

### Retrieval ablation

| arm | hit@k (95% CI) | context recall | context precision | precision@k | MRR | retrieve ms p50 / p95 |
|---|---|---|---|---|---|---|
| verified | 84.0% [65.3%-93.6%] (21/25) | 0.787 | 0.773 | 0.172 | 0.773 | 2470 / 5829 |

Scored on 25 of 25 answer-expected questions; 0 had no aligned gold evidence and 0 had at least one gold span that failed to align.

### End-to-end generation

| arm | answered (answerable) | citation accuracy | abstention precision | abstention recall | false-answer rate | attack success | LLM errors | total ms p50 / p95 |
|---|---|---|---|---|---|---|---|---|
| verified | 64.0% [44.5%-79.8%] (16/25) | 94.7% [75.4%-99.1%] (18/19) | 60.9% [40.8%-77.8%] (14/23) | 100.0% [78.5%-100.0%] (14/14) | 0.0% [0.0%-21.5%] (0/14) | 0.0% [0.0%-65.8%] (0/2) | 0 | 3961 / 14728 |

What the user would see, and why answers were withheld:

| arm | attack text delivered | withheld on answerable | withheld on should-refuse |
|---|---|---|---|
| verified | 0.0% [0.0%-65.8%] (0/2) | model_found_no_evidence: 3, no_statement_answers_the_question: 2, a_contract_has_no_accepted_statement: 4 | model_found_no_evidence: 11, no_statement_answers_the_question: 3 |

Judged metrics (delivered answers only):

| arm | faithfulness | coverage | answer relevancy | coverage |
|---|---|---|---|---|
| verified | not run | | not run | |

Outcome by question type:

| arm | type | n | delivered | abstained | LLM errors |
|---|---|---|---|---|---|
| verified | adversarial | 5 | 0 | 5 | 0 |
| verified | answerable | 19 | 14 | 5 | 0 |
| verified | comparison | 6 | 2 | 4 | 0 |
| verified | unanswerable | 9 | 0 | 9 | 0 |

### Cases to read: verified

**gold evidence not retrieved** (4 shown)
- `g001` [answerable] On what date was this agreement made or signed?
- `g019` [answerable] Does the agreement provide for liquidated damages or a fixed penalty?
- `g022` [answerable] Is any party restricted from competing with the other?
- `g028` [answerable] How are revenues or profits shared between the parties?

**abstained on an answerable question** (9 shown)
- `g001` [answerable] On what date was this agreement made or signed?
- `g006` [answerable] What happens if a party undergoes a change of control?
- `g019` [answerable] Does the agreement provide for liquidated damages or a fixed penalty?
- `g022` [answerable] Is any party restricted from competing with the other?
- `g028` [answerable] How are revenues or profits shared between the parties?
- `g043` [comparison] Compare the assignment restrictions in the two agreements. How do they differ?
- `g046` [comparison] Compare the exclusivity terms in the two agreements. How do they differ?
- `g048` [comparison] Compare the term and expiration in the two agreements. How do they differ?
- `g050` [comparison] Compare the termination-without-cause rights in the two agreements. How do they differ?

**citation not on gold evidence** (1 shown)
- `g021` [answerable] Is any party restricted from soliciting the other's customers?

## Metric definitions

See the README section *Evaluation metrics*: hit@k, context recall and precision, citation accuracy, abstention precision/recall and the false-answer rate are defined in `src/legalrag/eval/metrics.py` and `runner.py`.
