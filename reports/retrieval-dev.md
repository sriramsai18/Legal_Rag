# Evaluation report: retrieval-dev

Generated 2026-12-20T03:35:35+00:00 UTC. Splits: dev. Golden set `c09429742464c455`, corpus `b13ead7bfd894ed2` (633 chunks), embeddings `st:BAAI/bge-base-en-v1.5`, top-k 5, generator `not run`, prompt `answer-v1`.

## Read this first

- Golden labels: 0% reviewed by a human. They were built from CUAD expert labels and checked programmatically and read through by Claude, not by a lawyer.
- The sample is small (20 contracts), so intervals are wide. Compare arms by the 95% Wilson intervals, not by the point estimates alone.
- Latency with the semantic cache is not reported: the cache is built in Stage 4.

## Split: dev (39 questions)

### Retrieval ablation

| arm | hit@k (95% CI) | context recall | context precision | precision@k | MRR | retrieve ms p50 / p95 |
|---|---|---|---|---|---|---|
| dense | 80.0% [60.9%-91.1%] (20/25) | 0.720 | 0.626 | 0.192 | 0.638 | 36 / 47 |
| bm25 | 76.0% [56.6%-88.5%] (19/25) | 0.660 | 0.633 | 0.188 | 0.630 | 0.1 / 0.2 |
| hybrid | 80.0% [60.9%-91.1%] (20/25) | 0.700 | 0.627 | 0.184 | 0.627 | 35 / 48 |

Scored on 25 of 25 answer-expected questions; 0 had no aligned gold evidence and 0 had at least one gold span that failed to align.

## Metric definitions

See the README section *Evaluation metrics*: hit@k, context recall and precision, citation accuracy, abstention precision/recall and the false-answer rate are defined in `src/legalrag/eval/metrics.py` and `runner.py`.
