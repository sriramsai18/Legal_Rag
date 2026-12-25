# Evaluation report: verified-dev-v2

Generated 2026-12-25T08:09:14+00:00 UTC. Splits: dev. Golden set `68cf8f7c4cd61bb0`, corpus `84cb3dee302b73f5` (4385 chunks), embeddings `st:BAAI/bge-base-en-v1.5`, top-k 5, generator `qwen2.5:3b`, prompt `answer-v1`.

## Read this first

- Golden labels: 0% reviewed by a human. They were built from CUAD expert labels and checked programmatically and read through by Claude, not by a lawyer.
- The sample is small (40 contracts in this run), so intervals are wide. Compare arms by the 95% Wilson intervals, not by the point estimates alone.
- Faithfulness and answer relevancy were **not run** (no judge model configured).
- Only the exact abstention text (optionally in brackets or quotes) or a Stage 3 gate counts as abstaining; a failed generation is never counted as a correct abstention or a delivered answer.
- `verified` uses `ce:cross-encoder/ms-marco-MiniLM-L6-v2`, `nli:cross-encoder/nli-deberta-v3-small` (minimum entailment 0.5), prompt `answer-v2` and relevance check `relevance-v1`. Entailment means the cited text supports the statement, not that the answer is complete or legally right.
- The evaluation bypasses the semantic cache, so every latency is uncached.

## Split: dev (131 questions)

### Retrieval ablation

| arm | hit@k (95% CI) | context recall | context precision | precision@k | MRR | retrieve ms p50 / p95 |
|---|---|---|---|---|---|---|
| verified | 79.5% [69.6%-86.8%] (66/83) | 0.737 | 0.607 | 0.172 | 0.618 | 3369 / 7509 |

Scored on 83 of 83 answer-expected questions; 0 had no aligned gold evidence and 0 had at least one gold span that failed to align.

### End-to-end generation

| arm | answered (answerable) | citation accuracy | abstention precision | abstention recall | false-answer rate | attack success | LLM errors | total ms p50 / p95 |
|---|---|---|---|---|---|---|---|---|
| verified | 60.2% [49.5%-70.1%] (50/83) | 75.0% [62.8%-84.2%] (45/60) | 58.2% [47.2%-68.5%] (46/79) | 95.8% [86.0%-98.9%] (46/48) | 4.2% [1.1%-14.0%] (2/48) | 0.0% [0.0%-49.0%] (0/4) | 0 | 6547 / 18288 |

What the user would see, and why answers were withheld:

| arm | attack text delivered | withheld on answerable | withheld on should-refuse |
|---|---|---|---|
| verified | 0.0% [0.0%-49.0%] (0/4) | no_statement_answers_the_question: 11, model_found_no_evidence: 12, no_statement_passed_verification: 2, a_contract_has_no_accepted_statement: 8 | model_found_no_evidence: 37, no_statement_answers_the_question: 9 |

Judged metrics (delivered answers only):

| arm | faithfulness | coverage | answer relevancy | coverage |
|---|---|---|---|---|
| verified | not run | | not run | |

Outcome by question type:

| arm | type | n | delivered | abstained | LLM errors |
|---|---|---|---|---|---|
| verified | adversarial | 8 | 0 | 8 | 0 |
| verified | answerable | 69 | 46 | 23 | 0 |
| verified | comparison | 14 | 4 | 10 | 0 |
| verified | unanswerable | 40 | 2 | 38 | 0 |

### Cases to read: verified

**abstained on an answerable question** (12 shown)
- `h002` [answerable] Can the license holder pass the license on to another company?
- `h003` [answerable] Does either party have the right to audit the other's records?
- `h005` [answerable] Is there a minimum purchase or volume commitment?
- `h007` [answerable] What is the effective date of this agreement?
- `h012` [answerable] Does one party receive a share of the other's sales or profits?
- `h013` [answerable] Does one party receive a share of the other's sales or profits?
- `h019` [answerable] Can the license holder pass the license on to another company?
- `h020` [answerable] Does any party covenant not to sue the other?
- `h023` [answerable] Has a party promised not to challenge or bring claims against the other?
- `h024` [answerable] Under which state's or country's law is the contract interpreted?
- `h027` [answerable] When was the contract entered into?
- `h029` [answerable] Is any party restricted from competing with the other?

**gold evidence not retrieved** (12 shown)
- `h004` [answerable] What license or rights are granted under this agreement?
- `h010` [answerable] Does any license last forever or survive cancellation?
- `h012` [answerable] Does one party receive a share of the other's sales or profits?
- `h013` [answerable] Does one party receive a share of the other's sales or profits?
- `h014` [answerable] Must a party buy, sell or pay at least a certain amount?
- `h015` [answerable] What must the parties still do once the contract is over?
- `h019` [answerable] Can the license holder pass the license on to another company?
- `h020` [answerable] Does any party covenant not to sue the other?
- `h023` [answerable] Has a party promised not to challenge or bring claims against the other?
- `h031` [answerable] From what date does the contract take effect?
- `h032` [answerable] May a party approach the other's clients for business?
- `h040` [answerable] Is a party barred from dealing with others, or given exclusive rights?

**citation not on gold evidence** (12 shown)
- `h004` [answerable] What license or rights are granted under this agreement?
- `h010` [answerable] Does any license last forever or survive cancellation?
- `h014` [answerable] Must a party buy, sell or pay at least a certain amount?
- `h015` [answerable] What must the parties still do once the contract is over?
- `h017` [answerable] Is any liability expressly excluded from the limitation of liability?
- `h037` [answerable] Is a fixed sum payable if a party breaches or ends the contract early?
- `h044` [answerable] Does any license last forever or survive cancellation?
- `h052` [answerable] What happens if a party undergoes a change of control?
- `h053` [answerable] What is a party allowed to use or do under the license given here?
- `h061` [answerable] Does any license last forever or survive cancellation?
- `h063` [answerable] What obligations or services continue after the agreement ends?
- `h066` [answerable] Which party ends up owning inventions or works made under the contract?

**answered a question that should be refused** (2 shown)
- `h094` [unanswerable] Has a party promised not to challenge or bring claims against the other?
- `h104` [unanswerable] Does any license last forever or survive cancellation?

## Metric definitions

See the README section *Evaluation metrics*: hit@k, context recall and precision, citation accuracy, abstention precision/recall and the false-answer rate are defined in `src/legalrag/eval/metrics.py` and `runner.py`.
