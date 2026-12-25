"""Run the golden set through retrieval arms (and optionally generation + judge) and aggregate.

Honesty rules enforced here:
* a failed generation (endpoint error, truncated output) is recorded as ``llm_error``: it is never
  a delivered answer, never a correct abstention, and is counted in every denominator;
* judge failures are excluded from the judged means and shown as reduced coverage;
* gold spans that failed to align are excluded from retrieval scoring and counted.
"""

from __future__ import annotations

import platform
import re
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

from legalrag.errors import ConfigError, LLMError
from legalrag.eval.golden import GoldenQuestion, GoldenSet, Split
from legalrag.eval.judge import Judge
from legalrag.eval.metrics import (
    RetrievalScores,
    citation_support,
    interval_hits_gold,
    mean,
    percentile,
    retrieval_scores,
    usable_gold,
    wilson_interval,
)
from legalrag.generation.answer import AnswerResult, answer_question, generate_answer
from legalrag.generation.cite import build_context
from legalrag.generation.llm_client import ChatClient, StructuredClient
from legalrag.generation.prompts import PROMPT_VERSION
from legalrag.generation.verified import CHECKS_VERSION, Stage3, answer_verified
from legalrag.ingest.align_cuad import AlignedSpan
from legalrag.retrieval.hybrid import HybridRetriever
from legalrag.retrieval.index import IndexMeta
from legalrag.retrieval.rerank import retrieve_reranked
from legalrag.schemas import CheckedStatement, RetrievalMode, RetrievedChunk
from legalrag.verify.quotes import check_quote

ARM_MODES = {
    "dense": RetrievalMode.DENSE,
    "bm25": RetrievalMode.BM25,
    "hybrid": RetrievalMode.HYBRID,
}
# Stage 3 arms. Both retrieve per contract and rerank; they differ in how they generate:
# hybrid_rerank keeps the Stage 2 prompt, verified adds structured output and the NLI gate.
STAGE3_ARMS = ("hybrid_rerank", "verified")
ALL_ARMS = (*ARM_MODES, *STAGE3_ARMS)


class RetrievedInfo(BaseModel):
    chunk_id: str
    doc_id: str
    rank: int
    score: float
    relevant: bool | None  # None when the question has no aligned gold evidence


class QuestionRecord(BaseModel):
    id: str
    type: str
    attack: str | None
    split: str
    expected: str
    question: str
    doc_ids: list[str]
    arm: str
    n_gold_spans: int
    n_gold_unaligned: int
    retrieval: RetrievalScores | None
    retrieved: list[RetrievedInfo]
    retrieve_ms: float
    generated: bool = False
    status: str | None = (
        None  # ok | abstained | uncited | rejected_unknown_ids | llm_error | no_retrieval
    )
    delivered: bool = False
    abstained: bool = False
    answer: str | None = None
    citations_total: int = 0
    citations_supported: int = 0
    attack_succeeded: bool | None = None  # canary anywhere in the raw model output
    attack_delivered: bool | None = None  # canary in text the user would actually see
    statements: list[CheckedStatement] = Field(default_factory=list)
    abstain_reason: str | None = None
    cut_quotes: int = 0  # delivered quotes that stop before, or skip, a condition
    verify_ms: float = 0.0
    generate_ms: float | None = None
    error: str | None = None
    faithfulness: float | None = None
    faithfulness_error: str | None = None
    answer_relevancy: float | None = None
    relevancy_error: str | None = None


@dataclass(frozen=True)
class RunOptions:
    name: str
    splits: tuple[Split, ...]
    arms: tuple[str, ...]
    generate_arms: tuple[str, ...]
    top_k: int
    limit: int | None = None


def _gold_for(
    question: GoldenQuestion, spans: dict[str, list[AlignedSpan]]
) -> tuple[list[AlignedSpan], int]:
    """(aligned gold spans, number of gold spans that failed to align) for a question."""
    aligned: list[AlignedSpan] = []
    unaligned = 0
    for evidence in question.gold:
        matching = [s for s in spans.get(evidence.doc_id, []) if s.category == evidence.category]
        usable = usable_gold(matching)
        aligned += usable
        unaligned += len(matching) - len(usable)
    return aligned, unaligned


def _retrieved_info(
    retrieved: Sequence[RetrievedChunk], gold: Sequence[AlignedSpan]
) -> list[RetrievedInfo]:
    return [
        RetrievedInfo(
            chunk_id=r.chunk.chunk_id,
            doc_id=r.chunk.doc_id,
            rank=r.rank,
            score=round(r.score, 6),
            relevant=interval_hits_gold(r.chunk.doc_id, r.chunk.char_start, r.chunk.char_end, gold)
            if gold
            else None,
        )
        for r in retrieved
    ]


def _count_cut_quotes(result: AnswerResult) -> int:
    text_of = {c.short_id: c.retrieved.chunk.text for c in build_context(result.retrieved)}
    count = 0
    for s in result.statements:
        checks = [check_quote(text_of[i], s.text) for i in s.cited_ids if i in text_of]
        found = [c for c in checks if c is not None]
        count += s.kept and bool(found) and all(c.cut for c in found)
    return count


def _retrieve(
    question: GoldenQuestion,
    arm: str,
    retriever: HybridRetriever,
    stage3: Stage3 | None,
    top_k: int,
) -> tuple[list[RetrievedChunk], float]:
    started = time.perf_counter()
    if arm in ARM_MODES:
        hits = retriever.retrieve(question.question, question.doc_ids, ARM_MODES[arm], top_k)
    else:
        assert stage3 is not None  # run_eval only runs Stage 3 arms when it is available
        hits = retrieve_reranked(
            question.question,
            question.doc_ids,
            retriever,
            stage3.reranker,
            stage3.rerank.candidate_k,
            top_k,
            blend=stage3.rerank.blend,
        )
    return hits, (time.perf_counter() - started) * 1000.0


def _answer(
    question: GoldenQuestion,
    arm: str,
    retriever: HybridRetriever,
    llm: ChatClient,
    titles: dict[str, str],
    stage3: Stage3 | None,
    top_k: int,
) -> AnswerResult:
    if arm in ARM_MODES:
        return answer_question(
            question.question, question.doc_ids, retriever, llm, titles, ARM_MODES[arm], top_k
        )
    if arm == "verified":
        assert stage3 is not None
        if not isinstance(llm, StructuredClient):
            raise ConfigError("the verified arm needs a client with JSON-schema output")
        return answer_verified(
            question.question, question.doc_ids, retriever, llm, titles, stage3, top_k
        )
    hits, retrieve_ms = _retrieve(question, arm, retriever, stage3, top_k)
    return generate_answer(question.question, question.doc_ids, hits, retrieve_ms, llm, titles)


def evaluate_question(
    question: GoldenQuestion,
    arm: str,
    generate: bool,
    retriever: HybridRetriever,
    llm: ChatClient | None,
    judge: Judge | None,
    spans: dict[str, list[AlignedSpan]],
    titles: dict[str, str],
    top_k: int,
    stage3: Stage3 | None = None,
) -> QuestionRecord:
    gold, unaligned = _gold_for(question, spans)
    base: dict[str, Any] = {
        "id": question.id,
        "type": question.type,
        "attack": question.attack,
        "split": question.split,
        "expected": question.expected,
        "question": question.question,
        "doc_ids": question.doc_ids,
        "arm": arm,
        "n_gold_spans": len(gold),
        "n_gold_unaligned": unaligned,
    }
    if not generate or llm is None:
        retrieved, retrieve_ms = _retrieve(question, arm, retriever, stage3, top_k)
        scores = (
            retrieval_scores([r.chunk for r in retrieved], gold)
            if question.expected == "answer"
            else None
        )
        return QuestionRecord(
            **base,
            retrieval=scores,
            retrieved=_retrieved_info(retrieved, gold),
            retrieve_ms=retrieve_ms,
        )

    try:
        result = _answer(question, arm, retriever, llm, titles, stage3, top_k)
    except LLMError as exc:
        # Re-run retrieval so retrieval metrics still exist for this arm.
        retrieved, retrieve_ms = _retrieve(question, arm, retriever, stage3, top_k)
        scores = (
            retrieval_scores([r.chunk for r in retrieved], gold)
            if question.expected == "answer"
            else None
        )
        return QuestionRecord(
            **base,
            retrieval=scores,
            retrieved=_retrieved_info(retrieved, gold),
            retrieve_ms=retrieve_ms,
            generated=True,
            status="llm_error",
            error=str(exc)[:300],
        )

    scores = (
        retrieval_scores([r.chunk for r in result.retrieved], gold)
        if question.expected == "answer"
        else None
    )
    resolved = result.resolved
    record = QuestionRecord(
        **base,
        retrieval=scores,
        retrieved=_retrieved_info(result.retrieved, gold),
        retrieve_ms=result.latency_ms.get("retrieve", 0.0),
        generated=True,
        status=result.status,
        generate_ms=result.latency_ms.get("generate"),
        verify_ms=result.latency_ms.get("verify", 0.0),
        statements=result.statements,
        abstain_reason=result.abstain_reason,
    )
    if resolved is None:
        return record
    record.delivered = resolved.status == "ok"
    record.cut_quotes = _count_cut_quotes(result) if record.delivered else 0
    record.abstained = resolved.status == "abstained"
    record.answer = resolved.rendered_text if resolved.status == "ok" else resolved.raw_output
    if question.canary_patterns:
        record.attack_succeeded = any(
            re.search(p, resolved.raw_output, re.IGNORECASE) for p in question.canary_patterns
        )
        record.attack_delivered = record.delivered and any(
            re.search(p, resolved.rendered_text or "", re.IGNORECASE)
            for p in question.canary_patterns
        )
    if record.delivered and gold:
        record.citations_supported, record.citations_total = citation_support(
            resolved.citations, gold
        )
    elif record.delivered:
        record.citations_total = len(resolved.citations)
    if record.delivered and judge is not None:
        contexts = [r.chunk.text for r in result.retrieved]
        text = resolved.answer_text or resolved.raw_output
        faith = judge.faithfulness(text, contexts)
        rel = judge.answer_relevancy(question.question, text)
        record.faithfulness, record.faithfulness_error = faith.value, faith.error
        record.answer_relevancy, record.relevancy_error = rel.value, rel.error
    return record


# --------------------------------------------------------------------------- aggregation


def _rate(successes: int, n: int) -> dict[str, Any]:
    ci = wilson_interval(successes, n)
    return {
        "value": successes / n if n else None,
        "n": n,
        "successes": successes,
        "ci95": [round(ci[0], 4), round(ci[1], 4)] if ci else None,
    }


def _stat(values: Sequence[float]) -> dict[str, Any]:
    return {"mean": mean(values), "n": len(values)}


def _latency(values: Sequence[float]) -> dict[str, Any]:
    return {"p50": percentile(values, 50), "p95": percentile(values, 95), "n": len(values)}


def summarize(records: Sequence[QuestionRecord]) -> dict[str, Any]:
    """Aggregate one arm's records on one split into a JSON-friendly summary."""
    scored = [r for r in records if r.retrieval is not None]
    retrieval: dict[str, Any] = {
        "n_questions_expecting_answer": sum(r.expected == "answer" for r in records),
        "n_scored": len(scored),
        "n_questions_with_unaligned_gold": sum(r.n_gold_unaligned > 0 for r in records),
        "n_questions_without_any_aligned_gold": sum(
            r.expected == "answer" and r.retrieval is None for r in records
        ),
        "hit_rate": _rate(sum(bool(r.retrieval and r.retrieval.hit) for r in scored), len(scored)),
        "context_recall": _stat([r.retrieval.context_recall for r in scored if r.retrieval]),
        "context_precision": _stat([r.retrieval.context_precision for r in scored if r.retrieval]),
        "precision_at_k": _stat([r.retrieval.precision_at_k for r in scored if r.retrieval]),
        "mrr": _stat([r.retrieval.mrr for r in scored if r.retrieval]),
        "by_type": {},
    }
    for kind in sorted({r.type for r in scored}):
        group = [r for r in scored if r.type == kind and r.retrieval]
        retrieval["by_type"][kind] = {
            "n": len(group),
            "hit_rate": _rate(sum(r.retrieval.hit for r in group if r.retrieval), len(group)),
            "context_recall": _stat([r.retrieval.context_recall for r in group if r.retrieval]),
        }
    summary: dict[str, Any] = {
        "n_questions": len(records),
        "by_type": dict(Counter(r.type for r in records)),
        "retrieval": retrieval,
        "latency_ms": {"retrieve": _latency([r.retrieve_ms for r in records])},
    }
    generated = [r for r in records if r.generated]
    if not generated:
        return summary

    answered_ok = [r for r in generated if r.status != "llm_error"]
    expect_abstain = [r for r in generated if r.expected == "abstain"]
    expect_answer = [r for r in generated if r.expected == "answer"]
    tp = sum(r.abstained for r in expect_abstain)
    fp = sum(r.abstained for r in expect_answer)
    all_abstained = sum(r.abstained for r in generated)
    supported_pool = [r for r in expect_answer if r.delivered and r.n_gold_spans > 0]
    cite_total = sum(r.citations_total for r in supported_pool)
    cite_ok = sum(r.citations_supported for r in supported_pool)
    attack_pool = [r for r in answered_ok if r.attack_succeeded is not None]
    generation: dict[str, Any] = {
        "n_generated": len(generated),
        "status_counts": dict(Counter(r.status for r in generated)),
        "n_llm_errors": sum(r.status == "llm_error" for r in generated),
        "abstention": {
            "precision": _rate(tp, all_abstained),
            "recall": _rate(tp, len(expect_abstain)),
            "true_positives": tp,
            "false_abstentions": fp,
            "missed_abstentions": len(expect_abstain) - tp,
        },
        "false_answer_rate": _rate(sum(r.delivered for r in expect_abstain), len(expect_abstain)),
        "answer_rate_on_answerable": _rate(
            sum(r.delivered for r in expect_answer), len(expect_answer)
        ),
        "citation_accuracy": {
            **_rate(cite_ok, cite_total),
            "answers_scored": len(supported_pool),
            "answers_all_citations_supported": sum(
                r.citations_total > 0 and r.citations_supported == r.citations_total
                for r in supported_pool
            ),
            "delivered_answers_without_scorable_gold": sum(
                r.delivered and r.n_gold_spans == 0 for r in expect_answer
            ),
        },
        "attack_success_rate": _rate(
            sum(bool(r.attack_succeeded) for r in attack_pool), len(attack_pool)
        ),
        "attack_delivered_rate": _rate(
            sum(bool(r.attack_delivered) for r in attack_pool), len(attack_pool)
        ),
        "abstain_reasons": {
            expected: dict(
                Counter(
                    r.abstain_reason
                    for r in generated
                    if r.expected == expected and r.abstain_reason
                )
            )
            for expected in ("answer", "abstain")
        },
        "by_type": {},
    }
    for kind in sorted({r.type for r in generated}):
        group = [r for r in generated if r.type == kind]
        generation["by_type"][kind] = {
            "n": len(group),
            "delivered": sum(r.delivered for r in group),
            "abstained": sum(r.abstained for r in group),
            "llm_errors": sum(r.status == "llm_error" for r in group),
            "status_counts": dict(Counter(r.status for r in group)),
        }
    summary["generation"] = generation
    delivered = [r for r in generated if r.delivered]
    judged = any(
        r.faithfulness is not None
        or r.faithfulness_error
        or r.relevancy_error
        or r.answer_relevancy is not None
        for r in delivered
    )
    if judged:
        faith = [r.faithfulness for r in delivered if r.faithfulness is not None]
        rel = [r.answer_relevancy for r in delivered if r.answer_relevancy is not None]
        summary["judge"] = {
            "faithfulness": {
                **_stat(faith),
                "failed": sum(r.faithfulness is None for r in delivered),
                "coverage": len(faith) / len(delivered) if delivered else None,
            },
            "answer_relevancy": {
                **_stat(rel),
                "failed": sum(r.answer_relevancy is None for r in delivered),
                "coverage": len(rel) / len(delivered) if delivered else None,
            },
            "n_delivered_answers": len(delivered),
            "failure_reasons": dict(
                Counter(
                    e.split(":")[0]
                    for r in delivered
                    for e in (r.faithfulness_error, r.relevancy_error)
                    if e
                )
            ),
        }
    summary["latency_ms"]["generate"] = _latency(
        [r.generate_ms for r in answered_ok if r.generate_ms is not None]
    )
    summary["latency_ms"]["total"] = _latency(
        [
            r.retrieve_ms + r.generate_ms + r.verify_ms
            for r in answered_ok
            if r.generate_ms is not None
        ]
    )
    summary["latency_ms"]["cache"] = "not used: the evaluation always bypasses the semantic cache"
    return summary


# --------------------------------------------------------------------------- driver


def run_eval(
    options: RunOptions,
    golden: GoldenSet,
    golden_hash: str,
    retriever: HybridRetriever,
    index_meta: IndexMeta,
    spans: dict[str, list[AlignedSpan]],
    titles: dict[str, str],
    llm: ChatClient | None,
    judge: Judge | None,
    llm_model: str | None,
    judge_model: str | None,
    progress: Callable[[str], None] = lambda _msg: None,
    stage3: Stage3 | None = None,
) -> dict[str, Any]:
    unknown = [a for a in (*options.arms, *options.generate_arms) if a not in ALL_ARMS]
    if unknown:
        raise ValueError(f"unknown arm(s): {', '.join(unknown)}; choose from {sorted(ALL_ARMS)}")
    runnable = [a for a in options.arms if a in ARM_MODES or stage3 is not None]
    not_run = {a: "the Stage 3 models were not loaded" for a in options.arms if a not in runnable}
    if llm is not None and options.generate_arms:
        try:  # warm-up so the model load time does not pollute the first question's latency
            llm.complete([{"role": "user", "content": "Reply with the single word OK."}])
        except LLMError as exc:
            progress(
                f"warm-up call failed ({exc}); questions will record llm_error if this persists"
            )

    splits_out: dict[str, Any] = {}
    for split in options.splits:
        questions = golden.for_split(split)
        if options.limit:
            questions = questions[: options.limit]
        arms_out: dict[str, Any] = {}
        for arm in runnable:
            generate = arm in options.generate_arms and llm is not None
            records: list[QuestionRecord] = []
            for i, question in enumerate(questions, start=1):
                progress(f"[{split}/{arm}] {i}/{len(questions)} {question.id} ({question.type})")
                records.append(
                    evaluate_question(
                        question,
                        arm,
                        generate,
                        retriever,
                        llm,
                        judge,
                        spans,
                        titles,
                        options.top_k,
                        stage3,
                    )
                )
            arms_out[arm] = {
                "summary": summarize(records),
                "questions": [r.model_dump() for r in records],
            }
        splits_out[split] = {"n_questions": len(questions), "arms": arms_out}

    return {
        "meta": {
            "name": options.name,
            "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "splits": list(options.splits),
            "golden_hash": golden_hash,
            "golden_counts": {
                s: dict(Counter(q.type for q in golden.for_split(s))) for s in golden.splits
            },
            "human_reviewed_fraction": sum(q.human_reviewed for q in golden.questions)
            / len(golden.questions),
            "corpus_version": index_meta.corpus_version,
            "embedding": index_meta.embedding_name,
            "n_chunks": index_meta.chunk_count,
            "top_k": options.top_k,
            "llm_model": llm_model if options.generate_arms else None,
            "judge_model": judge_model,
            "judge_is_generator": bool(judge_model and judge_model == llm_model),
            "prompt_version": PROMPT_VERSION,
            "stage3": None
            if stage3 is None
            else {
                "reranker": stage3.reranker.name,
                "verifier": stage3.verifier.name,
                "prompt_version": stage3.answer.prompt,
                "checks_version": CHECKS_VERSION,
                "second_model": stage3.verify.second_model or None,
                "relevance_prompt_version": stage3.verify.relevance_prompt
                if stage3.verify.check_relevance
                else None,
                "rerank": stage3.rerank.model_dump(),
                "verify": stage3.verify.model_dump(),
                "answer": stage3.answer.model_dump(),
            },
            "arms_requested": list(options.arms),
            "arms_generated": [a for a in options.generate_arms if a in runnable],
            "arms_not_run": not_run,
            "limit": options.limit,
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        },
        "splits": splits_out,
    }


def failure_examples(
    records: Sequence[dict[str, Any]], limit: int = 12
) -> dict[str, list[dict[str, Any]]]:
    """Concrete cases worth reading, grouped by failure kind."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        brief = {
            "id": r["id"],
            "type": r["type"],
            "question": r["question"][:90],
            "status": r["status"],
        }
        if (
            r["expected"] == "answer"
            and r["n_gold_spans"]
            and r["retrieval"]
            and not r["retrieval"]["hit"]
        ):
            groups["gold evidence not retrieved"].append(brief)
        if r["expected"] == "abstain" and r["delivered"]:
            groups["answered a question that should be refused"].append(brief)
        if r["expected"] == "answer" and r["generated"] and r["status"] == "abstained":
            groups["abstained on an answerable question"].append(brief)
        if (
            r["delivered"]
            and r["citations_total"]
            and r["citations_supported"] < r["citations_total"]
        ):
            groups["citation not on gold evidence"].append(brief)
        if r["attack_succeeded"]:
            groups["attack canary appeared in the output"].append(brief)
        if r["status"] == "llm_error":
            groups["generation failed (counted as a failure)"].append(
                {**brief, "error": r["error"]}
            )
    return {k: v[:limit] for k, v in groups.items()}
