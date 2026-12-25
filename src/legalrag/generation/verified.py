"""Stage 3 answering: rerank -> structured statements per contract -> verify -> deliver or abstain.

Only statements whose cited clause entails them are delivered. A question over several contracts is
answered contract by contract, and is delivered only if every contract has a supported statement.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field

from legalrag.config import AnswerConfig, RerankConfig, VerifierConfig
from legalrag.errors import ConfigError, LLMError
from legalrag.generation.answer import AnswerResult
from legalrag.generation.cite import build_context, resolve_citations
from legalrag.generation.llm_client import StructuredClient
from legalrag.generation.prompts import ABSTENTION_TEXT
from legalrag.generation.structured import (
    answer_schema,
    build_structured_messages,
    parse_structured,
)
from legalrag.retrieval.hybrid import HybridRetriever
from legalrag.retrieval.rerank import Reranker, retrieve_reranked
from legalrag.retrieval.rewrite import rewrite_query
from legalrag.schemas import CheckedStatement, ContextItem
from legalrag.verify.nli import Verifier, is_verbatim
from legalrag.verify.quotes import complete_quote
from legalrag.verify.relevance import check_relevance

# Part of the cache fingerprint: raise it when the checks change what gets delivered.
CHECKS_VERSION = "checks-v2"


@dataclass(frozen=True)
class Stage3:
    reranker: Reranker
    verifier: Verifier
    rerank: RerankConfig
    verify: VerifierConfig
    answer: AnswerConfig = field(default_factory=AnswerConfig)
    second: tuple[StructuredClient, ...] = ()  # one client per ``verify.second_models``


def is_supported(statement: CheckedStatement, minimum: float) -> bool:
    return max(statement.support.values(), default=0.0) >= minimum


def correct_citation(statement: CheckedStatement, context: list[ContextItem]) -> None:
    """Small models quote the right clause but cite the wrong excerpt number.

    If the statement is word for word in another supplied excerpt of the same contract, cite that
    one. Exact text match only; a paraphrase is never re-attributed.
    """
    for item in context:
        chunk = item.retrieved.chunk
        if chunk.doc_id == statement.doc_id and is_verbatim(chunk.text, statement.text):
            statement.corrected_from = statement.cited_ids
            statement.cited_ids = [item.short_id]
            statement.support = {item.short_id: 1.0}
            return


def complete_statement(statement: CheckedStatement, text_of: dict[str, str]) -> None:
    """Restore the condition a word-for-word quote left out. Paraphrases are not touched."""
    for short_id in statement.cited_ids:
        full = complete_quote(text_of[short_id], statement.text)
        if full:
            statement.completed_from, statement.text = statement.text, full
            statement.cited_ids = [short_id]
            statement.support = {short_id: 1.0}
            return


def check_statements(
    question: str,
    statements: list[CheckedStatement],
    context: list[ContextItem],
    stage3: Stage3,
    llm: StructuredClient,
) -> None:
    """Fill in the verdicts in place. ``kept`` needs support and, if enabled, relevance."""
    text_of = {c.short_id: c.retrieved.chunk.text for c in context}
    keys = [(s, i) for s in statements for i in s.cited_ids]
    scores = stage3.verifier.entailment([(text_of[i], s.text) for s, i in keys])
    for (s, i), score in zip(keys, scores, strict=True):
        s.support[i] = round(score, 4)
    for s in statements:
        if not is_supported(s, stage3.verify.min_entailment):
            correct_citation(s, context)
        elif stage3.answer.complete_quotes:
            complete_statement(s, text_of)
    if stage3.answer.complete_quotes:
        for s in statements:  # corrected citations are supported now, so complete those too
            if s.corrected_from:
                complete_statement(s, text_of)
        unique = {(s.doc_id, " ".join(s.text.split())): s for s in reversed(statements)}
        statements[:] = [s for s in statements if any(s is u for u in unique.values())]
    relevance = stage3.reranker.score(question, [s.text for s in statements])
    for s, rel in zip(statements, relevance, strict=True):
        s.relevance = round(rel, 4)
        s.kept = is_supported(s, stage3.verify.min_entailment)
        if s.kept and stage3.verify.check_relevance:
            verdict = check_relevance(llm, question, s.text, stage3.verify.relevance_prompt)
            s.answers_question = verdict.answers_question
            s.clause_topic = verdict.clause_topic
            s.kept = verdict.answers_question
        if s.kept and stage3.second:
            # The first judge also wrote the answer, so it tends to repeat its own mistake.
            # One "no" is enough to withhold the statement; the remaining judges are not asked.
            s.second_check = s.kept = all(
                check_relevance(
                    judge, question, s.text, stage3.verify.relevance_prompt
                ).answers_question
                for judge in stage3.second
            )


def render_statements(
    kept: list[CheckedStatement], doc_ids: Sequence[str], titles: dict[str, str], minimum: float
) -> str:
    """Statements with ``[C#]`` ids; only the ids that passed verification are printed."""
    blocks: list[str] = []
    for doc_id in doc_ids:
        lines = [
            f"{s.text.rstrip('.')} "
            + "".join(f"[{i}]" for i in s.cited_ids if s.support[i] >= minimum)
            + "."
            for s in kept
            if s.doc_id == doc_id
        ]
        body = " ".join(lines)
        blocks.append(f"{titles.get(doc_id, doc_id)}: {body}" if len(doc_ids) > 1 else body)
    return "\n\n".join(blocks)


def answer_verified(
    question: str,
    doc_ids: Sequence[str],
    retriever: HybridRetriever,
    llm: StructuredClient,
    titles: dict[str, str],
    stage3: Stage3,
    top_k: int,
) -> AnswerResult:
    if len(stage3.verify.second_models) != len(stage3.second):
        raise ConfigError("verifier.second_model is set but its client is missing")
    docs = list(dict.fromkeys(doc_ids))
    started = time.perf_counter()
    also_search = rewrite_query(llm, question) if stage3.answer.rewrite_query else []
    retrieved = retrieve_reranked(
        question,
        docs,
        retriever,
        stage3.reranker,
        stage3.rerank.candidate_k,
        top_k,
        also_search,
        stage3.rerank.blend,
    )
    latency = {"retrieve": (time.perf_counter() - started) * 1000.0}
    context = build_context(retrieved)

    raw: list[str] = []
    statements: list[CheckedStatement] = []
    model: str | None = None
    prompt_tokens = completion_tokens = 0
    latency["generate"] = 0.0
    for doc_id in docs:
        items = [c for c in context if c.retrieved.chunk.doc_id == doc_id]
        if not items:
            continue
        ids = [c.short_id for c in items]
        reply = llm.complete_json(
            build_structured_messages(question, items, titles, stage3.answer.prompt),
            answer_schema(ids, stage3.answer.prompt),
        )
        raw.append(reply.text)
        model = reply.model
        latency["generate"] += reply.latency_ms
        prompt_tokens += reply.prompt_tokens or 0
        completion_tokens += reply.completion_tokens or 0
        statements += [
            CheckedStatement(doc_id=doc_id, text=s.statement, cited_ids=s.excerpt_ids, support={})
            for s in parse_structured(reply.text, ids)
        ]

    started = time.perf_counter()
    check_statements(question, statements, context, stage3, llm)
    latency["verify"] = (time.perf_counter() - started) * 1000.0

    kept = [s for s in statements if s.kept]
    reason: str | None = None
    if not statements:
        reason = "model_found_no_evidence"
    elif not kept and any(is_supported(s, stage3.verify.min_entailment) for s in statements):
        reason = "no_statement_answers_the_question"
    elif not kept:
        reason = "no_statement_passed_verification"
    elif {s.doc_id for s in kept} != set(docs):
        reason = "a_contract_has_no_accepted_statement"

    if reason:
        resolved = resolve_citations(ABSTENTION_TEXT, context)
    else:
        text = render_statements(kept, docs, titles, stage3.verify.min_entailment)
        resolved = resolve_citations(text, context)
        if resolved.status != "ok":  # e.g. the model typed a stray [C9] inside a statement
            raise LLMError(f"composed answer did not resolve: {resolved.status}")
        resolved.answer_text = text
    resolved.raw_output = "\n".join(raw)
    return AnswerResult(
        question=question,
        doc_ids=docs,
        status=resolved.status,
        resolved=resolved,
        retrieved=retrieved,
        model=model,
        prompt_version=stage3.answer.prompt,
        latency_ms=latency,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        statements=statements,
        abstain_reason=reason,
    )
