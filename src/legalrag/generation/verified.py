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
from legalrag.schemas import CheckedStatement, ContextItem, RetrievedChunk
from legalrag.verify.nli import Verifier, is_verbatim
from legalrag.verify.quotes import (
    complete_list,
    complete_quote,
    for_judge,
    snap_quote,
    without_number,
)
from legalrag.verify.relevance import check_relevance
from legalrag.verify.subject import problem, stops_early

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
    judge: Reranker | None = None  # ``verify.judge_model``: does the clause answer the question?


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


def use_exact_words(statement: CheckedStatement, text_of: dict[str, str]) -> None:
    """Replace a near copy with the contract's own text. ``rule_problem`` stops the rest."""
    for short_id in statement.cited_ids:
        if is_verbatim(text_of[short_id], statement.text):
            return
    for short_id in statement.cited_ids:
        exact = snap_quote(text_of[short_id], statement.text)
        if exact:
            statement.text = exact
            statement.cited_ids = [short_id]
            statement.support = {short_id: 1.0}
            return


def add_list(statement: CheckedStatement, text_of: dict[str, str]) -> None:
    """ "... the following insurance:" says nothing without the list below it."""
    for short_id in statement.cited_ids:
        full = complete_list(text_of[short_id], statement.text)
        if full:
            statement.completed_from, statement.text = statement.text, full
            statement.cited_ids = [short_id]
            statement.support = {short_id: 1.0}
            return


def rule_problem(
    question: str, statement: CheckedStatement, text_of: dict[str, str], stage3: Stage3
) -> str | None:
    """Checks that need no model, run before the relevance check."""
    if stage3.answer.exact_quotes and not any(
        is_verbatim(text_of[i], statement.text) for i in statement.cited_ids
    ):
        return "not the contract's own words"
    return problem(question, statement.text) if stage3.verify.check_subject else None


def complete_statement(statement: CheckedStatement, text_of: dict[str, str]) -> None:
    """Restore the condition a word-for-word quote left out. Paraphrases are not touched."""
    for short_id in statement.cited_ids:
        full = complete_quote(text_of[short_id], statement.text)
        if full:
            statement.completed_from, statement.text = statement.text, full
            statement.cited_ids = [short_id]
            statement.support = {short_id: 1.0}
            return


def judge_agrees(
    question: str, statement: CheckedStatement, judge: Reranker, stage3: Stage3
) -> bool:
    statement.judge_score = round(judge.score(question, [for_judge(statement.text)])[0], 4)
    return statement.judge_score >= stage3.verify.judge_min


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
        if stage3.answer.exact_quotes:  # first: the contract's own words need no entailment score
            use_exact_words(s, text_of)
        if not is_supported(s, stage3.verify.min_entailment):
            correct_citation(s, context)
            continue
        if stage3.answer.complete_quotes:
            complete_statement(s, text_of)
        if stage3.answer.exact_quotes and stops_early(s.text):
            add_list(s, text_of)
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
        if s.kept:
            s.withheld_because = rule_problem(question, s, text_of, stage3)
            s.kept = s.withheld_because is None
        if s.kept and stage3.judge and not stage3.verify.judge_warns:
            s.kept = judge_agrees(question, s, stage3.judge, stage3)  # first: faster than the LLM
        judged = without_number(s.text) if stage3.answer.exact_quotes else s.text
        if s.kept and stage3.verify.check_relevance:
            verdict = check_relevance(llm, question, judged, stage3.verify.relevance_prompt)
            s.answers_question = verdict.answers_question
            s.clause_topic = verdict.clause_topic
            s.kept = verdict.answers_question
        if s.kept and stage3.second:
            # The first judge also wrote the answer, so it tends to repeat its own mistake.
            # One "no" is enough to withhold the statement; the remaining judges are not asked.
            s.second_check = s.kept = all(
                check_relevance(
                    judge, question, judged, stage3.verify.relevance_prompt
                ).answers_question
                for judge in stage3.second
            )
        if s.kept and stage3.judge and stage3.verify.judge_warns:  # changes nothing but the label
            s.doubted = not judge_agrees(question, s, stage3.judge, stage3)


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


@dataclass
class Draft:
    """What the model wrote for each contract, before any check."""

    statements: list[CheckedStatement] = field(default_factory=list)
    raw: list[str] = field(default_factory=list)
    model: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0


def find_evidence(
    question: str,
    docs: Sequence[str],
    retriever: HybridRetriever,
    llm: StructuredClient,
    stage3: Stage3,
    top_k: int,
) -> list[RetrievedChunk]:
    if len(stage3.verify.second_models) != len(stage3.second):
        raise ConfigError("verifier.second_model is set but its client is missing")
    if stage3.verify.judge_model and stage3.judge is None:
        raise ConfigError("verifier.judge_model is set but the model is not loaded")
    also_search = rewrite_query(llm, question) if stage3.answer.rewrite_query else []
    return retrieve_reranked(
        question,
        docs,
        retriever,
        stage3.reranker,
        stage3.rerank.candidate_k,
        top_k,
        also_search,
        stage3.rerank.blend,
    )


def write_draft(
    question: str,
    docs: Sequence[str],
    context: list[ContextItem],
    llm: StructuredClient,
    titles: dict[str, str],
    stage3: Stage3,
) -> Draft:
    """One call per contract, so one contract's clauses cannot answer for another."""
    draft = Draft()
    for doc_id in docs:
        items = [c for c in context if c.retrieved.chunk.doc_id == doc_id]
        if not items:
            continue
        ids = [c.short_id for c in items]
        reply = llm.complete_json(
            build_structured_messages(question, items, titles, stage3.answer.prompt),
            answer_schema(ids, stage3.answer.prompt),
        )
        draft.raw.append(reply.text)
        draft.model = reply.model
        draft.latency_ms += reply.latency_ms
        draft.prompt_tokens += reply.prompt_tokens or 0
        draft.completion_tokens += reply.completion_tokens or 0
        draft.statements += [
            CheckedStatement(doc_id=doc_id, text=s.statement, cited_ids=s.excerpt_ids, support={})
            for s in parse_structured(reply.text, ids)
        ]
    return draft


def unanswered(draft: Draft, docs: Sequence[str]) -> list[str]:
    accepted = {s.doc_id for s in draft.statements if s.kept}
    return [d for d in docs if d not in accepted]


def look_again(
    question: str,
    docs: Sequence[str],
    context: list[ContextItem],
    draft: Draft,
    retriever: HybridRetriever,
    llm: StructuredClient,
    titles: dict[str, str],
    stage3: Stage3,
    top_k: int,
) -> list[ContextItem]:
    """One more try with the next best excerpts of the contracts that have no accepted statement.

    Every check runs again on what comes back. Adds to ``draft`` and returns the longer context.
    """
    missing = unanswered(draft, docs)
    seen = {c.retrieved.chunk.chunk_id for c in context}
    more = [
        r
        for r in find_evidence(question, missing, retriever, llm, stage3, 2 * top_k)
        if r.chunk.chunk_id not in seen
    ]
    if not more:
        return context
    whole = build_context([c.retrieved for c in context] + more)
    fresh = whole[len(context) :]
    second = write_draft(question, missing, fresh, llm, titles, stage3)
    check_statements(question, second.statements, fresh, stage3, llm)
    draft.statements += second.statements
    draft.raw += second.raw
    draft.prompt_tokens += second.prompt_tokens
    draft.completion_tokens += second.completion_tokens
    draft.latency_ms += second.latency_ms
    return whole


def abstain_reason(
    statements: list[CheckedStatement], docs: Sequence[str], minimum: float
) -> str | None:
    """None only if every contract in the question has a statement that passed every check."""
    kept = [s for s in statements if s.kept]
    if not statements:
        return "model_found_no_evidence"
    if not kept and any(is_supported(s, minimum) for s in statements):
        return "no_statement_answers_the_question"
    if not kept:
        return "no_statement_passed_verification"
    if {s.doc_id for s in kept} != set(docs):
        return "a_contract_has_no_accepted_statement"
    return None


def compose_answer(
    question: str,
    docs: Sequence[str],
    context: list[ContextItem],
    draft: Draft,
    titles: dict[str, str],
    stage3: Stage3,
    latency_ms: dict[str, float],
) -> AnswerResult:
    """Deliver the accepted statements, or the fixed refusal text."""
    minimum = stage3.verify.min_entailment
    reason = abstain_reason(draft.statements, docs, minimum)
    if reason:
        resolved = resolve_citations(ABSTENTION_TEXT, context)
    else:
        kept = [s for s in draft.statements if s.kept]
        text = render_statements(kept, docs, titles, minimum)
        resolved = resolve_citations(text, context)
        if resolved.status != "ok":  # e.g. the model typed a stray [C9] inside a statement
            raise LLMError(f"composed answer did not resolve: {resolved.status}")
        resolved.answer_text = text
    resolved.raw_output = "\n".join(draft.raw)
    return AnswerResult(
        question=question,
        doc_ids=list(docs),
        status=resolved.status,
        resolved=resolved,
        retrieved=[c.retrieved for c in context],
        model=draft.model,
        prompt_version=stage3.answer.prompt,
        latency_ms=latency_ms,
        prompt_tokens=draft.prompt_tokens,
        completion_tokens=draft.completion_tokens,
        statements=draft.statements,
        abstain_reason=reason,
    )


def answer_verified(
    question: str,
    doc_ids: Sequence[str],
    retriever: HybridRetriever,
    llm: StructuredClient,
    titles: dict[str, str],
    stage3: Stage3,
    top_k: int,
) -> AnswerResult:
    """The whole pipeline in one call, as the evaluation runs it.

    ``legalrag.workflow`` runs the same steps as a graph; a test keeps the two in agreement.
    """
    docs = list(dict.fromkeys(doc_ids))
    started = time.perf_counter()
    context = build_context(find_evidence(question, docs, retriever, llm, stage3, top_k))
    retrieved = time.perf_counter()
    draft = write_draft(question, docs, context, llm, titles, stage3)
    drafted = time.perf_counter()
    check_statements(question, draft.statements, context, stage3, llm)
    first_ms, checked = draft.latency_ms, time.perf_counter()
    if stage3.answer.second_look and unanswered(draft, docs):
        context = look_again(question, docs, context, draft, retriever, llm, titles, stage3, top_k)
    latency = {
        "retrieve": (retrieved - started) * 1000.0,
        "generate": first_ms,
        "verify": (checked - drafted) * 1000.0,
        "second_look": (time.perf_counter() - checked) * 1000.0,
    }
    return compose_answer(question, docs, context, draft, titles, stage3, latency)
