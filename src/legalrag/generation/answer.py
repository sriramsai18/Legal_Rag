"""Retrieve -> generate -> resolve citations, for one scoped question."""

from __future__ import annotations

import time
from collections.abc import Sequence

from pydantic import BaseModel, Field

from legalrag.generation.cite import build_context, resolve_citations
from legalrag.generation.llm_client import ChatClient
from legalrag.generation.prompts import PROMPT_VERSION, build_messages
from legalrag.retrieval.hybrid import HybridRetriever
from legalrag.schemas import CheckedStatement, ResolvedAnswer, RetrievalMode, RetrievedChunk


class AnswerResult(BaseModel):
    question: str
    doc_ids: list[str]
    status: str  # ResolvedAnswer.status, or "no_retrieval"
    resolved: ResolvedAnswer | None
    retrieved: list[RetrievedChunk]
    model: str | None
    prompt_version: str
    latency_ms: dict[str, float]
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    statements: list[CheckedStatement] = Field(default_factory=list)  # Stage 3 only
    cached_from: str | None = None  # the question originally answered, on a cache hit
    abstain_reason: str | None = None  # Stage 3 only: which gate stopped the answer


def answer_question(
    question: str,
    doc_ids: Sequence[str],
    retriever: HybridRetriever,
    llm: ChatClient,
    titles: dict[str, str],
    mode: RetrievalMode = RetrievalMode.HYBRID,
    top_k: int | None = None,
) -> AnswerResult:
    started = time.perf_counter()
    retrieved = retriever.retrieve(question, doc_ids, mode=mode, top_k=top_k)
    retrieve_ms = (time.perf_counter() - started) * 1000.0
    return generate_answer(question, doc_ids, retrieved, retrieve_ms, llm, titles)


def generate_answer(
    question: str,
    doc_ids: Sequence[str],
    retrieved: list[RetrievedChunk],
    retrieve_ms: float,
    llm: ChatClient,
    titles: dict[str, str],
) -> AnswerResult:
    """The Stage 2 free-text prompt on already retrieved chunks."""
    latency = {"retrieve": retrieve_ms}
    if not retrieved:
        return AnswerResult(
            question=question,
            doc_ids=list(doc_ids),
            status="no_retrieval",
            resolved=None,
            retrieved=[],
            model=None,
            prompt_version=PROMPT_VERSION,
            latency_ms=latency,
        )
    context = build_context(retrieved)
    result = llm.complete(build_messages(question, context, titles))
    latency["generate"] = result.latency_ms
    resolved = resolve_citations(result.text, context)
    return AnswerResult(
        question=question,
        doc_ids=list(doc_ids),
        status=resolved.status,
        resolved=resolved,
        retrieved=retrieved,
        model=result.model,
        prompt_version=PROMPT_VERSION,
        latency_ms=latency,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
    )
