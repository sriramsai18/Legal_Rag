"""Builds the parts of the pipeline from the settings; shared by the CLI and the API."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from legalrag.cache.semantic import SemanticCache, make_fingerprint
from legalrag.config import RerankConfig, Settings, VerifierConfig
from legalrag.generation.llm_client import OpenAICompatibleClient
from legalrag.generation.prompts import PROMPT_VERSION
from legalrag.generation.structured import ANSWER_PROMPTS
from legalrag.generation.verified import CHECKS_VERSION, Stage3
from legalrag.ingest.download_cuad import read_manifest
from legalrag.library import load_library
from legalrag.pipeline import load_retriever
from legalrag.retrieval.dense import Embedder, build_embedder
from legalrag.retrieval.index import META_FILE, IndexMeta
from legalrag.retrieval.rerank import CrossEncoderReranker
from legalrag.retrieval.rewrite import REWRITE_PROMPT_VERSION
from legalrag.verify.nli import NLIVerifier
from legalrag.verify.relevance import RELEVANCE_PROMPTS
from legalrag.verify.subject import RULES_VERSION

if TYPE_CHECKING:
    from legalrag.service import AskService


JUDGE_TOKENS = 352  # as in training/train_checker.py


def judge_config(cfg: VerifierConfig) -> RerankConfig:
    """The trained judge scores (question, text) pairs, so it runs on the reranker's code."""
    return RerankConfig(
        model_name=cfg.judge_model,
        max_length=JUDGE_TOKENS,
        batch_size=cfg.batch_size,
        device=cfg.device,
        offline=cfg.offline,
    )


def build_stage3(settings: Settings) -> Stage3:
    return Stage3(
        reranker=CrossEncoderReranker(settings.rerank),
        verifier=NLIVerifier(settings.verifier),
        rerank=settings.rerank,
        verify=settings.verifier,
        answer=settings.answer,
        judge=CrossEncoderReranker(judge_config(settings.verifier))
        if settings.verifier.judge_model
        else None,
    )


def second_clients(settings: Settings) -> tuple[OpenAICompatibleClient, ...]:
    """Clients for the independent second check, on the same server as the main model."""
    return tuple(
        OpenAICompatibleClient(settings.llm.model_copy(update={"model": model}))
        for model in settings.verifier.second_models
    )


def answer_fingerprint(
    settings: Settings, embedding: str, pipeline: str, mode: str, top_k: int
) -> str:
    """Everything that can change an answer; a different fingerprint starts an empty cache."""
    meta = IndexMeta.model_validate_json(
        (settings.index_dir / META_FILE).read_text(encoding="utf-8")
    )
    return make_fingerprint(
        {
            "corpus": meta.corpus_version,
            "chunks": meta.chunk_count,
            "embedding": embedding,
            "pipeline": pipeline,
            "mode": mode,
            "top_k": top_k,
            "retrieval": settings.retrieval.model_dump(),
            "rerank": settings.rerank.model_dump(),
            "verifier": settings.verifier.model_dump(),
            "answer": settings.answer.model_dump(),
            "llm": settings.llm.model_dump(),
            "checks": [CHECKS_VERSION, RULES_VERSION],
            "prompts": [
                PROMPT_VERSION,
                REWRITE_PROMPT_VERSION,
                ANSWER_PROMPTS[settings.answer.prompt],
                RELEVANCE_PROMPTS[settings.verifier.relevance_prompt],
            ],
        }
    )


def build_cache(settings: Settings, embedder: Embedder, fingerprint: str) -> SemanticCache:
    return SemanticCache(settings.answer_cache_path, embedder, fingerprint, settings.cache)


def build_service(settings: Settings, use_cache: bool = True) -> AskService:
    """Load every model once. Needs the ``api`` extra (LangGraph)."""
    from legalrag.review import ReviewQueue
    from legalrag.service import AskService, Tracer
    from legalrag.workflow import Parts

    embedder = build_embedder(settings.embedding)
    retriever = load_retriever(settings, embedder)
    top_k = settings.retrieval.top_k
    fingerprint = answer_fingerprint(settings, embedder.name, "verified", "hybrid", top_k)
    parts = Parts(
        retriever=retriever,
        llm=OpenAICompatibleClient(settings.llm),
        stage3=replace(build_stage3(settings), second=second_clients(settings)),
        titles={e.doc_id: e.title for e in read_manifest(settings.manifest_path)},
        top_k=top_k,
        cache=build_cache(settings, embedder, fingerprint) if use_cache else None,
    )
    return AskService(
        parts,
        settings.canonical_dir,
        ReviewQueue(settings.review_path),
        Tracer(settings.trace_dir),
        config_id=fingerprint[:12],
        library=load_library(settings.serve.library) if settings.serve.library else None,
    )
