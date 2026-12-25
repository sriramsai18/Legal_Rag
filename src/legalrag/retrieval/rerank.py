"""Cross-encoder reranking on top of the scoped hybrid candidates (Stage 3).

Each contract in scope gets its own candidate pool and its own ``top_k``. A pooled top-k lets one
contract crowd the other out, which left three of six dev comparison questions without evidence
for one side.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np

from legalrag.config import RerankConfig
from legalrag.cross_encoder import load_cross_encoder
from legalrag.retrieval.hybrid import HybridRetriever
from legalrag.retrieval.rrf import reciprocal_rank_fusion
from legalrag.schemas import Chunk, RetrievalMode, RetrievedChunk


class Reranker(Protocol):
    name: str

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        """Relevance in [0, 1] of each text to the query, in input order."""
        ...


class CrossEncoderReranker:
    def __init__(self, cfg: RerankConfig) -> None:
        self._model = load_cross_encoder(cfg.model_name, cfg.device, cfg.offline, cfg.max_length)
        self._batch = cfg.batch_size
        self.name = f"ce:{cfg.model_name}"

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        import torch

        logits = self._model.predict(
            [(query, t) for t in texts],
            batch_size=self._batch,
            activation_fn=torch.nn.Identity(),  # raw logits: model defaults differ
            show_progress_bar=False,
        )
        return [float(x) for x in 1.0 / (1.0 + np.exp(-np.asarray(logits, dtype=np.float64)))]


def rerank_text(chunk: Chunk) -> str:
    """Section titles + clause text: headings such as "9.6 Applicable Law" carry the topic."""
    return f"{' > '.join(chunk.section_path)}\n{chunk.text}"


def retrieve_reranked(
    question: str,
    doc_ids: Sequence[str],
    retriever: HybridRetriever,
    reranker: Reranker,
    candidate_k: int,
    top_k: int,
    also_search: Sequence[str] = (),
    blend: bool = False,
) -> list[RetrievedChunk]:
    """Best ``top_k`` chunks *per contract*, interleaved by per-contract rank.

    ``also_search`` holds rewordings of the question: they add candidates, and a chunk is ranked by
    its best score over all wordings. ``blend`` fuses the reranker's order with the search order, so
    the reranker cannot bury a clause that both searches ranked high.
    """
    queries = [question, *also_search]
    per_doc: list[list[RetrievedChunk]] = []
    for doc_id in dict.fromkeys(doc_ids):
        found: dict[str, RetrievedChunk] = {}
        for query in queries:
            for hit in retriever.retrieve(query, [doc_id], RetrievalMode.HYBRID, candidate_k):
                found.setdefault(hit.chunk.chunk_id, hit)
        pool = list(found.values())
        texts = [rerank_text(r.chunk) for r in pool]
        scores = [max(s) for s in zip(*(reranker.score(q, texts) for q in queries), strict=True)]
        order = sorted(range(len(pool)), key=lambda i: (-scores[i], i))
        if blend:
            by_search = [str(i) for i in range(len(pool))]
            fused = reciprocal_rank_fusion([by_search, [str(i) for i in order]])
            order = [int(i) for i, _ in fused]
        order = order[:top_k]
        per_doc.append([pool[i].model_copy(update={"score": scores[i]}) for i in order])
    merged = [
        hits[i]
        for i in range(max(map(len, per_doc), default=0))
        for hits in per_doc
        if i < len(hits)
    ]
    return [r.model_copy(update={"rank": rank}) for rank, r in enumerate(merged, start=1)]
