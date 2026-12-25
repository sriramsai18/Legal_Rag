"""Scoped dense / BM25 / hybrid (RRF) retrieval."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from legalrag.config import RetrievalConfig
from legalrag.errors import ScopeRequiredError, UnknownDocumentError
from legalrag.retrieval.bm25 import BM25Index
from legalrag.retrieval.dense import DenseIndex, Embedder
from legalrag.retrieval.index import keyword_text
from legalrag.retrieval.rrf import reciprocal_rank_fusion
from legalrag.schemas import Chunk, RetrievalMode, RetrievedChunk


class HybridRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        dense: DenseIndex,
        embedder: Embedder,
        cfg: RetrievalConfig,
    ) -> None:
        if dense.size != len(chunks):
            raise ValueError("dense index and chunk list differ in size")
        self.chunks = chunks
        self._dense = dense
        self._embedder = embedder
        self._cfg = cfg
        self._bm25 = BM25Index([keyword_text(c) for c in chunks])
        rows: dict[str, list[int]] = defaultdict(list)
        for row, chunk in enumerate(chunks):
            rows[chunk.doc_id].append(row)
        self._rows_by_doc = dict(rows)

    @property
    def doc_ids(self) -> list[str]:
        return sorted(self._rows_by_doc)

    def _scope_rows(self, doc_ids: Sequence[str]) -> list[int]:
        if not doc_ids:
            raise ScopeRequiredError(
                "No contract selected. Contract questions are ambiguous across a corpus: "
                "provide one or more doc_ids."
            )
        unknown = [d for d in doc_ids if d not in self._rows_by_doc]
        if unknown:
            raise UnknownDocumentError(f"unknown doc_id(s): {', '.join(unknown)}")
        return sorted(row for d in set(doc_ids) for row in self._rows_by_doc[d])

    def retrieve(
        self,
        query: str,
        doc_ids: Sequence[str],
        mode: RetrievalMode = RetrievalMode.HYBRID,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        rows = self._scope_rows(doc_ids)
        k = top_k or self._cfg.top_k
        cand = max(self._cfg.candidate_k, k)

        dense_hits: list[tuple[int, float]] = []
        bm25_hits: list[tuple[int, float]] = []
        if mode in (RetrievalMode.DENSE, RetrievalMode.HYBRID):
            qvec = self._embedder.encode_queries([query])[0]
            dense_hits = self._dense.search(qvec, cand, rows)
        if mode in (RetrievalMode.BM25, RetrievalMode.HYBRID):
            bm25_hits = self._bm25.search(query, cand, rows)

        dense_info = {r: (rank, s) for rank, (r, s) in enumerate(dense_hits, start=1)}
        bm25_info = {r: (rank, s) for rank, (r, s) in enumerate(bm25_hits, start=1)}

        if mode is RetrievalMode.DENSE:
            ordered = [(r, s) for r, s in dense_hits[:k]]
        elif mode is RetrievalMode.BM25:
            ordered = [(r, s) for r, s in bm25_hits[:k]]
        else:
            fused = reciprocal_rank_fusion(
                [[str(r) for r, _ in dense_hits], [str(r) for r, _ in bm25_hits]],
                k=self._cfg.rrf_k,
            )
            ordered = [(int(rid), score) for rid, score in fused[:k]]

        results: list[RetrievedChunk] = []
        for rank, (row, score) in enumerate(ordered, start=1):
            d = dense_info.get(row)
            b = bm25_info.get(row)
            results.append(
                RetrievedChunk(
                    chunk=self.chunks[row],
                    rank=rank,
                    score=score,
                    dense_rank=d[0] if d else None,
                    dense_score=d[1] if d else None,
                    bm25_rank=b[0] if b else None,
                    bm25_score=b[1] if b else None,
                )
            )
        return results
