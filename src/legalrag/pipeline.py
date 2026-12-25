"""Ingestion orchestration (PDF -> canonical -> chunks -> alignment -> indexes) and loading."""

from __future__ import annotations

import json
import time
from pathlib import Path

from pydantic import BaseModel

from legalrag.config import Settings
from legalrag.errors import ConfigError, IndexMismatchError
from legalrag.ingest.align_cuad import (
    AlignedSpan,
    AlignmentReport,
    CuadContract,
    align_contract,
    build_report,
)
from legalrag.ingest.canonical import (
    canonical_version,
    corpus_version,
    load_all_canonical,
    save_canonical,
)
from legalrag.ingest.chunker import UNSTRUCTURED_LABEL, chunk_document, verify_chunk_offsets
from legalrag.ingest.download_cuad import ManifestEntry
from legalrag.ingest.pdf_extract import extract_pdf
from legalrag.retrieval.dense import DenseIndex, Embedder
from legalrag.retrieval.hybrid import HybridRetriever
from legalrag.retrieval.index import (
    DENSE_FILE,
    IndexMeta,
    embedding_text,
    load_chunks,
    save_chunks,
)
from legalrag.schemas import Chunk

SPANS_FILE = "cuad_spans.json"
ALIGNMENT_REPORT_FILE = "alignment_report.json"


class IngestSummary(BaseModel):
    docs: int
    pages: int
    chunks: int
    mean_chunk_chars: float
    max_chunk_chars: int
    multi_page_chunks: int
    unstructured_chunks: int  # chunks in regions where no heading was detected
    corpus_version: str
    embedding_name: str
    alignment: AlignmentReport | None
    seconds: dict[str, float]


def ingest_corpus(
    entries: list[ManifestEntry],
    settings: Settings,
    embedder: Embedder,
    cuad: dict[str, CuadContract] | None,
) -> IngestSummary:
    missing = [e.title for e in entries if not e.pdf]
    if missing:
        raise ConfigError(
            f"{len(missing)} manifest entries have no PDF (first: {missing[0]}). "
            "Run `legalrag download` (needs Zenodo access) or provide CUAD_v1.zip with --zip."
        )
    seconds: dict[str, float] = {}

    def lap(name: str, since: float) -> float:
        seconds[name] = round(time.perf_counter() - since, 2)
        return time.perf_counter()

    t = time.perf_counter()
    for stale in settings.canonical_dir.glob("*.json"):
        stale.unlink()
    docs = []
    for entry in entries:
        assert entry.pdf is not None
        doc = extract_pdf(
            Path(entry.pdf), entry.doc_id, entry.title, settings.ingest.extractor_version
        )
        save_canonical(doc, settings.canonical_dir)
        docs.append(doc)
    t = lap("extract", t)

    chunks: list[Chunk] = []
    for doc in docs:
        doc_chunks = chunk_document(doc, settings.ingest.chunk)
        verify_chunk_offsets(doc, doc_chunks)  # ingestion fails loudly if any offset is wrong
        chunks.extend(doc_chunks)
    t = lap("chunk", t)

    report: AlignmentReport | None = None
    if cuad is not None:
        aligned: dict[str, list[AlignedSpan]] = {}
        for doc in docs:
            aligned[doc.doc_id] = align_contract(doc, cuad[doc.title], settings.ingest.align)
        report = build_report(aligned)
        settings.index_dir.mkdir(parents=True, exist_ok=True)
        spans_payload = {d: [s.model_dump() for s in spans] for d, spans in aligned.items()}
        (settings.index_dir / SPANS_FILE).write_text(json.dumps(spans_payload), encoding="utf-8")
        (settings.index_dir / ALIGNMENT_REPORT_FILE).write_text(
            report.model_dump_json(indent=2), encoding="utf-8"
        )
    t = lap("align", t)

    vectors = embedder.encode_documents([embedding_text(c) for c in chunks])
    dense = DenseIndex(vectors)
    t = lap("embed", t)

    version = corpus_version(docs)
    meta = IndexMeta(
        corpus_version=version,
        chunk_count=len(chunks),
        embedding_name=embedder.name,
        embedding_dim=embedder.dim,
        canonical_versions={d.doc_id: d.canonical_version for d in docs},
    )
    save_chunks(settings.index_dir, chunks, meta)
    dense.save(settings.index_dir / DENSE_FILE)
    lap("write", t)

    lengths = [c.char_end - c.char_start for c in chunks]
    return IngestSummary(
        docs=len(docs),
        pages=sum(len(d.pages) for d in docs),
        chunks=len(chunks),
        mean_chunk_chars=round(sum(lengths) / len(lengths), 1),
        max_chunk_chars=max(lengths),
        multi_page_chunks=sum(c.page_end > c.page_start for c in chunks),
        unstructured_chunks=sum(c.section_path[0] == UNSTRUCTURED_LABEL for c in chunks),
        corpus_version=version,
        embedding_name=embedder.name,
        alignment=report,
        seconds=seconds,
    )


def load_retriever(settings: Settings, embedder: Embedder) -> HybridRetriever:
    chunks, meta = load_chunks(settings.index_dir)
    if meta.embedding_name != embedder.name:
        raise IndexMismatchError(
            f"index was built with {meta.embedding_name} but config uses {embedder.name}; "
            "re-run ingest"
        )
    docs = load_all_canonical(settings.canonical_dir)
    for doc in docs:  # recompute: the stored version string alone would not notice an edited text
        if canonical_version(doc.extractor, doc.text) != doc.canonical_version:
            raise IndexMismatchError(
                f"canonical text of {doc.doc_id} does not match its recorded version; re-run ingest"
            )
    if corpus_version(docs) != meta.corpus_version:
        raise IndexMismatchError("canonical texts changed since the index was built; re-run ingest")
    dense = DenseIndex.load(settings.index_dir / DENSE_FILE)
    return HybridRetriever(chunks, dense, embedder, settings.retrieval)


def load_aligned_spans(settings: Settings) -> dict[str, list[AlignedSpan]]:
    path = settings.index_dir / SPANS_FILE
    if not path.exists():
        return {}
    raw: dict[str, list[dict[str, object]]] = json.loads(path.read_text(encoding="utf-8"))
    return {d: [AlignedSpan.model_validate(s) for s in spans] for d, spans in raw.items()}
