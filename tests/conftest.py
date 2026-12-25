from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from legalrag.config import CuadConfig, PathsConfig, Settings
from legalrag.ingest.canonical import load_all_canonical
from legalrag.ingest.download_cuad import ManifestEntry
from legalrag.ingest.synthetic_pdfs import render_text_pdf
from legalrag.pipeline import IngestSummary, ingest_corpus, load_retriever
from legalrag.retrieval.dense import HashingEmbedder
from legalrag.retrieval.hybrid import HybridRetriever
from legalrag.schemas import CanonicalDoc, Chunk
from tests.helpers import contract_text


@dataclass
class MiniCorpus:
    settings: Settings
    embedder: HashingEmbedder
    entries: list[ManifestEntry]
    summary: IngestSummary
    docs: list[CanonicalDoc]
    chunks: list[Chunk]
    retriever: HybridRetriever


def make_settings(root: Path) -> Settings:
    return Settings(
        paths=PathsConfig(data_dir=root / "data"),
        cuad=CuadConfig(github_zip_url="http://invalid", zenodo_zip_url="http://invalid"),
    )


@pytest.fixture
def mini_corpus(tmp_path: Path) -> MiniCorpus:
    """Two near-identical contracts (different governing-law state), real PDFs, hashing embedder."""
    settings = make_settings(tmp_path)
    entries: list[ManifestEntry] = []
    for doc_id, state in (("contract_texas", "Texas"), ("contract_ohio", "Ohio")):
        pdf = tmp_path / f"{doc_id}.pdf"
        render_text_pdf(contract_text(state), pdf)
        entries.append(
            ManifestEntry(
                doc_id=doc_id,
                title=f"Services Agreement {state}",
                pdf=str(pdf),
                pdf_source="synthetic",
            )
        )
    embedder = HashingEmbedder(256)
    summary = ingest_corpus(entries, settings, embedder, cuad=None)
    docs = load_all_canonical(settings.canonical_dir)
    from legalrag.retrieval.index import load_chunks

    chunks, _ = load_chunks(settings.index_dir)
    retriever = load_retriever(settings, embedder)
    return MiniCorpus(settings, embedder, entries, summary, docs, chunks, retriever)
