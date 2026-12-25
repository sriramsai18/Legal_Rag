from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from legalrag.config import ChunkConfig
from legalrag.ingest.canonical import load_all_canonical
from legalrag.ingest.chunker import chunk_document, verify_chunk_offsets
from legalrag.ingest.pdf_extract import extract_pdf
from legalrag.ingest.synthetic_pdfs import render_text_pdf
from legalrag.retrieval.index import load_chunks
from tests.conftest import MiniCorpus
from tests.helpers import contract_text

LONG_CLAUSE = "1. Term. " + " ".join(f"word{i}" for i in range(900))


def _extract(tmp_path: Path, text: str):  # type: ignore[no-untyped-def]
    pdf = tmp_path / "c.pdf"
    render_text_pdf(text, pdf)
    return extract_pdf(pdf, "c", "Contract", "pymupdf-words-v1")


def test_every_word_offset_maps_to_pdf_word(tmp_path: Path) -> None:
    doc = _extract(tmp_path, contract_text("Texas"))
    with pymupdf.open(tmp_path / "c.pdf") as pdf:
        pdf_words = [w[4] for page in pdf for w in page.get_text("words")]
    assert [doc.text[w[0] : w[1]] for w in doc.words] == pdf_words
    assert len(doc.pages) >= 2
    for first, second in zip(doc.pages, doc.pages[1:], strict=False):
        assert first.char_end <= second.char_start


def test_every_chunk_slices_canonical_text(tmp_path: Path) -> None:
    doc = _extract(tmp_path, contract_text("Texas"))
    chunks = chunk_document(doc, ChunkConfig(max_chars=600, min_chars=100))
    assert len(chunks) > 5
    for chunk in chunks:
        assert doc.text[chunk.char_start : chunk.char_end] == chunk.text
    verify_chunk_offsets(doc, chunks)


def test_clause_crossing_a_page_keeps_boxes_on_both_pages(tmp_path: Path) -> None:
    doc = _extract(tmp_path, LONG_CLAUSE)
    assert len(doc.pages) >= 2
    chunks = chunk_document(doc, ChunkConfig(max_chars=100_000, min_chars=0))
    assert len(chunks) == 1
    chunk = chunks[0]
    assert (chunk.page_start, chunk.page_end) == (1, len(doc.pages))
    assert {b.page for b in chunk.boxes} == set(range(1, len(doc.pages) + 1))
    for box in chunk.boxes:
        page = doc.pages[box.page - 1]
        assert 0 <= box.x0 < box.x1 <= page.width and 0 <= box.y0 < box.y1 <= page.height


def test_verify_rejects_corrupted_chunk(tmp_path: Path) -> None:
    doc = _extract(tmp_path, contract_text("Texas"))
    chunks = chunk_document(doc, ChunkConfig())
    chunks[2] = chunks[2].model_copy(update={"text": chunks[2].text + "x"})
    with pytest.raises(AssertionError, match="canonical_text"):
        verify_chunk_offsets(doc, chunks)


def test_verify_rejects_stale_canonical_version(tmp_path: Path) -> None:
    doc = _extract(tmp_path, contract_text("Texas"))
    chunks = chunk_document(doc, ChunkConfig())
    stale = chunks[0].model_copy(update={"canonical_version": "old"})
    with pytest.raises(AssertionError, match="stale"):
        verify_chunk_offsets(doc, [stale, *chunks[1:]])


def test_persisted_index_chunks_match_canonical_text(mini_corpus: MiniCorpus) -> None:
    chunks, meta = load_chunks(mini_corpus.settings.index_dir)
    docs = {d.doc_id: d for d in load_all_canonical(mini_corpus.settings.canonical_dir)}
    assert len(chunks) == meta.chunk_count > 0
    for chunk in chunks:
        doc = docs[chunk.doc_id]
        assert (
            chunk.canonical_version == doc.canonical_version == meta.canonical_versions[doc.doc_id]
        )
        assert doc.text[chunk.char_start : chunk.char_end] == chunk.text


CORPUS_INDEX = Path("data/index")
CORPUS_CANONICAL = Path("data/canonical")


@pytest.mark.skipif(
    not (CORPUS_INDEX / "chunks.jsonl").exists() or not CORPUS_CANONICAL.exists(),
    reason="no ingested corpus in data/ (run `legalrag ingest` first)",
)
def test_offsets_hold_for_every_chunk_in_ingested_corpus() -> None:
    chunks, meta = load_chunks(CORPUS_INDEX)
    docs = {d.doc_id: d for d in load_all_canonical(CORPUS_CANONICAL)}
    assert len(chunks) == meta.chunk_count > 0
    bad = [
        c.chunk_id
        for c in chunks
        if docs[c.doc_id].text[c.char_start : c.char_end] != c.text
        or c.canonical_version != docs[c.doc_id].canonical_version
    ]
    assert bad == [], f"{len(bad)} chunks fail the offset test, e.g. {bad[:3]}"
