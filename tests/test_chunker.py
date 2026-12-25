from __future__ import annotations

from legalrag.config import ChunkConfig
from legalrag.ingest.canonical import extract_parties
from legalrag.ingest.chunker import UNSTRUCTURED_LABEL, chunk_document, verify_chunk_offsets
from tests.helpers import doc_from_text

CFG = ChunkConfig(max_chars=400, min_chars=40)


def _chunks(text: str, cfg: ChunkConfig = CFG):  # type: ignore[no-untyped-def]
    doc = doc_from_text(text)
    chunks = chunk_document(doc, cfg)
    verify_chunk_offsets(doc, chunks)
    return doc, chunks


def test_headings_build_a_hierarchy() -> None:
    body = "The parties agree to the following terms and conditions in full. " * 2
    text = (
        f"ARTICLE I\n{body}\n\n1.1 Term. {body}\n\n1.2 Fees. {body}\n\n"
        f"ARTICLE II\n{body}\n\n2.1 Law. {body}"
    )
    _, chunks = _chunks(text, ChunkConfig(max_chars=400, min_chars=10))
    paths = [tuple(c.section_path) for c in chunks]
    assert ("ARTICLE I", "1.1 Term") in paths
    assert ("ARTICLE I", "1.2 Fees") in paths
    assert ("ARTICLE II", "2.1 Law") in paths
    assert all("Fees" not in " ".join(p) for p in paths if p[0] == "ARTICLE II")


def test_wrapped_sentences_are_not_headings() -> None:
    text = (
        "1. Scope. The services are described below and may change over time as agreed.\n"
        "Section 2 may not be used to promote any product that competes with the sponsor.\n"
        "30 days after notice the other party may cure the breach described in this clause.\n"
    )
    _, chunks = _chunks(text, ChunkConfig(max_chars=2000, min_chars=10))
    assert len(chunks) == 1
    assert chunks[0].section_path == ["1. Scope"]


def test_all_caps_heading_needs_paragraph_start_and_no_digits() -> None:
    filler = "Some ordinary sentence text that is long enough to stand on its own here. " * 2
    text = f"{filler}\n\nTERMINATION\n{filler}\n\nEXHIBIT 10.4\n{filler}"
    _, chunks = _chunks(text, ChunkConfig(max_chars=2000, min_chars=10))
    labels = [c.section_label for c in chunks]
    assert "TERMINATION" in labels
    assert not any("EXHIBIT" in label for label in labels)


def test_oversized_clause_is_split_under_max_chars_with_same_path() -> None:
    sentence = "The supplier shall perform the services with reasonable skill and care. "
    text = "1. Services. " + sentence * 30
    _, chunks = _chunks(text, ChunkConfig(max_chars=400, min_chars=10))
    assert len(chunks) >= 5
    assert all(len(c.text) <= 400 for c in chunks)
    assert {tuple(c.section_path) for c in chunks} == {("1. Services",)}
    assert chunks[0].section_label.endswith("(part 1)")


def test_tiny_clauses_merge_forward_into_next() -> None:
    text = "ARTICLE I\n\n1.1 Definitions. " + "Long definition text goes on and on. " * 5
    _, chunks = _chunks(text, ChunkConfig(max_chars=1000, min_chars=100))
    assert len(chunks) == 1
    assert chunks[0].text.startswith("ARTICLE I")


def test_chunks_partition_all_non_whitespace_text() -> None:
    sentence = "The supplier shall perform the services with reasonable skill and care. "
    text = (
        "PREAMBLE TEXT here for the agreement.\n\n1. Services. "
        + sentence * 12
        + "\n\n2. Fees. "
        + sentence * 3
    )
    doc, chunks = _chunks(text, ChunkConfig(max_chars=300, min_chars=50))
    assert "".join("".join(c.text.split()) for c in chunks) == "".join(doc.text.split())


def test_long_headingless_text_is_labelled_unstructured_not_preamble() -> None:
    text = ("Plain running text without any headings at all, just sentences. " * 20).strip()
    _, chunks = _chunks(text, ChunkConfig(max_chars=300, min_chars=10))
    assert all(c.section_path == [UNSTRUCTURED_LABEL] for c in chunks)


def test_context_header_carries_title_parties_and_section_path() -> None:
    _, chunks = _chunks("ARTICLE I\n\n1.1 Term. " + "The term lasts two years from signing. " * 4)
    header = chunks[0].context_header
    assert "Title of doc" in header and "Acme Corp.; Beta LLC" in header and "1.1 Term" in header


def test_extract_parties_finds_names_and_skips_generic_terms() -> None:
    text = (
        'This DISTRIBUTOR AGREEMENT (the "Agreement") is made by and between Electric City Corp., '
        'a Delaware corporation ("Company") and Electric City of Illinois LLC ("Distributor") today.'
    )
    assert extract_parties(text) == ["Electric City Corp.", "Electric City of Illinois LLC"]
    assert extract_parties("No defined terms in this preamble at all.") == []
