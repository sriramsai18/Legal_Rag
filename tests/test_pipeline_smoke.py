"""End-to-end on tiny real PDFs: ingest -> index -> retrieve -> (stub LLM) -> cited answer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from legalrag.cli import main
from legalrag.errors import IndexMismatchError, LLMError
from legalrag.generation.answer import answer_question
from legalrag.generation.llm_client import LLMResult
from legalrag.generation.prompts import ABSTENTION_TEXT
from legalrag.pipeline import load_retriever
from legalrag.retrieval.dense import HashingEmbedder
from tests.conftest import MiniCorpus

TITLES = {"contract_texas": "Services Agreement Texas", "contract_ohio": "Services Agreement Ohio"}


class StubLLM:
    """Test double: replies via a function of the prompt the real code built."""

    def __init__(self, reply: str | None = None, raises: Exception | None = None) -> None:
        self.reply, self.raises = reply, raises
        self.prompts: list[list[dict[str, str]]] = []

    def complete(self, messages: list[dict[str, str]]) -> LLMResult:
        self.prompts.append(messages)
        if self.raises:
            raise self.raises
        return LLMResult(
            text=self.reply or "",
            model="stub",
            prompt_tokens=1,
            completion_tokens=1,
            latency_ms=1.0,
        )


def test_ingest_summary_and_offsets(mini_corpus: MiniCorpus) -> None:
    s = mini_corpus.summary
    assert s.docs == 2 and s.pages >= 4 and s.chunks == len(mini_corpus.chunks) > 10
    assert s.multi_page_chunks >= 1 and s.max_chunk_chars <= 2000
    docs = {d.doc_id: d for d in mini_corpus.docs}
    for c in mini_corpus.chunks:
        assert docs[c.doc_id].text[c.char_start : c.char_end] == c.text


def test_cited_answer_points_at_the_governing_law_clause(mini_corpus: MiniCorpus) -> None:
    probe = mini_corpus.retriever.retrieve("governing law State", ["contract_ohio"], top_k=5)
    cid = next(i for i, h in enumerate(probe, start=1) if "Governing Law" in h.chunk.text)
    llm = StubLLM(f"It is governed by Ohio law [C{cid}].")
    result = answer_question(
        "governing law State", ["contract_ohio"], mini_corpus.retriever, llm, TITLES, top_k=5
    )
    assert result.status == "ok" and result.resolved is not None
    (citation,) = result.resolved.citations
    chunk = next(c for c in mini_corpus.chunks if c.chunk_id == citation.chunk_id)
    doc = next(d for d in mini_corpus.docs if d.doc_id == "contract_ohio")
    assert doc.text[citation.char_start : citation.char_end] == chunk.text and "Ohio" in chunk.text
    assert citation.doc_id == "contract_ohio" and citation.boxes and citation.page_start >= 1
    assert (
        citation.label
        == f"[contract_ohio | {chunk.section_label} | {chunk.char_start}-{chunk.char_end}]"
    )
    user_prompt = llm.prompts[0][1]["content"]
    assert "Texas" not in user_prompt  # the other contract never reaches the model


def test_unknown_citation_id_from_the_model_is_rejected(mini_corpus: MiniCorpus) -> None:
    result = answer_question(
        "governing law", ["contract_texas"], mini_corpus.retriever, StubLLM("Texas [C42]."), TITLES
    )
    assert result.status == "rejected_unknown_ids" and result.resolved is not None
    assert result.resolved.citations == [] and result.resolved.unknown_ids == ["C42"]


def test_abstention_and_llm_failure_paths(mini_corpus: MiniCorpus) -> None:
    abstained = answer_question(
        "x", ["contract_texas"], mini_corpus.retriever, StubLLM(ABSTENTION_TEXT), TITLES
    )
    assert abstained.status == "abstained"
    with pytest.raises(LLMError):
        answer_question(
            "x", ["contract_texas"], mini_corpus.retriever, StubLLM(raises=LLMError("down")), TITLES
        )


def test_index_built_with_another_embedder_is_refused(mini_corpus: MiniCorpus) -> None:
    with pytest.raises(IndexMismatchError, match="re-run ingest"):
        load_retriever(mini_corpus.settings, HashingEmbedder(512))


def test_index_is_refused_when_canonical_text_changed(mini_corpus: MiniCorpus) -> None:
    path = next(mini_corpus.settings.canonical_dir.glob("contract_texas.json"))
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert "State of Texas" in payload["text"]
    payload["text"] = payload["text"].replace("State of Texas", "State of Tex4s", 1)
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(IndexMismatchError, match="canonical text of contract_texas"):
        load_retriever(mini_corpus.settings, mini_corpus.embedder)


def test_cli_requires_a_document_scope_and_searches_when_given_one(
    mini_corpus: MiniCorpus, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = tmp_path / "settings.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "paths": {"data_dir": str(mini_corpus.settings.paths.data_dir)},
                "cuad": {"github_zip_url": "x", "zenodo_zip_url": "y"},
                "embedding": {"backend": "hashing", "hashing_dim": 256},
            }
        ),
        encoding="utf-8",
    )
    assert main(["search", "--config", str(cfg), "governing law"]) == 2
    assert "No contract selected" in capsys.readouterr().err
    assert (
        main(
            [
                "search",
                "--config",
                str(cfg),
                "--doc-id",
                "contract_texas",
                "governed by the laws of the State",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "contract_texas" in out and "contract_ohio" not in out and "Governing Law" in out
