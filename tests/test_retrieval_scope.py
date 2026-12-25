from __future__ import annotations

import pytest

from legalrag.errors import ScopeRequiredError, UnknownDocumentError
from legalrag.retrieval.dense import DenseIndex, HashingEmbedder
from legalrag.schemas import RetrievalMode
from tests.conftest import MiniCorpus

QUERY = "Which state's law governs this agreement?"


def test_missing_scope_asks_for_a_contract(mini_corpus: MiniCorpus) -> None:
    with pytest.raises(ScopeRequiredError, match="doc_ids"):
        mini_corpus.retriever.retrieve(QUERY, [])


def test_unknown_doc_id_is_rejected(mini_corpus: MiniCorpus) -> None:
    with pytest.raises(UnknownDocumentError, match="nope"):
        mini_corpus.retriever.retrieve(QUERY, ["contract_texas", "nope"])


@pytest.mark.parametrize("mode", list(RetrievalMode))
@pytest.mark.parametrize(
    "scope", [["contract_texas"], ["contract_ohio"], ["contract_texas", "contract_ohio"]]
)
def test_results_never_leave_the_scope(
    mini_corpus: MiniCorpus, mode: RetrievalMode, scope: list[str]
) -> None:
    hits = mini_corpus.retriever.retrieve(QUERY, scope, mode, top_k=8)
    assert hits and {h.chunk.doc_id for h in hits} <= set(scope)
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))


@pytest.mark.parametrize("mode", list(RetrievalMode))
def test_near_identical_contracts_do_not_leak_answers(
    mini_corpus: MiniCorpus, mode: RetrievalMode
) -> None:
    for doc_id, state, other in (
        ("contract_texas", "Texas", "Ohio"),
        ("contract_ohio", "Ohio", "Texas"),
    ):
        hits = mini_corpus.retriever.retrieve(
            "governed by the laws of the State", [doc_id], mode, top_k=3
        )
        governing = [h for h in hits if "Governing Law" in h.chunk.text]
        assert governing, f"{mode}: governing-law clause not retrieved for {doc_id}"
        assert all(state in h.chunk.text and other not in h.chunk.text for h in governing)


def test_hybrid_records_component_ranks(mini_corpus: MiniCorpus) -> None:
    hits = mini_corpus.retriever.retrieve(
        "assign this Agreement written consent", ["contract_texas"], RetrievalMode.HYBRID
    )
    top = hits[0]
    assert "Assignment" in top.chunk.text
    assert top.dense_rank is not None and top.bm25_rank is not None
    assert top.score > hits[-1].score


def test_dense_search_with_empty_allowed_rows_returns_nothing() -> None:
    emb = HashingEmbedder(64)
    index = DenseIndex(emb.encode_documents(["alpha beta", "gamma delta"]))
    assert index.search(emb.encode_queries(["alpha"])[0], 5, []) == []
    assert [r for r, _ in index.search(emb.encode_queries(["alpha"])[0], 5, [1])] == [1]
