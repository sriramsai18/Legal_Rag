from __future__ import annotations

import pytest

from legalrag.retrieval.bm25 import BM25Index, tokenize
from legalrag.retrieval.rrf import reciprocal_rank_fusion


def test_rrf_known_scores_and_order() -> None:
    fused = dict(reciprocal_rank_fusion([["a", "b", "c"], ["b", "c", "d"]], k=60))
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["c"] == pytest.approx(1 / 63 + 1 / 62)
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["d"] == pytest.approx(1 / 63)
    assert [i for i, _ in reciprocal_rank_fusion([["a", "b", "c"], ["b", "c", "d"]])] == [
        "b",
        "c",
        "a",
        "d",
    ]


def test_rrf_counts_a_duplicate_within_one_list_once() -> None:
    fused = dict(reciprocal_rank_fusion([["a", "a", "b"]], k=10))
    assert fused["a"] == pytest.approx(1 / 11) and fused["b"] == pytest.approx(1 / 13)


def test_rrf_ties_are_deterministic_first_seen_first() -> None:
    assert [i for i, _ in reciprocal_rank_fusion([["x"], ["y"]])] == ["x", "y"]
    assert [i for i, _ in reciprocal_rank_fusion([["y"], ["x"]])] == ["y", "x"]


def test_rrf_empty_and_invalid_k() -> None:
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], k=0)


def test_rrf_lower_k_favours_top_ranks_more() -> None:
    sharp = dict(reciprocal_rank_fusion([["a", "b"]], k=1))
    flat = dict(reciprocal_rank_fusion([["a", "b"]], k=1000))
    assert sharp["a"] / sharp["b"] > flat["a"] / flat["b"]


def test_bm25_matches_hand_computed_score() -> None:
    index = BM25Index(["apple banana", "apple cherry cherry"])
    # N=2, df(banana)=1 -> idf=ln(1+1.5/1.5)=ln 2; dl=2, avgdl=2.5, k1=1.5, b=0.75, tf=1
    expected = 0.6931471805599453 * 2.5 / (1 + 1.5 * (1 - 0.75 + 0.75 * 2 / 2.5))
    assert index.scores("banana") == {0: pytest.approx(expected)}
    assert index.scores("apple").keys() == {0, 1}


def test_bm25_idf_is_never_negative_and_scope_filter_applies() -> None:
    index = BM25Index(["common word"] * 5 + ["common rare"])
    assert index.idf("common") > 0
    ranked = index.search("rare common", k=10)
    assert ranked[0][0] == 5
    assert [row for row, _ in index.search("rare common", k=10, allowed_rows=[0, 1])] == [0, 1]
    assert index.search("zzzz", k=3) == []


def test_tokenizer_drops_stopwords_and_lowercases() -> None:
    assert tokenize("The Governing LAW of Texas, 30-day") == [
        "governing",
        "law",
        "texas",
        "30",
        "day",
    ]
