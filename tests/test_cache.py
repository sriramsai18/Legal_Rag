"""Semantic cache: hits only for the same contracts, fingerprint and meaning."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from legalrag.cache.semantic import (
    SemanticCache,
    clear_cache,
    closest_pairs,
    compatible,
    make_fingerprint,
)
from legalrag.config import CacheConfig
from legalrag.generation.answer import AnswerResult
from legalrag.retrieval.dense import Vectors


class SynonymEmbedder:
    """Test double: questions about the same keyword get the same vector."""

    name = "synonyms"
    dim = 3

    def encode_queries(self, texts: Sequence[str]) -> Vectors:
        rows = []
        for t in texts:
            low = t.lower()
            rows.append([float("law" in low), float("renew" in low), 0.01])
        out = np.asarray(rows, dtype=np.float32)
        return np.asarray(out / np.linalg.norm(out, axis=1, keepdims=True), dtype=np.float32)

    def encode_documents(self, texts: Sequence[str]) -> Vectors:
        return self.encode_queries(texts)


def answer(question: str, status: str = "ok") -> AnswerResult:
    return AnswerResult(
        question=question,
        doc_ids=["a"],
        status=status,
        resolved=None,
        retrieved=[],
        model="m",
        prompt_version="p",
        latency_ms={},
    )


def open_cache(path: Path, fingerprint: str = "f1") -> SemanticCache:
    return SemanticCache(path / "c" / "x.sqlite3", SynonymEmbedder(), fingerprint, CacheConfig())


def test_exact_and_reworded_questions_hit_after_reopening(tmp_path: Path) -> None:
    assert open_cache(tmp_path).store("Which law governs?", ["a"], answer("Which law governs?"))
    exact = open_cache(tmp_path).lookup("  which LAW governs ", ["a"])
    assert exact is not None and (exact.kind, exact.similarity) == ("exact", 1.0)
    reworded = open_cache(tmp_path).lookup("What is the governing law?", ["a"])
    assert reworded is not None and reworded.kind == "semantic"
    assert reworded.question == "Which law governs?" == reworded.result.question


def test_other_contracts_order_topic_or_fingerprint_miss(tmp_path: Path) -> None:
    cache = open_cache(tmp_path)
    cache.store("Which law governs?", ["a", "b"], answer("Which law governs?"))
    assert cache.lookup("Which law governs?", ["a", "b"]) is not None
    for scope in (["a"], ["b", "a"], ["a", "c"], []):
        assert cache.lookup("Which law governs?", scope) is None
    assert cache.lookup("How does it renew?", ["a", "b"]) is None
    assert open_cache(tmp_path, "f2").lookup("Which law governs?", ["a", "b"]) is None


def test_different_numbers_or_negation_never_share_an_answer(tmp_path: Path) -> None:
    cache = open_cache(tmp_path)
    cache.store("Does it renew after 30 days?", ["a"], answer("q"))
    assert cache.lookup("Does it renew after 60 days?", ["a"]) is None
    assert cache.lookup("Does it not renew after 30 days?", ["a"]) is None
    assert cache.lookup("Will it renew after 30 days?", ["a"]) is not None
    assert not compatible("Can they assign?", "Can't they assign?")


@pytest.mark.parametrize("status", ["abstained", "uncited", "no_retrieval"])
def test_only_delivered_answers_are_stored(tmp_path: Path, status: str) -> None:
    cache = open_cache(tmp_path)
    assert cache.store("Which law governs?", ["a"], answer("q", status)) is False
    assert cache.lookup("Which law governs?", ["a"]) is None


def test_storing_again_replaces_and_clear_empties(tmp_path: Path) -> None:
    cache = open_cache(tmp_path)
    cache.store("Which law governs?", ["a"], answer("old"))
    cache.store("which law governs", ["a"], answer("new"))
    hit = cache.lookup("Which law governs?", ["a"])
    assert hit is not None and hit.result.question == "new"
    path = tmp_path / "c" / "x.sqlite3"
    assert clear_cache(path) == 1 and clear_cache(path) == 0
    assert clear_cache(tmp_path / "missing.sqlite3") == 0
    assert cache.lookup("Which law governs?", ["a"]) is None


def test_fingerprint_changes_with_any_part_but_not_with_key_order() -> None:
    assert make_fingerprint({"a": 1, "b": 2}) == make_fingerprint({"b": 2, "a": 1})
    assert make_fingerprint({"a": 1, "b": 2}) != make_fingerprint({"a": 1, "b": 3})


def test_closest_pairs_ignores_repeats_and_flags_incompatible_pairs() -> None:
    questions = ["Renew in 30 days?", "renew in 30 days", "Renew in 60 days?", "Which law?"]
    pairs = closest_pairs(questions, SynonymEmbedder())
    assert len(pairs) == 3 and pairs[0][0] == pytest.approx(1.0) and pairs[0][1] is False
