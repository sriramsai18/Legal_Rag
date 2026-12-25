from __future__ import annotations

import itertools

import pytest

from legalrag.eval.metrics import (
    citation_support,
    coverage,
    interval_hits_gold,
    mean,
    percentile,
    retrieval_scores,
    wilson_interval,
)
from legalrag.ingest.align_cuad import AlignedSpan, AlignStatus, chunk_hits_gold
from legalrag.schemas import Box, Chunk, Citation


def span(
    start: int | None, end: int | None, doc: str = "d", status: AlignStatus = "exact"
) -> AlignedSpan:
    return AlignedSpan(
        doc_id=doc,
        category="c",
        cuad_start=0,
        cuad_end=1,
        text="x",
        status=status,
        canon_start=start,
        canon_end=end,
    )


def chunk(start: int, end: int, doc: str = "d") -> Chunk:
    return Chunk(
        chunk_id=f"{doc}:{start}",
        doc_id=doc,
        ordinal=0,
        canonical_version="v",
        char_start=start,
        char_end=end,
        text="x" * (end - start),
        section_label="s",
        section_path=["s"],
        page_start=1,
        page_end=1,
        boxes=[Box(page=1, x0=0, y0=0, x1=1, y1=1)],
        context_header="h",
    )


def test_coverage_merges_overlaps_clips_and_handles_edges() -> None:
    assert coverage(100, 200, [(0, 50)]) == 0.0
    assert coverage(100, 200, [(90, 130), (120, 150)]) == pytest.approx(0.5)  # union 100-150
    assert coverage(100, 200, [(0, 1000)]) == 1.0
    assert coverage(100, 200, [(100, 120), (180, 200)]) == pytest.approx(0.4)
    assert coverage(100, 100, [(0, 1000)]) == 0.0


def test_interval_rule_matches_the_chunk_rule_used_during_ingestion() -> None:
    gold = [span(100, 200)]
    for start, end in itertools.product(range(0, 320, 20), range(20, 340, 20)):
        if end > start:
            assert interval_hits_gold("d", start, end, gold) == chunk_hits_gold(
                chunk(start, end), gold
            )


def test_relevance_requires_the_same_contract() -> None:
    gold = [span(100, 200, doc="a")]
    assert interval_hits_gold("a", 100, 200, gold) and not interval_hits_gold("b", 100, 200, gold)


def test_retrieval_scores_match_hand_computation() -> None:
    gold = [span(100, 200)]
    chunks = [chunk(90, 210), chunk(300, 400), chunk(150, 180)]  # relevant, irrelevant, relevant
    scores = retrieval_scores(chunks, gold)
    assert scores is not None
    assert scores.relevant_ranks == [1, 3]
    assert scores.context_precision == pytest.approx((1 / 1 + 2 / 3) / 2)
    assert scores.precision_at_k == pytest.approx(2 / 3)
    assert scores.mrr == 1.0 and scores.hit and scores.context_recall == 1.0


def test_no_relevant_chunk_scores_zero_and_unaligned_gold_is_not_scorable() -> None:
    gold = [span(100, 200)]
    scores = retrieval_scores([chunk(300, 400), chunk(500, 600)], gold)
    assert scores is not None
    assert (scores.hit, scores.mrr, scores.context_precision, scores.context_recall) == (
        False,
        0.0,
        0.0,
        0.0,
    )
    assert retrieval_scores([chunk(0, 10)], [span(None, None, status="failed")]) is None
    assert retrieval_scores([chunk(0, 10)], []) is None


def test_recall_is_partial_when_a_long_span_is_only_half_covered() -> None:
    scores = retrieval_scores([chunk(0, 150)], [span(100, 200)])
    assert scores is not None and scores.context_recall == pytest.approx(0.5) and scores.hit


def test_wrong_contract_chunk_never_counts_even_with_matching_offsets() -> None:
    scores = retrieval_scores([chunk(100, 200, doc="other")], [span(100, 200, doc="d")])
    assert scores is not None and not scores.hit and scores.context_recall == 0.0


def test_citation_support_counts_only_citations_on_gold_evidence() -> None:
    def cite(start: int, end: int, doc: str = "d") -> Citation:
        return Citation(
            short_id="C1",
            chunk_id="c",
            doc_id=doc,
            section="s",
            char_start=start,
            char_end=end,
            label="l",
            snippet="s",
            page_start=1,
            page_end=1,
            boxes=[],
        )

    gold = [span(100, 200)]
    assert citation_support([cite(100, 200), cite(500, 600), cite(100, 200, doc="x")], gold) == (
        1,
        3,
    )
    assert citation_support([], gold) == (0, 0)
    assert citation_support([cite(100, 200)], [span(None, None, status="failed")]) == (0, 1)


def test_wilson_interval_known_values() -> None:
    interval = wilson_interval(5, 10)
    assert interval is not None
    assert interval[0] == pytest.approx(0.2366, abs=1e-3) and interval[1] == pytest.approx(
        0.7634, abs=1e-3
    )
    zero = wilson_interval(0, 10)
    assert zero is not None and zero[0] == 0.0 and zero[1] == pytest.approx(0.2775, abs=2e-3)
    full = wilson_interval(10, 10)
    assert full is not None and full[1] == 1.0
    assert wilson_interval(0, 0) is None


def test_percentile_and_mean_handle_empty_input() -> None:
    assert percentile([], 50) is None and mean([]) is None
    assert percentile([1, 2, 3, 4, 5], 50) == 3.0
    assert percentile([10.0, 20.0], 95) == pytest.approx(19.5)
    assert mean([1, 2, 3]) == 2.0
