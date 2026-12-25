"""Metric definitions. Everything here is deterministic and LLM-free.

Definitions (also in the README):

* gold evidence = CUAD expert spans for the question's category, aligned onto the canonical text.
  Spans whose alignment failed are excluded from scoring and counted separately.
* A chunk / citation is *relevant / supported* if its character range overlaps a gold span of the
  same contract by at least half of the shorter of the two (``interval_hits_gold``).
* hit@k            - some gold span has >= 50% of its characters covered by the retrieved chunks.
* context_recall   - mean fraction of each gold span's characters covered by the retrieved chunks.
* context_precision - average precision over the ranked chunks: sum(precision@i for relevant i)
                      divided by the number of relevant chunks (0 if none), as in RAGAS.
* mrr              - 1 / rank of the first relevant chunk (0 if none).
* citation_accuracy - supported citations / all citations, micro-averaged over delivered answers
                      to questions that have aligned gold evidence.
* abstention precision / recall - strict: only the exact abstention text counts as abstaining.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np
from pydantic import BaseModel

from legalrag.ingest.align_cuad import AlignedSpan
from legalrag.schemas import Chunk, Citation

HIT_FRACTION = 0.5


def usable_gold(gold: Iterable[AlignedSpan]) -> list[AlignedSpan]:
    return [
        g
        for g in gold
        if g.status != "failed" and g.canon_start is not None and g.canon_end is not None
    ]


def coverage(span_start: int, span_end: int, intervals: Iterable[tuple[int, int]]) -> float:
    """Fraction of [span_start, span_end) covered by the union of ``intervals``."""
    length = span_end - span_start
    if length <= 0:
        return 0.0
    clipped = sorted(
        (max(s, span_start), min(e, span_end))
        for s, e in intervals
        if min(e, span_end) > max(s, span_start)
    )
    covered = 0
    cur_start = cur_end = -1
    for start, end in clipped:
        if cur_end < 0 or start > cur_end:
            if cur_end >= 0:
                covered += cur_end - cur_start
            cur_start, cur_end = start, end
        else:
            cur_end = max(cur_end, end)
    if cur_end >= 0:
        covered += cur_end - cur_start
    return covered / length


def interval_hits_gold(
    doc_id: str,
    start: int,
    end: int,
    gold: Sequence[AlignedSpan],
    min_fraction: float = HIT_FRACTION,
) -> bool:
    for span in gold:
        g_start, g_end = span.canon_start, span.canon_end
        if span.doc_id != doc_id or g_start is None or g_end is None:
            continue
        overlap = min(end, g_end) - max(start, g_start)
        if overlap > 0 and overlap >= min_fraction * min(g_end - g_start, end - start):
            return True
    return False


class RetrievalScores(BaseModel):
    n_gold_spans: int
    hit: bool
    context_recall: float
    context_precision: float
    precision_at_k: float
    mrr: float
    relevant_ranks: list[int]


def retrieval_scores(
    chunks: Sequence[Chunk], gold: Sequence[AlignedSpan]
) -> RetrievalScores | None:
    """Score ranked chunks against aligned gold spans; None if no gold span could be aligned."""
    spans = usable_gold(gold)
    if not spans:
        return None
    relevant = [interval_hits_gold(c.doc_id, c.char_start, c.char_end, spans) for c in chunks]
    ranks = [i for i, r in enumerate(relevant, start=1) if r]
    precision_sum = sum(sum(relevant[:i]) / i for i in ranks)
    coverages: list[float] = []
    for span in spans:
        assert span.canon_start is not None and span.canon_end is not None
        same_doc = [(c.char_start, c.char_end) for c in chunks if c.doc_id == span.doc_id]
        coverages.append(coverage(span.canon_start, span.canon_end, same_doc))
    return RetrievalScores(
        n_gold_spans=len(spans),
        hit=any(c >= HIT_FRACTION for c in coverages) or bool(ranks),
        context_recall=sum(coverages) / len(coverages),
        context_precision=precision_sum / len(ranks) if ranks else 0.0,
        precision_at_k=len(ranks) / len(chunks) if chunks else 0.0,
        mrr=1.0 / ranks[0] if ranks else 0.0,
        relevant_ranks=ranks,
    )


def citation_support(citations: Sequence[Citation], gold: Sequence[AlignedSpan]) -> tuple[int, int]:
    """(supported, total) citations: supported = overlaps gold evidence in the same contract."""
    spans = usable_gold(gold)
    supported = sum(
        interval_hits_gold(c.doc_id, c.char_start, c.char_end, spans) for c in citations
    )
    return supported, len(citations)


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """95% Wilson score interval for a proportion; None when n == 0."""
    if n == 0:
        return None
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def percentile(values: Sequence[float], q: float) -> float | None:
    return float(np.percentile(list(values), q)) if values else None


def mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None
