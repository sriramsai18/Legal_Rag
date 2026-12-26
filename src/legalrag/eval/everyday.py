"""Questions in everyday words, with passages marked by hand as the right answers.

The other golden sets take their answers from CUAD's expert labels, so they only ask about CUAD's
topics. This set asks about whatever a randomly drawn passage says. Its gold evidence is the quote
itself (``cuad_text``), which is looked up in the contract when the set is used.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from legalrag.errors import ConfigError
from legalrag.eval.golden import EVERYDAY_VERSION, GoldenSet
from legalrag.ingest.align_cuad import AlignedSpan


def locate(text: str, quote: str) -> tuple[int, int]:
    """Where the quote is in the contract. Only line breaks and spaces may differ."""
    pattern = r"\s+".join(map(re.escape, quote.split()))
    found = [m.span() for m in re.finditer(pattern, text)]
    if len(found) != 1:
        raise ConfigError(f"quote occurs {len(found)} times instead of once: '{quote[:80]}'")
    return found[0]


def gold_spans(
    golden: GoldenSet,
    labelled: dict[str, list[AlignedSpan]],
    text_of: Callable[[str], str],
) -> dict[str, list[AlignedSpan]]:
    """The spans that count as right: CUAD's labels, or the quotes of an everyday set."""
    if golden.version != EVERYDAY_VERSION:
        return labelled
    spans: dict[str, list[AlignedSpan]] = {}
    for question in golden.questions:
        for g in question.gold:
            start, end = locate(text_of(g.doc_id), g.cuad_text)
            spans.setdefault(g.doc_id, []).append(
                AlignedSpan(
                    doc_id=g.doc_id, category=g.category, cuad_start=start, cuad_end=end,
                    text=g.cuad_text, status="exact", canon_start=start, canon_end=end,
                )
            )  # fmt: skip
    return spans
