"""Align CUAD's labeled spans (offsets into CUAD's own text) onto PyMuPDF canonical text.

Both texts are reduced to a "compact" form (NFKC, lower-case, whitespace and hyphens removed,
curly quotes/dashes folded) with a per-character map back to the original offsets. A span is:

* ``exact``    - its compact string occurs in the canonical compact string; the occurrence
                 nearest to the span's relative position in the CUAD text is used;
* ``anchored`` - no exact match, but the first and last ``anchor_chars`` characters both occur in
                 order and the covered length is within ``max_length_ratio`` of the original;
* ``failed``   - neither. Failed spans are kept in the output with a reason, never dropped.
"""

from __future__ import annotations

import json
import unicodedata
from array import array
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from legalrag.config import AlignConfig
from legalrag.schemas import CanonicalDoc, Chunk

_FOLD = {
    "“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-", "‑": "-",
    "\u00ad": "", "\u200b": "",
}  # fmt: skip


@dataclass(frozen=True)
class Compact:
    text: str
    index: array[int]  # compact char i came from original char index[i]


def compact(text: str) -> Compact:
    chars: list[str] = []
    index = array("i")
    for i, ch in enumerate(text):
        for c in unicodedata.normalize("NFKC", _FOLD.get(ch, ch)).lower():
            if c.isspace() or c == "-":
                continue
            chars.append(c)
            index.append(i)
    return Compact("".join(chars), index)


@dataclass(frozen=True)
class CuadSpan:
    category: str
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class CuadContract:
    title: str
    context: str
    spans: list[CuadSpan]


AlignStatus = Literal["exact", "anchored", "failed"]


class AlignedSpan(BaseModel):
    doc_id: str
    category: str
    cuad_start: int
    cuad_end: int
    text: str
    status: AlignStatus
    canon_start: int | None = None
    canon_end: int | None = None
    reason: str | None = None


class AlignmentReport(BaseModel):
    total: int
    exact: int
    anchored: int
    failed: int
    per_doc: dict[str, dict[str, int]]
    failures: list[AlignedSpan]

    @property
    def failure_rate(self) -> float:
        return self.failed / self.total if self.total else 0.0


def load_cuad(path: Path) -> dict[str, CuadContract]:
    """Load CUADv1.json into {title: CuadContract}; unanswered questions are skipped."""
    raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    contracts: dict[str, CuadContract] = {}
    for entry in raw["data"]:
        title: str = entry["title"]
        paragraph = entry["paragraphs"][0]
        spans: list[CuadSpan] = []
        for qa in paragraph["qas"]:
            category = str(qa["id"]).rsplit("__", 1)[-1]
            for answer in qa.get("answers", []):
                text = str(answer["text"])
                start = int(answer["answer_start"])
                if text.strip():
                    spans.append(CuadSpan(category, start, start + len(text), text))
        contracts[title] = CuadContract(title, str(paragraph["context"]), spans)
    return contracts


def _occurrences(haystack: str, needle: str, limit: int) -> list[int]:
    found: list[int] = []
    pos = haystack.find(needle)
    while pos != -1 and len(found) < limit:
        found.append(pos)
        pos = haystack.find(needle, pos + 1)
    return found


def _nearest(candidates: list[int], expected: float) -> int:
    return min(candidates, key=lambda c: abs(c - expected))


def _match(
    needle: str, canon: Compact, expected: float, cfg: AlignConfig
) -> tuple[AlignStatus, int, int, str | None]:
    """Return (status, compact_start, compact_end, failure_reason)."""
    if not needle:
        return "failed", 0, 0, "empty after normalisation"
    exact = _occurrences(canon.text, needle, cfg.max_occurrences)
    if exact:
        pos = _nearest(exact, expected)
        return "exact", pos, pos + len(needle), None
    anchor = cfg.anchor_chars
    if len(needle) < 2 * anchor:
        return "failed", 0, 0, "no exact match and span too short for anchoring"
    head, tail = needle[:anchor], needle[-anchor:]
    spans: list[tuple[int, int]] = []
    for head_pos in _occurrences(canon.text, head, cfg.max_occurrences):
        tail_pos = canon.text.find(tail, head_pos + anchor)
        if tail_pos == -1:
            continue
        length = tail_pos + anchor - head_pos
        if len(needle) / cfg.max_length_ratio <= length <= len(needle) * cfg.max_length_ratio:
            spans.append((head_pos, tail_pos + anchor))
    if spans:
        best = min(spans, key=lambda s: abs(s[0] - expected))
        return "anchored", best[0], best[1], None
    return "failed", 0, 0, "no exact match; head/tail anchors not found within length tolerance"


def align_contract(
    doc: CanonicalDoc, contract: CuadContract, cfg: AlignConfig
) -> list[AlignedSpan]:
    canon = compact(doc.text)
    source = compact(contract.context)
    results: list[AlignedSpan] = []
    for span in contract.spans:
        needle = compact(span.text).text
        source_pos = bisect_left(source.index, span.start)
        expected = source_pos / max(len(source.text), 1) * len(canon.text)
        status, c_start, c_end, reason = _match(needle, canon, expected, cfg)
        canon_start = canon_end = None
        if status != "failed":
            canon_start = canon.index[c_start]
            canon_end = canon.index[c_end - 1] + 1
        results.append(
            AlignedSpan(
                doc_id=doc.doc_id,
                category=span.category,
                cuad_start=span.start,
                cuad_end=span.end,
                text=span.text,
                status=status,
                canon_start=canon_start,
                canon_end=canon_end,
                reason=reason,
            )
        )
    return results


def build_report(aligned: dict[str, list[AlignedSpan]]) -> AlignmentReport:
    per_doc: dict[str, dict[str, int]] = {}
    totals: Counter[str] = Counter()
    failures: list[AlignedSpan] = []
    for doc_id, spans in aligned.items():
        counts = Counter(s.status for s in spans)
        per_doc[doc_id] = {k: counts.get(k, 0) for k in ("exact", "anchored", "failed")}
        totals.update(counts)
        failures.extend(s for s in spans if s.status == "failed")
    total = sum(totals.values())
    assert total == sum(len(v) for v in aligned.values()), "a span went missing during alignment"
    return AlignmentReport(
        total=total,
        exact=totals["exact"],
        anchored=totals["anchored"],
        failed=totals["failed"],
        per_doc=per_doc,
        failures=failures,
    )


def chunk_hits_gold(chunk: Chunk, gold: list[AlignedSpan], min_fraction: float = 0.5) -> bool:
    """True if the chunk and any aligned gold span substantially overlap.

    Substantial = the overlap covers at least ``min_fraction`` of the gold span or of the chunk,
    so a long clause split across chunks counts for the chunks that mostly lie inside it.
    """
    for span in gold:
        if span.canon_start is None or span.canon_end is None:
            continue
        overlap = min(chunk.char_end, span.canon_end) - max(chunk.char_start, span.canon_start)
        if overlap <= 0:
            continue
        gold_len = span.canon_end - span.canon_start
        chunk_len = chunk.char_end - chunk.char_start
        if overlap >= min_fraction * min(gold_len, chunk_len):
            return True
    return False
