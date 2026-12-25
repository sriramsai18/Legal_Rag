"""Legal-structure chunker.

Chunks follow headings (ARTICLE / SECTION / numbered clauses / ALL-CAPS headings). Oversized
clauses are split at paragraph, then sentence, then whitespace boundaries; tiny clauses are merged
forward. Chunks partition the non-whitespace text of the document (no overlap, nothing lost), and
``chunk.text == canonical.text[char_start:char_end]`` always holds (checked by
``verify_chunk_offsets`` during ingestion).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from legalrag.config import ChunkConfig
from legalrag.ingest.canonical import WordIndex
from legalrag.schemas import CanonicalDoc, Chunk

# A heading keyword must be followed by end-of-line, punctuation or a capitalised title, so a
# wrapped sentence such as "Section 2 may not be used ..." is not mistaken for a heading.
_HEADING_TAIL = r"(?=\s*$|\s*[.:\-–—]|\s+[A-Z\"“(])"
_ARTICLE_RE = re.compile(r"^(?:ARTICLE|Article)\s+(?:[IVXLCDM]+|\d+)\b" + _HEADING_TAIL)
_SECTION_RE = re.compile(r"^(?:SECTION|Section)\s+\d+(?:\.\d+)*\.?" + _HEADING_TAIL)
# "1.1 Title" (internal dot) or "1. Title" (trailing dot); a bare "30 days" is not a heading.
_NUMBERED_RE = re.compile(r"^(\d{1,3}(?:\.\d{1,3})+|\d{1,3}\.)\s+[A-Z\"“(]")
_LABEL_RE = re.compile(r"^(.{3,70}?[.:])\s")
_SENTENCE_END_RE = re.compile(r"[.;]\s")


@dataclass(frozen=True)
class _Unit:
    start: int
    end: int
    label: str
    path: tuple[str, ...]


def _heading_level(line: str, at_paragraph_start: bool) -> int | None:
    if _ARTICLE_RE.match(line):
        return 1
    if _SECTION_RE.match(line):
        return 2
    numbered = _NUMBERED_RE.match(line)
    if numbered:
        return numbered.group(1).rstrip(".").count(".") + 1
    letters = [c for c in line if c.isalpha()]
    if (
        at_paragraph_start
        and len(letters) >= 4
        and len(line) <= 80
        and sum(c.isupper() for c in letters) / len(letters) >= 0.9
        and not line.endswith(".")
        and not any(c.isdigit() for c in line)
    ):
        return 1
    return None


def _label(line: str) -> str:
    match = _LABEL_RE.match(line + " ")
    label = match.group(1) if match else line[:70]
    return label.strip().rstrip(".:").strip()


UNSTRUCTURED_LABEL = "Unstructured text"


def _units(text: str, preamble_max_chars: int) -> list[_Unit]:
    headings: list[tuple[int, int, str]] = []  # (start offset, level, label)
    offset = 0
    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if line:
            at_para_start = offset == 0 or text[max(0, offset - 2) : offset] == "\n\n"
            level = _heading_level(line, at_para_start)
            if level is not None:
                headings.append((offset, level, _label(line)))
        offset += len(raw_line) + 1

    units: list[_Unit] = []
    first_start = headings[0][0] if headings else len(text)
    if text[:first_start].strip():
        # A short lead-in is a real preamble; a long headingless region means no structure was
        # detected there, and calling it "Preamble" would mislead.
        label = "Preamble" if first_start <= preamble_max_chars else UNSTRUCTURED_LABEL
        units.append(_Unit(0, first_start, label, (label,)))
    stack: list[tuple[int, str]] = []
    for i, (start, level, label) in enumerate(headings):
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, label))
        end = headings[i + 1][0] if i + 1 < len(headings) else len(text)
        units.append(_Unit(start, end, label, tuple(lbl for _, lbl in stack)))
    if not headings and text.strip():
        units = [_Unit(0, len(text), UNSTRUCTURED_LABEL, (UNSTRUCTURED_LABEL,))]
    return units


def _find_cut(text: str, window_start: int, window_end: int) -> int:
    window = text[window_start:window_end]
    idx = window.rfind("\n\n")
    if idx != -1:
        return window_start + idx + 2
    sentence_ends = [m.end() for m in _SENTENCE_END_RE.finditer(window)]
    if sentence_ends:
        return window_start + sentence_ends[-1]
    idx = window.rfind("\n")
    if idx != -1:
        return window_start + idx + 1
    idx = window.rfind(" ")
    if idx != -1:
        return window_start + idx + 1
    return window_end


def _split_unit(text: str, unit: _Unit, max_chars: int) -> list[_Unit]:
    if unit.end - unit.start <= max_chars:
        return [unit]
    pieces: list[_Unit] = []
    cursor = unit.start
    part = 1
    while unit.end - cursor > max_chars:
        cut = _find_cut(text, cursor + max_chars // 2, cursor + max_chars)
        cut = max(cut, cursor + 1)
        pieces.append(_Unit(cursor, cut, f"{unit.label} (part {part})", unit.path))
        cursor, part = cut, part + 1
    pieces.append(_Unit(cursor, unit.end, f"{unit.label} (part {part})", unit.path))
    return pieces


def _merge_small(units: list[_Unit], min_chars: int, max_chars: int) -> list[_Unit]:
    merged: list[_Unit] = []
    acc: _Unit | None = None
    for unit in units:
        if acc is None:
            acc = unit
        elif unit.end - acc.start <= max_chars:
            # A heading-only parent merged into its first child takes the child's (more specific)
            # label and path; peers merged together keep the first unit's.
            is_child = unit.path[: len(acc.path)] == acc.path and len(unit.path) > len(acc.path)
            label, path = (unit.label, unit.path) if is_child else (acc.label, acc.path)
            acc = _Unit(acc.start, unit.end, label, path)
        else:
            merged.append(acc)
            acc = unit
        if acc.end - acc.start >= min_chars:
            merged.append(acc)
            acc = None
    if acc is not None:
        merged.append(acc)
    return merged


def _context_header(doc: CanonicalDoc, path: tuple[str, ...]) -> str:
    header = f"Contract: {doc.title}"
    if doc.parties:
        header += f" | Parties: {'; '.join(doc.parties)}"
    return header + f" | Section: {' > '.join(path)}"


def chunk_document(doc: CanonicalDoc, cfg: ChunkConfig) -> list[Chunk]:
    text = doc.text
    units: list[_Unit] = []
    for unit in _units(text, cfg.max_chars):
        units.extend(_split_unit(text, unit, cfg.max_chars))
    units = _merge_small(units, cfg.min_chars, cfg.max_chars)

    index = WordIndex(doc)
    chunks: list[Chunk] = []
    for unit in units:
        start, end = unit.start, unit.end
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if start == end:
            continue
        page_start, page_end, boxes = index.geometry(start, end)
        ordinal = len(chunks)
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}::c{ordinal:04d}",
                doc_id=doc.doc_id,
                ordinal=ordinal,
                canonical_version=doc.canonical_version,
                char_start=start,
                char_end=end,
                text=text[start:end],
                section_label=unit.label,
                section_path=list(unit.path),
                page_start=page_start,
                page_end=page_end,
                boxes=boxes,
                context_header=_context_header(doc, unit.path),
            )
        )
    return chunks


def verify_chunk_offsets(doc: CanonicalDoc, chunks: list[Chunk]) -> None:
    """Raise AssertionError unless every chunk maps exactly onto the canonical text."""
    previous_end = 0
    for chunk in chunks:
        assert chunk.doc_id == doc.doc_id, f"{chunk.chunk_id}: wrong doc_id"
        assert chunk.canonical_version == doc.canonical_version, f"{chunk.chunk_id}: stale version"
        assert 0 <= chunk.char_start < chunk.char_end <= len(doc.text), f"{chunk.chunk_id}: range"
        assert doc.text[chunk.char_start : chunk.char_end] == chunk.text, (
            f"{chunk.chunk_id}: text != canonical_text[char_start:char_end]"
        )
        assert chunk.char_start >= previous_end, f"{chunk.chunk_id}: overlaps previous chunk"
        assert chunk.page_start <= chunk.page_end, f"{chunk.chunk_id}: page order"
        assert chunk.boxes, f"{chunk.chunk_id}: no boxes"
        assert {b.page for b in chunk.boxes} >= {chunk.page_start, chunk.page_end}, (
            f"{chunk.chunk_id}: boxes missing for first/last page"
        )
        previous_end = chunk.char_end
