"""PDF -> canonical text. PyMuPDF is the single source of truth for text and boxes.

The canonical text is *built from* PyMuPDF words, so every character offset maps exactly to a
word, a page and a box. Line breaks are taken from PyMuPDF's line grouping; a blank line is
inserted where the vertical gap exceeds half the page's median line height (paragraph heuristic).
Known limitations: no de-hyphenation, no header/footer removal, single-column reading order.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from statistics import median

import pymupdf

from legalrag.errors import ExtractionError
from legalrag.ingest.canonical import canonical_version, extract_parties
from legalrag.schemas import CanonicalDoc, PageInfo, WordTuple


@dataclass
class _Line:
    words: list[tuple[str, float, float, float, float]]  # text, x0, y0, x1, y1

    @property
    def y0(self) -> float:
        return min(w[2] for w in self.words)

    @property
    def y1(self) -> float:
        return max(w[4] for w in self.words)


def _group_lines(
    raw_words: list[tuple[float, float, float, float, str, int, int, int]],
) -> list[_Line]:
    lines: list[_Line] = []
    current_key: tuple[int, int] | None = None
    for x0, y0, x1, y1, text, block, line, _word_no in raw_words:
        if not text.strip():
            continue
        key = (block, line)
        if key != current_key:
            lines.append(_Line(words=[]))
            current_key = key
        lines[-1].words.append((text, x0, y0, x1, y1))
    return lines


def extract_pdf(pdf_path: Path, doc_id: str, title: str, extractor_id: str) -> CanonicalDoc:
    parts: list[str] = []
    words: list[WordTuple] = []
    pages: list[PageInfo] = []
    pos = 0
    line_id = 0

    def emit(piece: str) -> None:
        nonlocal pos
        parts.append(piece)
        pos += len(piece)

    try:
        pdf = pymupdf.open(pdf_path)
    except Exception as exc:  # PyMuPDF raises several unrelated exception types
        raise ExtractionError(f"cannot open {pdf_path}: {exc}") from exc

    with pdf:
        for page_index in range(pdf.page_count):
            page = pdf.load_page(page_index)
            page_num = page_index + 1
            lines = _group_lines(page.get_text("words"))
            rect = page.rect
            if not lines:
                pages.append(
                    PageInfo(
                        page_num=page_num,
                        width=rect.width,
                        height=rect.height,
                        char_start=pos,
                        char_end=pos,
                    )
                )
                continue
            median_height = median(ln.y1 - ln.y0 for ln in lines) or 1.0
            page_start: int | None = None
            previous: _Line | None = None
            for ln in lines:
                if previous is None:
                    separator = "\n\n" if pos > 0 else ""
                else:
                    separator = "\n\n" if ln.y0 - previous.y1 > 0.5 * median_height else "\n"
                emit(separator)
                for k, (text, x0, y0, x1, y1) in enumerate(ln.words):
                    if k:
                        emit(" ")
                    start = pos
                    emit(text)
                    if page_start is None:
                        page_start = start
                    words.append((start, pos, page_num, line_id, x0, y0, x1, y1))
                line_id += 1
                previous = ln
            pages.append(
                PageInfo(
                    page_num=page_num,
                    width=rect.width,
                    height=rect.height,
                    char_start=page_start if page_start is not None else pos,
                    char_end=pos,
                )
            )

    text = "".join(parts)
    if not words:
        raise ExtractionError(
            f"no extractable text in {pdf_path} (scanned PDF? OCR is out of scope)"
        )
    return CanonicalDoc(
        doc_id=doc_id,
        title=title,
        canonical_version=canonical_version(extractor_id, text),
        extractor=extractor_id,
        text=text,
        pages=pages,
        words=words,
        parties=extract_parties(text),
    )
