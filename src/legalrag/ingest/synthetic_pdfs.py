"""DEV/TEST ONLY: render CUAD contract *text* into PDFs with PyMuPDF.

This exists because the original CUAD PDFs may not be reachable (e.g. in a locked-down sandbox).
The PDFs it produces are NOT the original CUAD PDFs: text is transliterated to ASCII, layout is a
plain single column, and there are no headers/footers/hyphenation. Results measured on them
validate the pipeline mechanics only and must never be reported as CUAD benchmark numbers.
"""

from __future__ import annotations

import unicodedata
from pathlib import Path

import pymupdf

from legalrag.ingest.align_cuad import CuadContract
from legalrag.ingest.download_cuad import ManifestEntry

_PAGE_W, _PAGE_H, _MARGIN = 612.0, 792.0, 72.0
_FONT, _SIZE, _LEADING, _PARA_GAP = "tiro", 10.0, 12.5, 6.0
_FOLD = {"“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-", "\u00a0": " "}


def _to_ascii(text: str) -> str:
    folded = "".join(_FOLD.get(c, c) for c in text)
    return unicodedata.normalize("NFKD", folded).encode("ascii", "ignore").decode("ascii")


def _wrap(paragraph: str, max_width: float) -> list[str]:
    lines: list[str] = []
    current = ""
    for word in paragraph.split():
        candidate = f"{current} {word}" if current else word
        if (
            current
            and pymupdf.get_text_length(candidate, fontname=_FONT, fontsize=_SIZE) > max_width
        ):
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def render_text_pdf(text: str, out_path: Path) -> int:
    """Write ``text`` (one paragraph per non-empty source line) to a PDF; return the page count."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pdf = pymupdf.open()
    page = pdf.new_page(width=_PAGE_W, height=_PAGE_H)
    y = _MARGIN
    max_width = _PAGE_W - 2 * _MARGIN
    for source_line in _to_ascii(text).split("\n"):
        lines = _wrap(source_line, max_width)
        if not lines:
            continue
        for line in lines:
            if y > _PAGE_H - _MARGIN:
                page = pdf.new_page(width=_PAGE_W, height=_PAGE_H)
                y = _MARGIN
            page.insert_text((_MARGIN, y), line, fontname=_FONT, fontsize=_SIZE)
            y += _LEADING
        y += _PARA_GAP
    pages = int(pdf.page_count)
    pdf.save(out_path)
    pdf.close()
    return pages


def render_manifest_pdfs(
    entries: list[ManifestEntry], contracts: dict[str, CuadContract], out_dir: Path
) -> list[ManifestEntry]:
    updated: list[ManifestEntry] = []
    for entry in entries:
        path = out_dir / f"{entry.doc_id}.pdf"
        render_text_pdf(contracts[entry.title].context, path)
        updated.append(entry.model_copy(update={"pdf": path.as_posix(), "pdf_source": "synthetic"}))
    return updated
