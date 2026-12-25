"""Test helpers: tiny contracts, fake canonical docs and synthetic PDFs."""

from __future__ import annotations

import re

from legalrag.ingest.canonical import canonical_version
from legalrag.schemas import CanonicalDoc, PageInfo, WordTuple


def doc_from_text(
    text: str, doc_id: str = "doc", page_breaks: tuple[int, ...] = ()
) -> CanonicalDoc:
    """Build a CanonicalDoc from plain text with fake geometry (one box per source line)."""
    words: list[WordTuple] = []
    line_starts = [0] + [m.end() for m in re.finditer(r"\n", text)]
    for m in re.finditer(r"\S+", text):
        line_no = sum(1 for s in line_starts if s <= m.start()) - 1
        page = 1 + sum(1 for b in page_breaks if m.start() >= b)
        words.append(
            (
                m.start(),
                m.end(),
                page,
                line_no,
                72.0 + m.start() % 300,
                72.0 + line_no,
                80.0 + m.start() % 300,
                82.0 + line_no,
            )
        )
    n_pages = 1 + len(page_breaks)
    pages = [
        PageInfo(page_num=p, width=612, height=792, char_start=0, char_end=len(text))
        for p in range(1, n_pages + 1)
    ]
    return CanonicalDoc(
        doc_id=doc_id,
        title=f"Title of {doc_id}",
        canonical_version=canonical_version("test", text),
        extractor="test",
        text=text,
        pages=pages,
        words=words,
        parties=["Acme Corp.", "Beta LLC"],
    )


def contract_text(state: str, clauses: int = 40) -> str:
    """A small contract; the governing-law state is the only thing that differs between copies."""
    lines = [
        "SERVICES AGREEMENT",
        "This Services Agreement is made by and between Acme Corp., a Delaware corporation "
        '("Company") and Beta LLC ("Vendor") as of January 1, 2020.',
        "1. Term. This Agreement shall continue for two years from the effective date unless "
        "terminated earlier in accordance with its terms.",
        "2. Payment. Company shall pay Vendor within thirty days of receipt of each invoice for "
        "services rendered under this Agreement.",
    ]
    for i in range(3, clauses):
        lines.append(
            f"{i}. Deliverable {i}. Vendor shall deliver work product number {i} according to the "
            f"schedule agreed by the parties, and Company shall review item {i} within ten days."
        )
    lines.append(
        f"{clauses}. Governing Law. This Agreement shall be governed by the laws of the State of "
        f"{state} without regard to conflict of laws principles."
    )
    lines.append(
        f"{clauses + 1}. Assignment. Neither party may assign this Agreement without the prior "
        "written consent of the other party."
    )
    return "\n".join(lines)
