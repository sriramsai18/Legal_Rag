"""Makes the files behind the app's opening: one real answer and the letters of its page.

The opening must work before the language model is up, so the answer is saved, not asked live.
Run ``legalrag opening`` again when a promoted setting changes the answers.
"""

from __future__ import annotations

import json
from pathlib import Path

import pymupdf

from legalrag.errors import ConfigError
from legalrag.service import AskService, Statement

UI_DIR = Path(__file__).parent / "ui"
EXAMPLE_FILE = "example.json"
LETTERS_FILE = "letters.json"


def page_letters(pdf: Path, statement: Statement) -> dict[str, object]:
    """The printed letters of the quoted page: [letter, x of its middle, baseline, in the quote]."""
    evidence = statement.evidence[0]
    page_no = evidence.page_start
    boxes = [b for b in evidence.boxes if b.page == page_no]
    letters: list[list[object]] = []
    size = 0.0
    with pymupdf.open(pdf) as document:  # type: ignore[no-untyped-call]
        page = document[page_no - 1]
        for block in page.get_text("rawdict")["blocks"]:
            for line in block.get("lines", []):
                for span in line["spans"]:
                    size = max(size, float(span["size"]))
                    for char in span["chars"]:
                        if not char["c"].strip():
                            continue
                        x, y = (char["bbox"][0] + char["bbox"][2]) / 2, char["origin"][1]
                        quoted = any(
                            b.x0 - 1 <= x <= b.x1 + 1 and b.y0 <= y - 2 <= b.y1 for b in boxes
                        )
                        letters.append([char["c"], round(x, 1), round(y, 1), int(quoted)])
        width = round(float(page.rect.width), 2)
    return {"page": page_no, "width": width, "size": round(size, 1), "chars": letters}


def write_opening(
    service: AskService, pdf: Path, doc_id: str, question: str, out: Path = UI_DIR
) -> int:
    """Ask the question once and save the answer. Returns the number of letters."""
    reply = service.ask(question, [doc_id])
    if reply.status != "answered" or not reply.statements[0].exact_quote:
        raise ConfigError(f"no quoted answer to show: {reply.message}")
    letters = page_letters(pdf, reply.statements[0])
    example = {"doc_ids": [doc_id], "reply": reply.model_dump(mode="json")}
    for name, data in ((EXAMPLE_FILE, example), (LETTERS_FILE, letters)):
        text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        (out / name).write_text(text + "\n", encoding="utf-8", newline="\n")
    chars = letters["chars"]
    assert isinstance(chars, list)
    return len(chars)
