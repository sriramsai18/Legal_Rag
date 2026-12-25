"""Canonical documents: persistence, versioning, party extraction and offset -> geometry lookup."""

from __future__ import annotations

import hashlib
import re
from bisect import bisect_right
from pathlib import Path

from legalrag.schemas import Box, CanonicalDoc


def slugify_title(title: str, max_len: int = 80) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")
    return slug[:max_len].strip("_") or "doc"


def canonical_version(extractor_id: str, text: str) -> str:
    return f"{extractor_id}:{hashlib.sha256(text.encode('utf-8')).hexdigest()[:12]}"


def save_canonical(doc: CanonicalDoc, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{doc.doc_id}.json"
    path.write_text(doc.model_dump_json(), encoding="utf-8")
    return path


def load_canonical(path: Path) -> CanonicalDoc:
    return CanonicalDoc.model_validate_json(path.read_text(encoding="utf-8"))


def load_all_canonical(directory: Path) -> list[CanonicalDoc]:
    return [load_canonical(p) for p in sorted(directory.glob("*.json"))]


def corpus_version(docs: list[CanonicalDoc]) -> str:
    """Stable id of the indexed corpus; later used as part of the semantic-cache key."""
    payload = "|".join(f"{d.doc_id}={d.canonical_version}" for d in sorted(docs, key=_doc_key))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _doc_key(doc: CanonicalDoc) -> str:
    return doc.doc_id


_ALIAS_RE = re.compile(
    r"\(\s*(?:hereinafter\s+)?(?:referred\s+to\s+as\s+)?(?:the\s+)?[\"“”']([^\"“”']{2,40})[\"“”']\s*\)",
    re.IGNORECASE,
)
_LAST_CONNECTIVE_RE = re.compile(r"\b(?:between|among|and)\s+", re.IGNORECASE)
_DESCRIPTOR_RE = re.compile(r",?\s+(?:a|an)\s+[A-Za-z ]+$|,\s+a\b.*$", re.IGNORECASE)
_GENERIC_ALIASES = frozenset(
    {"agreement", "contract", "effective date", "product", "products", "services", "territory",
     "term", "license", "licensed products", "software", "confidential information", "party",
     "parties", "affiliate", "affiliates", "date"}
)  # fmt: skip
_DOCUMENT_NOUN_RE = re.compile(r"\b(?:agreement|contract)\s*$", re.IGNORECASE)


def extract_parties(text: str, head_chars: int = 4000, limit: int = 4) -> list[str]:
    """Best-effort party names from the preamble (heuristic; not a validated extractor).

    Finds defined-term aliases such as ``("Company")`` and takes the organisation name that
    precedes each. Names containing the word "and" may be truncated.
    """
    head = text[:head_chars]
    parties: list[str] = []
    for match in _ALIAS_RE.finditer(head):
        if match.group(1).strip().lower() in _GENERIC_ALIASES:
            continue
        before = head[max(0, match.start() - 140) : match.start()].replace("\n", " ")
        connectives = list(_LAST_CONNECTIVE_RE.finditer(before))
        candidate = before[connectives[-1].end() :] if connectives else before
        candidate = _DESCRIPTOR_RE.sub("", candidate).strip(" ,;:")
        candidate = re.sub(r"\s+", " ", candidate)
        if _DOCUMENT_NOUN_RE.search(candidate):
            continue
        looks_like_name = (
            candidate[:1].isupper()
            and not re.search(r"[()\"“”]", candidate)
            and len(candidate.split()) <= 8
        )
        if looks_like_name and 2 <= len(candidate) <= 90 and candidate not in parties:
            parties.append(candidate)
        if len(parties) >= limit:
            break
    return parties


class WordIndex:
    """Maps character spans of a canonical text to pages and per-line boxes."""

    def __init__(self, doc: CanonicalDoc) -> None:
        self._words = doc.words
        self._ends = [w[1] for w in doc.words]

    def geometry(self, start: int, end: int) -> tuple[int, int, list[Box]]:
        """Return (page_start, page_end, boxes) for text[start:end].

        One box per line; a line is clipped to the words that fall inside the span, so a clause
        that crosses a page boundary yields boxes on both pages.
        """
        first = bisect_right(self._ends, start)
        lines: dict[tuple[int, int], list[float]] = {}
        order: list[tuple[int, int]] = []
        pages: list[int] = []
        for idx in range(first, len(self._words)):
            cs, _ce, page, line_id, x0, y0, x1, y1 = self._words[idx]
            if cs >= end:
                break
            pages.append(page)
            key = (page, line_id)
            if key not in lines:
                lines[key] = [x0, y0, x1, y1]
                order.append(key)
            else:
                box = lines[key]
                box[0], box[1] = min(box[0], x0), min(box[1], y0)
                box[2], box[3] = max(box[2], x1), max(box[3], y1)
        if not pages:
            raise ValueError(f"no words inside span {start}:{end}")
        boxes = [
            Box(
                page=key[0],
                x0=round(lines[key][0], 2),
                y0=round(lines[key][1], 2),
                x1=round(lines[key][2], 2),
                y1=round(lines[key][3], 2),
            )
            for key in order
        ]
        return pages[0], pages[-1], boxes
