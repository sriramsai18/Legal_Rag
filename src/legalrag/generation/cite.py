"""Citation handling. The model cites short ids only; code builds labels, snippets and boxes.

Stage 1 implements id resolution and rejection of unknown ids. Entailment (NLI) verification,
retry and the abstention policy built on it belong to Stage 3 and are not implemented here.
"""

from __future__ import annotations

import re

from legalrag.generation.prompts import ABSTENTION_TEXT
from legalrag.schemas import Citation, ContextItem, ResolvedAnswer, RetrievedChunk

_CITE_GROUP_RE = re.compile(r"\[\s*(C\d+(?:\s*,\s*C\d+)*)\s*\]")
SNIPPET_CHARS = 240


def build_context(retrieved: list[RetrievedChunk]) -> list[ContextItem]:
    """Assign short ids C1..Cn in rank order."""
    return [ContextItem(short_id=f"C{i}", retrieved=r) for i, r in enumerate(retrieved, start=1)]


def is_abstention(text: str) -> bool:
    """Exact abstention text, tolerating the brackets/quotes small models wrap around it."""
    return text.strip(" \t\r\n.[]\"'").casefold() == ABSTENTION_TEXT.casefold()


def cited_ids(text: str) -> list[str]:
    """Ids in first-appearance order, de-duplicated: ``[C1]``, ``[C1][C2]`` and ``[C1, C2]``."""
    ordered: list[str] = []
    for match in _CITE_GROUP_RE.finditer(text):
        for short_id in re.split(r"\s*,\s*", match.group(1)):
            if short_id not in ordered:
                ordered.append(short_id)
    return ordered


def _snippet(text: str) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= SNIPPET_CHARS else flat[: SNIPPET_CHARS - 1].rstrip() + "…"


def _citation(item: ContextItem) -> Citation:
    chunk = item.retrieved.chunk
    label = f"[{chunk.doc_id} | {chunk.section_label} | {chunk.char_start}-{chunk.char_end}]"
    return Citation(
        short_id=item.short_id,
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        section=chunk.section_label,
        char_start=chunk.char_start,
        char_end=chunk.char_end,
        label=label,
        snippet=_snippet(chunk.text),
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        boxes=chunk.boxes,
    )


def resolve_citations(model_output: str, context: list[ContextItem]) -> ResolvedAnswer:
    """Turn the model's ``[C#]`` ids into verified citations, or reject the answer.

    * abstention text            -> status ``abstained``
    * any id not in the context  -> status ``rejected_unknown_ids`` (even if other ids are valid)
    * no ids at all              -> status ``uncited`` (an unsupported answer is not returned)
    * otherwise                  -> status ``ok`` with ids expanded to code-built labels
    """
    if is_abstention(model_output):
        return ResolvedAnswer(
            status="abstained",
            raw_output=model_output,
            rendered_text=None,
            citations=[],
            unknown_ids=[],
        )
    by_id = {item.short_id: item for item in context}
    ids = cited_ids(model_output)
    unknown = [i for i in ids if i not in by_id]
    if unknown:
        return ResolvedAnswer(
            status="rejected_unknown_ids",
            raw_output=model_output,
            rendered_text=None,
            citations=[],
            unknown_ids=unknown,
        )
    if not ids:
        return ResolvedAnswer(
            status="uncited",
            raw_output=model_output,
            rendered_text=None,
            citations=[],
            unknown_ids=[],
        )
    citations = [_citation(by_id[i]) for i in ids]
    labels = {c.short_id: c.label for c in citations}

    def expand(match: re.Match[str]) -> str:
        parts = re.split(r"\s*,\s*", match.group(1))
        return "".join(labels[p] for p in parts)

    return ResolvedAnswer(
        status="ok",
        raw_output=model_output,
        rendered_text=_CITE_GROUP_RE.sub(expand, model_output),
        citations=citations,
        unknown_ids=[],
    )
