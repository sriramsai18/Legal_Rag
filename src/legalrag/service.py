"""One long-lived object behind the API: models stay loaded, one question is answered at a time."""

from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from legalrag.errors import ConfigError, LegalRagError, ScopeRequiredError, UnknownDocumentError
from legalrag.generation.answer import AnswerResult
from legalrag.generation.prompts import ABSTENTION_TEXT
from legalrag.ingest.canonical import WordIndex, load_canonical
from legalrag.library import LibraryEntry
from legalrag.review import ReviewQueue
from legalrag.schemas import Box, CanonicalDoc
from legalrag.verify.quotes import locate_quote
from legalrag.workflow import AskState, Parts, build_workflow, run_workflow

DISCLAIMER = "Quotes from the contract, found automatically. This is not legal advice."
REASONS = {
    "model_found_no_evidence": "Nothing in the selected contract seems to deal with this.",
    "no_statement_answers_the_question": (
        "Some clauses come close, but none of them clearly answers the question."
    ),
    "no_statement_passed_verification": (
        "An answer was drafted, but the contract text did not back it up, so it is not shown."
    ),
    "a_contract_has_no_accepted_statement": (
        "At least one of the contracts has no clear clause on this, so a comparison would mislead."
    ),
}


SHOWN_WITH_WARNING = "shown_with_a_warning"  # reason in the review queue


class BusyError(LegalRagError):
    """Another question is still being answered."""


class Evidence(BaseModel):
    section: str
    page_start: int
    page_end: int
    char_start: int
    char_end: int
    boxes: list[Box]  # exactly the quoted words where possible, else the whole clause


class Statement(BaseModel):
    doc_id: str
    contract: str
    text: str
    exact_quote: bool
    unsure: bool = False  # a second check doubts that it answers the question
    evidence: list[Evidence]


class Reply(BaseModel):
    request_id: str
    status: Literal["answered", "not_answered"]
    question: str
    message: str
    statements: list[Statement] = Field(default_factory=list)
    reason: str | None = None
    review_id: int | None = None
    cached: bool = False
    seconds: float
    disclaimer: str = DISCLAIMER


class Tracer:
    """One JSON line per question, kept on this machine. No contract text and no question text."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory
        self._lock = threading.Lock()

    def write(self, row: dict[str, Any]) -> None:
        now = datetime.now(UTC)
        self._directory.mkdir(parents=True, exist_ok=True)
        line = json.dumps({"time": now.isoformat(timespec="milliseconds"), **row})
        with (
            self._lock,
            (self._directory / f"{now:%Y-%m-%d}.jsonl").open(
                "a", encoding="utf-8", newline="\n"
            ) as handle,
        ):
            handle.write(line + "\n")


class AskService:
    def __init__(
        self,
        parts: Parts,
        canonical_dir: Path,
        reviews: ReviewQueue,
        tracer: Tracer,
        config_id: str = "",
        max_wait_s: float = 60.0,
        library: Sequence[LibraryEntry] | None = None,
    ) -> None:
        if parts.escalate is not None:
            raise ConfigError("the service sets up escalation itself")
        self._titles = parts.titles
        indexed = set(parts.retriever.doc_ids)
        self._library = {e.doc_id: e for e in library} if library is not None else None
        if self._library is not None and (missing := sorted(set(self._library) - indexed)):
            raise ConfigError(f"in the library but not indexed: {', '.join(missing)}")
        # A contract outside the library does not exist for the app, whatever the caller sends.
        self._known = indexed if self._library is None else set(self._library)
        self._canonical_dir = canonical_dir
        self.reviews = reviews
        self._tracer = tracer
        self._config_id = config_id
        self._max_wait_s = max_wait_s
        self._lock = threading.Lock()
        self._docs: dict[str, tuple[CanonicalDoc, WordIndex]] = {}
        self._workflow = build_workflow(
            Parts(
                parts.retriever, parts.llm, parts.stage3, parts.titles, parts.top_k, parts.cache,
                self._escalate,
            )
        )  # fmt: skip

    @property
    def contracts(self) -> dict[str, str]:
        return {doc_id: self._titles.get(doc_id, doc_id) for doc_id in sorted(self._known)}

    @property
    def library(self) -> list[LibraryEntry]:
        if self._library is not None:
            return list(self._library.values())
        return [
            LibraryEntry(doc_id=d, company=t, kind="Contract", pages=len(self.document(d).pages))
            for d, t in self.contracts.items()
        ]

    def document(self, doc_id: str) -> CanonicalDoc:
        return self._document(doc_id)[0]

    def _document(self, doc_id: str) -> tuple[CanonicalDoc, WordIndex]:
        if doc_id not in self._known:  # also keeps odd ids away from the file system
            raise UnknownDocumentError(f"unknown contract: {doc_id}")
        if doc_id not in self._docs:
            doc = load_canonical(self._canonical_dir / f"{doc_id}.json")
            self._docs[doc_id] = (doc, WordIndex(doc))
        return self._docs[doc_id]

    def _escalate(self, result: AnswerResult) -> int | None:
        """Near misses and answers with a warning go to a person. "Nothing found" does not: it is
        an answer in itself."""
        if result.abstain_reason is None and any(s.kept and s.doubted for s in result.statements):
            return self.reviews.add(result.question, result.doc_ids, SHOWN_WITH_WARNING)
        if result.abstain_reason in (None, "model_found_no_evidence"):
            return None
        return self.reviews.add(result.question, result.doc_ids, str(result.abstain_reason))

    def ask(self, question: str, doc_ids: Sequence[str]) -> Reply:
        question = " ".join(question.split())
        if not question:
            raise ConfigError("the question is empty")
        if not doc_ids:
            raise ScopeRequiredError("choose at least one contract")
        unknown = [d for d in doc_ids if d not in self._known]
        if unknown:
            raise UnknownDocumentError(f"unknown contract: {', '.join(unknown)}")
        request_id = uuid.uuid4().hex[:12]
        started = time.perf_counter()
        trace: dict[str, Any] = {
            "request_id": request_id,
            "question_hash": hashlib.sha256(question.encode("utf-8")).hexdigest()[:12],
            "doc_ids": list(doc_ids),
            "config": self._config_id,
        }
        if not self._lock.acquire(timeout=self._max_wait_s):
            self._tracer.write({**trace, "status": "busy"})
            raise BusyError("another question is still being answered; try again in a moment")
        try:
            state = run_workflow(self._workflow, question, doc_ids)
            reply = self._reply(request_id, state, time.perf_counter() - started)
        except LegalRagError as exc:
            self._tracer.write({**trace, "status": "error", "error": type(exc).__name__})
            raise
        finally:
            self._lock.release()
        result = state["result"]
        self._tracer.write(
            {
                **trace,
                "status": reply.status,
                "reason": reply.reason,
                "cached": reply.cached,
                "seconds": round(reply.seconds, 3),
                "steps_ms": {k: round(v, 1) for k, v in state.get("timings_ms", {}).items()},
                "statements": len(result.statements),
                "kept": sum(s.kept for s in result.statements),
                "doubted": sum(s.kept and s.doubted for s in result.statements),
                "withheld_because": [  # the part after ":" quotes the draft
                    why.split(":")[0]
                    for why in (s.withheld_because for s in result.statements)
                    if why
                ],
                "tokens": [result.prompt_tokens, result.completion_tokens],
                "model": result.model,
            }
        )  # fmt: skip
        return reply

    def _reply(self, request_id: str, state: AskState, seconds: float) -> Reply:
        result = state["result"]
        common: dict[str, Any] = {
            "request_id": request_id,
            "question": state["question"],
            "cached": result.cached_from is not None,
            "seconds": seconds,
        }
        if result.status != "ok":
            reason = result.abstain_reason or result.status
            return Reply(
                **common,
                status="not_answered",
                message=f"{ABSTENTION_TEXT}. {REASONS.get(reason, '')}".strip(),
                reason=reason,
                review_id=state.get("review_id"),
            )
        statements = self._statements(result)
        return Reply(
            **common,
            status="answered",
            message="\n\n".join(s.text for s in statements),
            statements=statements,
            review_id=None if result.cached_from else state.get("review_id"),
        )

    def _statements(self, result: AnswerResult) -> list[Statement]:
        chunks = {f"C{i}": r.chunk for i, r in enumerate(result.retrieved, start=1)}
        out: list[Statement] = []
        for s in result.statements:
            if not s.kept:
                continue
            doc, words = self._document(s.doc_id)
            evidence, exact = [], False
            for short_id in s.cited_ids:
                chunk = chunks[short_id]
                start, end, boxes = chunk.char_start, chunk.char_end, chunk.boxes
                pages = (chunk.page_start, chunk.page_end)
                found = locate_quote(doc.text[start:end], s.text)
                if found:
                    exact = True
                    start, end = start + found[0], start + found[1]
                    first, last, boxes = words.geometry(start, end)
                    pages = (first, last)
                evidence.append(
                    Evidence(
                        section=chunk.section_label, page_start=pages[0], page_end=pages[1],
                        char_start=start, char_end=end, boxes=boxes,
                    )
                )  # fmt: skip
            title = self._titles.get(s.doc_id, s.doc_id)
            out.append(
                Statement(
                    doc_id=s.doc_id, contract=title, text=s.text, exact_quote=exact,
                    evidence=evidence, unsure=s.doubted,
                )
            )  # fmt: skip
        return out
