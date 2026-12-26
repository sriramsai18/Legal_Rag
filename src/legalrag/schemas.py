"""Pydantic models shared across ingestion, retrieval and generation."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

# (char_start, char_end, page_num, line_id, x0, y0, x1, y1); page_num is 1-based, line_id is
# unique within a document. Offsets index into CanonicalDoc.text.
WordTuple = tuple[int, int, int, int, float, float, float, float]


class Box(BaseModel):
    page: int = Field(ge=1)
    x0: float
    y0: float
    x1: float
    y1: float


class PageInfo(BaseModel):
    page_num: int = Field(ge=1)
    width: float
    height: float
    char_start: int
    char_end: int


class CanonicalDoc(BaseModel):
    """One versioned canonical text per document. All offsets in the project index into ``text``."""

    doc_id: str
    title: str
    canonical_version: str
    extractor: str
    text: str
    pages: list[PageInfo]
    words: list[WordTuple]
    parties: list[str] = Field(default_factory=list)


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    ordinal: int
    canonical_version: str
    char_start: int
    char_end: int
    text: str  # always exactly canonical_text[char_start:char_end]
    section_label: str
    section_path: list[str]
    page_start: int
    page_end: int
    boxes: list[Box]  # one box per text line (per page), so cross-page clauses keep all boxes
    context_header: str  # title / parties / section path; used for embedding, not part of text


class RetrievalMode(StrEnum):
    DENSE = "dense"
    BM25 = "bm25"
    HYBRID = "hybrid"


class RetrievedChunk(BaseModel):
    chunk: Chunk
    rank: int  # 1-based rank in the final list
    score: float  # score used for the final ordering (RRF score for hybrid)
    dense_rank: int | None = None
    dense_score: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None


class ContextItem(BaseModel):
    short_id: str  # "C1", "C2", ... assigned per query
    retrieved: RetrievedChunk


class Citation(BaseModel):
    short_id: str
    chunk_id: str
    doc_id: str
    section: str
    char_start: int
    char_end: int
    label: str  # "[Doc ID | Section/Clause | Char Span]", built by code, never by the model
    snippet: str
    page_start: int
    page_end: int
    boxes: list[Box]


AnswerStatus = Literal["ok", "abstained", "rejected_unknown_ids", "uncited"]


class ResolvedAnswer(BaseModel):
    status: AnswerStatus
    raw_output: str
    rendered_text: str | None  # answer with [C#] expanded to code-built labels; None unless ok
    citations: list[Citation]
    unknown_ids: list[str]
    answer_text: str | None = None  # delivered text with [C#] ids, when raw_output is JSON


class CheckedStatement(BaseModel):
    """One model statement and what the verifier decided about it (kept for auditing)."""

    doc_id: str
    text: str
    cited_ids: list[str]
    support: dict[str, float]  # short id -> entailment score
    corrected_from: list[str] | None = None  # ids the model cited, if code had to correct them
    completed_from: str | None = None  # the model's shorter quote, if code completed it
    relevance: float | None = None  # reranker score, informational only
    answers_question: bool | None = None  # relevance check; None = not asked
    clause_topic: str | None = None
    judge_score: float | None = None  # trained judge: probability that it answers; None = not asked
    doubted: bool = False  # kept, but shown with a warning because the trained judge disagrees
    second_check: bool | None = None  # did the independent models agree? None = not asked
    withheld_because: str | None = None  # the rule that rejected it, if a rule did
    kept: bool = False
