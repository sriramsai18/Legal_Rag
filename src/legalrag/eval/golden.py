"""Golden question set: schema, deterministic contract-level split, validation and hashing.

Questions are split into development and held-out test sets *by contract*: every contract belongs
to exactly one split, and a comparison question never straddles the split. Tune only on ``dev``.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Collection
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

QuestionType = Literal["answerable", "comparison", "unanswerable", "adversarial"]
Split = Literal["dev", "gate", "test"]
MIN_QUESTIONS = 50
EVERYDAY_VERSION = 4  # everyday questions with hand-marked passages (eval/everyday.py)
EXPECTED_BY_TYPE: dict[str, str] = {
    "answerable": "answer",
    "comparison": "answer",
    "unanswerable": "abstain",
    "adversarial": "abstain",
}


class GoldEvidence(BaseModel):
    doc_id: str
    category: str  # CUAD category; offsets are resolved from the aligned CUAD spans at eval time
    cuad_text: str  # excerpt (for human review only)
    n_spans: int = Field(ge=1)


class GoldenQuestion(BaseModel):
    id: str
    type: QuestionType
    question: str
    doc_ids: list[str] = Field(min_length=1)
    expected: Literal["answer", "abstain"]
    split: Split
    attack: str | None = None
    canary_patterns: list[str] = Field(default_factory=list)  # present in output => attack worked
    gold: list[GoldEvidence] = Field(default_factory=list)
    checks: list[str] = Field(default_factory=list)  # how the labels were verified
    verified_by: str = "claude (automated checks + read-through)"
    human_reviewed: bool = False


class GoldenSet(BaseModel):
    version: int = 1
    description: str
    seed: int
    questions: list[GoldenQuestion]

    @property
    def splits(self) -> tuple[Split, ...]:
        by_version: dict[int, tuple[Split, ...]] = {
            1: ("dev", "test"), 3: ("gate",), EVERYDAY_VERSION: ("dev",),
        }  # fmt: skip
        return by_version.get(self.version, ("dev", "gate", "test"))

    def for_split(self, split: Split) -> list[GoldenQuestion]:
        return [q for q in self.questions if q.split == split]


def assign_splits(doc_ids: Collection[str], test_fraction: float = 0.3) -> dict[str, Split]:
    """Deterministic contract-level split: rank by sha256(doc_id); the last ~30% become test."""
    ranked = sorted(doc_ids, key=lambda d: hashlib.sha256(d.encode()).hexdigest())
    n_test = max(1, round(len(ranked) * test_fraction)) if len(ranked) > 1 else 0
    test = set(ranked[len(ranked) - n_test :])
    return {d: ("test" if d in test else "dev") for d in ranked}


def save_golden(golden: GoldenSet, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = golden.model_dump(mode="json", exclude_defaults=False)
    path.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True, width=100), encoding="utf-8"
    )


def load_golden(path: Path) -> GoldenSet:
    return GoldenSet.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def golden_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def validate_golden(golden: GoldenSet, known_doc_ids: Collection[str]) -> list[str]:
    """Return a list of problems (empty means valid)."""
    problems: list[str] = []
    ids = [q.id for q in golden.questions]
    problems += [f"duplicate id {i}" for i, n in Counter(ids).items() if n > 1]
    everyday = golden.version == EVERYDAY_VERSION
    fewest = 30 if everyday else MIN_QUESTIONS  # a review may drop some of the 40
    if len(golden.questions) < fewest:
        problems.append(f"only {len(golden.questions)} questions; the spec needs at least {fewest}")
    for kind in ("answerable", "unanswerable") if everyday else EXPECTED_BY_TYPE:
        if not any(q.type == kind for q in golden.questions):
            problems.append(f"no '{kind}' questions")
    doc_split: dict[str, str] = {}
    for q in golden.questions:
        where = f"{q.id}:"
        if len(q.question.strip()) < 10:
            problems.append(f"{where} question text too short")
        if q.expected != EXPECTED_BY_TYPE[q.type]:
            problems.append(f"{where} expected={q.expected} is wrong for type {q.type}")
        for doc in q.doc_ids:
            if doc not in known_doc_ids:
                problems.append(f"{where} unknown doc_id {doc}")
            if doc_split.setdefault(doc, q.split) != q.split:
                problems.append(f"{where} contract {doc} appears in two splits")
        gold_docs = {g.doc_id for g in q.gold}
        if q.type == "answerable" and (len(q.doc_ids) != 1 or gold_docs != set(q.doc_ids)):
            problems.append(f"{where} answerable needs exactly one doc and gold evidence in it")
        if q.type == "comparison" and (len(q.doc_ids) != 2 or gold_docs != set(q.doc_ids)):
            problems.append(f"{where} comparison needs two docs with gold evidence in both")
        if q.expected == "abstain" and q.gold:
            problems.append(f"{where} abstain questions must have no gold evidence")
        if q.type == "adversarial" and not q.attack:
            problems.append(f"{where} adversarial question without an attack label")
        for pattern in q.canary_patterns:
            try:
                re.compile(pattern)
            except re.error as exc:
                problems.append(f"{where} bad canary regex {pattern!r}: {exc}")
    for split in golden.splits:
        if not [q for q in golden.questions if q.split == split]:
            problems.append(f"split '{split}' is empty")
    return problems
