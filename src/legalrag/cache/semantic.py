"""Semantic answer cache (Stage 4): reuse a verified answer for a repeated or reworded question.

A wrong hit would show a correct-looking answer to a different question, so a hit requires:

* the same contracts in the same order;
* the same fingerprint (corpus, models, prompts, settings): any change starts an empty cache;
* the same numbers and the same negations in both questions;
* embedding similarity of at least ``min_similarity`` (or the same text after normalisation).

Only delivered answers are stored. Abstentions and errors are always recomputed.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from legalrag.config import CacheConfig
from legalrag.generation.answer import AnswerResult
from legalrag.retrieval.dense import Embedder, Vectors

_NEGATIONS = frozenset({"not", "no", "never", "without", "neither", "nor", "except", "unless"})
_SCHEMA = """CREATE TABLE IF NOT EXISTS answers (
    id INTEGER PRIMARY KEY,
    fingerprint TEXT NOT NULL,
    scope TEXT NOT NULL,
    question TEXT NOT NULL,
    normalised TEXT NOT NULL,
    vector BLOB NOT NULL,
    result TEXT NOT NULL,
    created REAL NOT NULL,
    UNIQUE (fingerprint, scope, normalised)
)"""


@dataclass(frozen=True)
class CacheHit:
    result: AnswerResult
    kind: Literal["exact", "semantic"]
    similarity: float
    question: str  # the question that was originally answered


def normalise(question: str) -> str:
    return " ".join(re.findall(r"[a-z0-9%$.]+", question.lower().replace("n't", " not"))).rstrip(
        "."
    )


def compatible(a: str, b: str) -> bool:
    """Embeddings barely notice "30 days" vs "60 days" or a missing "not"; compare them exactly."""

    def key(text: str) -> tuple[list[str], list[str]]:
        words = normalise(text).split()
        return (
            sorted(w for w in words if any(c.isdigit() for c in w)),
            sorted(w for w in words if w in _NEGATIONS),
        )

    return key(a) == key(b)


def make_fingerprint(parts: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


class SemanticCache:
    def __init__(self, path: Path, embedder: Embedder, fingerprint: str, cfg: CacheConfig) -> None:
        self._path = path
        self._embedder = embedder
        self._fingerprint = fingerprint
        self._cfg = cfg
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            db.execute(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._path, timeout=10.0)

    def _embed(self, question: str) -> Vectors:
        return np.asarray(self._embedder.encode_queries([question])[0], dtype=np.float32)

    def lookup(self, question: str, doc_ids: Sequence[str]) -> CacheHit | None:
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT question, normalised, vector, result FROM answers "
                "WHERE fingerprint = ? AND scope = ? ORDER BY id",
                (self._fingerprint, json.dumps(list(doc_ids))),
            ).fetchall()
        if not rows:
            return None
        wanted = normalise(question)
        for stored, normalised, _vector, result in rows:
            if normalised == wanted:
                return CacheHit(AnswerResult.model_validate_json(result), "exact", 1.0, stored)
        query = self._embed(question)
        best: tuple[float, str, str] | None = None
        for stored, _normalised, vector, result in rows:
            similarity = float(np.frombuffer(vector, dtype=np.float32) @ query)
            if (
                similarity >= self._cfg.min_similarity
                and compatible(question, stored)
                and (best is None or similarity > best[0])
            ):
                best = (similarity, stored, result)
        if best is None:
            return None
        return CacheHit(AnswerResult.model_validate_json(best[2]), "semantic", best[0], best[1])

    def store(self, question: str, doc_ids: Sequence[str], result: AnswerResult) -> bool:
        """Store a delivered answer; returns False (and stores nothing) for anything else."""
        if result.status != "ok":
            return False
        with closing(self._connect()) as db, db:
            db.execute(
                "INSERT OR REPLACE INTO answers "
                "(fingerprint, scope, question, normalised, vector, result, created) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    self._fingerprint,
                    json.dumps(list(doc_ids)),
                    question,
                    normalise(question),
                    self._embed(question).tobytes(),
                    result.model_dump_json(),
                    time.time(),
                ),
            )
        return True


def clear_cache(path: Path) -> int:
    """Delete every stored answer; returns how many there were."""
    if not path.exists():
        return 0
    with closing(sqlite3.connect(path, timeout=10.0)) as db, db:
        db.execute(_SCHEMA)
        return int(db.execute("DELETE FROM answers").rowcount)


def closest_pairs(
    questions: Sequence[str], embedder: Embedder
) -> list[tuple[float, bool, str, str]]:
    """Every pair of *different* questions, most similar first: (similarity, compatible, a, b).

    Any compatible pair at or above the threshold would be a false hit within one contract.
    """
    unique = list({normalise(q): q for q in questions}.values())
    vectors = embedder.encode_queries(unique)
    similarity = vectors @ vectors.T
    pairs = [
        (float(similarity[i, j]), compatible(unique[i], unique[j]), unique[i], unique[j])
        for i in range(len(unique))
        for j in range(i + 1, len(unique))
    ]
    return sorted(pairs, key=lambda p: -p[0])
