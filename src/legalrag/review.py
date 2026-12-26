"""Queue of questions a person should look at (rule: escalate when unsure, never guess)."""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

Decision = Literal[
    "answered_by_person", "correctly_refused", "should_have_answered", "dismissed",
    "answer_right", "answer_wrong",  # for answers that were shown with a warning
]  # fmt: skip
_SCHEMA = """CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY,
    created REAL NOT NULL,
    question TEXT NOT NULL,
    doc_ids TEXT NOT NULL,
    reason TEXT NOT NULL,
    times_asked INTEGER NOT NULL DEFAULT 1,
    decision TEXT,
    note TEXT,
    decided REAL
)"""
_COLUMNS = "id, created, question, doc_ids, reason, times_asked, decision, note, decided"


class ReviewItem(BaseModel):
    id: int
    created: float
    question: str
    doc_ids: list[str]
    reason: str
    times_asked: int
    decision: Decision | None = None
    note: str | None = None
    decided: float | None = None


class ReviewQueue:
    def __init__(self, path: Path) -> None:
        self._path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            db.execute(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._path, timeout=10.0)

    def add(self, question: str, doc_ids: Sequence[str], reason: str) -> int:
        """Queue a question. An open item for the same question and contracts is counted instead."""
        scope = json.dumps(list(doc_ids))
        with closing(self._connect()) as db, db:
            row = db.execute(
                "SELECT id FROM reviews WHERE question = ? AND doc_ids = ? AND decision IS NULL",
                (question, scope),
            ).fetchone()
            if row:
                db.execute(
                    "UPDATE reviews SET times_asked = times_asked + 1, reason = ? WHERE id = ?",
                    (reason, row[0]),
                )
                return int(row[0])
            cursor = db.execute(
                "INSERT INTO reviews (created, question, doc_ids, reason) VALUES (?, ?, ?, ?)",
                (time.time(), question, scope, reason),
            )
            return int(cursor.lastrowid or 0)

    def items(self, open_only: bool = True, limit: int = 100) -> list[ReviewItem]:
        where = "WHERE decision IS NULL" if open_only else ""
        with closing(self._connect()) as db:
            rows = db.execute(
                f"SELECT {_COLUMNS} FROM reviews {where} ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        names = _COLUMNS.split(", ")
        return [
            ReviewItem.model_validate(
                {**dict(zip(names, row, strict=True)), "doc_ids": json.loads(row[3])}
            )
            for row in rows
        ]

    def decide(self, item_id: int, decision: Decision, note: str = "") -> bool:
        """Close an open item; False if there is no such open item."""
        with closing(self._connect()) as db, db:
            changed = db.execute(
                "UPDATE reviews SET decision = ?, note = ?, decided = ? "
                "WHERE id = ? AND decision IS NULL",
                (decision, note, time.time(), item_id),
            ).rowcount
        return bool(changed)
