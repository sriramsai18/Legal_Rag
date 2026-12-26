"""The test result the app may show about itself."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from legalrag.config import Settings, merge_settings, read_promotions
from legalrag.eval.experiments import read_rows


class GateResult(BaseModel):
    """Counts of the last quality gate that the current settings passed."""

    n: int
    answerable: int
    refusable: int
    shown: int
    right: int
    risky: int
    false_answers: int


def gate_result(settings: Settings, promotions: Path, ledger: Path) -> GateResult | None:
    """None unless model and settings are the measured ones: other numbers would mislead."""
    models = ledger.parent / "models.json"  # the models the recorded results came from
    if not all(p.is_file() for p in (promotions, ledger, models)):
        return None
    if settings.llm.model not in json.loads(models.read_text(encoding="utf-8")):
        return None
    entries = read_promotions(promotions)
    current = settings.model_dump(mode="json")
    if not entries or not _all_active(current, entries):
        return None
    for row in read_rows(ledger):
        if row.get("key") == entries[-1].get("gate_key") and row["verdict"].startswith("PASS"):
            return GateResult.model_validate(row["result"])
    return None


def _all_active(current: dict[str, Any], entries: Sequence[dict[str, Any]]) -> bool:
    wanted = current
    for entry in entries:
        wanted = merge_settings(wanted, entry["set"])
    return wanted == current
