"""The contracts the app offers, with names a person can read."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field, ValidationError

from legalrag.errors import ConfigError


class LibraryEntry(BaseModel):
    doc_id: str
    company: str
    kind: str
    year: int | None = None
    pages: int = Field(ge=1)


def load_library(path: Path) -> list[LibraryEntry]:
    if not path.is_file():
        raise ConfigError(f"library file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    try:
        entries = [LibraryEntry.model_validate(e) for e in raw["contracts"]]
    except (KeyError, TypeError, ValidationError) as exc:
        raise ConfigError(f"{path} needs a list 'contracts': {exc}") from exc
    if len({e.doc_id for e in entries}) != len(entries):
        raise ConfigError(f"{path} lists a contract twice")
    return entries
