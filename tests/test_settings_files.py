"""The shipped YAML settings must load and keep the choices documented in README_LOCAL.md."""

from __future__ import annotations

from pathlib import Path

import pytest

from legalrag.cli import main
from legalrag.config import load_settings

ROOT = Path(__file__).resolve().parents[1]


def test_default_settings_load() -> None:
    settings = load_settings(ROOT / "config" / "settings.yaml")
    assert settings.embedding.model_name == "BAAI/bge-small-en-v1.5"
    assert settings.llm.model == ""  # no model name is invented for the portable default


def test_local_settings_are_offline_and_use_the_installed_models() -> None:
    settings = load_settings(ROOT / "config" / "settings.local.yaml")
    assert settings.embedding.offline is True and settings.embedding.device == "auto"
    assert settings.embedding.model_name == "BAAI/bge-base-en-v1.5"
    assert settings.llm.model == "qwen2.5:3b"
    assert settings.llm.base_url == "http://localhost:11434/v1"


def test_fetch_models_gets_the_search_model_too(monkeypatch: pytest.MonkeyPatch) -> None:
    """The app runs offline, so a new copy of the project cannot index without it."""
    hub = pytest.importorskip("huggingface_hub")
    fetched: list[str] = []
    monkeypatch.setattr(hub, "snapshot_download", lambda name, **_: fetched.append(name))
    assert main(["fetch-models", "--config", str(ROOT / "config" / "settings.local.yaml")]) == 0
    assert fetched == [
        "BAAI/bge-base-en-v1.5",
        "cross-encoder/ms-marco-MiniLM-L6-v2",
        "cross-encoder/nli-deberta-v3-small",
    ]
