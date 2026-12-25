"""Shared offline-first loader for the two sentence-transformers cross-encoders (reranker, NLI)."""

from __future__ import annotations

import os
from typing import Any

from legalrag.errors import ConfigError
from legalrag.local_models import resolve_local_model
from legalrag.retrieval.dense import _resolve_device


def load_cross_encoder(model_name: str, device: str, offline: bool, max_length: int) -> Any:
    """Load from disk when possible; with ``offline`` never touch the network."""
    local = resolve_local_model(model_name)
    if offline and (local is None or not (local / "config.json").exists()):
        raise ConfigError(
            f"offline mode: model '{model_name}' was not found on disk. Fetch it once while "
            "online with `legalrag fetch-models` (Windows: .\\tasks.ps1 fetch-models)."
        )
    if offline:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise ConfigError(
            "sentence-transformers is not installed; run `uv sync --extra dense`"
        ) from exc
    return CrossEncoder(
        str(local) if local is not None else model_name,
        device=_resolve_device(device),
        max_length=max_length,
        local_files_only=offline,
    )
