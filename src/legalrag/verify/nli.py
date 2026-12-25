"""Entailment check: does the cited clause actually support the statement?

premise = a window of the cited chunk, hypothesis = one statement. The score is the best window's
entailment probability. This tests *support*, not relevance and not legal correctness.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Protocol

import numpy as np

from legalrag.config import VerifierConfig
from legalrag.cross_encoder import load_cross_encoder
from legalrag.errors import ConfigError

_SENTENCE_END_RE = re.compile(r"(?<=[.;:])\s+")
MIN_VERBATIM_CHARS = 25


class Verifier(Protocol):
    name: str

    def entailment(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Support in [0, 1] for each (chunk text, statement) pair."""
        ...


def _normalise(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9$%]+", text.lower()))


def is_verbatim(premise: str, statement: str) -> bool:
    """A statement copied word for word from the clause needs no model to be supported."""
    needle = _normalise(statement)
    return len(needle) >= MIN_VERBATIM_CHARS and f" {needle} " in f" {_normalise(premise)} "


def premise_windows(text: str, window_chars: int) -> list[str]:
    """Overlapping sentence-aligned windows; a sentence longer than the window stays whole."""
    sentences = [s for s in _SENTENCE_END_RE.split(" ".join(text.split())) if s]
    windows: list[str] = []
    start = 0
    while start < len(sentences):
        end, size = start, 0
        while end < len(sentences) and (end == start or size + len(sentences[end]) <= window_chars):
            size += len(sentences[end]) + 1
            end += 1
        windows.append(" ".join(sentences[start:end]))
        if end >= len(sentences):
            break
        start = max(start + 1, (start + end + 1) // 2)  # about half a window of overlap
    return windows


class NLIVerifier:
    def __init__(self, cfg: VerifierConfig) -> None:
        self._model = load_cross_encoder(cfg.model_name, cfg.device, cfg.offline, cfg.max_length)
        self._cfg = cfg
        self.name = f"nli:{cfg.model_name}"
        labels = {str(v).lower(): int(k) for k, v in self._model.model.config.id2label.items()}
        if "entailment" not in labels:
            raise ConfigError(f"{cfg.model_name} is not an NLI model (labels: {sorted(labels)})")
        self._entailment = labels["entailment"]  # label order differs between NLI models

    def entailment(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        scores = [1.0 if is_verbatim(p, s) else 0.0 for p, s in pairs]
        inputs: list[tuple[str, str]] = []
        owner: list[int] = []
        for i, (premise, statement) in enumerate(pairs):
            if scores[i] < 1.0:
                for window in premise_windows(premise, self._cfg.window_chars):
                    inputs.append((window, statement))
                    owner.append(i)
        if inputs:
            probs = np.asarray(
                self._model.predict(
                    inputs,
                    batch_size=self._cfg.batch_size,
                    apply_softmax=True,
                    show_progress_bar=False,
                )
            )
            for i, p in zip(owner, probs[:, self._entailment], strict=True):
                scores[i] = max(scores[i], float(p))
        return scores
