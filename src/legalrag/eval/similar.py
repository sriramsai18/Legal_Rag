"""Finds contracts that share long passages, such as two versions of one company's template."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Mapping

SHINGLE = 8  # words
MAX_SHARED = 0.25


def _shingles(text: str) -> set[int]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {hash(tuple(words[i : i + SHINGLE])) for i in range(len(words) - SHINGLE + 1)}


def near_copies(
    candidates: Mapping[str, str], references: Mapping[str, str], limit: float = MAX_SHARED
) -> dict[str, tuple[str, float]]:
    """Candidates that share more than ``limit`` of their word sequences with one reference.

    Returns ``{candidate: (most similar reference, shared fraction)}``. A contract is not compared
    with itself.
    """
    holders: dict[int, list[str]] = defaultdict(list)
    for name, text in references.items():
        for shingle in _shingles(text):
            holders[shingle].append(name)
    copies: dict[str, tuple[str, float]] = {}
    for name, text in candidates.items():
        own = _shingles(text)
        shared = Counter(ref for s in own for ref in holders.get(s, ()) if ref != name)
        if own and shared:
            ref, count = min(shared.items(), key=lambda item: (-item[1], item[0]))
            if count / len(own) > limit:
                copies[name] = (ref, round(count / len(own), 2))
    return copies
