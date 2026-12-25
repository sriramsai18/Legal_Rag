"""Okapi BM25 with an inverted index (Lucene-style non-negative IDF). No external dependency."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Collection, Sequence

_TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "of",
        "to",
        "in",
        "on",
        "at",
        "by",
        "for",
        "with",
        "and",
        "or",
        "but",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "as",
        "that",
        "this",
        "these",
        "those",
        "it",
        "its",
        "from",
        "into",
        "than",
        "then",
        "such",
        "any",
        "all",
    ]
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


class BM25Index:
    def __init__(self, documents: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self._lengths: list[int] = []
        for row, doc in enumerate(documents):
            tokens = tokenize(doc)
            self._lengths.append(len(tokens))
            for term, tf in Counter(tokens).items():
                self._postings[term].append((row, tf))
        self.n_docs = len(documents)
        self._avg_len = (sum(self._lengths) / self.n_docs) if self.n_docs else 0.0

    def idf(self, term: str) -> float:
        df = len(self._postings.get(term, ()))
        return math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))

    def scores(self, query: str, allowed_rows: Collection[int] | None = None) -> dict[int, float]:
        """Scores for rows with a non-zero score, restricted to ``allowed_rows`` if given."""
        allowed = set(allowed_rows) if allowed_rows is not None else None
        result: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            idf = self.idf(term)
            for row, tf in self._postings.get(term, ()):
                if allowed is not None and row not in allowed:
                    continue
                norm = self.k1 * (1.0 - self.b + self.b * self._lengths[row] / self._avg_len)
                result[row] += idf * tf * (self.k1 + 1.0) / (tf + norm)
        return dict(result)

    def search(
        self, query: str, k: int, allowed_rows: Collection[int] | None = None
    ) -> list[tuple[int, float]]:
        ranked = sorted(
            self.scores(query, allowed_rows).items(), key=lambda item: (-item[1], item[0])
        )
        return ranked[:k]
