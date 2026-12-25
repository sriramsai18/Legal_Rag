"""Does a word-for-word quote stop before a condition, or skip one that introduces it?

"X may assign this Agreement" is a true quote of "X may assign this Agreement, provided that ..."
and still misleading. These rules are deterministic; they only look inside the cited chunk, so a
condition in another section (or cut off by the chunk boundary) is not seen.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[a-z0-9$%]+")
_ABBREVIATION_RE = re.compile(
    r"(?:\b(?:inc|corp|ltd|co|llc|no|nos|sec|art|v|vs|mr|ms|mrs|dr|st|u\.s|e\.g|i\.e)|\b[a-z])$",
    re.IGNORECASE,
)
_STOP_RE = re.compile(r"[.;](?=[\"'\u201d\u2019)\]]*(?:\s|$))")
# These still belong to the sentence before them. After a full stop, "Except for ..." usually opens
# a new sentence, so only the unambiguous ones count there.
_QUALIFIER_RE = re.compile(
    r"[\s\"'\u201d\u2019)\]]*(?:and\s+|but\s+)?(?:provided|except|unless|however|subject\s+to|notwithstanding\s+the\s+(?:foregoing|above))\b",
    re.IGNORECASE,
)
_NEW_SENTENCE_QUALIFIER_RE = re.compile(
    r"[\s\"'\u2019\u201d)\]]*(?:provided|however|notwithstanding\s+the\s+(?:foregoing|above))\b",
    re.IGNORECASE,
)
_LEAD_IN_RE = re.compile(
    r"\b(?:subject\s+to|except|unless|provided|notwithstanding|if|upon|in\s+the\s+event|to\s+the\s+extent|other\s+than|until)\b",
    re.IGNORECASE,
)
MAX_COMPLETED_CHARS = 1800


@dataclass(frozen=True)
class QuoteCheck:
    start: int
    end: int
    full_start: int
    full_end: int

    @property
    def cut(self) -> bool:
        return self.full_start < self.start or self.full_end > self.end


def _locate(source: str, quote: str) -> tuple[int, int] | None:
    wanted = _TOKEN_RE.findall(quote.lower())
    tokens = list(_TOKEN_RE.finditer(source.lower()))
    words = [t.group() for t in tokens]
    if not wanted:
        return None
    for i in range(len(words) - len(wanted) + 1):
        if words[i : i + len(wanted)] == wanted:
            return tokens[i].start(), tokens[i + len(wanted) - 1].end()
    return None


def _is_stop(source: str, pos: int) -> bool:
    return source[pos] == ";" or not _ABBREVIATION_RE.search(source[:pos])


def _sentence_end(source: str, start: int, pos: int) -> int:
    """End of the sentence that is still open at ``pos``, including trailing qualifiers."""
    if source[start:pos].rstrip().endswith((".", ";")):
        pos = len(source[:pos].rstrip()) - 1
    while True:
        stop = next(
            (m for m in _STOP_RE.finditer(source, pos) if _is_stop(source, m.start())), None
        )
        if stop is None:
            return len(source.rstrip())
        semicolon = source[stop.start()] == ";"
        qualifier = _QUALIFIER_RE if semicolon else _NEW_SENTENCE_QUALIFIER_RE
        if not qualifier.match(source, stop.end()):
            return stop.end()
        pos = stop.end()


def _sentence_start(source: str, pos: int) -> int:
    """``pos``, or the start of the sentence if the skipped part contains a condition."""
    stops = [m.end() for m in _STOP_RE.finditer(source, 0, pos) if _is_stop(source, m.start())]
    blank = source.rfind("\n\n", 0, pos)
    begin = max([0, blank + 2 if blank >= 0 else 0, *stops])
    begin += len(source[begin:pos]) - len(source[begin:pos].lstrip())
    return begin if _LEAD_IN_RE.search(source, begin, pos) else pos


def check_quote(source: str, quote: str) -> QuoteCheck | None:
    """None when ``quote`` is not word for word in ``source``."""
    found = _locate(source, quote)
    if found is None:
        return None
    start, end = found
    full_end = _sentence_end(source, start, end)
    # Closing punctuation alone is not a missing condition.
    if not _TOKEN_RE.search(source[end:full_end].lower()):
        full_end = end
    return QuoteCheck(start, end, _sentence_start(source, start), full_end)


def complete_quote(source: str, quote: str) -> str | None:
    """The quote with its whole sentence, or None if nothing was cut or it would be too long."""
    check = check_quote(source, quote)
    if check is None or not check.cut:
        return None
    text = " ".join(source[check.full_start : check.full_end].split())
    return text if len(text) <= MAX_COMPLETED_CHARS else None
