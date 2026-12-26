"""Does a word-for-word quote stop before a condition, or skip one that introduces it?

"X may assign this Agreement" is a true quote of "X may assign this Agreement, provided that ..."
and still misleading. These rules are deterministic; they only look inside the cited chunk, so a
condition in another section (or cut off by the chunk boundary) is not seen.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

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
_MIN_BLOCK = 3  # shorter runs of equal words are coincidence
_MIN_SHARED = 0.85
_MAX_STRETCH = 1.4
_MAX_LOST_START = 90  # characters before the first equal words that may belong to the sentence


@dataclass(frozen=True)
class QuoteCheck:
    start: int
    end: int
    full_start: int
    full_end: int

    @property
    def cut(self) -> bool:
        return self.full_start < self.start or self.full_end > self.end


def locate_quote(source: str, quote: str) -> tuple[int, int] | None:
    """Where the quote's words stand in ``source``, ignoring case, spacing and punctuation."""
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


def _sentence_begin(source: str, pos: int) -> int:
    stops = [m.end() for m in _STOP_RE.finditer(source, 0, pos) if _is_stop(source, m.start())]
    blank = source.rfind("\n\n", 0, pos)
    begin = max([0, blank + 2 if blank >= 0 else 0, *stops])
    return begin + len(source[begin:pos]) - len(source[begin:pos].lstrip())


def _sentence_start(source: str, pos: int) -> int:
    """``pos``, or the start of the sentence if the skipped part contains a condition."""
    begin = _sentence_begin(source, pos)
    return begin if _LEAD_IN_RE.search(source, begin, pos) else pos


def check_quote(source: str, quote: str) -> QuoteCheck | None:
    """None when ``quote`` is not word for word in ``source``."""
    found = locate_quote(source, quote)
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


_NUMBERING_RE = re.compile(
    r"^\s*(?:\(?(?:\d+(?:\.\d+)*|[a-z]|[ivx]+)[.)]\)?|\d+(?:\.\d+)+)\s+", re.IGNORECASE
)


JUDGE_CHARS = 1200  # the longest clause the judge was trained on


def without_number(text: str) -> str:
    """The clause without its leading number: "13. Neither Party ..." confuses a small judge."""
    return _NUMBERING_RE.sub("", text, count=1)


def for_judge(text: str) -> str:
    """How a clause reaches the trained judge, in training and in the app: one line, no number."""
    return without_number(" ".join(text.split()))[:JUDGE_CHARS]


def complete_list(source: str, quote: str) -> str | None:
    """A lead-in such as "the following insurance:" together with the list that follows it.

    The list ends at the first full stop. None if there is no list here or it is too long to show.
    """
    found = locate_quote(source, quote)
    if found is None:
        return None
    start, end = found
    while end < len(source) and source[end] in " :;,.()\n-":
        end += 1
    stop = next(
        (
            m
            for m in _STOP_RE.finditer(source, end)
            if source[m.start()] == "." and _is_stop(source, m.start())
        ),
        None,
    )
    if stop is None:  # the chunk ends inside the list, so part of it would be missing
        return None
    text = " ".join(source[start : stop.end()].split())
    return text if len(text) <= MAX_COMPLETED_CHARS else None


def snap_quote(source: str, text: str) -> str | None:
    """The contract's own words for a nearly word-for-word copy, or None if ``text`` is no copy.

    Small models drop a clause number, join two sentences or change a word. Showing the source text
    instead means that a displayed sentence is never misquoted.
    """
    tokens = list(_TOKEN_RE.finditer(source.lower()))
    wanted = _TOKEN_RE.findall(text.lower())
    if not wanted:
        return None
    matcher = SequenceMatcher(None, [t.group() for t in tokens], wanted, autojunk=False)
    blocks = [b for b in matcher.get_matching_blocks() if b.size >= min(_MIN_BLOCK, len(wanted))]
    if not blocks or sum(b.size for b in blocks) < _MIN_SHARED * len(wanted):
        return None
    first, last = blocks[0].a, blocks[-1].a + blocks[-1].size - 1
    if last - first + 1 > _MAX_STRETCH * len(wanted):
        return None  # the parts are far apart: the model joined different sentences
    start, end = tokens[first].start(), tokens[last].end()
    begin = _sentence_begin(source, start)
    if start - begin <= _MAX_LOST_START:  # a changed first word is not part of an equal block
        start = begin
    closing = re.match(r"[\"'\u201d\u2019)\]]*[.;:]?", source[end:])
    end += closing.end() if closing else 0
    return " ".join(source[start:end].split())
