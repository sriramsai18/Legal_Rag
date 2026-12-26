"""Deterministic check: does a clause contain what the question cannot be answered without?

A small model accepts "these indemnity obligations shall survive" as an answer to "does any license
survive?", because the sentences look alike. Three plain rules catch such cases:

* subject  - a question about a license, insurance, a cap, ... needs a clause that mentions it;
* date     - "effective as of the Effective Date" does not say when;
* fragment - "Licensee agrees that it shall not:" stops before the answer.

The rules can only withhold a statement, never add one. The word lists describe topics of commercial
contracts in general, not particular questions; a topic they do not know is simply not checked.
"""

from __future__ import annotations

import re

RULES_VERSION = "rules-v2"  # raise it when a rule here or in quotes.py changes


def _rx(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE)


# (topic, what in the question raises it, what the clause must then mention)
_SUBJECTS: tuple[tuple[str, re.Pattern[str], re.Pattern[str]], ...] = tuple(
    (topic, _rx(asked), _rx(needed))
    for topic, asked, needed in (
        ("license", r"\blicen[sc]",
         r"licen[sc]|permission to use|\brights?\W{1,3}to (use|sell|distribut|market|make)"),
        ("governing law", r"\blaws?\b.*\b(govern|interpret|appl)|govern\w* law", r"\blaws?\b"),
        ("insurance", r"\binsur", r"insur"),
        ("audit", r"\baudit|\binspect", r"audit|inspect|examin|access|\bbooks\b|\brecords\b"),
        ("source code", r"source code|escrow", r"source code|source materials|escrow"),
        ("liability", r"\bliabilit|\bdamages\b", r"liab|damages|indemnif|losses"),
        ("insolvency", r"\binsolven|\bbankrupt", r"insolven|bankrupt|receiver|creditors"),
        ("confidentiality", r"\bconfidential", r"confiden|proprietary|disclos"),
        ("warranty", r"\bwarrant(y|ies)\b", r"warrant|as[ -]is|represent"),
        ("disparagement", r"\bdisparag", r"disparag|derogat|defam|negative|detriment|reputation"),
        ("survival", r"\bsurviv|\blasts? forever|\bperpetual|\birrevocable",
         r"surviv|perpetu|irrevocab|forever|after (the )?(expiration|termination)|remain in"),
        ("renewal", r"\brenew|\bextend",
         r"renew|exten[ds]|successive|thereafter|(month|year)[ -]to[ -]"),
        ("change of control", r"change of control|\bmerger\b|\btakeover",
         r"control|merge|consolidat|acqui|sale of|successor|ownership"),
        ("joint ownership", r"\bjoint(ly)?\b|share ownership", r"joint|co-?own|both parties"),
        ("minimum", r"\bminimum\b", r"minimum|at least|(not|no) (less|fewer) than|commit"),
        ("exclusivity", r"\bexclusiv", r"exclusiv|sole\b|solely|only|not .{0,80}\bother\b"),
        ("first refusal", r"first (refusal|offer|negotiation)|offered a deal first", r"\bfirst\b"),
        ("third-party rights", r"third part(y|ies)\b.*\benforce|not a party\b.*\benforce",
         r"beneficiar|enforc|confer|benefit"),
        ("assignment", r"\bassign|\bhand\b.*\bover\b|\bpass the licen[sc]e",
         r"assign|transfer|delegat|sublicen|successor|convey"),
        ("termination", r"\bterminate\b|\btermination\b", r"terminat|cancel|expir"),
        ("competition", r"\bcompet|\brival", r"compet|similar|rival|exclusiv"),
        ("solicitation", r"\bsolicit|\brecruit|\bapproach\b.*\b(clients|customers)",
         r"solicit|recruit|hir(e|ing)|employ|entice|induc|customer|client"),
        ("lawsuits", r"\bsue\b|\bbring claims\b|\bchallenge\b",
         r"\bsu(e|it|its)\b|claim|contest|challeng|\baction|proceeding|attack|disput"),
        ("a share or rate", r"\bshare of\b.*\b(sales|revenue|profit)",
         r"%|percent|royalt|\bshare|commission|portion"),
        ("equal terms", r"most[- ]favou?red|\bas good as\b",
         r"favou?r|lowest|no less|not less|as low|\bbest\b|comparable|\bany other\b"),
        ("ownership", r"\bown(s|ing|ed)?\b|\bownership\b",
         r"\bown|title|property|belong|\bvest|assign|for hire"),
    )
)  # fmt: skip

_START_QUESTION = _rx(
    r"\b(from )?(what|which) (date|day)\b|\beffective date\b|\bwhen (was|is|did|does|were)\b"
    r".*\b(enter|sign|dated|effect|start|begin|commence|execut)"
)
_MONTH = r"(jan|feb|mar|apr|may|june?|july?|aug|sept?|oct|nov|dec)[a-z]*\.?"
_DATE = _rx(
    rf"\b{_MONTH}\s+\d{{1,2}}\b|\b\d{{1,2}}(st|nd|rd|th)?\s+(day\s+of\s+)?{_MONTH}(\s|,|$)"
    rf"|\b{_MONTH},?\s+\d{{4}}\b|\b\d{{1,4}}[/.-]\d{{1,2}}[/.-]\d{{2,4}}\b"
)
# An event is an answer too: "effective when signed by both parties".
_EVENT = _rx(
    r"\b(sign(ed|ature|ing|s)?|execut(ed|ion)|closing|deliver(y|ed)|receipt|approv(al|ed)"
    r"|consummat\w+|date (first|last) (above|below|written))\b"
)
_PARENTHESES = re.compile(r"\([^()]*\)")
_OPEN_END = _rx(
    r"\b(to|not|shall|will|may|must|and|or|of|that|by|the|any|a|an|as follows|the following"
    r"|including|if|either)$"
)


def stops_early(statement: str) -> bool:
    """Does the text end where a list or an object must follow ("shall not:", "in excess of")?"""
    tail = _PARENTHESES.sub(" ", statement).strip().rstrip(" :;,.-\u2013\u2014").strip()
    return statement.rstrip().endswith(":") or bool(_OPEN_END.search(tail))


def problem(question: str, statement: str) -> str | None:
    """Why ``statement`` cannot answer ``question``, or None if no rule objects."""
    if stops_early(statement):
        return "the quote stops before the answer"
    if _START_QUESTION.search(question) and not (
        _DATE.search(statement) or _EVENT.search(statement)
    ):
        return "the clause names no date"
    for topic, asked, needed in _SUBJECTS:
        if asked.search(question) and not needed.search(statement):
            return f"the clause does not mention {topic}"
    return None
