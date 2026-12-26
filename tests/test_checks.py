"""Deterministic checks on a statement: its subject and its exact words."""

from __future__ import annotations

import pytest

from legalrag.verify.nli import is_verbatim
from legalrag.verify.quotes import complete_list, locate_quote, snap_quote, without_number
from legalrag.verify.subject import problem

# Invented clauses and questions, not taken from any golden set.
SOURCE = (
    "4. Transfer. 4.1 Upon thirty (30) days notice, Baker may transfer this Agreement to an "
    "Affiliate. Baker shall not transfer it to a competitor of Miller. 4.2 Fees stay due."
)


@pytest.mark.parametrize(
    ("question", "clause", "blocked"),
    [
        ("Does any license continue forever?", "The payment duties survive termination.", True),
        ("Does any license last forever?", "The licence in Section 2 is perpetual.", False),
        ("What insurance is required?", "Baker shall indemnify Miller.", True),
        ("What insurance is required?", "Baker shall insure the ovens for $5,000.", False),
        ("From what date does this apply?", "It is effective as of the Effective Date.", True),
        ("From what date does this apply?", "It is effective as of March 3, 2011.", False),
        ("From what date does this apply?", "It is effective on 3/3/2011.", False),
        ("From what date does this apply?", "It is effective when signed by both parties.", False),
        ("May Baker sell bread elsewhere?", "Baker agrees that it shall not:", True),
        ("May Baker sell bread elsewhere?", "Baker may not (nor may its staff to);", True),
        ("May Baker sell bread elsewhere?", "Baker may sell bread to anyone.", False),
        ("Is there a cap on liability?", "Baker's liability is limited to $100.", False),
        ("Is there a cap on liability?", "Baker shall deliver bread daily.", True),
        ("Can Baker assign this contract?", "Baker owns the ovens.", True),
        ("Can Baker assign this contract?", "Baker may transfer it to an Affiliate.", False),
        ("Has Baker promised not to sue Miller?", "No waiver covers a later breach.", True),
        ("May Baker recruit Miller's staff?", "Baker shall not hire Miller's bakers.", False),
        ("What colour is the van?", "The van shall be painted blue.", False),  # unknown topic
    ],
)
def test_subject_rules(question: str, clause: str, blocked: bool) -> None:
    assert (problem(question, clause) is not None) is blocked


def test_a_near_copy_becomes_the_contracts_own_words() -> None:
    copy = "On thirty (30) days notice, Baker may transfer this Agreement to an affiliate"
    exact = snap_quote(SOURCE, copy)
    assert exact is not None and is_verbatim(SOURCE, exact)
    assert "Upon thirty (30) days" in exact and exact.endswith("Affiliate.")


@pytest.mark.parametrize(
    "text",
    [
        "Baker is allowed to hand the contract to a sister company after a month.",  # paraphrase
        "Transfer. Fees stay due.",  # two distant pieces joined
        "",
    ],
)
def test_other_texts_are_not_snapped(text: str) -> None:
    assert snap_quote(SOURCE, text) is None


def test_a_lead_in_gets_its_list_or_nothing() -> None:
    source = "Baker shall insure: (i) the ovens for $5,000; and (ii) the van. Fees stay due."
    full = "Baker shall insure: (i) the ovens for $5,000; and (ii) the van."
    assert complete_list(source, "Baker shall insure:") == full
    assert (
        complete_list("Baker shall insure: (i) the ovens; and (ii) the", "Baker shall insure:")
        is None
    )
    assert complete_list(source, "Miller shall insure:") is None


@pytest.mark.parametrize(
    ("text", "bare"),
    [
        ("13. Neither Party pays.", "Neither Party pays."),
        ("9.6 No party may assign.", "No party may assign."),
        ("(a) Baker pays.", "Baker pays."),
        ("d. Baker pays.", "Baker pays."),
        ("30 days notice is enough.", "30 days notice is enough."),
        ("I pay. You bake.", "I pay. You bake."),
    ],
)
def test_clause_numbers_are_hidden_from_the_judge(text: str, bare: str) -> None:
    assert without_number(text) == bare


def test_locate_quote_ignores_layout() -> None:
    found = locate_quote(SOURCE, "baker  may transfer\nthis agreement")
    assert found is not None
    assert SOURCE[found[0] : found[1]] == "Baker may transfer this Agreement"
    assert locate_quote(SOURCE, "no such words") is None
