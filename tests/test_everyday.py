"""The questions in everyday words: complete, honest about their labels, and scored by hand-marked quotes."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from legalrag import cli
from legalrag.config import load_settings
from legalrag.errors import ConfigError
from legalrag.eval.everyday import gold_spans, locate
from legalrag.eval.experiments import TUNABLE, load_trials
from legalrag.eval.golden import GoldenSet, load_golden, validate_golden
from legalrag.eval.runner import _gold_for

ROOT = Path(__file__).resolve().parents[1]
CANONICAL = ROOT / "data_v2" / "canonical"
SHEET = ROOT / "golden" / "HUMAN_REVIEW_EVERYDAY.md"


@pytest.fixture(scope="module")
def shipped() -> GoldenSet:
    return load_golden(ROOT / "golden" / "golden_everyday.yaml")


def contract(doc_id: str) -> str:
    text: str = json.loads((CANONICAL / f"{doc_id}.json").read_text(encoding="utf-8"))["text"]
    return text


def test_one_valid_question_for_each_contract_of_the_app(shipped: GoldenSet) -> None:
    library = yaml.safe_load((ROOT / "config" / "library.yaml").read_text(encoding="utf-8"))
    offered = sorted(c["doc_id"] for c in library["contracts"])
    assert sorted(d for q in shipped.questions for d in q.doc_ids) == offered
    assert validate_golden(shipped, offered) == []
    assert shipped.splits == ("dev",)
    assert sum(q.expected == "abstain" for q in shipped.questions) == 10


def test_the_review_sheet_shows_every_question_and_quote(shipped: GoldenSet) -> None:
    sheet = SHEET.read_text(encoding="utf-8")
    for q in shipped.questions:
        assert f"{q.id} (" in sheet and f"**Question:** {q.question}\n" in sheet
        assert all(f'"{g.cuad_text}"' in sheet for g in q.gold), q.id


def test_only_questions_with_an_ok_in_the_sheet_count_as_human_reviewed(shipped: GoldenSet) -> None:
    parts = re.split(r"^## \d+\. ", SHEET.read_text(encoding="utf-8"), flags=re.MULTILINE)[1:]
    ok = {p[:3] for p in parts if re.search(r"^Verdict: *OK\b", p, re.MULTILINE)}
    assert {q.id for q in shipped.questions if q.human_reviewed} == ok


def test_nothing_but_the_question_set_differs_from_the_dev_runs() -> None:
    dev = load_settings(ROOT / "config" / "settings.v2.yaml")
    everyday = load_settings(ROOT / "config" / "settings.everyday.yaml")
    assert all(getattr(everyday, s) == getattr(dev, s) for s in (*TUNABLE, "llm", "paths"))
    assert everyday.eval.reports_dir != dev.eval.reports_dir
    assert everyday.eval.gate_settings is None


def test_a_win_on_everyday_questions_does_not_open_the_gate(
    shipped: GoldenSet, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(cli, "find_row", lambda *_: {"verdict": "WIN on dev"})
    runner: Any = SimpleNamespace(
        settings=load_settings(ROOT / "config" / "settings.everyday.yaml"),
        out_dir=tmp_path, golden=shipped, key=lambda *_: "key",
    )  # fmt: skip
    trial = load_trials(ROOT / "config" / "experiments.yaml", "checker")[0]
    with pytest.raises(ConfigError, match="no gate questions"):
        cli._run_gate(runner, "checker", trial)


@pytest.mark.skipif(not CANONICAL.is_dir(), reason="data_v2 not ingested")
def test_quotes_are_in_the_contracts_and_absences_hold(shipped: GoldenSet) -> None:
    spans = gold_spans(shipped, {}, contract)
    for q in shipped.questions:
        gold, unaligned = _gold_for(q, spans)
        assert len(gold) == len(q.gold) and unaligned == 0, q.id
        for pattern in re.findall(r"regex /(.+)/i has 0 matches", "\n".join(q.checks)):
            assert not re.search(pattern, contract(q.doc_ids[0]), re.IGNORECASE), q.id


def test_a_quote_may_differ_in_line_breaks_only() -> None:
    text = "1. Fees.\nThe fee is\n  due monthly. The rent is due weekly."
    start, end = locate(text, "The fee is due monthly.")
    assert text[start:end] == "The fee is\n  due monthly."
    for quote in ("The fee is due yearly.", "is"):  # not there, and there more than once
        with pytest.raises(ConfigError, match="instead of once"):
            locate(text, quote)


def test_other_golden_sets_keep_their_expert_labels() -> None:
    golden = load_golden(ROOT / "golden" / "golden_v2.yaml")
    assert gold_spans(golden, {"doc": []}, contract) == {"doc": []}
