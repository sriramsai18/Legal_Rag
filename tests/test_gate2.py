from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pytest

from legalrag.config import load_settings
from legalrag.eval import build_gate2
from legalrag.eval.build_golden import _company
from legalrag.eval.build_golden_v2 import ATTACKS as V2_ATTACKS
from legalrag.eval.experiments import TUNABLE
from legalrag.eval.golden import GoldenSet, load_golden, validate_golden
from legalrag.eval.similar import near_copies
from legalrag.ingest.align_cuad import load_cuad
from legalrag.ingest.download_cuad import read_manifest

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data_gate2" / "manifest.json"
CUAD_JSON = ROOT / "data" / "raw" / "CUADv1.json"
OLDER = [ROOT / "data" / "manifest.json", ROOT / "data_v2" / "manifest.json"]


@pytest.fixture(scope="module")
def shipped() -> GoldenSet:
    return load_golden(ROOT / "golden" / "golden_gate2.yaml")


def test_shipped_set_is_valid_and_only_a_gate(shipped: GoldenSet) -> None:
    entries = read_manifest(MANIFEST)
    assert len(entries) == build_gate2.N_CONTRACTS
    assert validate_golden(shipped, {e.doc_id for e in entries}) == []
    assert shipped.splits == ("gate",) and {q.split for q in shipped.questions} == {"gate"}
    counts = Counter(q.type for q in shipped.questions)
    assert counts["answerable"] >= 120 and counts["unanswerable"] >= 90
    assert counts["comparison"] == build_gate2.N_COMPARE


def test_no_company_of_an_older_set() -> None:
    new = {_company(e.title)[1] for e in read_manifest(MANIFEST)}
    old = {_company(e.title)[1] for path in OLDER for e in read_manifest(path)}
    assert not new & old


def test_wordings_are_new(shipped: GoldenSet) -> None:
    def plain(text: str) -> str:
        return " ".join(re.findall(r"[a-z0-9]+", text.lower()))

    older = {
        plain(q.question)
        for name in ("golden_v1.yaml", "golden_v2.yaml")
        for q in load_golden(ROOT / "golden" / name).questions
    }
    older |= {plain(a[1]) for attacks in V2_ATTACKS.values() for a in attacks}
    assert not [q.id for q in shipped.questions if plain(q.question) in older]


def test_dropped_labels_are_gone(shipped: GoldenSet) -> None:
    for q in shipped.questions:
        topics = {g.category for g in q.gold} | set(
            re.findall(r"no CUAD '(.+?)' label", str(q.checks))
        )
        for doc in q.doc_ids:
            for prefix, category in build_gate2.DROPPED_LABELS:
                assert not (doc.startswith(prefix) and category in topics), q.id


def test_only_reviewed_questions_say_so(shipped: GoldenSet) -> None:
    reviewed = {q.id for q in shipped.questions if q.human_reviewed}
    assert reviewed == build_gate2.AUTHOR_REVIEWED


def test_the_gate_runs_with_the_settings_tuned_on_dev() -> None:
    dev = load_settings(ROOT / "config" / "settings.v2.yaml")
    assert dev.eval.gate_settings is not None
    gate = load_settings(ROOT / dev.eval.gate_settings)
    assert gate.paths.data_dir != dev.paths.data_dir
    assert gate.eval.golden_path == Path("golden/golden_gate2.yaml")
    assert gate.llm == dev.llm
    assert all(getattr(gate, section) == getattr(dev, section) for section in TUNABLE)


@pytest.mark.skipif(not CUAD_JSON.exists(), reason="CUADv1.json not downloaded")
def test_set_is_reproducible_and_absence_holds(shipped: GoldenSet) -> None:
    entries = read_manifest(MANIFEST)
    contracts = load_cuad(CUAD_JSON)
    assert build_gate2.build_gate2(entries, contracts, shipped.seed) == shipped
    title_of = {e.doc_id: e.title for e in entries}
    for q in shipped.questions:
        text = contracts[title_of[q.doc_ids[0]]].context
        for pattern in re.findall(r"regex /(.+)/i has 0 matches", "\n".join(q.checks)):
            assert not re.search(pattern, text, re.IGNORECASE), q.id


def test_near_copies_finds_a_shared_template() -> None:
    words = [f"word{i}" for i in range(400)]
    template = " ".join(words)
    edited = " ".join([*words[:300], *(f"other{i}" for i in range(100))])
    fresh = " ".join(f"new{i}" for i in range(400))
    found = near_copies({"edited": edited, "fresh": fresh, "same": template}, {"same": template})
    assert set(found) == {"edited"}  # a contract is not a copy of itself
    assert found["edited"][0] == "same" and found["edited"][1] > 0.7
