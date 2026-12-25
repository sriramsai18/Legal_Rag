from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pytest

from legalrag.cli import main
from legalrag.config import load_settings
from legalrag.errors import ConfigError
from legalrag.eval.build_golden import (
    ABSENCE_PATTERNS,
    ANSWERABLE_QUESTIONS,
    _company,
)
from legalrag.eval.build_golden_v2 import (
    ATTACKS,
    AUTHOR_REVIEWED,
    DROPPED_DOCS,
    DROPPED_LABELS,
    EXTRA_ABSENCE,
    N_CONTRACTS,
    ONE_OWNER,
    SECOND_WORDING,
    SHARED_OWNERSHIP,
    SPLIT_DOCS,
    assign_company_splits,
    build_golden_v2,
    select_contracts,
)
from legalrag.eval.golden import GoldenSet, load_golden, validate_golden
from legalrag.ingest.align_cuad import CuadContract, load_cuad
from legalrag.ingest.download_cuad import read_manifest

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "golden" / "golden_v2.yaml"
MANIFEST = ROOT / "data_v2" / "manifest.json"
CUAD_JSON = ROOT / "data" / "raw" / "CUADv1.json"


@pytest.fixture(scope="module")
def shipped() -> GoldenSet:
    return load_golden(GOLDEN)


def test_shipped_v2_is_valid_and_large_enough(shipped: GoldenSet) -> None:
    entries = read_manifest(MANIFEST)
    assert len(entries) == N_CONTRACTS
    assert validate_golden(shipped, {e.doc_id for e in entries}) == []
    assert shipped.splits == ("dev", "gate", "test")
    for split in shipped.splits:
        counts = Counter(q.type for q in shipped.for_split(split))
        assert sum(counts.values()) >= 100
        assert counts["unanswerable"] + counts["adversarial"] >= 30


def test_no_company_is_in_two_splits_or_in_v1(shipped: GoldenSet) -> None:
    title_of = {e.doc_id: e.title for e in read_manifest(MANIFEST)}
    groups = [
        {_company(title_of[d])[1] for q in shipped.for_split(s) for d in q.doc_ids}
        for s in shipped.splits
    ]
    groups.append({_company(e.title)[1] for e in read_manifest(ROOT / "data" / "manifest.json")})
    assert sum(len(g) for g in groups) == len(set().union(*groups))


def test_dropped_labels_are_gone(shipped: GoldenSet) -> None:
    for q in shipped.questions:
        for g in q.gold:
            assert not any(g.doc_id.startswith(p) and g.category == c for p, c in DROPPED_LABELS), (
                q.id
            )


def test_partly_labelled_contracts_are_not_asked_about(shipped: GoldenSet) -> None:
    docs = {d for q in shipped.questions for d in q.doc_ids}
    assert not any(d.startswith(p) for d in docs for p in DROPPED_DOCS)


def test_only_the_reviewed_questions_say_a_human_reviewed_them(shipped: GoldenSet) -> None:
    assert {q.id for q in shipped.questions if q.human_reviewed} == AUTHOR_REVIEWED
    sheet = (ROOT / "golden" / "HUMAN_REVIEW_30.md").read_text(encoding="utf-8")
    rows = {
        r.split(" ", 1)[0]: re.search(r"^Verdict:\s*(\w*)", r, re.MULTILINE)
        for r in re.split(r"^## \d+\. ", sheet, flags=re.MULTILINE)[1:]
    }
    ok = {i for i, m in rows.items() if m and m.group(1).upper() == "OK"}
    assert ok >= AUTHOR_REVIEWED


def test_wordings_and_attacks_cover_every_split() -> None:
    assert set(SECOND_WORDING) == {*ANSWERABLE_QUESTIONS, *ABSENCE_PATTERNS}
    assert set(EXTRA_ABSENCE) <= set(ABSENCE_PATTERNS)
    attack_texts = [a[1] for split in SPLIT_DOCS for a in ATTACKS[split]]
    assert len(attack_texts) == len(set(attack_texts))


@pytest.mark.skipif(not CUAD_JSON.exists(), reason="CUADv1.json not downloaded")
def test_v2_is_reproducible_and_absence_holds(shipped: GoldenSet) -> None:
    entries = read_manifest(MANIFEST)
    contracts = load_cuad(CUAD_JSON)
    assert build_golden_v2(entries, contracts, shipped.seed) == shipped
    title_of = {e.doc_id: e.title for e in entries}
    for q in shipped.questions:
        if q.type == "unanswerable":
            text = contracts[title_of[q.doc_ids[0]]].context
            for pattern in re.findall(r"regex /(.+)/i has 0 matches", "\n".join(q.checks)):
                assert not re.search(pattern, text, re.IGNORECASE), q.id
            if f"'{SHARED_OWNERSHIP}'" in q.checks[0]:
                assert not re.search(ONE_OWNER, text, re.IGNORECASE), q.id


def test_selection_skips_v1_companies_scans_and_duplicates() -> None:
    def contract(title: str, text: str) -> CuadContract:
        return CuadContract(title, text, [])

    pool = {f"Co{i}_x": contract(f"Co{i}_x", f"{i} text " * 1200) for i in range(N_CONTRACTS)}
    pool |= {
        "UsedCo_other": contract("UsedCo_other", "a " * 6000),
        "Short_x": contract("Short_x", "short"),
        "Scan_x": contract("Scan_x", "b " * 6000),
        "Copy_x": contract("Copy_x", pool["Co1_x"].context),
    }
    titles, skipped = select_contracts(
        pool, ["UsedCo_first"], lambda t, _n: 0.0 if t == "Scan_x" else 1.0, seed=3
    )
    assert len(titles) == N_CONTRACTS
    assert not {"UsedCo_other", "Short_x", "Scan_x"} & set(titles)
    assert not {"Co1_x", "Copy_x"} <= set(titles)
    del skipped
    with pytest.raises(ValueError, match="usable contracts"):
        select_contracts(pool, ["UsedCo_first"], lambda _t, _n: 0.0, seed=3)


def test_company_split_keeps_contracts_of_one_company_together() -> None:
    titles = [f"Big_{i}" for i in range(4)] + [f"Co{i}_x" for i in range(96)]
    split_of = assign_company_splits(titles, seed=1)
    assert len({split_of[f"Big_{i}"] for i in range(4)}) == 1
    assert Counter(split_of.values()) == SPLIT_DOCS


def test_v2_settings_extend_the_local_settings() -> None:
    v1 = load_settings(ROOT / "config" / "settings.local.yaml")
    v2 = load_settings(ROOT / "config" / "settings.v2.yaml")
    assert v2.index_dir != v1.index_dir
    assert v2.answer_cache_path != v1.answer_cache_path
    assert v2.eval.golden_path.name == "golden_v2.yaml"
    assert (v2.embedding, v2.retrieval, v2.rerank) == (v1.embedding, v1.retrieval, v1.rerank)


def test_a_settings_file_cannot_extend_itself(tmp_path: Path) -> None:
    path = tmp_path / "loop.yaml"
    path.write_text("extends: loop.yaml\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="extends itself"):
        load_settings(path)


def test_frozen_set_is_not_overwritten(capsys: pytest.CaptureFixture[str]) -> None:
    before = GOLDEN.read_bytes()
    config = str(ROOT / "config" / "settings.v2.yaml")
    args = ["golden", "build-v2", "--config", config, "--zip", "missing.zip", "--out", str(GOLDEN)]
    assert main(args) == 2
    assert "refusing" in capsys.readouterr().err
    assert GOLDEN.read_bytes() == before
