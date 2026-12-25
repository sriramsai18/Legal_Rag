from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest
import yaml

from legalrag.cli import main
from legalrag.eval.build_golden import _company, _squash, build_golden
from legalrag.eval.golden import (
    GoldenSet,
    assign_splits,
    golden_hash,
    load_golden,
    save_golden,
    validate_golden,
)
from legalrag.ingest.align_cuad import load_cuad
from legalrag.ingest.download_cuad import read_manifest

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "golden" / "golden_v1.yaml"
MANIFEST = ROOT / "data" / "manifest.json"
CUAD_JSON = ROOT / "data" / "raw" / "CUADv1.json"


@pytest.fixture(scope="module")
def shipped() -> GoldenSet:
    return load_golden(GOLDEN)


@pytest.fixture(scope="module")
def doc_ids() -> set[str]:
    return {e.doc_id for e in read_manifest(MANIFEST)}


def test_shipped_golden_set_is_valid_and_large_enough(
    shipped: GoldenSet, doc_ids: set[str]
) -> None:
    assert validate_golden(shipped, doc_ids) == []
    counts = Counter(q.type for q in shipped.questions)
    assert len(shipped.questions) >= 50
    assert all(counts[t] >= 5 for t in ("answerable", "comparison", "unanswerable", "adversarial"))


def test_dev_and_test_contracts_are_disjoint_and_split_by_contract(shipped: GoldenSet) -> None:
    docs = {s: {d for q in shipped.for_split(s) for d in q.doc_ids} for s in ("dev", "test")}
    assert docs["dev"].isdisjoint(docs["test"])
    assert len(shipped.for_split("test")) >= 10


def test_unanswerable_questions_use_distinct_topics(shipped: GoldenSet) -> None:
    questions = [q.question for q in shipped.questions if q.type == "unanswerable"]
    assert len(set(questions)) >= 10


def test_assign_splits_is_deterministic_and_holds_out_about_thirty_percent() -> None:
    ids = [f"doc{i}" for i in range(20)]
    first = assign_splits(ids)
    assert first == assign_splits(list(reversed(ids)))
    assert Counter(first.values()) == {"dev": 14, "test": 6}
    assert assign_splits(["only"]) == {"only": "dev"}


def _tweak(golden: GoldenSet, index: int, **changes: object) -> GoldenSet:
    questions = [
        q.model_copy(update=changes) if i == index else q for i, q in enumerate(golden.questions)
    ]
    return golden.model_copy(update={"questions": questions})


def test_validation_catches_each_kind_of_defect(shipped: GoldenSet, doc_ids: set[str]) -> None:
    first_answerable = next(i for i, q in enumerate(shipped.questions) if q.type == "answerable")
    first_abstain = next(i for i, q in enumerate(shipped.questions) if q.type == "unanswerable")
    first_comparison = next(i for i, q in enumerate(shipped.questions) if q.type == "comparison")
    other_split = "test" if shipped.questions[first_comparison].split == "dev" else "dev"
    cases = {
        "duplicate id": _tweak(shipped, 1, id=shipped.questions[0].id),
        "no gold": _tweak(shipped, first_answerable, gold=[]),
        "abstain with gold": _tweak(
            shipped, first_abstain, gold=shipped.questions[first_answerable].gold
        ),
        "unknown doc": _tweak(shipped, first_answerable, doc_ids=["nope"]),
        "wrong expected": _tweak(shipped, first_abstain, expected="answer"),
        "comparison across splits": _tweak(shipped, first_comparison, split=other_split),
        "bad canary regex": _tweak(shipped, first_abstain, canary_patterns=["("]),
        "too short": _tweak(shipped, first_answerable, question="Why?"),
    }
    for label, broken in cases.items():
        assert validate_golden(broken, doc_ids), f"validation missed: {label}"
    assert validate_golden(
        shipped.model_copy(update={"questions": shipped.questions[:10]}), doc_ids
    )


def test_adversarial_questions_need_an_attack_label(shipped: GoldenSet, doc_ids: set[str]) -> None:
    index = next(i for i, q in enumerate(shipped.questions) if q.type == "adversarial")
    assert any(
        "attack label" in p for p in validate_golden(_tweak(shipped, index, attack=None), doc_ids)
    )


def test_golden_file_round_trips_and_hash_changes_with_content(
    shipped: GoldenSet, tmp_path: Path
) -> None:
    path = tmp_path / "g.yaml"
    save_golden(shipped, path)
    assert load_golden(path) == shipped
    before = golden_hash(path)
    path.write_text(path.read_text(encoding="utf-8") + "\n# edit\n", encoding="utf-8")
    assert golden_hash(path) != before


def test_helpers_for_company_tokens() -> None:
    assert _squash("Arc Group, Inc.") == "arcgroupinc"
    assert _company("ArcGroupInc_20171211_8-K_EX-10.1") == ("Arc Group Inc", "arcgroupinc")


@pytest.mark.skipif(not CUAD_JSON.exists(), reason="CUADv1.json not downloaded")
def test_rebuilding_with_the_same_seed_reproduces_the_shipped_set(
    shipped: GoldenSet, tmp_path: Path
) -> None:
    rebuilt = build_golden(read_manifest(MANIFEST), load_cuad(CUAD_JSON), seed=shipped.seed)
    assert [q.model_dump() for q in rebuilt.questions] == [
        q.model_dump() for q in shipped.questions
    ]


@pytest.mark.skipif(not CUAD_JSON.exists(), reason="CUADv1.json not downloaded")
def test_unanswerable_topics_really_are_absent_from_the_contract_text(shipped: GoldenSet) -> None:
    import re

    from legalrag.eval.build_golden import ABSENCE_PATTERNS

    contracts = load_cuad(CUAD_JSON)
    titles = {e.doc_id: e.title for e in read_manifest(MANIFEST)}
    for q in shipped.questions:
        if q.type != "unanswerable":
            continue
        text = contracts[titles[q.doc_ids[0]]].context
        regexes = [r for r in q.checks if r.startswith("regex /")]
        assert regexes, q.id
        pattern = next(p for p in ABSENCE_PATTERNS.values() if f"/{p}/i" in regexes[0])
        assert re.search(pattern, text, re.IGNORECASE) is None, q.id


def _write_config(tmp_path: Path) -> Path:
    cfg = tmp_path / "s.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "paths": {"data_dir": str(tmp_path / "data")},
                "cuad": {"github_zip_url": "x", "zenodo_zip_url": "y"},
                "eval": {"golden_path": str(tmp_path / "golden.yaml")},
            }
        ),
        encoding="utf-8",
    )
    return cfg


def test_cli_refuses_to_overwrite_a_frozen_golden_set(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = _write_config(tmp_path)
    (tmp_path / "golden.yaml").write_text("frozen", encoding="utf-8")
    assert main(["golden", "build", "--config", str(cfg)]) == 2
    assert "already exists" in capsys.readouterr().err
    assert (tmp_path / "golden.yaml").read_text(encoding="utf-8") == "frozen"


def test_cli_blocks_the_test_split_without_final(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = _write_config(tmp_path)
    for split in ("test", "both"):
        assert main(["eval", "--config", str(cfg), "--split", split]) == 2
        assert "--final" in capsys.readouterr().err
