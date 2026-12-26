"""The clause checker must be trained without seeing anything that later evaluates it."""

from __future__ import annotations

import gzip
import importlib.util
import json
import random
import re
import sys
from pathlib import Path
from types import ModuleType

import pytest

from legalrag.eval import build_gate2
from legalrag.eval.build_golden import ANSWERABLE_QUESTIONS, EXTRA_QUESTIONS, _company
from legalrag.eval.build_golden_v2 import ATTACKS, SECOND_WORDING
from legalrag.eval.checker_data import choose_contracts, contract_rows, load_wordings
from legalrag.eval.golden import load_golden
from legalrag.ingest.align_cuad import CuadContract, CuadSpan, load_cuad
from legalrag.ingest.download_cuad import read_manifest
from legalrag.ingest.synthetic_pdfs import render_text_pdf
from legalrag.verify.quotes import for_judge

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "training" / "questions.yaml"
CUAD_JSON = ROOT / "data" / "raw" / "CUADv1.json"
MANIFESTS = [ROOT / d / "manifest.json" for d in ("data", "data_v2", "data_gate2")]


def words(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"[a-z0-9]+", text.lower()))


def test_no_training_wording_is_used_for_evaluation() -> None:
    evaluated = {
        *ANSWERABLE_QUESTIONS.values(),
        *EXTRA_QUESTIONS.values(),
        *SECOND_WORDING.values(),
        *(q for pair in build_gate2.WORDINGS.values() for q in pair),
        *(a[1] for attacks in ATTACKS.values() for a in attacks),
        *(a[1] for a in build_gate2.ATTACKS),
        *(
            q.question
            for name in ("golden_v1", "golden_v2", "golden_gate2", "golden_everyday")
            for q in load_golden(ROOT / "golden" / f"{name}.yaml").questions
        ),
    }
    bags = {words(q): q for q in evaluated}
    for topic, wording in load_wordings(QUESTIONS).all_questions():
        mine = words(wording)
        for bag, question in bags.items():
            shared = len(mine & bag) / len(mine | bag)
            assert shared < 0.75, f"{topic}: '{wording}' is too close to '{question}'"


def test_wordings_are_complete_and_check_wordings_are_held_out() -> None:
    wordings = load_wordings(QUESTIONS)
    trained = {q for t in wordings.topics for q in (*t.train, *t.narrow)}
    held_out = [q for t in wordings.topics for q in t.check]
    assert len(held_out) == len(set(held_out)) and not trained & set(held_out)
    unseen = [t for t in wordings.topics if t.unseen]
    assert len(unseen) >= 5 and not any(t.train or t.narrow for t in unseen)
    for part in (wordings.compare, wordings.broad, wordings.junk):
        assert part["train"] and part["check"] and not set(part["train"]) & set(part["check"])
    if CUAD_JSON.exists():
        labels = {s.category for c in load_cuad(CUAD_JSON).values() for s in c.spans}
        assert {t.name for t in wordings.topics if not t.heading} == labels


def body(seed: int, n: int = 1500) -> str:
    rng = random.Random(seed)
    return " ".join(rng.choice("abcdefghij") + str(rng.randint(0, 9999)) for _ in range(n))


def test_contracts_of_golden_companies_and_their_copies_are_left_out() -> None:
    texts = {f"Company{i}Name_10-K": body(i) for i in range(12)}
    texts["Company0Name_8-K"] = body(100)  # same company as a golden contract
    texts["Copycat_10-K"] = body(0) + " a few words more"  # same text as a golden contract
    texts["Tiny_10-K"] = "too short"
    contracts = {t: CuadContract(t, text, []) for t, text in texts.items()}
    pool = choose_contracts(contracts, {"Company0Name_10-K"}, n_check=3, seed=1)
    chosen = {*pool.train, *pool.check}
    assert chosen == {f"Company{i}Name_10-K" for i in range(1, 12)}
    assert len(pool.check) == 3 and not set(pool.train) & set(pool.check)
    assert pool.left_out["company in a golden set"] == 2
    assert pool.left_out["near copy of a golden contract"] == 1


@pytest.mark.skipif(
    not (CUAD_JSON.exists() and all(m.exists() for m in MANIFESTS)), reason="CUAD not downloaded"
)
def test_real_pool_shares_no_company_with_any_golden_set() -> None:
    golden = {e.title for m in MANIFESTS for e in read_manifest(m)}
    pool = choose_contracts(load_cuad(CUAD_JSON), golden, n_check=40, seed=23)
    taken = {_company(t)[1] for t in golden}
    train, check = ({_company(t)[1] for t in titles} for titles in (pool.train, pool.check))
    assert not taken & (train | check) and not train & check
    assert len(pool.train) > 200 and len(pool.check) >= 40


LAW = "This Agreement shall be governed by the laws of the State of Texas without regard to its rules."
FILLER = [
    "The Supplier shall pack every machine in a wooden crate before it leaves the workshop.",
    "The Customer shall name one contact person who answers technical questions within two days.",
    "Each machine carries a serial number that the Supplier writes into a common register.",
    "The parties meet every quarter in the Supplier's office to talk about open orders.",
    "Spare parts are listed in the attached price list and are ordered with the usual form.",
    "The Supplier trains two employees of the Customer in the use of every new machine.",
    "The colour of the machines follows the sample that the Customer approved in spring.",
    "Machines that stand still for longer than a week are reported to the hotline.",
    "The Customer keeps the hall dry and heated so that the machines do not rust.",
    "The Supplier may replace a part by a newer one that does the same work.",
    "A technician visits the hall twice a year and writes a short report.",
    "Old machines go back to the Supplier when the new ones have been set up.",
]


def test_rows_of_one_contract(tmp_path: Path) -> None:
    clauses = [f"{i + 1}. Clause number {i + 1}\n{text}" for i, text in enumerate(FILLER)]
    text = "\n\n".join([*clauses, f"13. Governing Law\n{LAW}"])
    path = tmp_path / "c.pdf"
    render_text_pdf(text, path)
    start = text.index(LAW)
    span = CuadSpan("Governing Law", start, start + len(LAW), LAW)
    contract = CuadContract("Machines_10-K", text, [span])
    wordings = load_wordings(QUESTIONS)
    pdf = path.read_bytes()
    rows = contract_rows(pdf, "Machines_10-K", contract, wordings, "train", 5)
    assert rows == contract_rows(pdf, "Machines_10-K", contract, wordings, "train", 5)

    law = [r for r in rows["judge"] if r["topic"] == "Governing Law"]
    right = [r["p"] for r in law if r["y"]]
    assert right and all("State of Texas" in p for p in right)
    assert not any("State of Texas" in r["p"] for r in law if not r["y"])
    chunks = [r for r in rows["rerank"] if r["topic"] == "Governing Law"]
    assert any(r["y"] for r in chunks)
    assert all(("State of Texas" in r["p"]) == bool(r["y"]) for r in chunks)
    unseen = {t.name for t in wordings.topics if t.unseen}
    assert not unseen & {r["topic"] for task in rows.values() for r in task}
    assert all(not r["y"] for r in rows["judge"] if r["kind"] != "label")


def test_statements_reach_the_judge_without_line_breaks_or_clause_numbers() -> None:
    assert for_judge("4.2  The fee\nis due  monthly.") == "The fee is due monthly."


# ------------------------------------------------------------------- the script for Kaggle


@pytest.fixture(scope="module")
def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "train_checker", ROOT / "training" / "train_checker.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["train_checker"] = module
    spec.loader.exec_module(module)
    return module


def test_ranking_scores(script: ModuleType) -> None:
    rows = [{"group": g, "y": y} for g, y in (("a", 0), ("a", 1), ("b", 1), ("b", 0), ("b", 0))]
    result = script.ranking_scores(rows, [0.9, 0.5, 0.8, 0.1, 0.2])
    assert result["questions"] == 2 and result["mrr"] == 0.75
    assert result["found_in_top1"] == 0.5 and result["found_in_top3"] == 1.0
    tied = script.ranking_scores(rows, [0.0] * 5)  # equal scores must not look like success
    assert tied["found_in_top1"] == 0.0


def test_judge_scores_ignore_unsure_rows(script: ModuleType) -> None:
    kinds = [("label", 1, 3.0), ("label", 1, -1.0), ("hard", 0, 1.0), ("hard", 0, -4.0)]
    rows = [{"kind": k, "y": y} for k, y, _ in kinds]
    scores = [s for *_, s in kinds]
    result = script.judge_scores([*rows, {"kind": "unsure", "y": 0}], [*scores, 9.0])
    assert result["rows"] == 4 and result["wrong_accepted_at_0.5"] == {"hard": 0.5}
    half, high = result["thresholds"][0], result["thresholds"][4]
    assert (half["probability"], half["right_kept"], half["precision"]) == (0.5, 0.5, 0.5)
    assert (high["probability"], high["right_kept"], high["precision"]) == (0.9, 0.5, 1.0)
    assert script.average_precision([(2.0, 1), (1.0, 0)]) == 1.0
    assert script.average_precision([(1.0, 1), (1.0, 0)]) == 0.5


def test_data_is_read_packed_or_unpacked_and_counted(script: ModuleType, tmp_path: Path) -> None:
    lines = "".join(json.dumps({"q": str(i)}) + "\n" for i in range(3))
    with gzip.open(tmp_path / "judge-train.jsonl.gz", "wt", encoding="utf-8") as handle:
        handle.write(lines)
    (tmp_path / "unpacked").mkdir()
    (tmp_path / "unpacked" / "judge-check.jsonl").write_text(lines, encoding="utf-8")
    (tmp_path / "meta.json").write_text("{}", encoding="utf-8")
    assert script.find_data(str(tmp_path)) == tmp_path
    assert len(script.read_rows(tmp_path, "judge-train", 3)) == 3
    assert len(script.read_rows(tmp_path, "judge-check", 3)) == 3
    with pytest.raises(SystemExit, match="expected 4"):
        script.read_rows(tmp_path, "judge-train", 4)
