"""The models trained on Kaggle: found by name and weights, off by default, and never a way around a check."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest
from pydantic import ValidationError

from legalrag.config import AnswerConfig, RerankConfig, VerifierConfig, load_settings
from legalrag.cross_encoder import load_cross_encoder
from legalrag.errors import ConfigError
from legalrag.eval.experiments import apply_trial, load_trials, trial_key
from legalrag.generation.verified import Stage3, answer_verified
from legalrag.local_models import resolve_local_model, weights_id
from legalrag.runtime import JUDGE_TOKENS, judge_config
from legalrag.verify.quotes import JUDGE_CHARS, for_judge
from tests.conftest import MiniCorpus
from tests.test_api import QUESTION, governing_law_llm
from tests.test_stage3 import JsonLLM, KeywordVerifier, WordReranker

ROOT = Path(__file__).parent.parent
JUDGE = "checker/judge@4e6077c3"


class FixedJudge:
    name = "fixed"

    def __init__(self, probability: float) -> None:
        self.probability = probability
        self.asked: list[tuple[str, str]] = []

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        self.asked += [(query, t) for t in texts]
        return [self.probability] * len(texts)


def ask(corpus: MiniCorpus, judge: FixedJudge | None, verify: VerifierConfig, llm: JsonLLM):  # type: ignore[no-untyped-def]
    stage3 = Stage3(
        WordReranker(), KeywordVerifier(), RerankConfig(), verify, AnswerConfig(), judge=judge
    )
    titles = {e.doc_id: e.title for e in corpus.entries}
    return answer_verified(QUESTION, ["contract_texas"], corpus.retriever, llm, titles, stage3, 5)


@pytest.mark.parametrize(("probability", "shown"), [(0.95, True), (0.9, True), (0.89, False)])
def test_the_judge_withholds_below_its_limit(
    mini_corpus: MiniCorpus, probability: float, shown: bool
) -> None:
    judge = FixedJudge(probability)
    verify = VerifierConfig(judge_model=JUDGE, judge_min=0.9)
    result = ask(mini_corpus, judge, verify, governing_law_llm())
    assert (result.abstain_reason is None) is shown
    assert judge.asked and all(q == QUESTION for q, _ in judge.asked)
    assert {s.judge_score for s in result.statements} == {probability}
    if not shown:  # one "no" is enough: the LLM is not asked as well
        assert all(s.answers_question is None for s in result.statements)
        assert result.abstain_reason == "no_statement_answers_the_question"


def test_the_judge_can_replace_the_llm_check(mini_corpus: MiniCorpus) -> None:
    verify = VerifierConfig(judge_model=JUDGE, judge_min=0.9, check_relevance=False)
    result = ask(mini_corpus, FixedJudge(0.95), verify, governing_law_llm())
    assert result.abstain_reason is None
    assert all(s.answers_question is None for s in result.statements)


def test_a_missing_judge_is_an_error_and_not_a_skipped_check(mini_corpus: MiniCorpus) -> None:
    verify = VerifierConfig(judge_model=JUDGE, judge_min=0.9, check_relevance=False)
    with pytest.raises(ConfigError, match="not loaded"):
        ask(mini_corpus, None, verify, governing_law_llm())


def test_model_and_limit_belong_together() -> None:
    for bad in ({"judge_model": JUDGE}, {"judge_min": 0.5}):
        with pytest.raises(ValidationError, match="together"):
            VerifierConfig.model_validate(bad)
    assert judge_config(VerifierConfig(judge_model=JUDGE, judge_min=0.5)).max_length == JUDGE_TOKENS


def test_the_judge_reads_clauses_as_in_training() -> None:
    assert for_judge("4.2  The fee\nis due  monthly.") == "The fee is due monthly."
    assert len(for_judge("word " * 1000)) == JUDGE_CHARS


def test_a_model_is_found_by_name_and_refused_with_other_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LEGALRAG_MODELS", str(tmp_path))
    with pytest.raises(ConfigError, match=r"training/README\.md"):
        load_cross_encoder("checker/judge@00000000", "cpu", False, 352)
    folder = tmp_path / "checker" / "judge"
    folder.mkdir(parents=True)
    (folder / "model.safetensors").write_bytes(b"weights")
    assert resolve_local_model("checker/judge@00000000") == folder
    with pytest.raises(ConfigError, match=f"other weights \\({weights_id(folder)}\\)"):
        load_cross_encoder("checker/judge@00000000", "cpu", False, 352)


def test_model_and_limit_are_part_of_a_trials_key() -> None:
    settings = load_settings(ROOT / "config" / "settings.v2.yaml")
    assert not settings.verifier.judge_model
    before = trial_key(settings, "g", "c", None)
    on = settings.model_copy(deep=True)
    on.verifier = VerifierConfig(judge_model=JUDGE, judge_min=0.5)
    other = settings.model_copy(deep=True)
    other.verifier = VerifierConfig(judge_model=JUDGE, judge_min=0.9)
    keys = {before, trial_key(on, "g", "c", None), trial_key(other, "g", "c", None)}
    assert len(keys) == 3


def test_every_checker_trial_fits_the_current_settings() -> None:
    settings = load_settings(ROOT / "config" / "settings.v2.yaml")
    trials = {t.name: t for t in load_trials(ROOT / "config" / "experiments.yaml", "checker")}
    changed = {name: apply_trial(settings, t) for name, t in trials.items()}
    assert changed["judge-extra"].verifier.check_relevance
    assert not changed["judge-instead"].verifier.check_relevance
    assert all(c.rerank.blend and c.verifier.check_subject for c in changed.values())
    assert changed["rank-and-judge"].rerank.model_name == changed["rank-trained"].rerank.model_name
