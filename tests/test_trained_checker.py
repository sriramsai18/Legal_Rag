"""The models trained on Kaggle: found by name and weights, off by default, and never a way around a check."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest
from pydantic import ValidationError

from legalrag.config import (
    AnswerConfig,
    RerankConfig,
    VerifierConfig,
    load_settings,
    read_promotions,
)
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


WARNS = VerifierConfig(judge_model=JUDGE, judge_min=0.5, judge_warns=True)


@pytest.mark.parametrize(("probability", "doubted"), [(0.5, False), (0.49, True)])
def test_a_warning_changes_the_label_and_nothing_else(
    mini_corpus: MiniCorpus, probability: float, doubted: bool
) -> None:
    plain = ask(mini_corpus, None, VerifierConfig(), governing_law_llm())
    judge = FixedJudge(probability)
    warned = ask(mini_corpus, judge, WARNS, governing_law_llm())
    assert plain.abstain_reason is None and warned.resolved == plain.resolved
    label = {"doubted", "judge_score"}
    assert [s.model_dump(exclude=label) for s in warned.statements] == [
        s.model_dump(exclude=label) for s in plain.statements
    ]
    assert {s.doubted for s in warned.statements if s.kept} == {doubted}


def test_what_the_llm_check_rejects_stays_hidden_and_unlabelled(mini_corpus: MiniCorpus) -> None:
    judge = FixedJudge(0.99)
    result = ask(mini_corpus, judge, WARNS, governing_law_llm(irrelevant="law"))
    assert result.abstain_reason == "no_statement_answers_the_question"
    assert not judge.asked and not any(s.doubted for s in result.statements)


def test_a_warning_needs_a_judge_and_the_check_that_withholds(mini_corpus: MiniCorpus) -> None:
    for bad in (
        {"judge_warns": True},
        {"judge_model": JUDGE, "judge_min": 0.5, "judge_warns": True, "check_relevance": False},
    ):
        with pytest.raises(ValidationError, match="judge_warns"):
            VerifierConfig.model_validate(bad)
    with pytest.raises(ConfigError, match="not loaded"):  # never silently without the warning
        ask(mini_corpus, None, WARNS, governing_law_llm())


def test_the_app_shows_the_label_only_once_it_is_promoted() -> None:
    settings = load_settings(ROOT / "config" / "settings.v2.yaml")
    entries = read_promotions(ROOT / "config" / "promoted.yaml")
    promoted = "not-sure" in {entry["name"] for entry in entries}
    assert settings.verifier.judge_warns == promoted  # never before it passed the gate
    (trial,) = load_trials(ROOT / "config" / "experiments.yaml", "label")
    assert trial.goal == "label"
    preview = load_settings(ROOT / "config" / "settings.label.yaml")
    assert preview == (settings if promoted else apply_trial(settings, trial))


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


def test_model_limit_and_warning_are_part_of_a_trials_key() -> None:
    settings = load_settings(ROOT / "config" / "settings.v2.yaml")

    def key(model: str = "", limit: float = 0.0, warns: bool = False) -> str:
        changed = settings.model_copy(deep=True)
        judge = {"judge_model": model, "judge_min": limit, "judge_warns": warns}
        changed.verifier = settings.verifier.model_copy(update=judge)
        return trial_key(changed, "g", "c", None)

    keys = [key(), key(JUDGE, 0.5), key(JUDGE, 0.9), key(JUDGE, 0.5, warns=True)]
    assert len(set(keys)) == 4


def test_every_checker_trial_fits_the_current_settings() -> None:
    settings = load_settings(ROOT / "config" / "settings.v2.yaml")
    trials = {t.name: t for t in load_trials(ROOT / "config" / "experiments.yaml", "checker")}
    changed = {name: apply_trial(settings, t) for name, t in trials.items()}
    assert changed["judge-extra"].verifier.check_relevance
    assert not changed["judge-instead"].verifier.check_relevance
    for (
        name,
        trial,
    ) in trials.items():  # a trial of the judge measures it as a filter, not a warning
        if "verifier" in trial.overrides:
            assert not changed[name].verifier.judge_warns, name
    assert all(c.rerank.blend and c.verifier.check_subject for c in changed.values())
    assert changed["rank-and-judge"].rerank.model_name == changed["rank-trained"].rerank.model_name
