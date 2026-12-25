from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from legalrag import cli
from legalrag.config import AnswerConfig, RerankConfig, Settings, VerifierConfig, load_settings
from legalrag.errors import ConfigError, LLMError
from legalrag.eval.experiments import (
    CachedLLM,
    Trial,
    append_ledger,
    apply_trial,
    compare,
    dev_only,
    load_trials,
    mcnemar_p,
    render_group,
    score,
    trial_key,
)
from legalrag.eval.golden import load_golden, save_golden
from legalrag.generation.llm_client import LLMResult
from legalrag.generation.structured import ANSWER_PROMPTS, answer_schema, parse_structured
from legalrag.generation.verified import Stage3, answer_verified
from legalrag.ingest.download_cuad import write_manifest
from legalrag.retrieval.rewrite import rewrite_query
from legalrag.verify.quotes import check_quote, complete_quote
from legalrag.verify.relevance import check_relevance
from tests.conftest import MiniCorpus
from tests.test_eval_runner import aligned_spans, mini_golden
from tests.test_stage3 import TITLES, JsonLLM, KeywordVerifier, WordReranker, law_of

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "config" / "experiments.yaml"
GROUPS = ("clause", "relevance", "rewrite", "chunks")

CLAUSE = (
    "9.1 Assignment. Subject to Section 4, either party may assign this Agreement to Acme Inc. or "
    "an affiliate, provided, however, that it stays liable. Except for fraud, liability is capped "
    "at $100. Notices must be in writing."
)


def test_quotes_that_drop_a_condition_are_found_and_completed() -> None:
    tail = complete_quote(
        CLAUSE, "either party may assign this Agreement to Acme Inc. or an affiliate"
    )
    assert tail is not None
    assert tail.startswith("Subject to Section 4") and tail.endswith("stays liable.")
    assert complete_quote(CLAUSE, "liability is capped at $100.") == (
        "Except for fraud, liability is capped at $100"  # the renderer adds the full stop
    )


@pytest.mark.parametrize(
    "quote", ["Notices must be in writing", "Except for fraud, liability is capped at $100."]
)
def test_whole_sentences_are_left_alone(quote: str) -> None:
    check = check_quote(CLAUSE, quote)
    assert check is not None and not check.cut
    assert complete_quote(CLAUSE, quote) is None


def test_a_proviso_after_a_semicolon_or_full_stop_still_counts() -> None:
    for mark in (";", "."):
        source = f"Reseller may appoint resellers{mark} PROVIDED that it gives notice. Next clause."
        assert complete_quote(source, "Reseller may appoint resellers") == (
            f"Reseller may appoint resellers{mark} PROVIDED that it gives notice."
        )


def test_paraphrases_are_not_quotes() -> None:
    assert check_quote(CLAUSE, "Either side can transfer the contract") is None


def test_every_shipped_trial_is_valid_and_changes_something() -> None:
    settings = load_settings(ROOT / "config" / "settings.v2.yaml")
    names: list[str] = []
    keys = {trial_key(settings, "g", "c", None)}
    for group in GROUPS:
        for trial in load_trials(EXPERIMENTS, group):
            changed = apply_trial(settings, trial)
            names.append(trial.name)
            keys.add(trial_key(changed, "g", "c", None))
            own_index = changed.index_dir != settings.index_dir
            assert own_index == (group == "chunks")
    assert len(names) == len(set(names)) and len(keys) == len(names) + 1


@pytest.mark.parametrize(
    "overrides",
    [{"answer": {"complete_quote": True}}, {"llm": {"model": "x"}}, {"retrieval": {"top_k": 5}},
     {"answer": {"prompt": "nope"}}],
)  # fmt: skip
def test_typos_forbidden_sections_and_no_ops_are_refused(overrides: dict[str, Any]) -> None:
    settings = load_settings(ROOT / "config" / "settings.v2.yaml")
    with pytest.raises(ConfigError):
        apply_trial(settings, Trial(name="t", why="w", set=overrides))


def test_only_dev_questions_can_be_scored() -> None:
    golden = load_golden(ROOT / "golden" / "golden_v2.yaml")
    assert {q.split for q in dev_only(golden, None).questions} == {"dev"}
    subset = dev_only(golden, 12).questions
    assert len(subset) == 12 and len({q.type for q in subset}) >= 3


def record(qid: str, outcome: str) -> dict[str, Any]:
    expected = "abstain" if outcome in ("false", "refused") else "answer"
    shown = outcome not in ("refused", "withheld")
    return {
        "id": qid, "expected": expected, "delivered": shown, "status": "ok" if shown else "abstained",
        "citations_total": int(shown), "citations_supported": int(outcome in ("right", "cut")),
        "cut_quotes": int(outcome == "cut"), "retrieval": {"hit": True} if expected == "answer" else None,
    }  # fmt: skip


def runs(base: str, trial: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    names = {"R": "right", "O": "off", "C": "cut", "W": "withheld", "F": "false", "N": "refused"}
    return tuple(  # type: ignore[return-value]
        [record(f"q{i}", names[c]) for i, c in enumerate(codes)] for codes in (base, trial)
    )


@pytest.mark.parametrize(
    ("base", "trial", "verdict"),
    [
        ("WWWWWWN", "RRRRRRN", "WIN"),
        ("WWWWWN", "RRRRRN", "PROMISING"),
        ("CCCN", "RRRN", "PROMISING"),
        ("WWWWWWN", "RRRRRRF", "REJECT: more false answers"),
        ("WRN", "ORN", "REJECT: more risky"),
        ("RON", "WWN", "TRADE-OFF"),
        ("RRN", "RWN", "REJECT: fewer right"),
        ("RWN", "RWN", "NO GAIN"),
    ],
)
def test_verdicts_put_safety_first(base: str, trial: str, verdict: str) -> None:
    assert compare(*runs(base, trial)).verdict.startswith(verdict)


def test_a_cut_condition_is_risky_not_right() -> None:
    result = score(runs("CRFN", "CRFN")[0])
    assert (result.right, result.risky, result.false_answers, result.cut_quotes) == (1, 2, 1, 1)


def test_mcnemar_matches_known_values() -> None:
    assert mcnemar_p(0, 0) == 1.0
    assert mcnemar_p(5, 0) == pytest.approx(0.0625)
    assert mcnemar_p(6, 0) == pytest.approx(0.03125)
    assert mcnemar_p(3, 3) == 1.0


def test_ledger_keeps_losers_and_skips_repeats(tmp_path: Path) -> None:
    path = tmp_path / "ledger.jsonl"
    for key in ("a", "b", "a"):
        append_ledger(path, {"key": key, "baseline_key": "base", "verdict": "REJECT"})
    assert [json.loads(x)["key"] for x in path.read_text().splitlines()] == ["a", "b"]


def test_report_lists_every_trial() -> None:
    base, trial = runs("WWN", "RWN")
    rows = [
        {"name": "baseline", "score": score(base), "comparison": None, "llm_s": 1.0},
        {"name": "t", "score": score(trial), "comparison": compare(base, trial), "llm_s": 1.0},
    ]
    text = render_group("g", rows, [Trial(name="t", why="Because.", set={"answer": {}})], "hash")
    assert "| t | 1/2 |" in text and "`q0`" in text and "Because." in text


class CountingLLM:
    def __init__(self) -> None:
        self.calls = 0

    def complete(self, messages: list[dict[str, str]]) -> LLMResult:
        raise AssertionError("not used")

    def complete_json(self, messages: list[dict[str, str]], schema: dict[str, Any]) -> LLMResult:
        self.calls += 1
        if messages[0]["content"] == "fail":
            raise LLMError("down")
        return LLMResult('{"a": 1}', "m", 1, 1, 7.0)


def test_llm_replies_are_replayed_only_for_identical_requests(tmp_path: Path) -> None:
    client, path = CountingLLM(), tmp_path / "c" / "llm.jsonl"
    llm = CachedLLM(client, {"model": "m"}, path)
    ask = [{"role": "user", "content": "q"}]
    llm.complete_json(ask, {"x": 1})
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"key": "cut o')  # a run stopped in the middle of a write
    again = CachedLLM(client, {"model": "m"}, path)
    assert again.complete_json(ask, {"x": 1}).latency_ms == 7.0
    assert (client.calls, again.replayed, again.llm_ms) == (1, 1, 7.0)
    again.complete_json(ask, {"x": 2})
    CachedLLM(client, {"model": "other"}, path).complete_json(ask, {"x": 1})
    assert client.calls == 3
    for _ in range(2):  # errors are never stored
        with pytest.raises(LLMError):
            again.complete_json([{"role": "user", "content": "fail"}], {})
    assert client.calls == 5


def ask_with(corpus: MiniCorpus, llm: JsonLLM, answer: AnswerConfig) -> Any:
    stage3 = Stage3(WordReranker(), KeywordVerifier(), RerankConfig(), VerifierConfig(), answer)
    question = "Which law governs this agreement?"
    return answer_verified(question, ["contract_texas"], corpus.retriever, llm, TITLES, stage3, 3)


def test_complete_quotes_restores_the_rest_of_the_sentence(mini_corpus: MiniCorpus) -> None:
    text = next(c.text for c in mini_corpus.chunks if "Texas" in c.text and "govern" in c.text)
    sentence = next(s for s in text.replace("\n", " ").split(". ") if "State of Texas" in s)
    quote = sentence.split("State of Texas")[0].strip() + " State of Texas"
    if check_quote(text, quote) is None or not check_quote(text, quote).cut:  # type: ignore[union-attr]
        pytest.skip("the fixture sentence ends at the state name")
    llm = JsonLLM(lambda _u: [(quote, r"State\s+of\s+Texas")])
    plain = ask_with(mini_corpus, llm, AnswerConfig())
    full = ask_with(mini_corpus, llm, AnswerConfig(complete_quotes=True))
    assert plain.statements[0].completed_from is None
    assert full.statements[0].completed_from == quote
    assert len(full.statements[0].text) > len(quote)


def test_triage_schema_asks_for_topics_before_statements() -> None:
    schema = answer_schema(["C1"], "answer-v3-triage")
    assert list(schema["properties"]) == ["excerpt_topics", "statements"]
    assert "excerpt_topics" not in answer_schema(["C1"])["properties"]
    reply = {"excerpt_topics": [], "statements": [{"excerpt_ids": ["C1"], "statement": "S."}]}
    assert len(parse_structured(json.dumps(reply), ["C1"])) == 1
    assert set(ANSWER_PROMPTS) == {"answer-v2", "answer-v3-verbatim", "answer-v3-triage"}


class Reply:
    def __init__(self, text: str) -> None:
        self.text = text

    def complete_json(self, messages: list[dict[str, str]], schema: dict[str, Any]) -> LLMResult:
        return LLMResult(self.text, "m", 1, 1, 1.0)


def test_rewrite_falls_back_to_the_question_alone() -> None:
    good = Reply('{"clause_title": "Assignment", "clause_wording": "Neither party may assign."}')
    assert rewrite_query(good, "q") == ["Assignment. Neither party may assign."]
    assert rewrite_query(Reply("not json"), "q") == []


def test_relevance_v2_verdict_is_parsed() -> None:
    verdict = Reply(
        '{"question_topic": "a", "clause_topic": "b", "answer_given": "none", "answers_question": false}'
    )
    assert check_relevance(verdict, "q", "s", "relevance-v2").answers_question is False


def test_experiment_command_end_to_end(
    mini_corpus: MiniCorpus, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Baseline + trials, a separate index for chunk trials, reuse on a second run, one ledger."""
    data = mini_corpus.settings.paths.data_dir
    write_manifest(mini_corpus.entries, mini_corpus.settings.manifest_path)
    save_golden(mini_golden(), tmp_path / "golden.yaml")
    config = {
        "paths": {"data_dir": str(data)},
        "cuad": {"github_zip_url": "http://invalid", "zenodo_zip_url": "http://invalid"},
        "embedding": {"backend": "hashing", "hashing_dim": 256},
        "llm": {"model": "stub"},
        "eval": {
            "golden_path": str(tmp_path / "golden.yaml"),
            "reports_dir": str(tmp_path / "reports"),
        },
    }
    trials = {
        "g": {
            "quotes": {"why": "w", "set": {"answer": {"complete_quotes": True}}},
            "small": {"why": "w", "set": {"ingest": {"chunk": {"max_chars": 300}}}},
        }
    }
    for name, body in (("settings.yaml", config), ("trials.yaml", trials)):
        (tmp_path / name).write_text(yaml.safe_dump(body), encoding="utf-8")

    class Client(JsonLLM):
        calls = 0

        def __init__(self, _cfg: object) -> None:
            super().__init__(self.answer)

        @staticmethod
        def answer(user: str) -> list[tuple[str, str]]:
            clause = r"laws\s+of\s+the\s+State\s+of\s+\w+"
            return [(f"{law_of(user)} law governs.", clause)] if re.search(clause, user) else []

        def complete(self, messages: list[dict[str, str]]) -> LLMResult:
            return LLMResult("OK", "stub", 1, 1, 1.0)

        def complete_json(
            self, messages: list[dict[str, str]], schema: dict[str, Any]
        ) -> LLMResult:
            Client.calls += 1
            return super().complete_json(messages, schema)

    def fake_stage3(s: Settings) -> Stage3:
        return Stage3(WordReranker(), KeywordVerifier(), s.rerank, s.verifier, s.answer)

    spans = aligned_spans(mini_corpus)
    monkeypatch.setattr(cli, "OpenAICompatibleClient", Client)
    monkeypatch.setattr(cli, "_stage3", fake_stage3)
    monkeypatch.setattr(cli, "validate_golden", lambda *_: [])
    monkeypatch.setattr(cli, "load_cuad", lambda _p: None)
    monkeypatch.setattr(cli, "load_aligned_spans", lambda _s: spans)
    live_index = (data / "index" / "chunks.jsonl").read_bytes()
    command = ["experiment", "g", "--config", str(tmp_path / "settings.yaml"),
               "--experiments", str(tmp_path / "trials.yaml")]  # fmt: skip

    assert cli.main([*command, "--limit", "3"]) == 0
    out = tmp_path / "reports" / "experiments"
    assert (out / "g-limit3.md").exists() and not (out / "ledger.jsonl").exists()

    assert cli.main(command) == 0
    first_calls = Client.calls
    rows = [json.loads(x) for x in (out / "ledger.jsonl").read_text().splitlines()]
    assert [r["trial"] for r in rows] == ["quotes", "small"]
    assert "| baseline |" in (out / "g.md").read_text(encoding="utf-8")
    assert len(list((data / "experiments").iterdir())) == 1
    assert (data / "index" / "chunks.jsonl").read_bytes() == live_index

    assert cli.main(command) == 0  # finished trials are reused, not run or logged again
    assert Client.calls == first_calls
    assert len((out / "ledger.jsonl").read_text().splitlines()) == 2
