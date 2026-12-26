from __future__ import annotations

import dataclasses
import json
import re
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from legalrag import cli
from legalrag.config import (
    AnswerConfig,
    RerankConfig,
    Settings,
    VerifierConfig,
    load_settings,
    read_promotions,
)
from legalrag.errors import ConfigError, LLMError
from legalrag.eval.experiments import (
    CachedLLM,
    CachedReranker,
    ScoreStore,
    Trial,
    append_ledger,
    apply_trial,
    compare,
    find_drift,
    gate_verdict,
    label_p,
    load_trials,
    mcnemar_p,
    open_trials,
    promote,
    render_gate,
    render_group,
    rollback,
    score,
    settle,
    split_only,
    trial_key,
    unproven_promotions,
    write_promotions,
)
from legalrag.eval.golden import load_golden, save_golden
from legalrag.generation.llm_client import LLMResult
from legalrag.generation.structured import ANSWER_PROMPTS, answer_schema, parse_structured
from legalrag.generation.verified import Stage3, answer_verified
from legalrag.ingest.download_cuad import write_manifest
from legalrag.retrieval.rerank import retrieve_reranked
from legalrag.retrieval.rewrite import rewrite_query
from legalrag.verify.nli import is_verbatim
from legalrag.verify.quotes import check_quote, complete_quote
from legalrag.verify.relevance import check_relevance
from tests.conftest import MiniCorpus
from tests.test_eval_runner import aligned_spans, mini_golden
from tests.test_stage3 import TITLES, JsonLLM, KeywordVerifier, WordReranker, law_of

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "config" / "experiments.yaml"
GROUPS = ("clause", "relevance", "second", "rewrite", "rank", "checks", "chunks")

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
    promotions = read_promotions(ROOT / "config" / "promoted.yaml")
    baseline = trial_key(settings, "g", "c", None)
    shipped = [t for group in GROUPS for t in load_trials(EXPERIMENTS, group)]
    assert len({t.name for t in shipped}) == len(shipped)
    assert len({json.dumps(t.overrides, sort_keys=True) for t in shipped}) == len(shipped)
    for group in GROUPS:
        for trial in open_trials(load_trials(EXPERIMENTS, group), promotions):
            changed = apply_trial(settings, trial)
            assert trial_key(changed, "g", "c", None) != baseline
            own_index = changed.index_dir != settings.index_dir
            assert own_index == (group == "chunks")


def test_trials_inside_a_promoted_bundle_are_not_run_again() -> None:
    def trial(name: str, **overrides: Any) -> Trial:
        return Trial(name=name, why="w", set=overrides)

    trials = [
        trial("bundle", rerank={"blend": True}, answer={"exact_quotes": True}),
        trial("part", rerank={"blend": True}),
        trial("other-value", rerank={"blend": False}),
        trial("larger", rerank={"blend": True}, retrieval={"top_k": 8}),
    ]
    assert open_trials(trials, []) == trials
    promoted = [{"name": "bundle", "set": trials[0].overrides}]
    assert [t.name for t in open_trials(trials, promoted)] == ["other-value", "larger"]


@pytest.mark.parametrize(
    "overrides",
    [{"answer": {"complete_quote": True}}, {"llm": {"model": "x"}}, {"retrieval": {"top_k": 5}},
     {"answer": {"prompt": "nope"}}],
)  # fmt: skip
def test_typos_forbidden_sections_and_no_ops_are_refused(overrides: dict[str, Any]) -> None:
    settings = load_settings(ROOT / "config" / "settings.v2.yaml")
    with pytest.raises(ConfigError):
        apply_trial(settings, Trial(name="t", why="w", set=overrides))


def test_the_sealed_test_split_cannot_be_scored() -> None:
    golden = load_golden(ROOT / "golden" / "golden_v2.yaml")
    assert {q.split for q in split_only(golden, "dev", None).questions} == {"dev"}
    with pytest.raises(ConfigError, match="test split"):
        split_only(golden, "test", None)
    subset = split_only(golden, "dev", 12).questions
    assert len(subset) == 12 and len({q.type for q in subset}) >= 3


def record(qid: str, outcome: str) -> dict[str, Any]:
    expected = "abstain" if outcome in ("false", "refused") else "answer"
    shown = outcome not in ("refused", "withheld")
    return {
        "id": qid, "expected": expected, "delivered": shown, "status": "ok" if shown else "abstained",
        "citations_total": int(shown), "citations_supported": int(outcome in ("right", "cut")),
        "cut_quotes": int(outcome == "cut"), "retrieval": {"hit": True} if expected == "answer" else None,
    }  # fmt: skip


def labelled(right: int, risky: int, marked_right: int, marked_risky: int) -> list[dict[str, Any]]:
    """Shown answers, of which some carry the warning, and one correct refusal."""
    rows = [record(f"r{i}", "right") for i in range(right)]
    rows += [record(f"o{i}", "off") for i in range(risky)]
    for row in [*rows[:marked_right], *rows[right : right + marked_risky]]:
        row["statements"] = [{"kept": True, "doubted": True}, {"kept": False, "doubted": False}]
    return [*rows, record("n", "refused")]


@pytest.mark.parametrize(
    ("marked_right", "marked_risky", "dev", "gate"),
    [
        (5, 5, "WIN", "PASS"),  # what dev and the everyday questions showed together
        (3, 2, "WIN", "FAIL: could be luck"),
        (0, 0, "NO GAIN: the warning does not point", "FAIL: the warning does not point"),
        (6, 1, "NO GAIN: the warning does not point", "FAIL: the warning does not point"),
        (9, 8, "NO GAIN: too many right", "FAIL: too many right"),
    ],
)
def test_a_warning_must_point_at_the_doubtful_answers(
    marked_right: int, marked_risky: int, dev: str, gate: str
) -> None:
    base, trial = labelled(55, 11, 0, 0), labelled(55, 11, marked_right, marked_risky)
    result = compare(base, trial, "label")
    assert result.verdict.startswith(dev)
    verdict = gate_verdict(score(base), score(trial), "label")
    assert verdict.startswith(gate)
    report = render_gate("t", score(base), score(trial), result, verdict, "hash", "label")
    assert (
        f"with the warning: {marked_right + marked_risky} answers, {marked_right} of them" in report
    )


def test_a_warning_may_not_change_an_answer() -> None:
    base, trial = labelled(55, 11, 0, 0), labelled(55, 11, 5, 5)
    trial[-2] = {**trial[-2], "delivered": False, "status": "abstained"}
    assert compare(base, trial, "label").verdict.startswith("NO GAIN: the answers changed")
    assert gate_verdict(score(base), score(trial), "label").startswith("FAIL: the answers changed")


def test_the_warnings_p_value_is_the_exact_one() -> None:
    assert label_p(score(labelled(3, 1, 0, 1))) == pytest.approx(1 / 4)
    assert label_p(score(labelled(2, 2, 0, 2))) == pytest.approx(1 / 6)
    assert label_p(score([record("n", "refused")])) == 1.0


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


@pytest.mark.parametrize(
    ("base", "trial", "verdict"),
    [
        ("WN", "RN", "PASS"),
        ("CN", "RN", "PASS"),
        ("WWN", "RRF", "FAIL: more false answers, more risky answers"),
        ("ORN", "WWN", "FAIL: fewer right answers"),
        ("RWN", "RWN", "FAIL: no improvement"),
        ("WRN", "RON", "FAIL: more risky answers"),
    ],
)
def test_gate_rule(base: str, trial: str, verdict: str) -> None:
    a, b = runs(base, trial)
    assert gate_verdict(score(a), score(b)) == verdict


def test_promotions_change_settings_and_can_be_rolled_back(tmp_path: Path) -> None:
    for name in ("settings.local.yaml", "settings.v2.yaml"):
        (tmp_path / name).write_bytes((ROOT / "config" / name).read_bytes())
    path = tmp_path / "promoted.yaml"
    path.write_text("promoted: []\n", encoding="utf-8")
    before = load_settings(tmp_path / "settings.v2.yaml")
    trial = Trial(name="t", why="w", set={"retrieval": {"top_k": 7}})
    with pytest.raises(ConfigError, match="did not pass"):
        promote(path, trial, {"key": "k", "verdict": "FAIL: no improvement"})
    promote(path, trial, {"key": "k", "verdict": "PASS"})
    for name in ("settings.local.yaml", "settings.v2.yaml"):
        assert load_settings(tmp_path / name).retrieval.top_k == 7
    with pytest.raises(ConfigError, match="already promoted"):
        promote(path, trial, {"key": "k", "verdict": "PASS"})
    assert rollback(path) == "t"
    assert load_settings(tmp_path / "settings.v2.yaml") == before
    with pytest.raises(ConfigError, match="nothing"):
        rollback(path)


@pytest.mark.parametrize(
    ("base", "trial", "dev", "gate"),
    [
        ("RROOOOOON", "RWWWWWWWN", "WIN on dev for safety", "PASS"),
        ("RROON", "RWWWN", "PROMISING", "PASS"),
        ("RROON", "WWWWN", "TRADE-OFF", "FAIL: too few risky"),
        ("RON", "RON", "NO GAIN", "FAIL: too few risky"),
        ("ROON", "RWWF", "REJECT: more false", "FAIL: more false"),
    ],
)
def test_safety_goal_accepts_a_fair_price(base: str, trial: str, dev: str, gate: str) -> None:
    a, b = runs(base, trial)
    assert compare(a, b, "safety").verdict.startswith(dev)
    assert gate_verdict(score(a), score(b), "safety").startswith(gate)
    if dev.startswith(("WIN", "PROMISING")):
        assert compare(a, b).verdict.startswith("TRADE-OFF")  # other trials keep the old rule


def test_second_check_does_not_change_the_keys_of_earlier_runs(tmp_path: Path) -> None:
    config = shutil.copytree(ROOT / "config", tmp_path / "config")  # as it was before this run
    write_promotions(config / "promoted.yaml", read_promotions(config / "promoted.yaml")[:1])
    settings = load_settings(config / "settings.v2.yaml")
    with_second = settings.model_copy(deep=True)
    with_second.verifier.second_model = "other"
    assert trial_key(settings, "g", "c", None) != trial_key(with_second, "g", "c", None)
    rows = [json.loads(x) for x in (ROOT / "reports/experiments/ledger.jsonl").read_text(
        encoding="utf-8").splitlines()]  # fmt: skip
    win = next(r for r in rows if r["trial"] == "complete-quotes" and r["verdict"][:3] == "WIN")
    corpus = json.loads((ROOT / "reports/verified-dev-v2.json").read_text(encoding="utf-8"))
    version = corpus["meta"]["corpus_version"]
    assert trial_key(settings, win["golden"], version, None) == win["key"]


def test_both_judges_must_agree(mini_corpus: MiniCorpus) -> None:
    text = next(c.text for c in mini_corpus.chunks if "Texas" in c.text and "govern" in c.text)
    quote = next(s for s in text.replace("\n", " ").split(". ") if "State of Texas" in s).strip()
    writer = JsonLLM(lambda _u: [(quote, r"State\s+of\s+Texas")])
    question = "Which law governs this agreement?"
    config = VerifierConfig(second_model="judge")
    base = Stage3(WordReranker(), KeywordVerifier(), RerankConfig(), config)

    def run(stage3: Stage3) -> Any:
        return answer_verified(
            question, ["contract_texas"], mini_corpus.retriever, writer, TITLES, stage3, 3
        )

    def judge(agrees: bool) -> Reply:
        reply = {"question_topic": "a", "clause_topic": "b", "answers_question": agrees}
        return Reply(json.dumps(reply))

    for votes in ((True,), (False,), (True, True), (True, False), (False, True)):
        names = VerifierConfig(second_model=", ".join("judge" for _ in votes))
        judges = tuple(judge(v) for v in votes)
        result = run(dataclasses.replace(base, verify=names, second=judges))
        assert result.statements[0].second_check is all(votes)
        assert (result.abstain_reason is None) is all(votes)
    with pytest.raises(ConfigError, match="client is missing"):  # two named, one supplied
        run(dataclasses.replace(base, verify=names, second=(judge(True),)))
    with pytest.raises(ConfigError, match="client is missing"):  # never silently skipped
        run(base)


def test_blend_keeps_a_clause_the_reranker_buries(mini_corpus: MiniCorpus) -> None:
    question, docs = "Which law governs this agreement?", ["contract_texas"]
    searched = [h.chunk.chunk_id for h in mini_corpus.retriever.retrieve(question, docs, top_k=20)]
    n = len(searched)
    assert n >= 3

    class Burying:
        """Puts the best search hit last and keeps the rest in order."""

        name = "burying"

        def score(self, query: str, texts: Any) -> list[float]:
            return [0.0, *(1.0 - i / 100 for i in range(1, len(texts)))]

    def ids(blend: bool) -> list[str]:
        hits = retrieve_reranked(
            question, docs, mini_corpus.retriever, Burying(), 20, n, blend=blend
        )
        assert [h.rank for h in hits] == list(range(1, n + 1))
        return [h.chunk.chunk_id for h in hits]

    assert ids(False) == [*searched[1:], searched[0]]
    assert sorted(ids(True)) == sorted(searched)
    assert ids(True).index(searched[0]) < n - 1


@pytest.mark.parametrize(
    ("recorded", "fresh", "dropped"),
    [
        ("RRWN", "RRWN", False),
        ("RRRN", "RRWN", False),  # one flip may be noise
        ("RRRN", "RWWN", True),
        ("RRON", "RWON", False),
        ("RROON", "WWWWN", True),  # a silent model shows nothing risky, and is still broken
        ("RRN", "RRF", True),  # one new false answer is enough
    ],
)
def test_drift(recorded: str, fresh: str, dropped: bool) -> None:
    a, b = runs(recorded, fresh)
    drift = find_drift(a, b)
    assert drift.dropped is dropped
    assert len(drift.changed) == sum(x != y for x, y in zip(recorded, fresh, strict=True))


@pytest.mark.parametrize(
    ("again", "dropped"),
    [
        ("RRRN", False),  # the second answers are fine: it was noise
        ("RWWN", True),  # worse both times
        ("RRRF", True),  # a false answer on the second try counts as well
    ],
)
def test_a_drop_must_show_up_twice(again: str, dropped: bool) -> None:
    recorded, fresh = runs("RRRN", "RWWN")
    _, second = runs("RRRN", again)
    assert find_drift(recorded, fresh).dropped
    assert find_drift(recorded, settle(recorded, fresh, second)).dropped is dropped


def test_a_false_answer_gets_no_second_chance() -> None:
    recorded, fresh = runs("RRN", "RRF")
    assert find_drift(recorded, settle(recorded, fresh, recorded)).dropped


def test_hand_edited_promotions_are_noticed() -> None:
    entries = read_promotions(ROOT / "config" / "promoted.yaml")
    rows = [json.loads(x) for x in (ROOT / "reports/experiments/gate.jsonl").read_text(
        encoding="utf-8").splitlines()]  # fmt: skip
    assert unproven_promotions(entries, rows) == []
    edited = [{**entries[0], "set": {"answer": {"complete_quotes": True, "rewrite_query": True}}}]
    assert unproven_promotions(edited, rows) == [entries[0]["name"]]
    failed = [{**r, "verdict": "FAIL"} for r in rows]
    assert len(unproven_promotions(entries, failed)) == len(entries)


def test_a_replaced_model_gets_new_keys() -> None:
    settings = Settings.model_validate(load_settings(ROOT / "config" / "settings.v2.yaml"))
    before = trial_key(settings, "g", "c", None)
    settings.llm.revision = "abc"
    assert trial_key(settings, "g", "c", None) != before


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
        {"name": "t", "score": score(trial), "comparison": compare(base, trial), "llm_s": None},
    ]
    text = render_group("g", rows, [Trial(name="t", why="Because.", set={"answer": {}})], "hash")
    assert "| not timed |" in text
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


def test_exact_quotes_show_the_contract_or_nothing(mini_corpus: MiniCorpus) -> None:
    clause = r"State\s+of\s+Texas"
    text = next(c.text for c in mini_corpus.chunks if re.search(clause, c.text))
    quote = next(s for s in " ".join(text.split()).split(". ") if "State of Texas" in s)
    words = quote.split()
    near = " ".join(["The", *words[1:]])  # one changed word
    for written, shown in ((quote, True), (near, True), ("Texas law governs.", False)):
        llm = JsonLLM(lambda _u, w=written: [(w, clause)])
        plain = ask_with(mini_corpus, llm, AnswerConfig())
        assert plain.status == "ok" and plain.statements[0].text == written
        strict = ask_with(mini_corpus, llm, AnswerConfig(exact_quotes=True))
        assert (strict.status == "ok") is shown
        if shown:
            assert " ".join(words[1:-1]) in strict.statements[0].text
            assert is_verbatim(text, strict.statements[0].text)
        else:
            assert strict.statements[0].withheld_because == "not the contract's own words"


def test_scores_are_computed_once(tmp_path: Path) -> None:
    class Counting(WordReranker):
        seen = 0

        def score(self, query: str, texts: Any) -> list[float]:
            self.seen += len(texts)
            return super().score(query, texts)

    path, inner = tmp_path / "scores.jsonl", Counting()
    texts = ["law of Ohio", "a fee", "law"]
    expected = WordReranker().score("law of Ohio", texts)
    cached = CachedReranker(inner, ScoreStore(path), 512)
    assert cached.score("law of Ohio", texts[:2]) == expected[:2]
    assert cached.score("law of Ohio", texts) == expected and inner.seen == 3
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"key": "cut')  # a run stopped in the middle of a line
    again = CachedReranker(inner, ScoreStore(path), 512)
    assert again.score("law of Ohio", texts[::-1]) == expected[::-1] and inner.seen == 3
    assert CachedReranker(inner, ScoreStore(path), 256).score("law of Ohio", texts) == expected
    assert inner.seen == 6  # another setting is another score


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
    shipped = {"answer-v2", "answer-v3-verbatim", "answer-v3-triage", "answer-v4-plain"}
    assert set(ANSWER_PROMPTS) == shipped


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


@pytest.mark.parametrize("own_gate_set", [False, True])
def test_experiment_gate_promote_and_rollback_end_to_end(
    own_gate_set: bool,
    mini_corpus: MiniCorpus,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Trials, a separate index for chunk trials, reuse, one ledger; then the one-shot gate."""
    data = mini_corpus.settings.paths.data_dir
    write_manifest(mini_corpus.entries, mini_corpus.settings.manifest_path)
    dev = mini_golden()
    gate = [q.model_copy(update={"id": f"gate-{q.id}", "split": "gate"}) for q in dev.questions]
    both = dev.model_copy(update={"questions": [*dev.questions, *gate]})
    save_golden(dev if own_gate_set else both, tmp_path / "golden.yaml")
    save_golden(both.model_copy(update={"questions": gate}), tmp_path / "golden_gate.yaml")
    config = {
        "promotions": "promoted.yaml",
        "paths": {"data_dir": str(data)},
        "cuad": {"github_zip_url": "http://invalid", "zenodo_zip_url": "http://invalid"},
        "embedding": {"backend": "hashing", "hashing_dim": 256},
        "llm": {"model": "stub"},
        "eval": {
            "golden_path": str(tmp_path / "golden.yaml"),
            "reports_dir": str(tmp_path / "reports"),
            "gate_settings": str(tmp_path / "gate.yaml") if own_gate_set else None,
        },
    }
    own = {"extends": "settings.yaml", "eval": {"golden_path": str(tmp_path / "golden_gate.yaml")}}
    trials = {
        "g": {
            "quotes": {"why": "w", "set": {"answer": {"complete_quotes": True}}},
            "small": {"why": "w", "set": {"ingest": {"chunk": {"max_chars": 300}}}},
        }
    }
    nothing: dict[str, Any] = {"promoted": []}
    files = {"settings.yaml": config, "trials.yaml": trials, "promoted.yaml": nothing}
    for name, body in {**files, "gate.yaml": own}.items():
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
    monkeypatch.setattr(cli, "build_stage3", fake_stage3)
    monkeypatch.setattr(cli, "validate_golden", lambda *_: [])
    monkeypatch.setattr(cli, "load_cuad", lambda _p: None)
    monkeypatch.setattr(cli, "load_aligned_spans", lambda _s: spans)
    live_index = (data / "index" / "chunks.jsonl").read_bytes()
    where = ["--config", str(tmp_path / "settings.yaml"), "--experiments",
             str(tmp_path / "trials.yaml"), "--promoted", str(tmp_path / "promoted.yaml")]  # fmt: skip
    command = ["experiment", "g", *where]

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

    # Only a dev winner may use the gate split.
    assert cli.main(["gate", "g", "quotes", *where]) == 2
    assert "may not use the gate split" in capsys.readouterr().err
    assert not (out / "gate.jsonl").exists()
    rows[0]["verdict"] = "WIN on dev: try it on the gate split"
    (out / "ledger.jsonl").write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
    assert cli.main(["promote", "g", "quotes", *where]) == 2  # no gate result yet

    assert cli.main(["gate", "g", "quotes", *where]) == 0
    gate_rows = [json.loads(x) for x in (out / "gate.jsonl").read_text().splitlines()]
    assert len(gate_rows) == 1 and gate_rows[0]["result"]["n"] == len(gate)
    report = (out / "gate-quotes.md").read_text(encoding="utf-8")
    assert "Rule, fixed before the run" in report and "gate-a1" not in report
    calls = Client.calls
    capsys.readouterr()
    assert cli.main(["gate", "g", "quotes", *where]) == 0  # a second look changes nothing
    assert "the result stands" in capsys.readouterr().out and Client.calls == calls
    assert len((out / "gate.jsonl").read_text().splitlines()) == 1

    gate_rows[0]["verdict"] = "PASS"
    (out / "gate.jsonl").write_text(json.dumps(gate_rows[0]) + "\n", encoding="utf-8")
    assert cli.main(["promote", "g", "quotes", *where]) == 0
    assert load_settings(tmp_path / "settings.yaml").answer.complete_quotes
    assert cli.main([*command, "--only", "quotes"]) == 0
    assert "already part of the current settings" in capsys.readouterr().out

    # Nothing changed, so there is no drop; heal stops there and leaves the settings alone.
    monkeypatch.setattr(cli, "model_digest", lambda *_: "digest-1")
    capsys.readouterr()
    assert cli.main(["monitor", *where[:2], "--limit", "3"]) == 0
    assert "no drop" in capsys.readouterr().out
    before = (tmp_path / "promoted.yaml").read_text(encoding="utf-8")
    assert cli.main(["heal", *where, "--groups", "g", "--limit", "3"]) == 0
    # The model breaks: it now answers everything with nothing, so right answers disappear.
    monkeypatch.setattr(Client, "answer", staticmethod(lambda _user: []))
    monkeypatch.setattr(cli, "model_digest", lambda *_: "digest-2")
    assert cli.main(["heal", *where, "--groups", "g", "--limit", "9"]) == 1
    healed = capsys.readouterr().out
    assert "QUALITY DROPPED" in healed and "has changed" in healed
    assert (tmp_path / "promoted.yaml").read_text(encoding="utf-8") == before
    assert cli.main(["rollback", "--promoted", str(tmp_path / "promoted.yaml")]) == 0
    assert not load_settings(tmp_path / "settings.yaml").answer.complete_quotes
