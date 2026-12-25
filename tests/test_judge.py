from __future__ import annotations

import json
from pathlib import Path

import pytest

from legalrag.errors import LLMError
from legalrag.eval.judge import Judge, parse_json_object, strip_citations
from legalrag.generation.llm_client import LLMResult
from legalrag.retrieval.dense import HashingEmbedder


class ScriptedClient:
    """Test double: returns the next scripted reply (or raises it, if it is an exception)."""

    def __init__(self, replies: list[str | Exception]) -> None:
        self.replies = list(replies)
        self.prompts: list[list[dict[str, str]]] = []

    def complete(self, messages: list[dict[str, str]]) -> LLMResult:
        self.prompts.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return LLMResult(
            text=reply, model="judge", prompt_tokens=1, completion_tokens=1, latency_ms=1.0
        )


def make_judge(
    replies: list[str | Exception], cache: Path | None = None
) -> tuple[Judge, ScriptedClient]:
    client = ScriptedClient(replies)
    return Judge(
        client, HashingEmbedder(128), "judge-model", cache, n_relevancy_questions=2
    ), client


CLAIMS = json.dumps({"claims": ["a", "b", "c"]})


def test_faithfulness_is_supported_claims_over_claims() -> None:
    judge, client = make_judge([CLAIMS, json.dumps({"verdicts": [True, True, False]})])
    score = judge.faithfulness(
        "The term is two years [C1]. Payment is due in 30 days [C2].", ["ctx one", "ctx two"]
    )
    assert score.error is None and score.value == pytest.approx(2 / 3)
    assert score.detail == {"n_claims": 3, "n_supported": 2}
    assert "[C1]" not in client.prompts[0][1]["content"]  # citation markers are not claims
    assert "[1] ctx one" in client.prompts[1][1]["content"]


def test_json_in_code_fences_and_prose_is_accepted() -> None:
    assert parse_json_object('```json\n{"claims": ["x"]}\n```') == {"claims": ["x"]}
    assert parse_json_object('Sure! Here you go: {"claims": []} Hope it helps.') == {"claims": []}
    with pytest.raises(ValueError):
        parse_json_object("no json here")


def test_one_malformed_reply_is_retried() -> None:
    judge, client = make_judge(["not json", CLAIMS, json.dumps({"verdicts": [True, True, True]})])
    score = judge.faithfulness("answer", ["ctx"])
    assert score.value == 1.0 and len(client.prompts) == 3
    assert client.prompts[1][-1]["content"].startswith("That was not valid JSON")


def test_two_malformed_replies_become_an_error_not_a_pass() -> None:
    judge, _ = make_judge(["nope", "still nope"])
    score = judge.faithfulness("answer", ["ctx"])
    assert score.value is None and score.error is not None and score.error.startswith("unparseable")


def test_wrong_number_of_verdicts_is_rejected() -> None:
    judge, _ = make_judge(
        [CLAIMS, json.dumps({"verdicts": [True]}), json.dumps({"verdicts": [True, True]})]
    )
    score = judge.faithfulness("answer", ["ctx"])
    assert score.value is None and "exactly 3" in str(score.error)


def test_no_claims_and_endpoint_failures_are_errors() -> None:
    judge, _ = make_judge([json.dumps({"claims": []})])
    assert judge.faithfulness("answer", ["ctx"]).error == "no_claims"
    judge, _ = make_judge([LLMError("endpoint down")])
    failed = judge.faithfulness("answer", ["ctx"])
    assert failed.value is None and str(failed.error).startswith("judge_call_failed")


def test_replies_are_cached_in_memory_and_on_disk(tmp_path: Path) -> None:
    cache = tmp_path / "c" / "judge.jsonl"
    judge, client = make_judge([CLAIMS, json.dumps({"verdicts": [True, False, True]})], cache)
    first = judge.faithfulness("answer", ["ctx"])
    again = judge.faithfulness("answer", ["ctx"])
    assert first.value == again.value and len(client.prompts) == 2 and judge.cache_hits == 2
    fresh, fresh_client = make_judge([], cache)  # a new process with the same cache file
    assert fresh.faithfulness("answer", ["ctx"]).value == first.value and fresh_client.prompts == []


def test_answer_relevancy_is_embedding_similarity_to_the_original_question() -> None:
    question = "which state law governs this agreement"
    same, _ = make_judge([json.dumps({"questions": [question, question]})])
    other, _ = make_judge(
        [json.dumps({"questions": ["banana smoothie recipe", "tropical fruit prices"]})]
    )
    assert same.answer_relevancy(question, "answer [C1]").value == pytest.approx(1.0, abs=1e-5)
    off = other.answer_relevancy(question, "answer").value
    assert off is not None and off < 0.3


def test_answer_relevancy_failures_are_errors() -> None:
    judge, _ = make_judge(["x", "y"])
    assert judge.answer_relevancy("q", "a").error is not None


def test_strip_citations() -> None:
    assert strip_citations("Two years [C1]. Net 30 [C2, C3][C4].") == "Two years . Net 30 ."
