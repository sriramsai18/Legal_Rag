from __future__ import annotations

import json

import httpx
import pytest

from legalrag.config import LLMConfig
from legalrag.errors import ConfigError, LLMError
from legalrag.generation.llm_client import (
    _UNLOAD_EVERY,
    OpenAICompatibleClient,
    server_url,
    strip_reasoning,
)

MESSAGES = [{"role": "user", "content": "hi"}]


def _ok(text: str = "answer [C1]") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": "m-1",
            "choices": [{"message": {"content": text}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 3},
        },
    )


def _client(
    handler: httpx.MockTransport, sleeps: list[float], retries: int = 2
) -> OpenAICompatibleClient:
    cfg = LLMConfig(base_url="http://llm.test/v1", model="m", max_retries=retries)
    return OpenAICompatibleClient(cfg, transport=handler, sleep=sleeps.append)


def test_success_parses_text_model_and_usage() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _ok()

    result = _client(httpx.MockTransport(handler), []).complete(MESSAGES)
    assert (result.text, result.model, result.prompt_tokens, result.completion_tokens) == (
        "answer [C1]",
        "m-1",
        11,
        3,
    )
    body = json.loads(seen[0].content)
    assert (
        seen[0].url.path == "/v1/chat/completions"
        and body["temperature"] == 0.0
        and body["model"] == "m"
    )


def test_rate_limit_is_retried_honouring_retry_after() -> None:
    calls = iter([httpx.Response(429, headers={"retry-after": "7"}, text="slow down"), _ok()])
    sleeps: list[float] = []
    result = _client(httpx.MockTransport(lambda r: next(calls)), sleeps).complete(MESSAGES)
    assert result.text == "answer [C1]" and sleeps == [7.0]


def test_persistent_failure_raises_instead_of_returning_text() -> None:
    sleeps: list[float] = []
    client = _client(
        httpx.MockTransport(lambda r: httpx.Response(503, text="down")), sleeps, retries=2
    )
    with pytest.raises(LLMError, match="3 attempts"):
        client.complete(MESSAGES)
    assert sleeps == [1.0, 2.0]


def test_client_error_is_not_retried() -> None:
    sleeps: list[float] = []
    client = _client(httpx.MockTransport(lambda r: httpx.Response(401, text="bad key")), sleeps)
    with pytest.raises(LLMError, match="401"):
        client.complete(MESSAGES)
    assert sleeps == []


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, json={"choices": []}),
        httpx.Response(200, json={"choices": [{"message": {"content": "   "}}]}),
        httpx.Response(200, text="not json"),
    ],
)
def test_unusable_responses_raise(response: httpx.Response) -> None:
    with pytest.raises(LLMError):
        _client(httpx.MockTransport(lambda r: response), []).complete(MESSAGES)


def test_connection_errors_are_retried_then_raised() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    sleeps: list[float] = []
    with pytest.raises(LLMError, match="ConnectError"):
        _client(httpx.MockTransport(handler), sleeps, retries=1).complete(MESSAGES)
    assert len(sleeps) == 1


def test_empty_model_is_a_config_error() -> None:
    with pytest.raises(ConfigError, match=r"llm\.model"):
        OpenAICompatibleClient(LLMConfig(model=""))


def test_api_key_header_comes_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sekret")
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _ok()

    _client(httpx.MockTransport(handler), []).complete(MESSAGES)
    assert seen[0].headers["authorization"] == "Bearer sekret"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("<think>maybe [C9] applies</think>Answer [C1].", "Answer [C1]."),
        ("plain answer [C2]", "plain answer [C2]"),
        (
            "thinking about [C7]...\n</think>\nAnswer [C1].",
            "Answer [C1].",
        ),  # opening tag lives in the prompt template
        ("<think>a</think>x<think>b</think>y", "xy"),
        ("<THINK>loud</THINK>ok", "ok"),
        ("Answer [C1]. <think>cut off mid-thought", "Answer [C1]."),
        ("<think>only thoughts, never finished", ""),
    ],
)
def test_strip_reasoning(raw: str, expected: str) -> None:
    assert strip_reasoning(raw) == expected


def test_reasoning_is_removed_before_citations_are_parsed() -> None:
    reply = httpx.Response(
        200,
        json={
            "choices": [
                {
                    "message": {
                        "content": "<think>[C9] looks relevant</think>Governed by Texas [C1]."
                    },
                    "finish_reason": "stop",
                }
            ]
        },
    )
    result = _client(httpx.MockTransport(lambda r: reply), []).complete(MESSAGES)
    assert result.text == "Governed by Texas [C1]."


def test_truncated_output_is_an_error_not_an_answer() -> None:
    reply = httpx.Response(
        200,
        json={"choices": [{"message": {"content": "The term is two"}, "finish_reason": "length"}]},
    )
    with pytest.raises(LLMError, match="cut off"):
        _client(httpx.MockTransport(lambda r: reply), []).complete(MESSAGES)


def test_reasoning_only_output_is_an_error() -> None:
    reply = httpx.Response(
        200,
        json={"choices": [{"message": {"content": "<think>hmm</think>"}, "finish_reason": "stop"}]},
    )
    with pytest.raises(LLMError, match="only reasoning"):
        _client(httpx.MockTransport(lambda r: reply), []).complete(MESSAGES)


@pytest.mark.parametrize(
    ("base_url", "status", "unloads"),
    [
        ("http://127.0.0.1:11434/v1", 200, 3),
        ("http://localhost:1234/v1", 404, 1),  # not Ollama: asked once, then left alone
        ("https://llm.example.com/v1", 200, 0),  # somebody else's server is never touched
    ],
)
def test_a_local_model_is_unloaded_now_and_then_to_free_memory(
    base_url: str, status: int, unloads: int
) -> None:
    unloaded: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/generate":
            unloaded.append(json.loads(request.content))
            return httpx.Response(status, json={})
        return _ok()

    cfg = LLMConfig(base_url=base_url, model="m")
    client = OpenAICompatibleClient(cfg, transport=httpx.MockTransport(handler))
    assert all(client.complete(MESSAGES).text == "answer [C1]" for _ in range(3 * _UNLOAD_EVERY))
    assert unloaded == [{"model": "m", "keep_alive": 0}] * unloads


def test_a_failed_unload_does_not_fail_the_question() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/generate":
            raise httpx.ConnectError("gone")
        return _ok()

    cfg = LLMConfig(base_url="http://localhost:11434/v1", model="m")
    client = OpenAICompatibleClient(cfg, transport=httpx.MockTransport(handler))
    assert all(client.complete(MESSAGES).text == "answer [C1]" for _ in range(_UNLOAD_EVERY))


def test_windows_connects_by_number_so_that_no_time_is_lost() -> None:
    assert server_url("http://localhost:11434/v1/", "win32") == "http://127.0.0.1:11434/v1"
    assert server_url("http://localhost:11434/v1", "linux") == "http://localhost:11434/v1"
    assert server_url("https://api.example.com/v1", "win32") == "https://api.example.com/v1"
