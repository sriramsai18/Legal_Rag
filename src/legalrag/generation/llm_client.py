"""Minimal OpenAI-compatible chat client (works with hosted free tiers and local servers)."""

from __future__ import annotations

import os
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import httpx

from legalrag.config import LLMConfig
from legalrag.errors import ConfigError, LLMError

_RETRY_STATUS = frozenset({408, 429, 500, 502, 503, 504})
# Ollama keeps old prompts in main memory, up to 8 GB. On a 16 GB laptop everything else starves
# and calls start to time out, so a local model is unloaded now and then. Reloading takes seconds.
_UNLOAD_EVERY = 40
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "host.docker.internal"})
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def server_url(base_url: str, platform: str = sys.platform) -> str:
    """The address to connect to. On Windows, "localhost" costs 2 seconds per new connection.

    Windows tries IPv6 first and waits, while Ollama listens on IPv4. The setting itself stays as
    it is, because it is part of the key of every recorded result.
    """
    url = httpx.URL(base_url)
    if platform == "win32" and url.host == "localhost":
        url = url.copy_with(host="127.0.0.1")
    return str(url).rstrip("/")


def strip_reasoning(text: str) -> str:
    """Remove chain-of-thought emitted by reasoning models (e.g. deepseek-r1) from the answer.

    Handles complete ``<think>...</think>`` blocks, a lone closing tag (the opening one is often
    part of the prompt template) and an unterminated block (output cut off mid-thought).
    """
    cleaned = _THINK_BLOCK_RE.sub("", text)
    lowered = cleaned.lower()
    if "</think>" in lowered:
        cleaned = cleaned[lowered.rindex("</think>") + len("</think>") :]
        lowered = cleaned.lower()
    if "<think>" in lowered:
        cleaned = cleaned[: lowered.index("<think>")]
    return cleaned.strip()


@dataclass(frozen=True)
class LLMResult:
    text: str
    model: str
    prompt_tokens: int | None
    completion_tokens: int | None
    latency_ms: float


class ChatClient(Protocol):
    def complete(self, messages: list[dict[str, str]]) -> LLMResult: ...


@runtime_checkable
class StructuredClient(Protocol):
    """A client whose server can constrain the reply to a JSON schema."""

    def complete_json(
        self, messages: list[dict[str, str]], schema: dict[str, Any]
    ) -> LLMResult: ...


class OpenAICompatibleClient:
    def __init__(
        self,
        cfg: LLMConfig,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not cfg.model:
            raise ConfigError(
                "llm.model is empty. Set it in config/settings.yaml or via LLM_MODEL "
                "(and LLM_BASE_URL for your endpoint)."
            )
        self._cfg = cfg
        self._sleep = sleep
        self._calls = 0
        self._can_unload = httpx.URL(cfg.base_url).host in _LOCAL_HOSTS
        headers = {"Content-Type": "application/json"}
        key = os.environ.get(cfg.api_key_env, "").strip()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        self._client = httpx.Client(
            base_url=server_url(cfg.base_url),
            headers=headers,
            timeout=cfg.timeout_s,
            transport=transport,
        )

    def _delay(self, attempt: int, response: httpx.Response | None) -> float:
        if response is not None:
            retry_after = response.headers.get("retry-after", "")
            if retry_after.replace(".", "", 1).isdigit():
                return min(float(retry_after), 60.0)
        return float(min(2**attempt, 30))

    def complete(self, messages: list[dict[str, str]]) -> LLMResult:
        return self._send(messages, {})

    def complete_json(self, messages: list[dict[str, str]], schema: dict[str, Any]) -> LLMResult:
        """OpenAI ``response_format`` JSON-schema mode (supported by Ollama and LM Studio)."""
        json_schema = {"name": "answer", "strict": True, "schema": schema}
        return self._send(
            messages, {"response_format": {"type": "json_schema", "json_schema": json_schema}}
        )

    def _free_memory(self) -> None:
        """Now and then, drop the model and its prompt cache. Never fails a question."""
        self._calls += 1
        if not self._can_unload or self._calls % _UNLOAD_EVERY:
            return
        root = server_url(self._cfg.base_url).removesuffix("/v1")
        try:
            reply = self._client.post(
                f"{root}/api/generate", json={"model": self._cfg.model, "keep_alive": 0}
            )
            self._can_unload = reply.status_code == 200  # another server: do not ask again
        except httpx.TransportError:
            pass

    def _send(self, messages: list[dict[str, str]], extra: dict[str, Any]) -> LLMResult:
        payload = {
            **extra,
            "model": self._cfg.model,
            "messages": messages,
            "temperature": self._cfg.temperature,
            "max_tokens": self._cfg.max_tokens,
        }
        self._free_memory()
        last_error = "unknown error"
        for attempt in range(self._cfg.max_retries + 1):
            started = time.perf_counter()
            response: httpx.Response | None = None
            try:
                response = self._client.post("/chat/completions", json=payload)
            except httpx.TransportError as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            else:
                if response.status_code in _RETRY_STATUS:
                    last_error = f"HTTP {response.status_code}: {response.text[:200]}"
                elif response.status_code >= 400:
                    raise LLMError(f"HTTP {response.status_code}: {response.text[:300]}")
                else:
                    return self._parse(response, (time.perf_counter() - started) * 1000.0)
            if attempt < self._cfg.max_retries:
                self._sleep(self._delay(attempt, response))
        raise LLMError(
            f"generation failed after {self._cfg.max_retries + 1} attempts: {last_error}"
        )

    def _parse(self, response: httpx.Response, latency_ms: float) -> LLMResult:
        try:
            body: dict[str, Any] = response.json()
            choice = body["choices"][0]
            raw_text = choice["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"unexpected response shape: {response.text[:200]}") from exc
        if not isinstance(raw_text, str) or not raw_text.strip():
            raise LLMError("endpoint returned empty content")
        if choice.get("finish_reason") == "length":
            raise LLMError(
                "output was cut off (finish_reason=length); a truncated answer cannot be "
                "verified. Raise llm.max_tokens (reasoning models need a large budget)."
            )
        text = strip_reasoning(raw_text)
        if not text:
            raise LLMError("model output contained only reasoning and no answer")
        usage = body.get("usage") or {}
        return LLMResult(
            text=text,
            model=str(body.get("model", self._cfg.model)),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            latency_ms=latency_ms,
        )
