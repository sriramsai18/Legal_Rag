"""LLM-judged metrics: faithfulness and answer relevancy (RAGAS-style definitions, in-repo).

* faithfulness     = supported claims / claims. The judge splits the answer into atomic claims,
                     then decides for each whether the retrieved context entails it.
* answer relevancy = mean cosine similarity between the question and N questions that the judge
                     generates from the answer (embedding similarity, as in RAGAS).

Reliability rules: temperature 0 (set in the judge client's config); replies are cached on disk by
(model, prompt) so reruns are reproducible and cheap; a reply that is not valid JSON of the
expected shape is retried once; anything still unusable becomes an *error*: it is excluded from
the mean and reported as lower coverage. A failed judge call is never counted as a pass.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from legalrag.errors import LLMError
from legalrag.generation.llm_client import ChatClient
from legalrag.retrieval.dense import Embedder

JUDGE_PROMPT_VERSION = "judge-v1"
_CITATION_RE = re.compile(r"\[\s*C\d+(?:\s*,\s*C\d+)*\s*\]")
_SYSTEM = "You are a strict, literal evaluator. Reply with a single JSON object and nothing else."


@dataclass
class JudgeScore:
    value: float | None
    error: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)


def strip_citations(text: str) -> str:
    return " ".join(_CITATION_RE.sub("", text).split())


def parse_json_object(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found")
    obj = json.loads(cleaned[start : end + 1])
    if not isinstance(obj, dict):
        raise ValueError("JSON root is not an object")
    return obj


class Judge:
    def __init__(
        self,
        client: ChatClient,
        embedder: Embedder,
        model_name: str,
        cache_path: Path | None = None,
        n_relevancy_questions: int = 3,
    ) -> None:
        self._client = client
        self._embedder = embedder
        self.model_name = model_name
        self._n_questions = n_relevancy_questions
        self._cache: dict[str, str] = {}
        self._cache_path = cache_path
        self.calls = 0
        self.cache_hits = 0
        if cache_path is not None and cache_path.exists():
            for line in cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self._cache[row["key"]] = row["text"]

    def _ask(self, messages: list[dict[str, str]]) -> str:
        key = hashlib.sha256(
            json.dumps([self.model_name, JUDGE_PROMPT_VERSION, messages], sort_keys=True).encode()
        ).hexdigest()
        if key in self._cache:
            self.cache_hits += 1
            return self._cache[key]
        text = self._client.complete(messages).text
        self.calls += 1
        self._cache[key] = text
        if self._cache_path is not None:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self._cache_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"key": key, "text": text}) + "\n")
        return text

    def _ask_json(self, prompt: str, validate: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
        """Ask for JSON; retry once with a correction; raise ValueError if still unusable."""
        base = [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": prompt}]
        messages = base
        last_error = "unknown"
        for _attempt in range(2):
            text = self._ask(messages)
            try:
                obj = parse_json_object(text)
                validate(obj)
                return obj
            except (ValueError, KeyError, TypeError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                messages = [
                    *base,
                    {"role": "assistant", "content": text},
                    {
                        "role": "user",
                        "content": "That was not valid JSON of the requested shape. "
                        "Reply again with ONLY the JSON object.",
                    },
                ]
        raise ValueError(last_error)

    # ------------------------------------------------------------------ metrics

    def faithfulness(self, answer: str, contexts: Sequence[str]) -> JudgeScore:
        answer_clean = strip_citations(answer)
        context = "\n\n".join(f"[{i}] {c}" for i, c in enumerate(contexts, start=1))

        def claims_ok(obj: dict[str, Any]) -> None:
            claims = obj["claims"]
            if not isinstance(claims, list) or not all(isinstance(c, str) for c in claims):
                raise ValueError("claims must be a list of strings")

        try:
            claims_obj = self._ask_json(
                "Break the ANSWER into atomic factual claims that can each be checked on their "
                "own. Resolve pronouns. Skip anything that is not a factual claim. Return "
                '{"claims": ["...", "..."]}.\n\nANSWER:\n' + answer_clean,
                claims_ok,
            )
            claims: list[str] = claims_obj["claims"]
            if not claims:
                return JudgeScore(None, "no_claims")
            listed = "\n".join(f"{i}. {c}" for i, c in enumerate(claims, start=1))

            def verdicts_ok(obj: dict[str, Any]) -> None:
                v = obj["verdicts"]
                if (
                    not isinstance(v, list)
                    or len(v) != len(claims)
                    or not all(isinstance(x, bool) for x in v)
                ):
                    raise ValueError(f"need exactly {len(claims)} boolean verdicts")

            verdict_obj = self._ask_json(
                "For each CLAIM decide whether it can be directly inferred from the CONTEXT alone "
                "(not from outside knowledge). Return "
                '{"verdicts": [true, false, ...]} with exactly one boolean per claim, in order.'
                f"\n\nCONTEXT:\n{context}\n\nCLAIMS:\n{listed}",
                verdicts_ok,
            )
        except ValueError as exc:
            return JudgeScore(None, f"unparseable: {exc}")
        except LLMError as exc:
            return JudgeScore(None, f"judge_call_failed: {exc}")
        verdicts: list[bool] = verdict_obj["verdicts"]
        return JudgeScore(
            sum(verdicts) / len(verdicts),
            None,
            {"n_claims": len(claims), "n_supported": sum(verdicts)},
        )

    def answer_relevancy(self, question: str, answer: str) -> JudgeScore:
        def questions_ok(obj: dict[str, Any]) -> None:
            qs = obj["questions"]
            if (
                not isinstance(qs, list)
                or not qs
                or not all(isinstance(q, str) and q.strip() for q in qs)
            ):
                raise ValueError("questions must be a non-empty list of strings")

        try:
            obj = self._ask_json(
                f"Write {self._n_questions} different questions to which the ANSWER is a direct "
                'and complete answer. Return {"questions": ["...", "..."]}.\n\nANSWER:\n'
                + strip_citations(answer),
                questions_ok,
            )
        except ValueError as exc:
            return JudgeScore(None, f"unparseable: {exc}")
        except LLMError as exc:
            return JudgeScore(None, f"judge_call_failed: {exc}")
        generated: list[str] = obj["questions"]
        original = self._embedder.encode_queries([question])[0]
        vectors = self._embedder.encode_queries(generated)
        similarity = float(np.mean(vectors @ original))
        return JudgeScore(similarity, None, {"n_generated": len(generated)})
