"""Workflow, service and HTTP API with test doubles for the models."""

from __future__ import annotations

import dataclasses
import json
import re
import threading
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("langgraph")
pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from legalrag.api import create_app
from legalrag.cache.semantic import SemanticCache
from legalrag.config import AnswerConfig, CacheConfig, VerifierConfig
from legalrag.errors import LLMError
from legalrag.generation.verified import answer_verified
from legalrag.review import ReviewQueue
from legalrag.service import AskService, BusyError, Tracer
from legalrag.workflow import Parts, build_workflow, run_workflow
from tests.conftest import MiniCorpus
from tests.test_stage3 import TITLES, JsonLLM, law_of, stage3

QUESTION = "Which law governs this agreement?"
LAW_CLAUSE = r"laws\s+of\s+the\s+State\s+of"


def governing_law_llm(irrelevant: str | None = None) -> JsonLLM:
    return JsonLLM(
        lambda user: [(f"The law of {law_of(user)} governs", LAW_CLAUSE)], irrelevant=irrelevant
    )


def make_parts(corpus: MiniCorpus, llm: Any, cache: SemanticCache | None = None) -> Parts:
    return Parts(corpus.retriever, llm, stage3(), TITLES, top_k=3, cache=cache)


def make_service(
    corpus: MiniCorpus, tmp_path: Path, llm: Any, cached: bool = False, wait: float = 5.0
) -> AskService:
    cache = (
        SemanticCache(tmp_path / "answers.sqlite3", corpus.embedder, "f", CacheConfig())
        if cached
        else None
    )
    return AskService(
        make_parts(corpus, llm, cache),
        corpus.settings.canonical_dir,
        ReviewQueue(tmp_path / "reviews.sqlite3"),
        Tracer(tmp_path / "traces"),
        config_id="test",
        max_wait_s=wait,
    )


def make_client(service: AskService, corpus: MiniCorpus) -> TestClient:
    pdfs = {e.doc_id: Path(str(e.pdf)) for e in corpus.entries}
    return TestClient(create_app(service, pdfs), base_url="http://localhost")


def traces(tmp_path: Path) -> list[dict[str, Any]]:
    lines = [x for f in (tmp_path / "traces").glob("*.jsonl") for x in f.read_text().splitlines()]
    return [json.loads(x) for x in lines]


@pytest.mark.parametrize("irrelevant", [None, "law"])
@pytest.mark.parametrize("docs", [["contract_texas"], ["contract_texas", "contract_ohio"]])
def test_the_workflow_gives_the_evaluated_answer(
    mini_corpus: MiniCorpus, docs: list[str], irrelevant: str | None
) -> None:
    llm = governing_law_llm(irrelevant)
    parts = make_parts(mini_corpus, llm)
    direct = answer_verified(QUESTION, docs, parts.retriever, llm, TITLES, parts.stage3, 3)
    served = run_workflow(build_workflow(parts), QUESTION, docs)["result"]
    skip = {"latency_ms"}
    assert served.model_dump(exclude=skip) == direct.model_dump(exclude=skip)
    assert (served.status == "ok") is (irrelevant is None)


@pytest.mark.parametrize("docs", [["contract_texas"], ["contract_texas", "contract_ohio"]])
def test_a_second_look_uses_other_excerpts_and_runs_once(
    mini_corpus: MiniCorpus, docs: list[str]
) -> None:
    """The first excerpts hold nothing; the next ones do, and they pass the same checks."""
    base = make_parts(mini_corpus, JsonLLM(lambda _user: []))
    top_k = 1
    question = "Which fees are due?"
    order = {
        d: [
            h.chunk.text
            for h in answer_verified(
                question, [d], base.retriever, base.llm, TITLES, base.stage3, 2
            ).retrieved
        ]
        for d in docs
    }

    def reply(user: str) -> list[tuple[str, str]]:
        for texts in order.values():
            if texts[1] in user:
                return [(texts[1], re.escape(texts[1]))]
        return []

    outcomes = []
    for again in (False, True):
        llm = JsonLLM(reply)
        checks = dataclasses.replace(base.stage3, answer=AnswerConfig(second_look=again))
        parts = Parts(base.retriever, llm, checks, TITLES, top_k)
        direct = answer_verified(question, docs, parts.retriever, llm, TITLES, checks, top_k)
        drafts = len(llm.prompts)
        served = run_workflow(build_workflow(parts), question, docs)["result"]
        skip = {"latency_ms"}
        assert served.model_dump(exclude=skip) == direct.model_dump(exclude=skip)
        assert drafts == len(docs) * (2 if again else 1)
        assert len({r.chunk.chunk_id for r in direct.retrieved}) == len(direct.retrieved)
        outcomes.append(direct.status)
    assert outcomes == ["abstained", "ok"]


@pytest.mark.parametrize("probability", [0.9, 0.1])
def test_an_answer_with_a_warning_is_shown_marked_and_queued(
    mini_corpus: MiniCorpus, tmp_path: Path, probability: float
) -> None:
    class Judge:
        name = "judge"

        def score(self, _query: str, texts: Any) -> list[float]:
            return [probability] * len(texts)

    parts = make_parts(
        mini_corpus,
        governing_law_llm(),
        SemanticCache(tmp_path / "a.sqlite3", mini_corpus.embedder, "f", CacheConfig()),
    )
    verify = VerifierConfig(judge_model="m", judge_min=0.5, judge_warns=True)
    checks = dataclasses.replace(parts.stage3, verify=verify, judge=Judge())
    service = AskService(
        dataclasses.replace(parts, stage3=checks), mini_corpus.settings.canonical_dir,
        ReviewQueue(tmp_path / "reviews.sqlite3"), Tracer(tmp_path / "traces"),
    )  # fmt: skip
    client = make_client(service, mini_corpus)
    ask = {"question": QUESTION, "doc_ids": ["contract_texas"]}
    first, again = (client.post("/ask", json=ask).json() for _ in range(2))
    doubted = probability < 0.5
    for body in (first, again):  # the warning survives the cache
        assert body["status"] == "answered"
        assert [s["unsure"] for s in body["statements"]] == [doubted]
    assert again["cached"] and again["review_id"] is None
    queue = client.get("/reviews").json()
    assert [(r["reason"], r["times_asked"]) for r in queue] == (
        [("shown_with_a_warning", 1)] if doubted else []
    )
    assert first["review_id"] == (queue[0]["id"] if doubted else None)
    assert [t["doubted"] for t in traces(tmp_path)] == [int(doubted)] * 2
    if doubted:
        done = client.post(f"/reviews/{first['review_id']}", json={"decision": "answer_right"})
        assert done.status_code == 200 and client.get("/reviews").json() == []


def test_an_answer_shows_where_its_words_stand(mini_corpus: MiniCorpus, tmp_path: Path) -> None:
    text = next(c.text for c in mini_corpus.chunks if "Texas" in c.text and "govern" in c.text)
    quote = next(s for s in " ".join(text.split()).split(". ") if "State of Texas" in s)
    llm = JsonLLM(lambda _user: [(quote, r"State\s+of\s+Texas")])
    client = make_client(make_service(mini_corpus, tmp_path, llm), mini_corpus)
    body = client.post("/ask", json={"question": QUESTION, "doc_ids": ["contract_texas"]}).json()
    assert body["status"] == "answered" and not body["cached"]
    (statement,) = body["statements"]
    assert statement["exact_quote"] is True
    (evidence,) = statement["evidence"]
    doc = next(d for d in mini_corpus.docs if d.doc_id == "contract_texas")
    shown = " ".join(doc.text[evidence["char_start"] : evidence["char_end"]].split())
    assert shown.rstrip(".") == quote.rstrip(".")
    page = client.get("/contracts/contract_texas").json()["pages"][evidence["page_start"] - 1]
    assert evidence["boxes"]
    for box in evidence["boxes"]:
        assert 0 <= box["x0"] < box["x1"] <= page["width"]
        assert 0 <= box["y0"] < box["y1"] <= page["height"]


def test_near_misses_go_to_a_person_and_nothing_is_shown(
    mini_corpus: MiniCorpus, tmp_path: Path
) -> None:
    service = make_service(mini_corpus, tmp_path, governing_law_llm("law"))
    client = make_client(service, mini_corpus)
    ask = {"question": QUESTION, "doc_ids": ["contract_texas"]}
    first, again = (client.post("/ask", json=ask).json() for _ in range(2))
    assert first["status"] == "not_answered" and first["statements"] == []
    assert first["review_id"] == again["review_id"] is not None
    (item,) = client.get("/reviews").json()
    assert item["times_asked"] == 2 and item["reason"] == "no_statement_answers_the_question"
    decision = {"decision": "correctly_refused", "note": "fine"}
    assert client.post(f"/reviews/{item['id']}", json=decision).json() == {"saved": True}
    assert client.post(f"/reviews/{item['id']}", json=decision).status_code == 404
    assert client.get("/reviews").json() == []
    assert len(client.get("/reviews", params={"open_only": False}).json()) == 1


def test_off_topic_questions_are_refused_without_a_review(
    mini_corpus: MiniCorpus, tmp_path: Path
) -> None:
    client = make_client(
        make_service(mini_corpus, tmp_path, JsonLLM(lambda _user: [])), mini_corpus
    )
    ask = {"question": "How do I boil an egg?", "doc_ids": ["contract_texas"]}
    body = client.post("/ask", json=ask).json()
    assert body["status"] == "not_answered" and body["review_id"] is None
    assert body["message"].startswith("Insufficient evidence")


def test_repeated_questions_come_from_the_cache(mini_corpus: MiniCorpus, tmp_path: Path) -> None:
    llm = governing_law_llm()
    service = make_service(mini_corpus, tmp_path, llm, cached=True)
    first = service.ask(QUESTION, ["contract_texas"])
    calls = len(llm.prompts)
    second = service.ask(f"  {QUESTION} ", ["contract_texas"])
    assert (first.cached, second.cached) == (False, True)
    assert second.statements == first.statements and len(llm.prompts) == calls
    assert not service.ask(QUESTION, ["contract_ohio"]).cached


def test_a_model_failure_is_never_an_answer(mini_corpus: MiniCorpus, tmp_path: Path) -> None:
    class Broken(JsonLLM):
        def complete_json(self, messages: Any, schema: Any) -> Any:
            raise LLMError("secret internal detail")

    service = make_service(mini_corpus, tmp_path, Broken(lambda _user: []))
    client = make_client(service, mini_corpus)
    ask = {"question": QUESTION, "doc_ids": ["contract_texas"]}
    for _ in range(2):  # the lock is released after a failure
        response = client.post("/ask", json=ask)
        assert response.status_code == 503 and "secret" not in response.text
    assert [t["status"] for t in traces(tmp_path)] == ["error", "error"]


def test_only_one_question_at_a_time(mini_corpus: MiniCorpus, tmp_path: Path) -> None:
    entered, release = threading.Event(), threading.Event()

    def reply(user: str) -> list[tuple[str, str]]:
        entered.set()
        assert release.wait(10)
        return [(f"The law of {law_of(user)} governs", LAW_CLAUSE)]

    service = make_service(mini_corpus, tmp_path, JsonLLM(reply), wait=0.05)
    worker = threading.Thread(target=service.ask, args=(QUESTION, ["contract_texas"]))
    worker.start()
    assert entered.wait(10)
    with pytest.raises(BusyError):
        service.ask(QUESTION, ["contract_ohio"])
    release.set()
    worker.join(10)
    assert [t["status"] for t in traces(tmp_path)] == ["busy", "answered"]


@pytest.mark.parametrize(
    ("body", "code"),
    [
        ({"question": QUESTION, "doc_ids": []}, 422),
        ({"question": QUESTION}, 422),
        ({"question": "", "doc_ids": ["contract_texas"]}, 422),
        ({"question": "x" * 501, "doc_ids": ["contract_texas"]}, 422),
        ({"question": QUESTION, "doc_ids": ["contract_texas"] * 5}, 422),
        ({"question": QUESTION, "doc_ids": ["../../secrets"]}, 404),
    ],
)
def test_bad_requests_are_refused(
    mini_corpus: MiniCorpus, tmp_path: Path, body: dict[str, Any], code: int
) -> None:
    client = make_client(make_service(mini_corpus, tmp_path, governing_law_llm()), mini_corpus)
    assert client.post("/ask", json=body).status_code == code


def test_contract_files_and_host_check(mini_corpus: MiniCorpus, tmp_path: Path) -> None:
    service = make_service(mini_corpus, tmp_path, governing_law_llm())
    client = make_client(service, mini_corpus)
    assert client.get("/health").json() == {"status": "ok", "contracts": 2}
    assert [c["doc_id"] for c in client.get("/contracts").json()] == [
        "contract_ohio", "contract_texas",
    ]  # fmt: skip
    assert client.get("/contracts/contract_ohio/pdf").content[:4] == b"%PDF"
    assert client.get("/contracts/contract_ohio/pages/1.png").content[1:4] == b"PNG"
    assert client.get("/contracts/contract_ohio/pages/999.png").status_code == 404
    assert client.get("/contracts/nope/pdf").status_code == 404
    assert client.get("/health", headers={"host": "evil.example"}).status_code == 400


def test_nothing_is_sent_to_langsmith(
    mini_corpus: MiniCorpus, monkeypatch: pytest.MonkeyPatch
) -> None:
    import langsmith.utils

    for name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
        monkeypatch.setenv(name, "true")
    langsmith.utils.get_env_var.cache_clear()  # type: ignore[attr-defined]
    seen: list[object] = []

    def reply(user: str) -> list[tuple[str, str]]:
        seen.append(langsmith.utils.tracing_is_enabled())
        return [(f"The law of {law_of(user)} governs", LAW_CLAUSE)]

    assert langsmith.utils.tracing_is_enabled()  # the environment does ask for it
    run_workflow(
        build_workflow(make_parts(mini_corpus, JsonLLM(reply))), QUESTION, ["contract_texas"]
    )
    assert seen == [False]
    monkeypatch.undo()
    langsmith.utils.get_env_var.cache_clear()  # type: ignore[attr-defined]


def test_traces_hold_no_question_or_contract_text(mini_corpus: MiniCorpus, tmp_path: Path) -> None:
    make_service(mini_corpus, tmp_path, governing_law_llm()).ask(QUESTION, ["contract_texas"])
    (row,) = traces(tmp_path)
    assert {"retrieve", "draft", "check", "compose"} <= set(row["steps_ms"])
    text = json.dumps(row)
    assert "governs" not in text and "Texas" not in text and row["kept"] == 1
