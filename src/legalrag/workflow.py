"""The verified pipeline as a LangGraph workflow (Stage 6).

    lookup --hit-> END
    lookup --miss-> retrieve -> draft -> check --accepted-------------> compose
                                         check --nothing--> look_again -> compose   (at most once)
    compose --answered-> remember -> END, or -> escalate if it carries a warning
    compose --withheld-> escalate -> END

The nodes call the same functions as ``answer_verified``, which the evaluation measures, so the
served answers are the measured ones. A failure in any node raises: nothing unchecked gets out.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypedDict

import langsmith
from langgraph.graph import END, START, StateGraph

from legalrag.cache.semantic import SemanticCache
from legalrag.generation.answer import AnswerResult
from legalrag.generation.cite import build_context
from legalrag.generation.llm_client import StructuredClient
from legalrag.generation.verified import (
    Draft,
    Stage3,
    check_statements,
    compose_answer,
    find_evidence,
    look_again,
    unanswered,
    write_draft,
)
from legalrag.retrieval.hybrid import HybridRetriever
from legalrag.schemas import ContextItem


class AskState(TypedDict, total=False):
    question: str
    doc_ids: list[str]
    context: list[ContextItem]
    draft: Draft
    result: AnswerResult
    review_id: int | None
    timings_ms: dict[str, float]


@dataclass(frozen=True)
class Parts:
    """Everything the nodes need; built once and kept in memory."""

    retriever: HybridRetriever
    llm: StructuredClient
    stage3: Stage3
    titles: dict[str, str]
    top_k: int
    cache: SemanticCache | None = None
    escalate: Callable[[AnswerResult], int | None] | None = None  # returns the review id


def build_workflow(parts: Parts) -> Any:
    def timed(
        name: str, step: Callable[[AskState], dict[str, Any]]
    ) -> Callable[[AskState], dict[str, Any]]:
        def node(state: AskState) -> dict[str, Any]:
            started = time.perf_counter()
            update = step(state)
            spent = (time.perf_counter() - started) * 1000.0
            return {**update, "timings_ms": {**state.get("timings_ms", {}), name: spent}}

        return node

    def lookup(state: AskState) -> dict[str, Any]:
        hit = parts.cache.lookup(state["question"], state["doc_ids"]) if parts.cache else None
        if hit is None:
            return {}
        hit.result.cached_from = hit.question
        return {"result": hit.result}

    def retrieve(state: AskState) -> dict[str, Any]:
        found = find_evidence(
            state["question"], state["doc_ids"], parts.retriever, parts.llm, parts.stage3,
            parts.top_k,
        )  # fmt: skip
        return {"context": build_context(found)}

    def draft(state: AskState) -> dict[str, Any]:
        written = write_draft(
            state["question"], state["doc_ids"], state["context"], parts.llm, parts.titles,
            parts.stage3,
        )  # fmt: skip
        return {"draft": written}

    def check(state: AskState) -> dict[str, Any]:
        check_statements(
            state["question"], state["draft"].statements, state["context"], parts.stage3, parts.llm
        )
        return {"draft": state["draft"]}

    def second_look(state: AskState) -> dict[str, Any]:
        context = look_again(
            state["question"], state["doc_ids"], state["context"], state["draft"],
            parts.retriever, parts.llm, parts.titles, parts.stage3, parts.top_k,
        )  # fmt: skip
        return {"context": context, "draft": state["draft"]}

    def compose(state: AskState) -> dict[str, Any]:
        spent = state.get("timings_ms", {})
        latency = {
            "retrieve": spent.get("retrieve", 0.0),
            "generate": state["draft"].latency_ms,
            "verify": spent.get("check", 0.0),
            "second_look": spent.get("look_again", 0.0),
        }
        result = compose_answer(
            state["question"], state["doc_ids"], state["context"], state["draft"], parts.titles,
            parts.stage3, latency,
        )  # fmt: skip
        return {"result": result}

    def remember(state: AskState) -> dict[str, Any]:
        if parts.cache:
            parts.cache.store(state["question"], state["doc_ids"], state["result"])
        return {}

    def escalate(state: AskState) -> dict[str, Any]:
        return {"review_id": parts.escalate(state["result"]) if parts.escalate else None}

    def after_lookup(state: AskState) -> Literal["done", "retrieve"]:
        return "done" if "result" in state else "retrieve"

    def after_check(state: AskState) -> Literal["look_again", "compose"]:
        again = parts.stage3.answer.second_look and unanswered(state["draft"], state["doc_ids"])
        return "look_again" if again else "compose"

    def after_compose(state: AskState) -> Literal["remember", "escalate"]:
        return "remember" if state["result"].status == "ok" else "escalate"

    def after_remember(state: AskState) -> Literal["done", "escalate"]:
        doubted = any(s.kept and s.doubted for s in state["result"].statements)
        return "escalate" if doubted else "done"

    graph: Any = StateGraph(AskState)
    for name, step in (
        ("lookup", lookup), ("retrieve", retrieve), ("draft", draft), ("check", check),
        ("look_again", second_look),
        ("compose", compose), ("remember", remember), ("escalate", escalate),
    ):  # fmt: skip
        graph.add_node(name, timed(name, step))
    graph.add_edge(START, "lookup")
    graph.add_conditional_edges("lookup", after_lookup, {"done": END, "retrieve": "retrieve"})
    graph.add_edge("retrieve", "draft")
    graph.add_edge("draft", "check")
    graph.add_conditional_edges(
        "check", after_check, {"look_again": "look_again", "compose": "compose"}
    )
    graph.add_edge("look_again", "compose")
    graph.add_conditional_edges(
        "compose", after_compose, {"remember": "remember", "escalate": "escalate"}
    )
    graph.add_conditional_edges("remember", after_remember, {"done": END, "escalate": "escalate"})
    graph.add_edge("escalate", END)
    return graph.compile()


def run_workflow(workflow: Any, question: str, doc_ids: Sequence[str]) -> AskState:
    # LangChain sends every step to its cloud if LANGSMITH_TRACING happens to be set on the machine.
    # Contract text must not leave it, so that is switched off here, whatever the environment says.
    with langsmith.tracing_context(enabled=False):
        state: AskState = workflow.invoke(
            {"question": question, "doc_ids": list(dict.fromkeys(doc_ids)), "timings_ms": {}}
        )
    return state
