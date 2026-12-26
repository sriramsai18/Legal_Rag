"""The app's pages: what they may load, which contracts they may offer, what they may claim."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml

pytest.importorskip("langgraph")
pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from legalrag.about import GateResult, gate_result
from legalrag.api import create_app
from legalrag.config import load_settings
from legalrag.errors import ConfigError
from legalrag.eval.golden import load_golden
from legalrag.library import LibraryEntry, load_library
from legalrag.opening import UI_DIR, page_letters, write_opening
from legalrag.review import ReviewQueue
from legalrag.service import AskService, Tracer
from tests.conftest import MiniCorpus
from tests.test_api import QUESTION, governing_law_llm, make_client, make_parts, make_service
from tests.test_stage3 import JsonLLM

ROOT = Path(__file__).parent.parent
V2 = ROOT / "config" / "settings.v2.yaml"
TEXAS = LibraryEntry(doc_id="contract_texas", company="Lone Star", kind="Lease", year=2001, pages=1)
RESULT = GateResult(
    n=101, answerable=66, refusable=35, shown=41, right=27, risky=14, false_answers=3
)


def library_service(corpus: MiniCorpus, tmp_path: Path, library: list[LibraryEntry]) -> AskService:
    return AskService(
        make_parts(corpus, governing_law_llm()),
        corpus.settings.canonical_dir,
        ReviewQueue(tmp_path / "reviews.sqlite3"),
        Tracer(tmp_path / "traces"),
        library=library,
    )


def test_the_page_and_its_files_are_served(mini_corpus: MiniCorpus, tmp_path: Path) -> None:
    client = make_client(make_service(mini_corpus, tmp_path, governing_law_llm()), mini_corpus)
    page = client.get("/")
    assert page.status_code == 200 and "<title>Redletter</title>" in page.text
    policy = page.headers["content-security-policy"]
    assert "default-src 'none'" in policy and "unsafe" not in policy and "http" not in policy
    kinds = {
        "app.js": "text/javascript", "dom.js": "text/javascript", "splash.js": "text/javascript",
        "painter.js": "text/javascript",
        "app.css": "text/css", "icon.svg": "image/svg+xml", "letters.json": "application/json",
        "example.json": "application/json", "fonts/stix-two-text-400-normal.woff2": "font/woff2",
    }  # fmt: skip
    for name, kind in kinds.items():
        response = client.get(f"/ui/{name}")
        assert response.status_code == 200, name
        assert response.headers["content-type"].startswith(kind), name
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["cache-control"] == "no-cache"
    assert client.get("/ui/../api.py").status_code == 404
    assert client.get("/ui/%2e%2e/api.py").status_code == 404


def test_the_page_loads_nothing_from_elsewhere_and_has_no_inline_code() -> None:
    page = (UI_DIR / "index.html").read_text(encoding="utf-8")
    assert not re.search(r"<style|\sstyle=|\son\w+=|<script(?![^>]*\ssrc=)", page)
    for path in [*UI_DIR.glob("*.js"), *UI_DIR.glob("*.css"), UI_DIR / "index.html"]:
        assert not re.search(r"https?://|url\(\"?//", path.read_text(encoding="utf-8")), path.name
    for path in UI_DIR.glob("*.js"):  # one escaping template, no other way into the page
        text = path.read_text(encoding="utf-8")
        assert text.count("innerHTML") == (1 if path.name == "dom.js" else 0), path.name
        assert " style=" not in text and "insertAdjacentHTML" not in text, path.name
    css = (UI_DIR / "app.css").read_text(encoding="utf-8")
    for name in re.findall(r'url\("([^"]+)"\)', css):
        assert (UI_DIR / name).is_file(), name


def test_only_contracts_of_the_library_exist_for_the_app(
    mini_corpus: MiniCorpus, tmp_path: Path
) -> None:
    client = make_client(library_service(mini_corpus, tmp_path, [TEXAS]), mini_corpus)
    assert client.get("/contracts").json() == [TEXAS.model_dump()]
    hidden = "contract_ohio"
    for path in (
        f"/contracts/{hidden}",
        f"/contracts/{hidden}/pdf",
        f"/contracts/{hidden}/pages/1.png",
    ):
        assert client.get(path).status_code == 404
    ask = {"question": QUESTION, "doc_ids": ["contract_texas", hidden]}
    assert client.post("/ask", json=ask).status_code == 404
    assert client.post("/ask", json={**ask, "doc_ids": ["contract_texas"]}).status_code == 200
    unknown = TEXAS.model_copy(update={"doc_id": "gone"})
    with pytest.raises(ConfigError, match="not indexed: gone"):
        library_service(mini_corpus, tmp_path, [unknown])


def test_without_a_library_every_indexed_contract_is_offered(
    mini_corpus: MiniCorpus, tmp_path: Path
) -> None:
    client = make_client(make_service(mini_corpus, tmp_path, governing_law_llm()), mini_corpus)
    rows = client.get("/contracts").json()
    assert [r["doc_id"] for r in rows] == ["contract_ohio", "contract_texas"]
    assert all(r["pages"] >= 1 and r["company"] for r in rows)


def test_the_library_holds_no_gate_or_test_contract() -> None:
    """The final test counts only if nobody has asked about its contracts before."""
    settings = load_settings(V2)
    assert settings.serve.library is not None
    offered = {e.doc_id for e in load_library(ROOT / settings.serve.library)}
    questions = load_golden(ROOT / settings.eval.golden_path).questions
    split_of: dict[str, set[str]] = {}
    for q in questions:
        for doc_id in q.doc_ids:
            split_of.setdefault(doc_id, set()).add(q.split)
    assert len(offered) == 40
    assert {d: split_of.get(d) for d in offered if split_of.get(d) != {"dev"}} == {}


@pytest.mark.parametrize("text", ["contracts: 3", "[]", "contracts:\n- doc_id: a"])
def test_a_broken_library_is_reported(tmp_path: Path, text: str) -> None:
    path = tmp_path / "library.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError):
        load_library(path)
    with pytest.raises(ConfigError, match="not found"):
        load_library(tmp_path / "none.yaml")
    row = TEXAS.model_dump()
    path.write_text(yaml.safe_dump({"contracts": [row, row]}), encoding="utf-8")
    with pytest.raises(ConfigError, match="twice"):
        load_library(path)


def test_status_and_about(mini_corpus: MiniCorpus, tmp_path: Path) -> None:
    service = make_service(mini_corpus, tmp_path, governing_law_llm())
    app = create_app(
        service, {}, model="small:3b", model_state=lambda: "not_running", result=RESULT
    )
    client = TestClient(app, base_url="http://localhost")
    assert client.get("/status").json() == {"state": "not_running", "model": "small:3b"}
    assert client.get("/about").json() == {
        "model": "small:3b", "result": RESULT.model_dump(), "warns": False,
    }  # fmt: skip
    plain = make_client(service, mini_corpus)
    assert plain.get("/about").json()["result"] is None


def test_test_results_are_shown_only_for_the_measured_settings(tmp_path: Path) -> None:
    promoted = ROOT / "config" / "promoted.yaml"
    ledger = ROOT / "reports" / "experiments" / "gate.jsonl"
    settings = load_settings(V2)
    settings.llm.model = "qwen2.5:3b"
    found = gate_result(settings, promoted, ledger)
    last = yaml.safe_load(promoted.read_text(encoding="utf-8"))["promoted"][-1]
    row = next(
        r
        for r in map(json.loads, ledger.read_text(encoding="utf-8").splitlines())
        if r["key"] == last["gate_key"]
    )
    assert found is not None and row["verdict"] == "PASS"
    assert (found.n, found.right, found.risky) == tuple(
        row["result"][k] for k in ("n", "right", "risky")
    )

    other = settings.model_copy(deep=True)
    other.rerank.blend = not other.rerank.blend
    assert gate_result(other, promoted, ledger) is None
    other = settings.model_copy(deep=True)
    other.llm.model = "another:1b"
    assert gate_result(other, promoted, ledger) is None
    assert gate_result(settings, promoted, tmp_path / "none.jsonl") is None


def test_the_opening_is_made_from_a_real_answer(mini_corpus: MiniCorpus, tmp_path: Path) -> None:
    text = next(c.text for c in mini_corpus.chunks if "Texas" in c.text and "govern" in c.text)
    quote = next(s for s in " ".join(text.split()).split(". ") if "State of Texas" in s)
    llm = JsonLLM(lambda _user: [(quote, r"State\s+of\s+Texas")])
    service = make_service(mini_corpus, tmp_path, llm)
    pdf = next(Path(str(e.pdf)) for e in mini_corpus.entries if e.doc_id == "contract_texas")
    count = write_opening(service, pdf, "contract_texas", QUESTION, tmp_path)
    example = json.loads((tmp_path / "example.json").read_text(encoding="utf-8"))
    letters = json.loads((tmp_path / "letters.json").read_text(encoding="utf-8"))
    assert example["reply"]["status"] == "answered" and count == len(letters["chars"]) > 100
    quoted = "".join(c[0] for c in letters["chars"] if c[3])
    assert "".join(quote.split()).rstrip(".") in quoted
    statement = service.ask(QUESTION, ["contract_texas"]).statements[0]
    assert page_letters(pdf, statement) == letters

    nothing = make_service(mini_corpus, tmp_path, JsonLLM(lambda _user: []))
    with pytest.raises(ConfigError, match="no quoted answer"):
        write_opening(nothing, pdf, "contract_texas", QUESTION, tmp_path)


def test_the_shipped_opening_fits_together() -> None:
    example = json.loads((UI_DIR / "example.json").read_text(encoding="utf-8"))
    letters = json.loads((UI_DIR / "letters.json").read_text(encoding="utf-8"))
    (statement,) = example["reply"]["statements"]
    offered = {e.doc_id for e in load_library(ROOT / "config" / "library.yaml")}
    assert example["doc_ids"] == [statement["doc_id"]] and set(example["doc_ids"]) <= offered
    assert statement["exact_quote"] and statement["evidence"][0]["page_start"] == letters["page"]
    quoted = "".join(c[0] for c in letters["chars"] if c[3])
    assert quoted == "".join(statement["text"].split())
