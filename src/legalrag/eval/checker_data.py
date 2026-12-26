"""Training data for the clause checker: "does this clause answer this question?"

CUAD labels 510 contracts. Those that have nothing to do with a golden set go through the same PDF
extraction and chunking as in the product, and every label becomes (question, passage, 1 or 0) rows
for two small models:

* ``rerank`` - passages are whole chunks: which ones belong in the top 5?
* ``judge``  - passages are single statements: may this one be shown as an answer?

No contract, company or near copy of a contract in a golden set is used, and the question wordings
come from training/questions.yaml, which shares none with the golden sets.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import random
import re
import tempfile
import zipfile
from collections import Counter
from collections.abc import Collection, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

from legalrag.config import AlignConfig, ChunkConfig
from legalrag.eval.build_gate2 import EXTRA_ABSENCE, MAX_PDF_TEXT_RATIO
from legalrag.eval.build_golden import ABSENCE_PATTERNS, _company, _squash
from legalrag.eval.build_golden_v2 import MIN_PDF_TEXT_RATIO, absence_patterns
from legalrag.eval.similar import near_copies
from legalrag.ingest.align_cuad import CuadContract, align_contract, chunk_hits_gold
from legalrag.ingest.canonical import slugify_title
from legalrag.ingest.chunker import chunk_document
from legalrag.ingest.pdf_extract import extract_pdf
from legalrag.retrieval.bm25 import BM25Index
from legalrag.retrieval.rerank import rerank_text
from legalrag.verify.quotes import without_number

Part = Literal["train", "check"]
Row = dict[str, Any]  # q, p, y, kind, topic, doc, and for ranking rows of the check part: group
TASKS = ("rerank", "judge")
MIN_CHARS, MAX_CHARS = 3_000, 250_000
MIN_STATEMENT, MAX_STATEMENT = 40, 1200
SHORT_SPAN = 60  # a date or a name alone is no statement: use its sentence
NEIGHBOUR = 300  # characters
COMPARE_SHARE = 0.12  # rows that use a comparison question
RANK_POOL = 40  # candidates per question when the ranking is measured
_SENTENCE_RE = re.compile(r"(?<=[.;:?!])\s+(?=[A-Z(\"\u201c'\u20180-9])|\n\s*\n")


@dataclass(frozen=True)
class Topic:
    name: str
    phrase: str
    train: tuple[str, ...] = ()
    narrow: tuple[str, ...] = ()
    check: tuple[str, ...] = ()
    heading: str | None = None  # known by its section heading instead of a CUAD label
    words: str | None = None
    unseen: bool = False  # never trained on

    def maybe(self, text: str) -> bool:
        """Could this unlabelled text be about the topic after all?"""
        patterns = [self.words] if self.words else []
        if self.name in ABSENCE_PATTERNS and not self.heading:
            extra = EXTRA_ABSENCE.get(self.name)
            patterns = [*absence_patterns(self.name), *([extra] if extra else [])]
        return any(re.search(p, text, re.IGNORECASE) for p in patterns if p)


@dataclass(frozen=True)
class Wordings:
    topics: tuple[Topic, ...]
    compare: dict[str, list[str]]
    broad: dict[str, list[str]]
    junk: dict[str, list[str]]

    def all_questions(self) -> list[tuple[str, str]]:
        """(topic, wording) for every wording, to compare with the golden sets."""
        rows = [(t.name, q) for t in self.topics for q in (*t.train, *t.narrow, *t.check)]
        for part in ("train", "check"):
            rows += [("junk", q) for q in self.junk[part]]
            rows += [
                (t.name, template.format(phrase=t.phrase))
                for t in self.topics
                for template in (*self.compare[part], *self.broad[part])
            ]
        return rows


def load_wordings(path: Path) -> Wordings:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    topics = [
        Topic(
            name=name, phrase=body["phrase"], unseen=bool(body.get("unseen")),
            heading=body.get("heading"), words=body.get("words"),
            train=tuple(body.get("train", ())), narrow=tuple(body.get("narrow", ())),
            check=tuple(body["check"]),
        )
        for section in ("cuad", "heading")
        for name, body in raw[section].items()
    ]  # fmt: skip
    return Wordings(tuple(topics), raw["compare"], raw["broad"], raw["junk"])


# --------------------------------------------------------------------------- choosing contracts


@dataclass
class Pool:
    train: list[str]
    check: list[str]
    left_out: Counter[str] = field(default_factory=Counter)


def choose_contracts(
    contracts: dict[str, CuadContract], golden_titles: Collection[str], n_check: int, seed: int
) -> Pool:
    """Contracts of companies outside the golden sets; the check part has its own companies."""
    pool = Pool([], [])
    companies = {_company(t)[1] for t in golden_titles}
    copies = near_copies(
        {t: c.context for t, c in contracts.items() if t not in golden_titles},
        {t: contracts[t].context for t in golden_titles},
    )
    by_company: dict[str, list[str]] = {}
    seen: set[str] = set()
    for title in sorted(contracts):
        context = contracts[title].context
        text_id = hashlib.sha256(_squash(context)[:3000].encode()).hexdigest()
        if _company(title)[1] in companies:
            pool.left_out["company in a golden set"] += 1
        elif title in copies:
            pool.left_out["near copy of a golden contract"] += 1
        elif not MIN_CHARS <= len(context) <= MAX_CHARS:
            pool.left_out["too short or too long"] += 1
        elif text_id in seen:
            pool.left_out["duplicate text"] += 1
        else:
            seen.add(text_id)
            by_company.setdefault(_company(title)[1], []).append(title)
    order = sorted(by_company)
    random.Random(seed).shuffle(order)
    for company in order:
        part = pool.check if len(pool.check) < n_check else pool.train
        part.extend(by_company[company])
    # A near copy on both sides would make the measured quality look better than it is.
    twins = near_copies(
        {t: contracts[t].context for t in pool.train}, {t: contracts[t].context for t in pool.check}
    )
    pool.left_out["near copy of a check contract"] += len(twins)
    pool.train = sorted(t for t in pool.train if t not in twins)
    pool.check.sort()
    return pool


# --------------------------------------------------------------------------- one contract


def clean(text: str) -> str:
    """How a statement reaches the judge: one line, without its clause number."""
    return without_number(" ".join(text.split()))


@dataclass(frozen=True)
class Piece:
    start: int
    end: int
    text: str

    def touches(self, spans: Iterable[tuple[int, int]]) -> bool:
        return any(self.start < e and s < self.end for s, e in spans)


def sentences(text: str) -> list[Piece]:
    pieces: list[Piece] = []
    start = 0
    for cut in [*(m.start() for m in _SENTENCE_RE.finditer(text)), len(text)]:
        body = clean(text[start:cut])
        if len(body) >= MIN_STATEMENT:
            pieces.append(Piece(start, cut, body[:MAX_STATEMENT]))
        start = cut
    return pieces


def _statement(text: str, span: tuple[int, int], parts: Sequence[Piece], whole: bool) -> str:
    start, end = span
    if whole or end - start < SHORT_SPAN:
        around = [p for p in parts if p.touches([span])]
        if around:
            start, end = min(start, around[0].start), max(end, around[-1].end)
    return clean(text[start:end])[:MAX_STATEMENT]


def _sections(text: str, pattern: str) -> list[tuple[int, int]]:
    """Clauses whose own heading (the first words of a line) matches ``pattern``."""
    heading = re.compile(
        r"^[ \t]*(?:(?:article|section)\s+)?(?:\(?[0-9ivx]+(?:\.\d+)*[.)]?\s+)?"
        r"(?P<title>[A-Z][^.\n:]{2,70})(?:[.:]|\n)",
        re.MULTILINE,
    )
    heads = [
        m for m in heading.finditer(text)
        if sum(w[0].isupper() for w in m["title"].split() if len(w) > 3)
        >= 0.6 * max(1, sum(len(w) > 3 for w in m["title"].split()))
    ]  # fmt: skip
    found = []
    for i, m in enumerate(heads):
        if re.search(pattern, m["title"], re.IGNORECASE):
            stop = heads[i + 1].start() if i + 1 < len(heads) else len(text)
            if stop - m.end() >= MIN_STATEMENT:
                found.append((m.start(), min(stop, m.end() + 3000)))
    return found


def contract_rows(
    pdf: bytes,
    title: str,
    contract: CuadContract,
    wordings: Wordings,
    part: Part,
    seed: int,
) -> dict[str, list[Row]]:
    """All rows of one contract. The same inputs always give the same rows."""
    rng = random.Random(f"{seed}-{title}")
    doc_id = slugify_title(title)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "contract.pdf"
        path.write_bytes(pdf)
        doc = extract_pdf(path, doc_id, title, "training")
    if not doc.text:
        return {"rerank": [], "judge": []}
    ratio = len(_squash(doc.text)) / max(1, len(_squash(contract.context)))
    if not MIN_PDF_TEXT_RATIO <= ratio <= MAX_PDF_TEXT_RATIO:
        return {"rerank": [], "judge": []}  # scanned, or CUAD labelled only a part of it
    text = doc.text
    chunks = chunk_document(doc, ChunkConfig())
    passages = [rerank_text(c) for c in chunks]
    parts = sentences(text)
    if len(parts) < 10:
        return {"rerank": [], "judge": []}
    chunk_search = BM25Index(passages)
    part_search = BM25Index([p.text for p in parts])

    aligned: dict[str, list[Any]] = {}
    for span in align_contract(doc, contract, AlignConfig()):
        aligned.setdefault(span.category, []).append(span)
    spans: dict[str, list[tuple[int, int]]] = {}
    for topic in wordings.topics:
        if topic.heading:
            spans[topic.name] = _sections(text, topic.heading)
        else:
            spans[topic.name] = [
                (s.canon_start, s.canon_end)
                for s in aligned.get(topic.name, [])
                if s.canon_start is not None and s.canon_end is not None
            ]
    labelled = {name: [p for p in parts if p.touches(s)] for name, s in spans.items() if s}

    rows: dict[str, list[Row]] = {"rerank": [], "judge": []}

    def add(task: str, q: str, p: str, y: int, kind: str, topic: Topic | None, **more: Any) -> None:
        name = topic.name if topic else "junk"
        rows[task].append(
            {"q": q, "p": p, "y": y, "kind": kind, "topic": name, "doc": doc_id, **more}
        )

    def ask(topic: Topic, task: str) -> str:
        if rng.random() < COMPARE_SHARE:
            return rng.choice(wordings.compare[part]).format(phrase=topic.phrase)
        if task == "judge" and topic.heading:
            return rng.choice(wordings.broad[part]).format(phrase=topic.phrase)
        if part == "check":
            return rng.choice(topic.check)
        return rng.choice([*topic.train, *(topic.narrow if task == "rerank" else ())])

    def judge_rows(topic: Topic) -> None:
        mine = spans[topic.name]
        search = f"{topic.phrase} {' '.join((topic.train or topic.check)[:2])}"
        hits = [parts[i] for i, _ in part_search.search(search, 12)]
        # The sentences right next to a labelled clause often continue it, so they are no negatives.
        around = [(s - NEIGHBOUR, e + NEIGHBOUR) for s, e in mine]
        near = [p for p in hits if not p.touches(around)]
        others = [
            p
            for name, theirs in labelled.items()
            if name != topic.name
            for p in theirs
            if not p.touches(around) and not topic.maybe(p.text)
        ]
        if not mine:  # the contract says nothing about the topic
            q = ask(topic, "judge")
            for p in near[:2]:
                add("judge", q, p.text, 0, "unsure" if topic.maybe(p.text) else "absent", topic)
            for p in rng.sample(others, min(1, len(others))):
                add("judge", q, p.text, 0, "other-topic", topic)
            return
        for span in rng.sample(mine, min(3, len(mine))):
            q = ask(topic, "judge")
            if topic.heading:  # the first full sentences after the heading
                inside = [p for p in parts if span[0] <= p.start < span[1]]
                good = [p.text for p in inside[:2] if topic.maybe(p.text)]
            else:
                good = [_statement(text, span, parts, whole=rng.random() < 0.5)]
            for statement in good:
                if len(statement) >= MIN_STATEMENT:
                    add("judge", q, statement, 1, "label", topic)
            hard = [p for p in near if not topic.maybe(p.text)]
            unsure = [p for p in near if topic.maybe(p.text)]
            for p in rng.sample(hard, min(2, len(hard))):
                add("judge", q, p.text, 0, "hard", topic)
            for p in unsure[:1]:
                add("judge", q, p.text, 0, "unsure", topic)
            for p in rng.sample(others, min(2, len(others))):
                add("judge", q, p.text, 0, "other-topic", topic)
            if rng.random() < 0.15:  # a bare heading names the topic and says nothing about it
                add("judge", q, topic.phrase.title(), 0, "heading-only", topic)

    def rerank_rows(topic: Topic) -> None:
        mine = spans[topic.name]
        if topic.heading:
            # The text after a heading can run into the next clause: it must name the topic too.
            hit = [
                any(c.char_start < e and s < c.char_end for s, e in mine) and topic.maybe(c.text)
                for c in chunks
            ]
        else:
            hit = [chunk_hits_gold(c, aligned.get(topic.name, [])) for c in chunks]
        gold = [i for i, h in enumerate(hit) if h]
        ranked = [i for i, _ in chunk_search.search(f"{topic.phrase} {topic.check[0]}", RANK_POOL)]
        if part == "check":
            if not gold:
                return
            pool = list(dict.fromkeys([*ranked, *gold, *range(len(chunks))]))[:RANK_POOL]
            pool = sorted({*pool, *gold})
            q, group = ask(topic, "rerank"), f"{doc_id}|{topic.name}"
            for i in pool:
                kind = "label" if hit[i] else "other"
                add("rerank", q, passages[i], int(hit[i]), kind, topic, group=group)
            return
        away = [i for i in ranked if not hit[i]]
        for _ in range(2 if gold else 1):
            q = ask(topic, "rerank")
            for i in rng.sample(gold, min(3, len(gold))):
                add("rerank", q, passages[i], 1, "label", topic)
            for i in away[:4] if gold else away[:2]:
                kind = "unsure" if topic.maybe(passages[i]) else "hard"
                add("rerank", q, passages[i], 0, kind, topic)
            rest = [i for i in range(len(chunks)) if not hit[i] and i not in away[:4]]
            for i in rng.sample(rest, min(1, len(rest))):
                add("rerank", q, passages[i], 0, "random", topic)

    usable = [t for t in wordings.topics if part == "check" or not t.unseen]
    present = [t for t in usable if spans[t.name]]
    missing = [t for t in usable if not spans[t.name]]
    asked = present if part == "train" else rng.sample(present, min(10, len(present)))
    for topic in asked:
        rerank_rows(topic)
    for topic in present:
        judge_rows(topic)
    for topic in rng.sample(missing, min(8, len(missing))):
        judge_rows(topic)
        if part == "train" and rng.random() < 0.4:
            rerank_rows(topic)
    for question in rng.sample(wordings.junk[part], 3):
        ref = f"{rng.choice('ABCQXZ')}-{rng.randint(20, 99)}"
        q = question.format(ref=ref)
        for piece in rng.sample(parts, 2):
            add("judge", q, piece.text, 0, "junk", None)
        if part == "train":
            add("rerank", q, rng.choice(passages), 0, "junk", None)
    return rows


# --------------------------------------------------------------------------- the whole set


def _job(args: tuple[str, str, str, CuadContract, Wordings, Part, int]) -> dict[str, list[Row]]:
    zip_path, member, title, contract, wordings, part, seed = args
    with zipfile.ZipFile(zip_path) as archive:
        return contract_rows(archive.read(member), title, contract, wordings, part, seed)


def build_checker_data(
    zip_path: Path,
    contracts: dict[str, CuadContract],
    golden_titles: Collection[str],
    wordings: Wordings,
    out_dir: Path,
    n_check: int = 40,
    seed: int = 23,
    workers: int = 6,
) -> dict[str, Any]:
    """Write ``<task>-<part>.jsonl.gz`` and ``meta.json`` to ``out_dir``; returns the meta data."""
    pool = choose_contracts(contracts, golden_titles, n_check, seed)
    with zipfile.ZipFile(zip_path) as archive:
        members = {
            slugify_title(Path(n).stem): n for n in archive.namelist() if n.lower().endswith(".pdf")
        }
    out_dir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {
        "source": "CUAD v1, The Atticus Project, CC BY 4.0; passages paired with our own questions",
        "seed": seed,
        "left_out": dict(pool.left_out),
        "unseen_topics": [t.name for t in wordings.topics if t.unseen],
        "files": {},
    }
    parts: tuple[tuple[Part, list[str]], ...] = (("train", pool.train), ("check", pool.check))
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for part, titles in parts:
            jobs = [
                (str(zip_path), members[slugify_title(t)], t, contracts[t], wordings, part, seed)
                for t in titles
                if slugify_title(t) in members
            ]
            results = list(executor.map(_job, jobs, chunksize=4))
            used = [j[2] for j, rows in zip(jobs, results, strict=True) if rows["judge"]]
            meta[f"{part}_contracts"] = used
            for task in TASKS:
                rows = [r for result in results for r in result[task]]
                if part == "train":
                    random.Random(seed).shuffle(rows)
                name = f"{task}-{part}.jsonl.gz"
                with (
                    (out_dir / name).open("wb") as raw,
                    gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as handle,
                ):
                    for row in rows:
                        handle.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
                meta["files"][name] = {
                    "rows": len(rows),
                    "right": sum(r["y"] for r in rows),
                    "kinds": dict(Counter(r["kind"] for r in rows)),
                    "sha256": hashlib.sha256((out_dir / name).read_bytes()).hexdigest()[:16],
                }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return meta
