from __future__ import annotations

import json
from pathlib import Path

from legalrag.config import AlignConfig
from legalrag.ingest.align_cuad import (
    AlignedSpan,
    CuadContract,
    CuadSpan,
    align_contract,
    build_report,
    chunk_hits_gold,
    compact,
    load_cuad,
)
from legalrag.schemas import Chunk
from tests.helpers import doc_from_text

CFG = AlignConfig(anchor_chars=20, max_length_ratio=1.3, max_occurrences=50)


def _align(canonical: str, cuad_text: str, spans: list[tuple[str, str]]) -> list[AlignedSpan]:
    contract_spans = []
    for category, answer in spans:
        start = cuad_text.find(answer)
        assert start != -1
        contract_spans.append(CuadSpan(category, start, start + len(answer), answer))
    contract = CuadContract("t", cuad_text, contract_spans)
    return align_contract(doc_from_text(canonical), contract, CFG)


def test_exact_match_ignores_whitespace_hyphens_quotes_and_ligatures() -> None:
    clause = "The “Agreement” shall be governed by the laws of the State of Texas, including the ﬁnal terms."
    cuad_text = f"Preamble.   {clause}   Other text."
    canonical = 'Preamble.\nThe "Agreement" shall be governed\nby the laws of the State of\nTexas, including the final terms.\nOther text.'
    (span,) = _align(canonical, cuad_text, [("Governing Law", clause)])
    assert span.status == "exact" and span.canon_start is not None and span.canon_end is not None
    assert compact(canonical[span.canon_start : span.canon_end]).text == compact(clause).text
    assert canonical[span.canon_start :].startswith('The "Agreement"')


def test_hyphenation_differences_still_align() -> None:
    cuad_text = (
        "Either party may terminate this Agreement upon thirty days written notice to the other."
    )
    canonical = "Either party may termi-\nnate this Agree-\nment upon thirty days written notice to the other."
    (span,) = _align(canonical, cuad_text, [("Termination", cuad_text)])
    assert span.status == "exact"


def test_nearest_occurrence_is_chosen_when_text_repeats() -> None:
    sentence = "This Agreement shall be governed by the laws of Ohio."
    filler = "Unrelated filler sentence number one. " * 40
    text = f"{sentence} {filler} {sentence}"
    cuad = CuadContract(
        "t",
        text,
        [CuadSpan("GL", text.rfind(sentence), text.rfind(sentence) + len(sentence), sentence)],
    )
    (span,) = align_contract(doc_from_text(text), cuad, CFG)
    assert span.canon_start == text.rfind(sentence)


def test_anchored_when_middle_differs() -> None:
    head = "The Supplier shall deliver conforming goods to the Buyer at the designated facility"
    tail = "and Buyer shall inspect and accept or reject the goods within ten business days of delivery."
    cuad_text = f"{head} on the agreed schedule {tail}"
    canonical = f"{head} on schedule {tail}"
    (span,) = _align(canonical, cuad_text, [("Delivery", cuad_text)])
    assert span.status == "anchored"
    assert canonical[span.canon_start : span.canon_end] == canonical


def test_failures_are_reported_not_dropped() -> None:
    cuad_text = "A clause that does not appear anywhere in the PDF text at all, nothing like it."
    spans = _align(
        "Completely different canonical text about something else entirely.",
        cuad_text,
        [("X", cuad_text)],
    )
    assert spans[0].status == "failed" and spans[0].reason
    report = build_report({"t": spans})
    assert (report.total, report.exact, report.anchored, report.failed) == (1, 0, 0, 1)
    assert report.failures == spans and report.failure_rate == 1.0


def test_report_totals_add_up() -> None:
    ok = AlignedSpan(
        doc_id="a",
        category="c",
        cuad_start=0,
        cuad_end=1,
        text="x",
        status="exact",
        canon_start=0,
        canon_end=1,
    )
    anc = ok.model_copy(update={"status": "anchored"})
    bad = ok.model_copy(
        update={"status": "failed", "canon_start": None, "canon_end": None, "reason": "r"}
    )
    report = build_report({"a": [ok, anc], "b": [bad, bad, ok]})
    assert report.total == 5 == report.exact + report.anchored + report.failed
    assert report.per_doc["b"] == {"exact": 1, "anchored": 0, "failed": 2}


def test_load_cuad_parses_categories_and_skips_unanswered(tmp_path: Path) -> None:
    raw = {
        "data": [
            {
                "title": "T__x",
                "paragraphs": [
                    {
                        "context": "Hello world clause.",
                        "qas": [
                            {
                                "id": "T__x__Governing Law",
                                "answers": [{"text": "world clause", "answer_start": 6}],
                            },
                            {"id": "T__x__Audit Rights", "answers": []},
                        ],
                    }
                ],
            }
        ]
    }
    path = tmp_path / "c.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    contracts = load_cuad(path)
    assert contracts["T__x"].spans == [CuadSpan("Governing Law", 6, 18, "world clause")]


def _chunk(start: int, end: int) -> Chunk:
    return Chunk(
        chunk_id="c",
        doc_id="d",
        ordinal=0,
        canonical_version="v",
        char_start=start,
        char_end=end,
        text="x" * (end - start),
        section_label="s",
        section_path=["s"],
        page_start=1,
        page_end=1,
        boxes=[],
        context_header="h",
    )


def test_chunk_hits_gold_overlap_rules() -> None:
    gold = [
        AlignedSpan(
            doc_id="d",
            category="c",
            cuad_start=0,
            cuad_end=1,
            text="x",
            status="exact",
            canon_start=100,
            canon_end=200,
        )
    ]
    assert chunk_hits_gold(_chunk(90, 250), gold)  # chunk covers the whole gold span
    assert chunk_hits_gold(_chunk(150, 180), gold)  # chunk lies inside a longer gold span
    assert not chunk_hits_gold(_chunk(0, 90), gold)  # disjoint
    assert not chunk_hits_gold(_chunk(190, 600), gold)  # tiny overlap with both
    failed = gold[0].model_copy(update={"status": "failed", "canon_start": None, "canon_end": None})
    assert not chunk_hits_gold(_chunk(90, 250), [failed])
