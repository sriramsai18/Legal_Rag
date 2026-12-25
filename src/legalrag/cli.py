"""Command line interface: download, ingest, search, ask, check-retrieval, dev-render-pdfs."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import yaml

from legalrag.cache.semantic import (
    SemanticCache,
    clear_cache,
    closest_pairs,
    make_fingerprint,
)
from legalrag.config import Settings, load_settings, read_promotions
from legalrag.doctor import run_doctor
from legalrag.errors import ConfigError, LegalRagError, LLMError
from legalrag.eval.build_golden import build_golden, render_review
from legalrag.eval.build_golden_v2 import (
    build_golden_v2,
    pdf_text_ratios,
    select_contracts,
)
from legalrag.eval.experiments import (
    BASELINE,
    CachedLLM,
    Goal,
    Trial,
    append_ledger,
    apply_trial,
    compare,
    find_row,
    gate_verdict,
    load_trials,
    promote,
    render_gate,
    render_group,
    rollback,
    score,
    split_only,
    trial_key,
)
from legalrag.eval.golden import Split, golden_hash, load_golden, save_golden, validate_golden
from legalrag.eval.judge import Judge
from legalrag.eval.report import write_report
from legalrag.eval.runner import ALL_ARMS, STAGE3_ARMS, RunOptions, run_eval
from legalrag.generation.answer import AnswerResult, answer_question
from legalrag.generation.llm_client import OpenAICompatibleClient
from legalrag.generation.prompts import PROMPT_VERSION
from legalrag.generation.verified import CHECKS_VERSION, Stage3, answer_verified
from legalrag.ingest.align_cuad import chunk_hits_gold, load_cuad
from legalrag.ingest.download_cuad import (
    build_manifest,
    download_file,
    extract_pdfs,
    fetch_annotations,
    read_manifest,
    select_sample,
    write_manifest,
)
from legalrag.ingest.synthetic_pdfs import render_manifest_pdfs
from legalrag.local_models import models_to_json, render_table, scan_all
from legalrag.pipeline import ingest_corpus, load_aligned_spans, load_retriever
from legalrag.retrieval.dense import Embedder, build_embedder
from legalrag.retrieval.index import META_FILE, IndexMeta
from legalrag.retrieval.rerank import CrossEncoderReranker
from legalrag.retrieval.rewrite import REWRITE_PROMPT_VERSION
from legalrag.schemas import RetrievalMode
from legalrag.verify.nli import NLIVerifier


def _settings(args: argparse.Namespace) -> Settings:
    settings = load_settings(Path(args.config) if args.config else None)
    if args.backend:
        settings.embedding.backend = args.backend
    return settings


def _embedder(settings: Settings) -> Embedder:
    if settings.embedding.backend == "hashing":
        print(
            "WARNING: hashing embedder is a non-semantic test backend; do not report its numbers.",
            file=sys.stderr,
        )
    return build_embedder(settings.embedding)


def _stage3(settings: Settings) -> Stage3:
    return Stage3(
        reranker=CrossEncoderReranker(settings.rerank),
        verifier=NLIVerifier(settings.verifier),
        rerank=settings.rerank,
        verify=settings.verifier,
        answer=settings.answer,
    )


def _second_clients(settings: Settings) -> tuple[OpenAICompatibleClient, ...]:
    """Clients for the independent second check, on the same server as the main model."""
    return tuple(
        OpenAICompatibleClient(settings.llm.model_copy(update={"model": model}))
        for model in settings.verifier.second_models
    )


def cmd_fetch_models(args: argparse.Namespace) -> int:
    """Download the Stage 3 encoders once, so every later run can stay offline."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("error: run `uv sync --extra dense` first", file=sys.stderr)
        return 2
    settings = _settings(args)
    for name in (settings.rerank.model_name, settings.verifier.model_name):
        if Path(name).expanduser().is_dir():
            print(f"{name}: local directory, nothing to fetch")
            continue
        print(f"fetching {name} ...")
        # weights + tokenizer only; the repos also hold several GB of ONNX/PyTorch duplicates
        path = snapshot_download(
            name, allow_patterns=["*.json", "model.safetensors", "*.model", "vocab.txt"]
        )
        print(f"  {path}")
    return 0


def cmd_download(args: argparse.Namespace) -> int:
    settings = _settings(args)
    local_zip = Path(args.zip) if args.zip else None
    try:
        annotations = fetch_annotations(
            settings.cuad,
            settings.raw_dir,
            local_zip,
            Path(args.annotations) if args.annotations else None,
        )
    except (httpx.HTTPError, OSError, StopIteration) as exc:
        print(
            f"error: could not obtain CUAD annotations ({type(exc).__name__}: {exc}).\n"
            "Offline? Pass the Zenodo archive (it contains the annotations):\n"
            "  legalrag download --zip C:\\path\\to\\CUAD_v1.zip\n"
            "or a local annotations file:  legalrag download --annotations CUADv1.json",
            file=sys.stderr,
        )
        return 2
    contracts = load_cuad(annotations)
    if args.keep_manifest:  # golden v2 froze its own contract list
        titles = [e.title for e in read_manifest(settings.manifest_path)]
    else:
        titles = select_sample(
            list(contracts), settings.cuad.sample_size, settings.cuad.sample_seed
        )
    entries = build_manifest(titles)
    print(f"annotations: {annotations} ({len(contracts)} contracts); sampled {len(entries)}")
    try:
        zip_path = (
            Path(args.zip)
            if args.zip
            else download_file(settings.cuad.zenodo_zip_url, settings.raw_dir / "CUAD_v1.zip")
        )
        entries, missing = extract_pdfs(zip_path, entries, settings.raw_dir / "pdfs")
        print(f"PDFs extracted: {len(entries) - len(missing)}/{len(entries)}")
        for title in missing:
            print(f"  missing PDF for: {title}")
    except (httpx.HTTPError, OSError) as exc:
        print(
            f"Could not obtain CUAD_v1.zip ({type(exc).__name__}: {exc}).\n"
            f"Download it from Zenodo (DOI 10.5281/zenodo.4595826), then re-run:\n"
            f"  legalrag download --zip /path/to/CUAD_v1.zip",
            file=sys.stderr,
        )
    write_manifest(entries, settings.manifest_path)
    print(f"manifest written: {settings.manifest_path}")
    return 0


def cmd_dev_render_pdfs(args: argparse.Namespace) -> int:
    settings = _settings(args)
    contracts = load_cuad(settings.raw_dir / "CUADv1.json")
    entries = read_manifest(settings.manifest_path)
    updated = render_manifest_pdfs(entries, contracts, settings.raw_dir / "synthetic_pdfs")
    write_manifest(updated, settings.manifest_path)
    print(f"rendered {len(updated)} SYNTHETIC PDFs (dev only; not the original CUAD PDFs)")
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    settings = _settings(args)
    entries = read_manifest(settings.manifest_path)
    annotations = settings.raw_dir / "CUADv1.json"
    cuad = load_cuad(annotations) if annotations.exists() else None
    if cuad is None:
        print("note: CUADv1.json not found; skipping span alignment", file=sys.stderr)
    sources = {e.pdf_source for e in entries}
    if "synthetic" in sources:
        print("WARNING: using SYNTHETIC PDFs; results validate mechanics only.", file=sys.stderr)
    summary = ingest_corpus(entries, settings, _embedder(settings), cuad)
    out = settings.index_dir / "ingest_summary.json"
    out.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
    print(summary.model_dump_json(indent=2, exclude={"alignment": {"failures"}}))
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    settings = _settings(args)
    retriever = load_retriever(settings, _embedder(settings))
    hits = retriever.retrieve(args.query, args.doc_id or [], RetrievalMode(args.mode), args.top_k)
    for hit in hits:
        c = hit.chunk
        snippet = " ".join(c.text.split())[:160]
        print(
            f"#{hit.rank} score={hit.score:.4f} dense_rank={hit.dense_rank} "
            f"bm25_rank={hit.bm25_rank} "
            f"| {c.doc_id} | {c.section_label} | pages {c.page_start}-{c.page_end} "
            f"| chars {c.char_start}-{c.char_end}\n    {snippet}"
        )
    return 0


def _answer_cache(
    args: argparse.Namespace, settings: Settings, embedder: Embedder
) -> SemanticCache:
    """Everything that can change an answer goes into the fingerprint."""
    meta = IndexMeta.model_validate_json(
        (settings.index_dir / META_FILE).read_text(encoding="utf-8")
    )
    fingerprint = make_fingerprint(
        {
            "corpus": meta.corpus_version,
            "chunks": meta.chunk_count,
            "embedding": embedder.name,
            "pipeline": args.pipeline,
            "mode": args.mode,
            "top_k": args.top_k or settings.retrieval.top_k,
            "retrieval": settings.retrieval.model_dump(),
            "rerank": settings.rerank.model_dump(),
            "verifier": settings.verifier.model_dump(),
            "answer": settings.answer.model_dump(),
            "llm": settings.llm.model_dump(),
            "checks": CHECKS_VERSION,
            "prompts": [PROMPT_VERSION, REWRITE_PROMPT_VERSION],
        }
    )
    return SemanticCache(settings.answer_cache_path, embedder, fingerprint, settings.cache)


def cmd_cache_clear(args: argparse.Namespace) -> int:
    print(f"removed {clear_cache(_settings(args).answer_cache_path)} cached answer(s)")
    return 0


def cmd_cache_check(args: argparse.Namespace) -> int:
    """False-hit risk: how close do *different* dev questions come to the cache threshold?"""
    settings = _settings(args)
    golden = load_golden(settings.eval.golden_path)
    pairs = closest_pairs([q.question for q in golden.for_split("dev")], _embedder(settings))
    threshold = settings.cache.min_similarity
    risky = [p for p in pairs if p[1] and p[0] >= threshold]
    print(f"threshold {threshold}; {len(pairs)} pairs of different dev questions")
    print(f"pairs that would wrongly share an answer: {len(risky)}")
    print("closest pairs:")
    for similarity, ok, a, b in pairs[: args.show]:
        note = "" if ok else "  (blocked: numbers or negation differ)"
        print(f"  {similarity:.3f}{note}\n      {a}\n      {b}")
    return 1 if risky else 0


def cmd_ask(args: argparse.Namespace) -> int:
    settings = _settings(args)
    if args.pipeline == "verified" and args.mode != "hybrid":
        print("error: --mode only applies to --pipeline baseline", file=sys.stderr)
        return 2
    embedder = _embedder(settings)
    retriever = load_retriever(settings, embedder)
    cache = _answer_cache(args, settings, embedder) if args.cache else None
    if cache is not None:
        started = time.perf_counter()
        hit = cache.lookup(args.question, args.doc_id or [])
        if hit is not None:
            elapsed = (time.perf_counter() - started) * 1000.0
            hit.result.cached_from = hit.question
            if not args.json:
                print(f"cache: {hit.kind} hit, similarity {hit.similarity:.3f}, {elapsed:.0f} ms")
                print(f"  originally asked: {hit.question}")
            return _print_answer(hit.result, args.json)
    titles = {e.doc_id: e.title for e in read_manifest(settings.manifest_path)}
    llm = OpenAICompatibleClient(settings.llm)
    if args.pipeline == "verified":
        result = answer_verified(
            args.question,
            args.doc_id or [],
            retriever,
            llm,
            titles,
            replace(_stage3(settings), second=_second_clients(settings)),
            args.top_k or settings.retrieval.top_k,
        )
    else:
        result = answer_question(
            args.question,
            args.doc_id or [],
            retriever,
            llm,
            titles,
            RetrievalMode(args.mode),
            args.top_k,
        )
    if cache is not None:
        stored = cache.store(args.question, args.doc_id or [], result)
        if not args.json:
            print(f"cache: miss, {'stored' if stored else 'not stored (nothing was delivered)'}")
    return _print_answer(result, args.json)


def _print_answer(result: AnswerResult, as_json: bool) -> int:
    if as_json:
        print(result.model_dump_json(indent=2))
        return 0
    print(f"status: {result.status} | model: {result.model} | prompt: {result.prompt_version}")
    resolved = result.resolved
    if resolved is None:
        print("No passages retrieved for this scope.")
    elif resolved.status == "ok":
        print(resolved.rendered_text)
        for cit in resolved.citations:
            print(
                f"  {cit.short_id} -> {cit.label} pages {cit.page_start}-{cit.page_end}\n"
                f"     {cit.snippet}"
            )
    elif resolved.status == "abstained":
        print("Insufficient evidence in indexed corpus")
        if result.abstain_reason:
            print(f"  reason: {result.abstain_reason}")
    else:
        print(f"REJECTED ({resolved.status}); unknown ids: {resolved.unknown_ids}")
        print(f"raw model output: {resolved.raw_output}")
    for s in result.statements:
        verdict = "kept" if s.kept else "dropped"
        if s.corrected_from:
            verdict += f", citation corrected from {'/'.join(s.corrected_from)}"
        print(
            f"  [{verdict}] support={s.support} answers_question={s.answers_question} "
            f"({s.clause_topic}) | {s.text}"
        )
    return 0


def cmd_check_retrieval(args: argparse.Namespace) -> int:
    """First-hit rank of CUAD gold spans for the sample questions (smoke check, not a benchmark)."""
    settings = _settings(args)
    retriever = load_retriever(settings, _embedder(settings))
    spans = load_aligned_spans(settings)
    questions = yaml.safe_load(Path(args.questions).read_text(encoding="utf-8"))
    rows: list[dict[str, object]] = []
    for q in questions:
        gold = [
            s
            for s in spans.get(q["doc_id"], [])
            if s.category == q["gold_category"] and s.status != "failed"
        ]
        row: dict[str, object] = {
            "id": q["id"],
            "doc_id": q["doc_id"],
            "category": q["gold_category"],
            "aligned_gold_spans": len(gold),
        }
        for mode in RetrievalMode:
            hits = retriever.retrieve(q["question"], [q["doc_id"]], mode, args.top_k)
            first = next((h.rank for h in hits if chunk_hits_gold(h.chunk, gold)), None)
            row[mode.value] = first
        rows.append(row)
    for row in rows:
        print(
            f"{row['id']:<4} {row['category']!s:<26} gold_spans={row['aligned_gold_spans']} "
            f"first-hit rank -> dense:{row['dense']} bm25:{row['bm25']} hybrid:{row['hybrid']}"
        )
    out = settings.index_dir / "retrieval_check.json"
    out.write_text(
        json.dumps(
            {"top_k": args.top_k, "embedding": retriever_embedding(settings), "rows": rows},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"written: {out}  (None = no gold-overlapping chunk in top-{args.top_k})")
    return 0


def cmd_list_models(args: argparse.Namespace) -> int:
    models = scan_all([Path(p) for p in args.path or []], include_default=not args.no_default)
    print(models_to_json(models) if args.json else render_table(models, args.paths))
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    checks = run_doctor(_settings(args))
    for c in checks:
        print(f"[{c.status:<4}] {c.name}: {c.detail}")
    return 1 if any(c.status == "FAIL" for c in checks) else 0


def cmd_golden_build(args: argparse.Namespace) -> int:
    settings = _settings(args)
    out = Path(args.out or settings.eval.golden_path)
    if out.exists() and not args.force:
        print(
            f"error: {out} already exists. The golden set must stay frozen so results stay "
            "comparable; pass --force only if you intend to start a new baseline.",
            file=sys.stderr,
        )
        return 2
    entries = read_manifest(settings.manifest_path)
    contracts = load_cuad(settings.raw_dir / "CUADv1.json")
    golden = build_golden(entries, contracts, args.seed)
    problems = validate_golden(golden, {e.doc_id for e in entries})
    if problems:
        print("error: generated set is invalid:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 2
    save_golden(golden, out)
    review = out.with_name("REVIEW.md")
    review.write_text(render_review(golden, {e.doc_id: e.title for e in entries}), encoding="utf-8")
    print(f"wrote {out} ({len(golden.questions)} questions) and {review}")
    return 0


def cmd_golden_build_v2(args: argparse.Namespace) -> int:
    settings = _settings(args)
    out = Path(args.out or settings.eval.golden_path)
    if "v2" not in out.name or (out.exists() and not args.force):
        print(
            f"error: refusing to write {out}. Use the v2 settings (config/settings.v2.yaml); an "
            "existing v2 set is frozen unless you pass --force.",
            file=sys.stderr,
        )
        return 2
    contracts = load_cuad(Path(args.annotations))
    v1_titles = [e.title for e in read_manifest(Path(args.exclude_manifest))]
    titles, skipped = select_contracts(
        contracts, v1_titles, pdf_text_ratios(Path(args.zip)), args.seed
    )
    entries = build_manifest(titles)
    golden = build_golden_v2(entries, contracts, args.seed)
    problems = validate_golden(golden, {e.doc_id for e in entries})
    if problems:
        print("error: generated set is invalid:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 2
    write_manifest(entries, settings.manifest_path)
    save_golden(golden, out)
    # The review sheet leaves the sealed test questions out, so nobody tunes on them by accident.
    visible = golden.model_copy(
        update={"questions": [q for q in golden.questions if q.split != "test"]}
    )
    review = out.with_name("REVIEW_V2.md")
    review.write_text(
        render_review(visible, {e.doc_id: e.title for e in entries}), encoding="utf-8"
    )
    print(f"wrote {out} ({len(golden.questions)} questions), {settings.manifest_path}, {review}")
    print(f"skipped while sampling: {dict(skipped)}")
    return 0


def cmd_golden_validate(args: argparse.Namespace) -> int:
    settings = _settings(args)
    path = Path(args.path or settings.eval.golden_path)
    entries = read_manifest(settings.manifest_path)
    golden = load_golden(path)
    problems = validate_golden(golden, {e.doc_id for e in entries})
    for problem in problems:
        print(f"PROBLEM: {problem}")
    counts = Counter((q.type, q.split) for q in golden.questions)
    print(
        f"{path} hash={golden_hash(path)} questions={len(golden.questions)} {dict(sorted(counts.items()))}"
    )
    return 1 if problems else 0


def cmd_eval(args: argparse.Namespace) -> int:
    settings = _settings(args)
    splits: tuple[Split, ...] = ("dev", "test") if args.split == "both" else (args.split,)
    if "test" in splits and not args.final:
        print(
            "error: the held-out test split is for the final report only. Re-run with --final "
            "once you have stopped tuning.",
            file=sys.stderr,
        )
        return 2
    golden_path = Path(args.golden or settings.eval.golden_path)
    entries = read_manifest(settings.manifest_path)
    golden = load_golden(golden_path)
    if any(s not in golden.splits for s in splits):
        print(f"error: {golden_path} has no '{args.split}' split", file=sys.stderr)
        return 2
    problems = validate_golden(golden, {e.doc_id for e in entries})
    if problems:
        print("error: golden set is invalid:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 2
    spans = load_aligned_spans(settings)
    if not spans:
        print(
            "error: no aligned CUAD spans found; run `legalrag ingest` with the annotations present.",
            file=sys.stderr,
        )
        return 2
    arms = tuple(a for a in args.arms.split(",") if a)
    generate = () if args.generate == "none" else tuple(a for a in args.generate.split(",") if a)
    embedder = _embedder(settings)
    retriever = load_retriever(settings, embedder)
    index_meta = IndexMeta.model_validate_json(
        (settings.index_dir / META_FILE).read_text(encoding="utf-8")
    )
    llm = OpenAICompatibleClient(settings.llm) if generate else None
    judge: Judge | None = None
    judge_model: str | None = None
    if args.judge:
        judge_cfg = settings.eval.judge.model_copy(
            update={"model": args.judge_model or settings.eval.judge.model,
                    "base_url": args.judge_base_url or settings.eval.judge.base_url}
        )  # fmt: skip
        if not judge_cfg.model:
            print(
                "error: --judge needs a model: set eval.judge.model or pass --judge-model.",
                file=sys.stderr,
            )
            return 2
        judge_model = judge_cfg.model
        judge = Judge(OpenAICompatibleClient(judge_cfg), embedder, judge_model,
                      settings.judge_cache_path, settings.eval.n_relevancy_questions)  # fmt: skip
    unknown = [a for a in (*arms, *generate) if a not in ALL_ARMS]
    if unknown:
        print(f"error: unknown arm(s) {unknown}; choose from {list(ALL_ARMS)}", file=sys.stderr)
        return 2
    stage3 = (
        replace(_stage3(settings), second=_second_clients(settings))
        if any(a in STAGE3_ARMS for a in arms)
        else None
    )
    options = RunOptions(
        name=args.name, splits=splits, arms=arms, generate_arms=generate,
        top_k=args.top_k or settings.retrieval.top_k, limit=args.limit,
    )  # fmt: skip
    report = run_eval(
        options, golden, golden_hash(golden_path), retriever, index_meta, spans,
        {e.doc_id: e.title for e in entries}, llm, judge,
        settings.llm.model if generate else None, judge_model,
        progress=lambda msg: print(msg, file=sys.stderr), stage3=stage3,
    )  # fmt: skip
    json_path, md_path = write_report(report, Path(args.out_dir or settings.eval.reports_dir))
    print(f"wrote {json_path}\nwrote {md_path}")
    return 0


class _TrialRunner:
    """Runs one configuration on one split, or reuses the finished run with the same key."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        golden_path = settings.eval.golden_path
        self.golden, self.digest = load_golden(golden_path), golden_hash(golden_path)
        self.entries = read_manifest(settings.manifest_path)
        problems = validate_golden(self.golden, {e.doc_id for e in self.entries})
        if problems:
            raise ConfigError("golden set is invalid:\n  " + "\n  ".join(problems))
        self.corpus_version = IndexMeta.model_validate_json(
            (settings.index_dir / META_FILE).read_text(encoding="utf-8")
        ).corpus_version
        self.titles = {e.doc_id: e.title for e in self.entries}
        self.out_dir = settings.eval.reports_dir / "experiments"
        self._llm: CachedLLM | None = None
        self._embedder: Embedder | None = None

    def key(self, config: Settings, split: Split = "dev", limit: int | None = None) -> str:
        return trial_key(config, self.digest, self.corpus_version, limit, split)

    def run(
        self, name: str, config: Settings, split: Split = "dev", limit: int | None = None
    ) -> dict[str, Any]:
        key = self.key(config, split, limit)
        raw_path = self.out_dir / "raw" / f"{key}.json"
        if raw_path.exists():
            print(f"{name}: already done, reusing {raw_path}")
            saved = json.loads(raw_path.read_text(encoding="utf-8"))
        else:
            saved = self._run(name, config, split, limit, raw_path)
        records = saved["report"]["splits"][split]["arms"]["verified"]["questions"]
        # Runs saved before the second models were timed would look as fast as the baseline.
        timed = saved.get("judges_timed") or not config.verifier.second_models
        return {
            "name": name, "key": key, "records": records, "score": score(records),
            "llm_s": saved["llm_ms"] / 1000 / max(1, len(records)) if timed else None,
            "created": saved["report"]["meta"]["created_utc"],
        }  # fmt: skip

    def _run(
        self, name: str, config: Settings, split: Split, limit: int | None, raw_path: Path
    ) -> dict[str, Any]:
        if self._llm is None or self._embedder is None:  # loaded only if something has to run
            self._llm = CachedLLM(
                OpenAICompatibleClient(self.settings.llm),
                self.settings.llm.model_dump(mode="json"),
                self.settings.paths.data_dir / "eval_cache" / "llm.jsonl",
            )
            self._embedder = _embedder(self.settings)
        llm, embedder = self._llm, self._embedder
        if not (config.index_dir / META_FILE).exists():
            print(f"{name}: building its own index in {config.paths.data_dir} (slow on a CPU)")
            ingest_corpus(
                self.entries, config, embedder, load_cuad(self.settings.raw_dir / "CUADv1.json")
            )
        index_meta = IndexMeta.model_validate_json(
            (config.index_dir / META_FILE).read_text(encoding="utf-8")
        )
        judges = self._second(config)
        stage3 = replace(_stage3(config), second=judges)
        golden = split_only(self.golden, split, limit)
        print(f"{name}: running {len(golden.questions)} {split} questions")
        llm.reset_counters()
        report = run_eval(
            RunOptions(
                name=name, splits=(split,), arms=("verified",), generate_arms=("verified",),
                top_k=config.retrieval.top_k,
            ),
            golden, self.digest, load_retriever(config, embedder), index_meta,
            load_aligned_spans(config), self.titles, llm, None, self.settings.llm.model, None,
            progress=lambda msg: print(msg, file=sys.stderr), stage3=stage3,
        )  # fmt: skip
        records = report["splits"][split]["arms"]["verified"]["questions"]
        if records and all(r["status"] == "llm_error" for r in records):
            raise LLMError("every LLM call failed; is Ollama running?")
        print(f"{name}: {llm.calls} LLM calls, {llm.replayed} replayed from the cache")
        llm_ms = llm.llm_ms + sum(j.llm_ms for j in judges)
        saved = {"report": report, "llm_ms": llm_ms, "judges_timed": True}
        if not any(r["status"] == "llm_error" for r in records):  # else retry next time
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            partial = raw_path.with_suffix(".tmp")
            partial.write_text(json.dumps(saved), encoding="utf-8")
            partial.replace(raw_path)
        return saved

    def _second(self, config: Settings) -> tuple[CachedLLM, ...]:
        judges = []
        for model, client in zip(
            config.verifier.second_models, _second_clients(config), strict=True
        ):
            try:  # otherwise only the questions that reach this check would fail, one by one
                client.complete([{"role": "user", "content": "Reply with OK."}])
            except LLMError as exc:
                raise LLMError(
                    f"second model '{model}' does not answer. "
                    f"Get it with `ollama pull {model}` ({exc})"
                ) from exc
            judges.append(
                CachedLLM(
                    client,
                    {**config.llm.model_dump(mode="json"), "model": model},
                    self.settings.paths.data_dir / "eval_cache" / "llm.jsonl",
                )
            )
        return tuple(judges)


def cmd_experiment(args: argparse.Namespace) -> int:
    """Run one group of trials on the dev split and compare each with the current settings."""
    settings = _settings(args)
    trials = load_trials(Path(args.experiments), args.group)
    if args.only:
        trials = [_pick(trials, args.only, args.group)]
    promoted = {e["name"] for e in read_promotions(Path(args.promoted))}
    for trial in [t for t in trials if t.name in promoted]:
        print(f"{trial.name}: already promoted, part of the baseline now")
        trials.remove(trial)
    if not trials:
        print("nothing to run")
        return 0
    plan = [(BASELINE, settings), *((t.name, apply_trial(settings, t)) for t in trials)]
    runner = _TrialRunner(settings)
    results: list[dict[str, Any]] = []
    for name, config in plan:
        row = runner.run(name, config, "dev", args.limit)
        goal: Goal = next((t.goal for t in trials if t.name == name), "accuracy")
        comparison = compare(results[0]["records"], row["records"], goal) if results else None
        row["comparison"] = comparison
        results.append(row)
        if comparison and not args.limit:  # a partial run is a smoke test, not a result
            append_ledger(
                runner.out_dir / "ledger.jsonl",
                {
                    "created_utc": row["created"], "group": args.group, "trial": name,
                    "overrides": next(t.overrides for t in trials if t.name == name),
                    "key": row["key"], "baseline_key": results[0]["key"], "golden": runner.digest,
                    "baseline": vars(results[0]["score"]), "result": vars(row["score"]),
                    "p_right": comparison.p_right, "p_risky": comparison.p_risky,
                    "verdict": comparison.verdict,
                },
            )  # fmt: skip
        verdict = comparison.verdict if comparison else "reference"
        s = row["score"]
        print(f"{name}: right {s.right}, risky shown {s.risky}, {verdict}")
        # Written after every trial, so stopping early still leaves a report.
        suffix = f"-limit{args.limit}" if args.limit else ""
        path = runner.out_dir / f"{args.group}{f'-{args.only}' if args.only else ''}{suffix}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_group(args.group, results, trials, runner.digest), encoding="utf-8")
    print(f"wrote {path}")
    return 0


def _pick(trials: list[Trial], name: str, group: str) -> Trial:
    for trial in trials:
        if trial.name == name:
            return trial
    raise ConfigError(f"no trial '{name}' in group '{group}'")


def cmd_gate(args: argparse.Namespace) -> int:
    """Run a dev winner once on the gate split. The result is final for this candidate."""
    settings = _settings(args)
    trial = _pick(load_trials(Path(args.experiments), args.group), args.trial, args.group)
    config = apply_trial(settings, trial)
    runner = _TrialRunner(settings)
    dev = find_row(runner.out_dir / "ledger.jsonl", runner.key(config), runner.key(settings))
    if dev is None or not dev["verdict"].startswith("WIN"):
        found = dev["verdict"] if dev else "no full dev run with the current settings"
        raise ConfigError(f"'{trial.name}' may not use the gate split: {found}")
    ledger = runner.out_dir / "gate.jsonl"
    keys = runner.key(config, "gate"), runner.key(settings, "gate")
    if done := find_row(ledger, *keys):
        print(f"{trial.name}: gate already run, the result stands: {done['verdict']}")
        return 0
    base, new = (runner.run(n, c, "gate") for n, c in ((BASELINE, settings), (trial.name, config)))
    if base["score"].llm_errors or new["score"].llm_errors:
        raise LLMError("some LLM calls failed, so nothing was recorded; run the same command again")
    comparison = compare(base["records"], new["records"], trial.goal)
    verdict = gate_verdict(base["score"], new["score"], trial.goal)
    path = runner.out_dir / f"gate-{trial.name}.md"
    path.write_text(
        render_gate(
            trial.name, base["score"], new["score"], comparison, verdict, runner.digest, trial.goal
        ),
        encoding="utf-8",
    )
    append_ledger(
        ledger,
        {
            "created_utc": new["created"], "group": args.group, "trial": trial.name,
            "overrides": trial.overrides, "key": keys[0], "baseline_key": keys[1],
            "golden": runner.digest, "baseline": vars(base["score"]), "result": vars(new["score"]),
            "p_right": comparison.p_right, "p_risky": comparison.p_risky, "verdict": verdict,
        },
    )  # fmt: skip
    for row in (base, new):
        s = row["score"]
        print(f"{row['name']}: right {s.right}, risky {s.risky}, false answers {s.false_answers}")
    print(f"{trial.name}: {verdict}\nwrote {path}")
    return 0


def cmd_promote(args: argparse.Namespace) -> int:
    """Make a trial that passed the gate part of the default settings."""
    settings = _settings(args)
    trial = _pick(load_trials(Path(args.experiments), args.group), args.trial, args.group)
    config = apply_trial(settings, trial)
    runner = _TrialRunner(settings)
    keys = runner.key(config, "gate"), runner.key(settings, "gate")
    row = find_row(runner.out_dir / "gate.jsonl", *keys)
    if row is None:
        raise ConfigError(f"'{trial.name}' has no gate result for the current settings")
    promote(Path(args.promoted), trial, row)
    print(f"promoted {trial.name}: {json.dumps(trial.overrides)} (undo with `legalrag rollback`)")
    return 0


def cmd_rollback(args: argparse.Namespace) -> int:
    print(f"rolled back {rollback(Path(args.promoted))}")
    return 0


def retriever_embedding(settings: Settings) -> str:
    return (
        build_embedder(settings.embedding).name
        if settings.embedding.backend == "hashing"
        else (f"st:{settings.embedding.model_name}")
    )


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", help="path to settings.yaml")
    common.add_argument(
        "--backend",
        choices=["sentence_transformers", "hashing"],
        help="override embedding backend (hashing = non-semantic test backend)",
    )
    parser = argparse.ArgumentParser(prog="legalrag", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser(
        "download", parents=[common], help="fetch CUAD annotations/PDFs, write manifest"
    )
    p.add_argument("--zip", help="path to a local CUAD_v1.zip (skips the Zenodo download)")
    p.add_argument("--annotations", help="path to a local CUADv1.json / CUAD_v1.json")
    p.add_argument(
        "--keep-manifest", action="store_true", help="fetch the contracts already in the manifest"
    )
    p.set_defaults(func=cmd_download)

    p = sub.add_parser(
        "experiment", parents=[common], help="compare settings on the dev split and log the results"
    )
    p.add_argument("group", help="group in config/experiments.yaml")
    p.add_argument("--only", help="run a single trial of the group")
    p.add_argument("--limit", type=int, help="spread-out subset for a quick smoke test")
    p.add_argument("--experiments", default="config/experiments.yaml")
    p.add_argument("--promoted", default="config/promoted.yaml")
    p.set_defaults(func=cmd_experiment)

    for name, func, helptext in (
        ("gate", cmd_gate, "run a dev winner once on the gate split"),
        ("promote", cmd_promote, "make a trial that passed the gate part of the default settings"),
    ):
        p = sub.add_parser(name, parents=[common], help=helptext)
        p.add_argument("group", help="group in config/experiments.yaml")
        p.add_argument("trial", help="trial name")
        p.add_argument("--experiments", default="config/experiments.yaml")
        p.add_argument("--promoted", default="config/promoted.yaml")
        p.set_defaults(func=func)

    p = sub.add_parser("rollback", parents=[common], help="undo the newest promotion")
    p.add_argument("--promoted", default="config/promoted.yaml")
    p.set_defaults(func=cmd_rollback)

    p = sub.add_parser("dev-render-pdfs", parents=[common], help="DEV ONLY: render synthetic PDFs")
    p.set_defaults(func=cmd_dev_render_pdfs)

    p = sub.add_parser("ingest", parents=[common], help="PDFs -> canonical text, chunks, indexes")
    p.set_defaults(func=cmd_ingest)

    for name, func, helptext in (
        ("search", cmd_search, "retrieve passages"),
        ("ask", cmd_ask, "retrieve and generate a cited answer"),
    ):
        p = sub.add_parser(name, parents=[common], help=helptext)
        p.add_argument("query" if name == "search" else "question")
        p.add_argument("--doc-id", action="append", help="contract scope (repeatable; required)")
        p.add_argument("--mode", choices=[m.value for m in RetrievalMode], default="hybrid")
        p.add_argument("--top-k", type=int, default=None)
        if name == "ask":
            p.add_argument("--json", action="store_true")
            p.add_argument(
                "--pipeline",
                choices=["baseline", "verified"],
                default="baseline",
                help="verified = Stage 3: rerank, structured output, NLI and relevance checks",
            )
            p.add_argument(
                "--cache", action="store_true", help="reuse and store answers (semantic cache)"
            )
        p.set_defaults(func=func)

    p = sub.add_parser(
        "cache-check", parents=[common], help="measure the semantic cache's false-hit risk"
    )
    p.add_argument("--show", type=int, default=8, help="how many of the closest pairs to print")
    p.set_defaults(func=cmd_cache_check)
    p = sub.add_parser("cache-clear", parents=[common], help="delete all cached answers")
    p.set_defaults(func=cmd_cache_clear)

    p = sub.add_parser(
        "fetch-models", parents=[common], help="download the reranker and NLI verifier once"
    )
    p.set_defaults(func=cmd_fetch_models)

    p = sub.add_parser("list-models", help="list models already downloaded on this machine")
    p.add_argument("--path", action="append", help="extra directory to scan (repeatable)")
    p.add_argument("--no-default", action="store_true", help="skip the default locations")
    p.add_argument("--json", action="store_true")
    p.add_argument("--paths", action="store_true", help="also print where each model lives")
    p.set_defaults(func=cmd_list_models)

    p = sub.add_parser("doctor", parents=[common], help="check GPU, models, endpoint and data")
    p.set_defaults(func=cmd_doctor)

    golden = sub.add_parser("golden", help="build or validate the golden question set")
    golden_sub = golden.add_subparsers(dest="golden_command", required=True)
    p = golden_sub.add_parser(
        "build", parents=[common], help="generate the golden set from CUAD labels"
    )
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", help="output path (default: eval.golden_path)")
    p.add_argument("--force", action="store_true", help="overwrite an existing (frozen) golden set")
    p.set_defaults(func=cmd_golden_build)
    p = golden_sub.add_parser(
        "build-v2", parents=[common], help="select 100 new contracts and generate golden set v2"
    )
    p.add_argument("--zip", required=True, help="CUAD_v1.zip (PDFs are checked for real text)")
    p.add_argument("--annotations", default="data/raw/CUADv1.json")
    p.add_argument("--exclude-manifest", default="data/manifest.json", help="contracts used in v1")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--out")
    p.add_argument("--force", action="store_true", help="overwrite the frozen v2 set")
    p.set_defaults(func=cmd_golden_build_v2)
    p = golden_sub.add_parser("validate", parents=[common], help="check the golden set")
    p.add_argument("--path")
    p.set_defaults(func=cmd_golden_validate)

    p = sub.add_parser(
        "eval", parents=[common], help="run the golden set: retrieval, generation, judge"
    )
    p.add_argument("--name", default="baseline", help="report file name (reports/<name>.json/.md)")
    p.add_argument("--split", choices=["dev", "gate", "test", "both"], default="dev")
    p.add_argument(
        "--final", action="store_true", help="confirm you are done tuning (needed for test)"
    )
    p.add_argument(
        "--arms", default="dense,bm25,hybrid", help=f"comma list of {','.join(ALL_ARMS)}"
    )
    p.add_argument(
        "--generate", default="hybrid", help="arms to run end-to-end with the LLM, or 'none'"
    )
    p.add_argument(
        "--judge", action="store_true", help="also compute faithfulness / answer relevancy"
    )
    p.add_argument("--judge-model")
    p.add_argument("--judge-base-url")
    p.add_argument("--top-k", type=int)
    p.add_argument("--limit", type=int, help="debug: only the first N questions per split")
    p.add_argument("--golden")
    p.add_argument("--out-dir")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("check-retrieval", parents=[common], help="gold-span hit check on samples")
    p.add_argument("--questions", default="examples/sample_questions.yaml")
    p.add_argument("--top-k", type=int, default=5)
    p.set_defaults(func=cmd_check_retrieval)
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252, not UTF-8
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except LegalRagError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
