"""Typed settings loaded from YAML, with a few environment overrides for secrets/endpoints."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import BaseModel, Field, model_validator

from legalrag.errors import ConfigError


class PathsConfig(BaseModel):
    data_dir: Path = Path("data")


class CuadConfig(BaseModel):
    github_zip_url: str
    zenodo_zip_url: str
    sample_size: int = Field(default=20, ge=1)
    sample_seed: int = 13


class ChunkConfig(BaseModel):
    max_chars: int = Field(default=2000, ge=200)
    min_chars: int = Field(default=150, ge=0)


class AlignConfig(BaseModel):
    anchor_chars: int = Field(default=40, ge=8)
    max_length_ratio: float = Field(default=1.3, ge=1.0)
    max_occurrences: int = Field(default=200, ge=1)


class IngestConfig(BaseModel):
    extractor_version: str = "pymupdf-words-v1"
    chunk: ChunkConfig = ChunkConfig()
    align: AlignConfig = AlignConfig()


class EmbeddingConfig(BaseModel):
    backend: Literal["sentence_transformers", "hashing"] = "sentence_transformers"
    model_name: str = "BAAI/bge-small-en-v1.5"
    query_prefix: str = ""
    batch_size: int = Field(default=32, ge=1)
    hashing_dim: int = Field(default=1024, ge=64)
    device: str = "auto"  # "auto" (CUDA if available), "cpu" or "cuda"
    offline: bool = False  # never touch the network; model must already be on disk


class RetrievalConfig(BaseModel):
    candidate_k: int = Field(default=20, ge=1)
    top_k: int = Field(default=5, ge=1)
    rrf_k: int = Field(default=60, ge=1)


class RerankConfig(BaseModel):
    model_name: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    blend: bool = (
        False  # order by hybrid rank and reranker rank together, not by the reranker alone
    )
    candidate_k: int = Field(default=20, ge=1)  # hybrid candidates per contract
    batch_size: int = Field(default=8, ge=1)
    max_length: int = Field(default=512, ge=64)
    device: str = "auto"
    offline: bool = False


class VerifierConfig(BaseModel):
    model_name: str = "cross-encoder/nli-deberta-v3-small"
    min_entailment: float = Field(default=0.5, ge=0, le=1)
    check_relevance: bool = True  # one extra LLM call per supported statement
    relevance_prompt: Literal["relevance-v1", "relevance-v2"] = "relevance-v1"
    # Other LLMs on the same server that must all agree, separated by commas; empty = off.
    second_model: str = ""
    check_subject: bool = False  # rules: the clause must mention what the question is about
    # A model trained for this one question: does the clause answer it? "checker/judge@4e6077c3"
    # names the folder and the start of the weights' SHA-256. Empty = off. With check_relevance
    # both must agree; without it, this model replaces the LLM's check.
    judge_model: str = ""
    judge_min: float = Field(default=0.0, ge=0, lt=1)  # probability it needs; no default on purpose
    # Below judge_min the statement is shown with a warning instead of being withheld.
    judge_warns: bool = False
    window_chars: int = Field(default=600, ge=100)  # premise window; short premises suit NLI
    batch_size: int = Field(default=16, ge=1)
    max_length: int = Field(default=512, ge=64)
    device: str = "auto"
    offline: bool = False

    @model_validator(mode="after")
    def _judge_needs_a_limit(self) -> Self:
        if bool(self.judge_model) != (self.judge_min > 0):
            raise ValueError("set verifier.judge_model and verifier.judge_min together")
        if self.judge_warns and not (self.judge_model and self.check_relevance):
            raise ValueError(
                "verifier.judge_warns needs judge_model, and check_relevance to withhold"
            )
        return self

    @property
    def second_models(self) -> list[str]:
        return [m.strip() for m in self.second_model.split(",") if m.strip()]


class AnswerConfig(BaseModel):
    """Choices the experiment runner compares; the defaults are the measured baseline."""

    prompt: Literal["answer-v2", "answer-v3-verbatim", "answer-v3-triage", "answer-v4-plain"] = (
        "answer-v2"
    )
    exact_quotes: bool = False  # show only the contract's own words, or nothing
    second_look: bool = False  # nothing accepted: try once more with the next best excerpts
    complete_quotes: bool = False  # extend a quote that stops before a condition
    rewrite_query: bool = False  # one extra LLM call: also search in contract wording


class CacheConfig(BaseModel):
    # Deliberately strict: a false hit answers a different question.
    min_similarity: float = Field(default=0.95, ge=0, le=1)


class LLMConfig(BaseModel):
    base_url: str = "http://localhost:11434/v1"
    model: str = ""
    revision: str = ""  # set by the experiment runner when the model behind the name has changed
    api_key_env: str = "LLM_API_KEY"
    temperature: float = 0.0
    max_tokens: int = Field(default=600, ge=1)
    timeout_s: float = Field(default=60.0, gt=0)
    max_retries: int = Field(default=3, ge=0)


class EvalConfig(BaseModel):
    golden_path: Path = Path("golden/golden_v1.yaml")
    reports_dir: Path = Path("reports")
    # Settings of a separate gate set (own contracts and questions). Empty: the golden set's own
    # gate split.
    gate_settings: Path | None = None
    n_relevancy_questions: int = Field(default=3, ge=1)
    # The judge needs a generous token budget (reasoning models) and is never the default
    # generator: leave ``model`` empty to skip judged metrics rather than self-judge by accident.
    judge: LLMConfig = LLMConfig(max_tokens=1500, timeout_s=300.0, max_retries=2)


class ServeConfig(BaseModel):
    # The contracts the app offers (config/library.yaml). Empty: everything that is indexed.
    library: Path | None = None


class Settings(BaseModel):
    paths: PathsConfig = PathsConfig()
    cuad: CuadConfig
    ingest: IngestConfig = IngestConfig()
    embedding: EmbeddingConfig = EmbeddingConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    rerank: RerankConfig = RerankConfig()
    verifier: VerifierConfig = VerifierConfig()
    answer: AnswerConfig = AnswerConfig()
    cache: CacheConfig = CacheConfig()
    llm: LLMConfig = LLMConfig()
    eval: EvalConfig = EvalConfig()
    serve: ServeConfig = ServeConfig()

    @property
    def raw_dir(self) -> Path:
        return self.paths.data_dir / "raw"

    @property
    def canonical_dir(self) -> Path:
        return self.paths.data_dir / "canonical"

    @property
    def index_dir(self) -> Path:
        return self.paths.data_dir / "index"

    @property
    def judge_cache_path(self) -> Path:
        return self.paths.data_dir / "eval_cache" / "judge.jsonl"

    @property
    def answer_cache_path(self) -> Path:
        return self.paths.data_dir / "answer_cache" / "answers.sqlite3"

    @property
    def review_path(self) -> Path:
        return self.paths.data_dir / "reviews" / "reviews.sqlite3"

    @property
    def trace_dir(self) -> Path:
        return self.paths.data_dir / "traces"

    @property
    def manifest_path(self) -> Path:
        return self.paths.data_dir / "manifest.json"


def merge_settings(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        old = merged.get(key)
        merged[key] = (
            merge_settings(old, value)
            if isinstance(old, dict) and isinstance(value, dict)
            else value
        )
    return merged


def _read_yaml(path: Path) -> dict[str, Any]:
    """One settings file; ``extends: other.yaml`` (same folder) supplies the defaults."""
    if not path.is_file():
        raise ConfigError(f"settings file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ConfigError(f"settings file is not a mapping: {path}")
    parent = raw.pop("extends", None)
    promotions = raw.pop("promotions", None)
    settings: dict[str, Any] = raw
    if parent is not None:
        if (path.parent / str(parent)).resolve() == path.resolve():
            raise ConfigError(f"{path} extends itself")
        settings = merge_settings(_read_yaml(path.parent / str(parent)), settings)
    if promotions is not None:
        for entry in read_promotions(path.parent / str(promotions)):
            settings = merge_settings(settings, entry["set"])
    return settings


def read_promotions(path: Path) -> list[dict[str, Any]]:
    """Settings that won on dev and passed the gate split, oldest first (config/promoted.yaml)."""
    if not path.is_file():
        raise ConfigError(f"promotions file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    entries = raw.get("promoted") if isinstance(raw, dict) else None
    if not isinstance(entries, list) or not all(
        isinstance(e, dict) and "name" in e and isinstance(e.get("set"), dict) for e in entries
    ):
        raise ConfigError(f"{path} needs a list 'promoted' of entries with 'name' and 'set'")
    return entries


def load_settings(path: Path | None = None) -> Settings:
    """Load settings from ``path``, ``$LEGALRAG_CONFIG`` or ``config/settings.yaml``.

    ``LLM_BASE_URL`` and ``LLM_MODEL`` override the YAML (empty values are ignored).
    """
    config_path = path or Path(os.environ.get("LEGALRAG_CONFIG", "config/settings.yaml"))
    settings = Settings.model_validate(_read_yaml(config_path))
    base_url = os.environ.get("LLM_BASE_URL", "").strip()
    model = os.environ.get("LLM_MODEL", "").strip()
    if base_url:
        settings.llm.base_url = base_url
    if model:
        settings.llm.model = model
    return settings
