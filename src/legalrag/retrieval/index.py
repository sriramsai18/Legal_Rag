"""On-disk chunk store and index metadata."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

from legalrag.schemas import Chunk


class IndexMeta(BaseModel):
    corpus_version: str
    chunk_count: int
    embedding_name: str
    embedding_dim: int
    canonical_versions: dict[str, str]  # doc_id -> canonical_version


CHUNKS_FILE = "chunks.jsonl"
META_FILE = "meta.json"
DENSE_FILE = "dense.faiss"


def save_chunks(index_dir: Path, chunks: list[Chunk], meta: IndexMeta) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    with (index_dir / CHUNKS_FILE).open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(chunk.model_dump_json() + "\n")
    (index_dir / META_FILE).write_text(meta.model_dump_json(indent=2) + "\n", encoding="utf-8")


def load_chunks(index_dir: Path) -> tuple[list[Chunk], IndexMeta]:
    with (index_dir / CHUNKS_FILE).open(encoding="utf-8") as handle:
        chunks = [Chunk.model_validate_json(line) for line in handle if line.strip()]
    meta = IndexMeta.model_validate_json((index_dir / META_FILE).read_text(encoding="utf-8"))
    return chunks, meta


def embedding_text(chunk: Chunk) -> str:
    """Text embedded for dense retrieval: legal context header + chunk text."""
    return f"{chunk.context_header}\n{chunk.text}"


def keyword_text(chunk: Chunk) -> str:
    """Text indexed by BM25: parent section titles + chunk text."""
    return f"{' '.join(chunk.section_path)}\n{chunk.text}"
