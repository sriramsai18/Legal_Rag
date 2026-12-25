"""Dense retrieval: embedders (config-driven) and a FAISS flat inner-product index."""

from __future__ import annotations

import math
import os
import re
import zlib
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import faiss
import numpy as np
from numpy.typing import NDArray

from legalrag.config import EmbeddingConfig
from legalrag.errors import ConfigError
from legalrag.local_models import resolve_local_model

Vectors = NDArray[np.float32]


class Embedder(Protocol):
    name: str
    dim: int

    def encode_documents(self, texts: Sequence[str]) -> Vectors: ...

    def encode_queries(self, texts: Sequence[str]) -> Vectors: ...


def _resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


class SentenceTransformerEmbedder:
    """Wraps a sentence-transformers model (default: BAAI/bge-small-en-v1.5), L2-normalised.

    ``offline=True`` loads only from disk (a directory path, or a repo id found in the local
    Hugging Face cache) and fails with a clear message instead of attempting a download.
    """

    def __init__(
        self,
        model_name: str,
        query_prefix: str,
        batch_size: int,
        device: str = "auto",
        offline: bool = False,
    ) -> None:
        local = resolve_local_model(model_name)
        if offline and local is None:
            raise ConfigError(
                f"offline mode: model '{model_name}' was not found on disk. Run "
                "`legalrag list-models` to see what is installed, point embedding.model_name at a "
                "local directory, or download it once while online."
            )
        if local is not None and local.is_dir() and not (local / "modules.json").exists():
            raise ConfigError(
                f"{local} has no modules.json (sentence-transformers config). Loading it anyway "
                "would silently use mean pooling, but BGE models need CLS pooling and the "
                "embeddings would be wrong. Fetch only the missing config files, once, while "
                "online:\n"
                '  python -c "from huggingface_hub import snapshot_download as d; '
                f"d('{model_name}', allow_patterns=['modules.json','1_Pooling/*',"
                "'sentence_bert_config.json','config_sentence_transformers.json'])\""
            )
        if offline:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ConfigError(
                "sentence-transformers is not installed; run `uv sync --extra dense`"
            ) from exc
        self._model = SentenceTransformer(
            str(local) if local is not None else model_name,
            device=_resolve_device(device),
            local_files_only=offline,
        )
        self.name = f"st:{model_name}"
        self._prefix = query_prefix
        self._batch = batch_size
        # Probe instead of calling a getter: its name changed across sentence-transformers majors.
        self.dim = int(self._encode(["dimension probe"]).shape[1])

    def _encode(self, texts: Sequence[str]) -> Vectors:
        out = self._model.encode(
            list(texts),
            batch_size=self._batch,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(out, dtype=np.float32)

    def encode_documents(self, texts: Sequence[str]) -> Vectors:
        return self._encode(texts)

    def encode_queries(self, texts: Sequence[str]) -> Vectors:
        return self._encode([self._prefix + t for t in texts])


class HashingEmbedder:
    """Deterministic feature-hashing bag-of-words embedder.

    NOT a semantic model: it exists so tests and offline smoke runs can exercise the dense code
    path (FAISS, scope filtering, fusion) without downloading model weights. Never report its
    retrieval numbers as dense-retrieval quality.
    """

    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _encode_one(self, text: str) -> Vectors:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token, tf in Counter(re.findall(r"[a-z0-9]+", text.lower())).items():
            h = zlib.crc32(token.encode("utf-8"))
            vec[h % self.dim] += (1.0 if (h >> 16) & 1 else -1.0) * (1.0 + math.log(tf))
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def encode_documents(self, texts: Sequence[str]) -> Vectors:
        return np.stack([self._encode_one(t) for t in texts]).astype(np.float32)

    def encode_queries(self, texts: Sequence[str]) -> Vectors:
        return self.encode_documents(texts)


def build_embedder(cfg: EmbeddingConfig) -> Embedder:
    if cfg.backend == "hashing":
        return HashingEmbedder(cfg.hashing_dim)
    return SentenceTransformerEmbedder(
        cfg.model_name, cfg.query_prefix, cfg.batch_size, cfg.device, cfg.offline
    )


class DenseIndex:
    """Exact inner-product search over L2-normalised vectors, with row-level scope filtering."""

    def __init__(self, vectors: Vectors) -> None:
        if vectors.ndim != 2 or vectors.shape[0] == 0:
            raise ValueError("vectors must be a non-empty 2-D array")
        self._index: faiss.Index = faiss.IndexFlatIP(int(vectors.shape[1]))
        self._index.add(np.ascontiguousarray(vectors, dtype=np.float32))
        self.size = int(vectors.shape[0])

    def search(
        self, query: Vectors, k: int, allowed_rows: Sequence[int]
    ) -> list[tuple[int, float]]:
        if not allowed_rows:
            return []
        params = faiss.SearchParameters()
        params.sel = faiss.IDSelectorBatch(np.asarray(allowed_rows, dtype=np.int64))
        q = np.ascontiguousarray(query.reshape(1, -1), dtype=np.float32)
        scores, rows = self._index.search(q, min(k, len(allowed_rows)), params=params)
        return [(int(r), float(s)) for r, s in zip(rows[0], scores[0], strict=True) if r != -1]

    def save(self, path: Path) -> None:
        faiss.write_index(self._index, str(path))

    @classmethod
    def load(cls, path: Path) -> DenseIndex:
        obj = cls.__new__(cls)
        obj._index = faiss.read_index(str(path))
        obj.size = int(obj._index.ntotal)
        return obj
