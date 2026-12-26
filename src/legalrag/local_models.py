"""Discover locally downloaded models and read their parameter counts without loading them.

Runs standalone with only the Python standard library:
``python src/legalrag/local_models.py [--path DIR ...] [--json]``.

Supported: the Hugging Face hub cache, Ollama's model store, GGUF files (LM Studio, llama.cpp, ...)
and plain directories in Hugging Face format. Parameter counts are exact where the file format
stores tensor shapes (safetensors, GGUF) and a labelled estimate otherwise.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

# Default models named in the project spec (lower-case repo id -> role).
SPEC_MODELS = {
    "baai/bge-small-en-v1.5": "embeddings (spec default)",
    "baai/bge-reranker-base": "reranker (spec default)",
    "cross-encoder/ms-marco-minilm-l-6-v2": "reranker (spec fallback)",
    "cross-encoder/nli-deberta-v3-small": "NLI verifier (spec default)",
    "qwen/qwen2.5-1.5b-instruct": "LoRA base (spec default)",
}

_ST_DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1,
                   "U8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1}  # fmt: skip
_TORCH_DTYPE_BYTES = {"float32": 4, "float16": 2, "bfloat16": 2}
# ggml tensor type ids (ggml.h) and llama "file type" ids used in GGUF metadata.
_GGML_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
               9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
               15: "Q8_K", 30: "BF16"}  # fmt: skip
_GGUF_FILE_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1",
                    10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S",
                    15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 32: "BF16"}  # fmt: skip
_EMBEDDING_ARCHS = frozenset({"bert", "nomic-bert", "nomic-bert-moe", "jina-bert-v2"})


@dataclass
class LocalModel:
    source: str  # huggingface-cache | ollama | gguf-file | hf-format-dir
    name: str
    path: str
    size_bytes: int
    format: str
    parameters: int | None
    parameters_how: str
    precision: str | None = None  # dtype (safetensors) or quantisation (GGUF)
    architecture: str | None = None
    role_hint: str | None = None
    spec_match: str | None = None
    details: dict[str, str | int] = field(default_factory=dict)


def format_params(count: int | None) -> str:
    if count is None:
        return "?"
    if count >= 10**9:
        return f"{count / 1e9:.2f}B"
    if count >= 10**6:
        return f"{count / 1e6:.1f}M"
    return str(count)


# ---------------------------------------------------------------- safetensors


def safetensors_parameters(paths: Iterable[Path]) -> tuple[int, str | None]:
    """Exact parameter count from safetensors headers (no tensor data is read)."""
    total = 0
    by_dtype: Counter[str] = Counter()
    for path in paths:
        with path.open("rb") as handle:
            raw = handle.read(8)
            if len(raw) < 8:
                raise ValueError(f"{path.name}: truncated safetensors file")
            (header_len,) = struct.unpack("<Q", raw)
            if header_len > 200_000_000:
                raise ValueError(f"{path.name}: implausible safetensors header")
            header: dict[str, Any] = json.loads(handle.read(header_len))
        for key, info in header.items():
            if key == "__metadata__":
                continue
            count = math.prod(info["shape"])
            total += count
            by_dtype[str(info["dtype"])] += count
    return total, (by_dtype.most_common(1)[0][0] if by_dtype else None)


# ----------------------------------------------------------------------- GGUF

_SCALAR_FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
               10: "<Q", 11: "<q", 12: "<d"}  # fmt: skip


class _Reader:
    def __init__(self, handle: BinaryIO) -> None:
        self._h = handle

    def read(self, n: int) -> bytes:
        data = self._h.read(n)
        if len(data) != n:
            raise EOFError("truncated GGUF file")
        return data

    def unpack(self, fmt: str) -> Any:
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        length = int(self.unpack("<Q"))
        if length > 10_000_000:
            raise ValueError("implausible GGUF string length")
        return self.read(length).decode("utf-8", "replace")

    def skip(self, n: int) -> None:
        self._h.seek(n, 1)


def _read_value(reader: _Reader, vtype: int) -> int | float | bool | str | None:
    fmt = _SCALAR_FMT.get(vtype)
    if fmt is not None:
        return reader.unpack(fmt)  # type: ignore[no-any-return]
    if vtype == 8:
        return reader.string()
    if vtype == 9:  # array: skipped (tokenizer vocabularies are huge); only its size is consumed
        element_type = int(reader.unpack("<I"))
        length = int(reader.unpack("<Q"))
        element_fmt = _SCALAR_FMT.get(element_type)
        if element_fmt is not None:
            reader.skip(struct.calcsize(element_fmt) * length)
        elif element_type == 8:
            for _ in range(length):
                reader.skip(int(reader.unpack("<Q")))
        else:
            raise ValueError(f"unsupported GGUF array element type {element_type}")
        return None
    raise ValueError(f"unsupported GGUF value type {vtype}")


@dataclass(frozen=True)
class GgufInfo:
    metadata: dict[str, int | float | bool | str]
    parameters: int
    quantization: str | None


def read_gguf(path: Path) -> GgufInfo:
    """Parse a GGUF header: metadata plus tensor shapes, giving an exact parameter count."""
    with path.open("rb") as handle:
        reader = _Reader(handle)
        if reader.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        version = int(reader.unpack("<I"))
        if version < 2:
            raise ValueError(f"unsupported GGUF version {version}")
        n_tensors, n_kv = int(reader.unpack("<Q")), int(reader.unpack("<Q"))
        if n_tensors > 1_000_000 or n_kv > 1_000_000:
            raise ValueError("implausible GGUF counts")
        metadata: dict[str, int | float | bool | str] = {}
        for _ in range(n_kv):
            key = reader.string()
            value = _read_value(reader, int(reader.unpack("<I")))
            if value is not None:
                metadata[key] = value
        total = 0
        by_type: Counter[int] = Counter()
        for _ in range(n_tensors):
            reader.string()
            n_dims = int(reader.unpack("<I"))
            if n_dims > 8:
                raise ValueError("implausible tensor rank")
            count = math.prod(int(reader.unpack("<Q")) for _ in range(n_dims))
            ggml_type = int(reader.unpack("<I"))
            reader.unpack("<Q")  # data offset
            total += count
            by_type[ggml_type] += count
    file_type = metadata.get("general.file_type")
    quant: str | None = _GGUF_FILE_TYPES.get(file_type) if isinstance(file_type, int) else None
    if quant is None and by_type:
        top = by_type.most_common(1)[0][0]
        quant = _GGML_TYPES.get(top, f"ggml-type-{top}")
    return GgufInfo(metadata, total, quant)


def _gguf_model(path: Path, name: str, source: str, size_bytes: int) -> LocalModel:
    try:
        info = read_gguf(path)
    except (ValueError, EOFError, OSError, struct.error) as exc:
        return LocalModel(
            source=source,
            name=name,
            path=str(path),
            size_bytes=size_bytes,
            format="gguf",
            parameters=None,
            parameters_how=f"unreadable GGUF: {exc}",
        )
    arch = info.metadata.get("general.architecture")
    arch_s = str(arch) if arch is not None else None
    details: dict[str, str | int] = {}
    for label, key in (("context_length", "context_length"), ("layers", "block_count"),
                       ("hidden_size", "embedding_length")):  # fmt: skip
        value = info.metadata.get(f"{arch_s}.{key}")
        if isinstance(value, int):
            details[label] = value
    return LocalModel(
        source=source, name=name, path=str(path), size_bytes=size_bytes, format="gguf",
        parameters=info.parameters, parameters_how="GGUF tensor shapes (exact)",
        precision=info.quantization, architecture=arch_s,
        role_hint="embedding model" if arch_s in _EMBEDDING_ARCHS else "LLM (text generation)",
        details=details,
    )  # fmt: skip


# ------------------------------------------------------- Hugging Face formats


def _load_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))  # tolerate a BOM
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


_TEXT_ENCODER_TYPES = frozenset(
    {
        "bert", "roberta", "xlm-roberta", "deberta", "deberta-v2", "electra", "mpnet",
        "distilbert", "modernbert", "nomic_bert", "albert", "camembert",
    }
)  # fmt: skip
_CAUSAL_LM_TYPES = frozenset(
    {
        "llama", "mistral", "mixtral", "qwen2", "qwen3", "gemma", "gemma2", "gemma3",
        "gemma3_text", "phi", "phi3", "falcon", "gpt2", "gpt_neox", "stablelm", "olmo", "opt",
    }
)  # fmt: skip
TEXT_ENCODER_ROLE = "text encoder (embedding-capable, no sentence-transformers config)"


def _role_from_config(directory: Path, config: dict[str, Any]) -> str | None:
    archs = [str(a) for a in config.get("architectures") or []]
    model_type = str(config.get("model_type", ""))
    if (directory / "modules.json").exists() or (directory / "sentence_bert_config.json").exists():
        return "embedding model (sentence-transformers)"
    if any(a.endswith("ForSequenceClassification") for a in archs):
        return "classifier / cross-encoder (reranker or NLI)"
    if any(a.endswith(("ForCausalLM", "LMHeadModel")) for a in archs) or (
        model_type in _CAUSAL_LM_TYPES
    ):
        return "LLM (text generation)"
    if model_type in _TEXT_ENCODER_TYPES:
        return TEXT_ENCODER_ROLE
    return "other (vision / audio / multimodal / unknown)" if archs or model_type else None


def describe_hf_dir(
    directory: Path, name: str, source: str, size_bytes: int | None = None
) -> LocalModel:
    files = [p for p in directory.iterdir() if p.is_file()]
    config = _load_json(directory / "config.json")
    safetensors = sorted({p.resolve() for p in files if p.suffix == ".safetensors"})
    torch_bins = [p for p in files if p.suffix == ".bin" and p.name.startswith("pytorch_model")]
    ggufs = [p for p in files if p.suffix == ".gguf"]
    if size_bytes is None:
        size_bytes = sum(p.stat().st_size for p in files)

    params: int | None = None
    how, precision, fmt = "no weight files found", None, "unknown"
    try:
        if safetensors:
            params, precision = safetensors_parameters(safetensors)
            how, fmt = "safetensors headers (exact)", "safetensors"
        elif torch_bins:
            width = _TORCH_DTYPE_BYTES.get(str(config.get("torch_dtype", "float32")), 4)
            params = sum(p.stat().st_size for p in torch_bins) // width
            how, fmt = "estimated from pytorch .bin file size", "pytorch-bin"
            precision = str(config.get("torch_dtype") or "float32?")
        elif ggufs:
            return _gguf_model(ggufs[0], name, source, size_bytes)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        params, how = None, f"unreadable weights: {exc}"

    details: dict[str, str | int] = {}
    for key in ("model_type", "hidden_size", "num_hidden_layers", "vocab_size",
                "max_position_embeddings"):  # fmt: skip
        value = config.get(key)
        if isinstance(value, str | int):
            details[key] = value
    if "quantization_config" in config:
        details["note"] = "quantized weights: count covers packed tensors, not logical parameters"
    role = _role_from_config(directory, config)
    if role == TEXT_ENCODER_ROLE:
        details["note"] = (
            "no modules.json / pooling config: sentence-transformers would fall back to mean "
            "pooling, which is wrong for BGE models (they use CLS pooling)"
        )
    if not config and params is None:
        details["note"] = (
            "no config.json or weights in this snapshot: likely an incomplete download"
        )
    archs = config.get("architectures") or []
    return LocalModel(
        source=source, name=name, path=str(directory), size_bytes=size_bytes, format=fmt,
        parameters=params, parameters_how=how, precision=precision,
        architecture=str(archs[0]) if archs else None,
        role_hint=role,
        spec_match=SPEC_MODELS.get(name.lower()), details=details,
    )  # fmt: skip


def _dir_size(directory: Path) -> int:
    """Real disk usage of a repo folder: every distinct file once.

    Counting only ``blobs/`` under-reports on Windows without symlink support, where Hugging Face
    moves the files into ``snapshots/`` and leaves ``blobs/`` (almost) empty.
    """
    seen: set[Path] = set()
    total = 0
    for path in directory.rglob("*"):
        try:
            if not path.is_file():
                continue
            key = path.resolve()
            if key in seen:
                continue
            seen.add(key)
            total += path.stat().st_size
        except OSError:
            continue
    return total


def _pick_snapshot(repo_dir: Path) -> Path | None:
    snapshots = repo_dir / "snapshots"
    if not snapshots.is_dir():
        return None
    ref = repo_dir / "refs" / "main"
    if ref.is_file():
        candidate = snapshots / ref.read_text(encoding="utf-8").strip()
        if candidate.is_dir():
            return candidate
    candidates = sorted(
        (p for p in snapshots.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime
    )
    return candidates[-1] if candidates else None


def hf_cache_dirs() -> list[Path]:
    """Hugging Face hub cache locations (env overrides first, then the default)."""
    found: list[Path] = []
    if os.environ.get("HF_HUB_CACHE"):
        found.append(Path(os.environ["HF_HUB_CACHE"]))
    if os.environ.get("HF_HOME"):
        found.append(Path(os.environ["HF_HOME"]) / "hub")
    if os.environ.get("SENTENCE_TRANSFORMERS_HOME"):
        found.append(Path(os.environ["SENTENCE_TRANSFORMERS_HOME"]))
    found.append(Path.home() / ".cache" / "huggingface" / "hub")
    unique: list[Path] = []
    for path in found:
        if path not in unique:
            unique.append(path)
    return unique


def scan_hf_cache(cache: Path) -> list[LocalModel]:
    models: list[LocalModel] = []
    for repo_dir in sorted(cache.glob("models--*")):
        name = repo_dir.name[len("models--") :].replace("--", "/")
        snapshot = _pick_snapshot(repo_dir)
        if snapshot is None or not any(snapshot.iterdir()):
            models.append(
                LocalModel(
                    source="huggingface-cache",
                    name=name,
                    path=str(repo_dir),
                    size_bytes=_dir_size(repo_dir),
                    format="unknown",
                    parameters=None,
                    parameters_how="no snapshot (incomplete download?)",
                )
            )
            continue
        models.append(describe_hf_dir(snapshot, name, "huggingface-cache", _dir_size(repo_dir)))
    return models


def own_models_dir() -> Path:
    """Models trained for this project. Outside the repo: large, and OneDrive would sync them."""
    if os.environ.get("LEGALRAG_MODELS"):
        return Path(os.environ["LEGALRAG_MODELS"])
    data = os.environ.get("LOCALAPPDATA") or Path.home() / ".local" / "share"
    return Path(data) / "legal-rag" / "models"


def weights_id(folder: Path) -> str:
    """The first 8 characters of the SHA-256 of the weights."""
    with (folder / "model.safetensors").open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()[:8]


def resolve_local_model(name: str, extra_cache_dirs: Sequence[Path] = ()) -> Path | None:
    """Find ``name`` (repo id or directory) on disk, or None. Used for offline loading.

    ``folder@weights`` is a model of our own; the part after "@" is checked when it is loaded.
    """
    if "@" in name:
        own = own_models_dir() / name.partition("@")[0]
        return own if own.is_dir() else None
    direct = Path(name).expanduser()
    if direct.is_dir():
        return direct
    folder = "models--" + name.replace("/", "--")
    for cache in [*extra_cache_dirs, *hf_cache_dirs()]:
        snapshot = _pick_snapshot(cache / folder)
        if snapshot is not None and any(snapshot.iterdir()):
            return snapshot
    legacy = Path.home() / ".cache" / "torch" / "sentence_transformers" / name.replace("/", "_")
    return legacy if legacy.is_dir() else None


# --------------------------------------------------------------------- Ollama


def ollama_root() -> Path:
    env = os.environ.get("OLLAMA_MODELS")
    return Path(env) if env else Path.home() / ".ollama" / "models"


def scan_ollama(root: Path) -> list[LocalModel]:
    manifests = root / "manifests"
    if not manifests.is_dir():
        return []
    models: list[LocalModel] = []
    for manifest in sorted(p for p in manifests.rglob("*") if p.is_file()):
        parts = manifest.relative_to(manifests).parts
        if len(parts) < 4:
            continue
        registry, namespace, model, tag = parts[0], parts[1], parts[-2], parts[-1]
        prefix = "" if registry == "registry.ollama.ai" else f"{registry}/"
        name = (
            f"{prefix}{model}:{tag}"
            if namespace == "library"
            else f"{prefix}{namespace}/{model}:{tag}"
        )
        data = _load_json(manifest)
        layers: list[dict[str, Any]] = [x for x in data.get("layers", []) if isinstance(x, dict)]
        layers += [data["config"]] if isinstance(data.get("config"), dict) else []
        size = sum(int(layer.get("size", 0)) for layer in layers)
        if tag == "cloud" or tag.endswith("-cloud"):
            models.append(
                LocalModel(
                    source="ollama",
                    name=name,
                    path=str(manifest),
                    size_bytes=size,
                    format="remote",
                    parameters=None,
                    parameters_how="remote model (no local weights)",
                    role_hint="remote (Ollama cloud)",
                    details={"note": "runs on Ollama's servers: needs internet; not offline"},
                )
            )
            continue
        blob = next(
            (layer for layer in layers if str(layer.get("mediaType", "")).endswith(".image.model")),
            None,
        )
        blob_path = root / "blobs" / str(blob["digest"]).replace(":", "-") if blob else None
        if blob_path is not None and blob_path.is_file():
            models.append(_gguf_model(blob_path, name, "ollama", size))
        else:
            models.append(
                LocalModel(
                    source="ollama",
                    name=name,
                    path=str(manifest),
                    size_bytes=size,
                    format="gguf",
                    parameters=None,
                    parameters_how="model blob missing",
                )
            )
    return models


# ------------------------------------------------------------- loose / driver


def default_loose_dirs() -> list[Path]:
    home = Path.home()
    return [home / ".lmstudio" / "models", home / ".cache" / "lm-studio" / "models",
            home / ".cache" / "torch" / "sentence_transformers", home / "models",
            Path.cwd() / "models"]  # fmt: skip


def scan_loose(root: Path) -> list[LocalModel]:
    """Find GGUF files and Hugging-Face-format directories under ``root``."""
    models: list[LocalModel] = []
    skip = {".git", "node_modules", "site-packages", "__pycache__"}
    for current, dirs, filenames in os.walk(root):
        dirs[:] = [d for d in dirs if d not in skip]
        here = Path(current)
        if "config.json" in filenames and any(
            f.endswith((".safetensors", ".bin")) for f in filenames
        ):
            models.append(
                describe_hf_dir(
                    here, str(here.relative_to(root)).replace("\\", "/"), "hf-format-dir"
                )
            )
            dirs[:] = []
            continue
        for filename in sorted(filenames):
            if filename.endswith(".gguf"):
                path = here / filename
                models.append(_gguf_model(path, path.stem, "gguf-file", path.stat().st_size))
    return models


def scan_all(extra_paths: Sequence[Path] = (), include_default: bool = True) -> list[LocalModel]:
    models: list[LocalModel] = []
    if include_default:
        for cache in hf_cache_dirs():
            if cache.is_dir():
                models += scan_hf_cache(cache)
        models += scan_ollama(ollama_root())
        for loose in default_loose_dirs():
            if loose.is_dir():
                models += scan_loose(loose)
    for extra in extra_paths:
        if extra.is_dir():
            models += scan_hf_cache(extra) if any(extra.glob("models--*")) else scan_loose(extra)
    seen: set[str] = set()
    unique: list[LocalModel] = []
    for model in models:
        key = str(Path(model.path).resolve())
        if key not in seen:
            seen.add(key)
            unique.append(model)
    return unique


# ------------------------------------------------------------------ rendering


def render_table(models: Sequence[LocalModel], show_paths: bool = False) -> str:
    if not models:
        return "No local models found in the default locations. Use --path DIR to scan elsewhere."
    lines = [f"{'SOURCE':<18}{'NAME':<46}{'PARAMS':>9}  {'PRECISION':<10}{'SIZE':>9}  ROLE"]
    for m in sorted(models, key=lambda x: (x.source, x.name)):
        spec = f"  <- {m.spec_match}" if m.spec_match else ""
        lines.append(
            f"{m.source:<18}{m.name[:44]:<46}{format_params(m.parameters):>9}  "
            f"{(m.precision or '-')[:9]:<10}{m.size_bytes / 1e9:>7.2f}GB  "
            f"{m.role_hint or '-'}{spec}"
        )
    lines.append("\nPARAMS come from: " + "; ".join(sorted({m.parameters_how for m in models})))
    found = {m.spec_match for m in models if m.spec_match}
    missing = [role for role in SPEC_MODELS.values() if role not in found]
    summary = f"Spec defaults found: {len(found)}/{len(SPEC_MODELS)}"
    lines.append(summary + (f"; missing: {', '.join(missing)}" if missing else ""))
    notes = [f"- {m.name}: {m.details['note']}" for m in models if "note" in m.details]
    if notes:
        lines += ["", "NOTES:", *notes]
    if show_paths:
        lines += ["", "PATHS:", *(f"- {m.name}: {m.path}" for m in models)]
    return "\n".join(lines)


def models_to_json(models: Sequence[LocalModel]) -> str:
    return json.dumps([asdict(m) for m in models], indent=2)


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="List locally downloaded models and parameters")
    parser.add_argument("--path", action="append", help="extra directory to scan (repeatable)")
    parser.add_argument("--no-default", action="store_true", help="skip the default locations")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--paths", action="store_true", help="also print where each model lives")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")
    models = scan_all([Path(p) for p in args.path or []], include_default=not args.no_default)
    print(models_to_json(models) if args.json else render_table(models, args.paths))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
