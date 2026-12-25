"""Environment checks for running the project on a local machine (GPU, models, endpoint, data)."""

from __future__ import annotations

import importlib.util
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import httpx

from legalrag.config import Settings
from legalrag.ingest.download_cuad import read_manifest
from legalrag.local_models import resolve_local_model

Status = Literal["OK", "WARN", "FAIL"]


@dataclass(frozen=True)
class Check:
    status: Status
    name: str
    detail: str


def _gpu_checks() -> list[Check]:
    checks: list[Check] = []
    smi = shutil.which("nvidia-smi")
    if smi is None:
        checks.append(
            Check("WARN", "NVIDIA driver", "nvidia-smi not found; GPU features unavailable")
        )
    else:
        try:
            out = subprocess.run(
                [smi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            ).stdout.strip()
            checks.append(Check("OK", "NVIDIA GPU", out or "nvidia-smi returned no devices"))
        except (OSError, subprocess.SubprocessError) as exc:
            checks.append(Check("WARN", "NVIDIA GPU", f"nvidia-smi failed: {exc}"))
    if importlib.util.find_spec("torch") is None:
        checks.append(
            Check(
                "WARN",
                "PyTorch",
                "not installed (needed for the bge embedder: uv sync --extra dense)",
            )
        )
    else:
        import torch

        cuda = bool(torch.cuda.is_available())
        cuda_text = (
            f"available: {torch.cuda.get_device_name(0)}"
            if cuda
            else "NOT available (CPU-only build or no driver)"
        )
        detail = f"torch {torch.__version__}, CUDA {cuda_text}"
        checks.append(Check("OK" if cuda else "WARN", "PyTorch", detail))
    return checks


def _llm_check(settings: Settings) -> list[Check]:
    cfg = settings.llm
    try:
        response = httpx.get(cfg.base_url.rstrip("/") + "/models", timeout=2.0)
        response.raise_for_status()
        ids = [str(m.get("id")) for m in response.json().get("data", []) if isinstance(m, dict)]
    except (httpx.HTTPError, ValueError):
        reachable = Check(
            "WARN", "LLM endpoint", f"{cfg.base_url} not reachable (start Ollama / your server)"
        )
        model = Check(
            "WARN",
            "LLM model",
            "not set" if not cfg.model else f"'{cfg.model}' (endpoint unreachable)",
        )
        return [reachable, model]
    reachable = Check("OK", "LLM endpoint", f"{cfg.base_url}: {len(ids)} model(s) listed")
    if not cfg.model:
        return [
            reachable,
            Check("WARN", "LLM model", f"not set; set LLM_MODEL to one of: {', '.join(ids[:8])}"),
        ]
    if cfg.model not in ids:
        return [
            reachable,
            Check(
                "WARN", "LLM model", f"'{cfg.model}' not served; available: {', '.join(ids[:8])}"
            ),
        ]
    return [reachable, Check("OK", "LLM model", cfg.model)]


def _encoder_check(role: str, name: str) -> Check:
    path = resolve_local_model(name)
    if path is None or not (path / "config.json").exists():
        return Check(
            "WARN", role, f"{name} not on disk; run `legalrag fetch-models` (Stage 3 only)"
        )
    return Check("OK", role, f"{name} found at {path}")


def run_doctor(settings: Settings) -> list[Check]:
    checks = [
        Check(
            "OK" if sys.version_info >= (3, 12) else "FAIL",
            "Python",
            f"{platform.python_version()} on {platform.system()} {platform.machine()}",
        )
    ]
    checks += _gpu_checks()
    emb = settings.embedding
    if emb.backend == "hashing":
        checks.append(
            Check("WARN", "Embedding model", "hashing backend (non-semantic test backend)")
        )
    else:
        path = resolve_local_model(emb.model_name)
        if path is not None and path.is_dir() and not (path / "modules.json").exists():
            checks.append(
                Check("FAIL", "Embedding model", f"{path} has no modules.json (wrong pooling risk)")
            )
        elif path is not None:
            checks.append(Check("OK", "Embedding model", f"{emb.model_name} found at {path}"))
        else:
            level: Status = "FAIL" if emb.offline else "WARN"
            hint = "offline mode cannot download" if emb.offline else "will be downloaded"
            checks.append(Check(level, "Embedding model", f"{emb.model_name} not on disk ({hint})"))
    checks += [
        _encoder_check("Reranker", settings.rerank.model_name),
        _encoder_check("NLI verifier", settings.verifier.model_name),
    ]
    checks += _llm_check(settings)
    if not settings.manifest_path.exists():
        checks.append(
            Check("WARN", "Manifest", f"{settings.manifest_path} missing; run `legalrag download`")
        )
    else:
        entries = read_manifest(settings.manifest_path)
        with_pdf = [e for e in entries if e.pdf and Path(e.pdf).exists()]
        synthetic = any(e.pdf_source == "synthetic" for e in entries)
        status: Status = "OK" if len(with_pdf) == len(entries) and not synthetic else "WARN"
        note = " (SYNTHETIC dev PDFs)" if synthetic else ""
        checks.append(
            Check(status, "Contract PDFs", f"{len(with_pdf)}/{len(entries)} present{note}")
        )
    chunks = settings.index_dir / "chunks.jsonl"
    checks.append(
        Check(
            "OK" if chunks.exists() else "WARN",
            "Index",
            str(chunks) if chunks.exists() else "not built; run `legalrag ingest`",
        )
    )
    return checks
