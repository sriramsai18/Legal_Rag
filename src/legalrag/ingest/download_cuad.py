"""Fetch CUAD annotations (GitHub) and contract PDFs (Zenodo), and write the sample manifest."""

from __future__ import annotations

import json
import random
import zipfile
from pathlib import Path
from typing import Literal

import httpx
from pydantic import BaseModel

from legalrag.config import CuadConfig
from legalrag.ingest.canonical import slugify_title


class ManifestEntry(BaseModel):
    doc_id: str
    title: str
    pdf: str | None = None  # path relative to the repo root
    pdf_source: Literal["cuad", "synthetic"] | None = None


def download_file(url: str, dest: Path, timeout_s: float = 600.0) -> Path:
    """Stream ``url`` to ``dest`` (skipped if it already exists). Raises httpx errors on failure."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with (
        httpx.Client(follow_redirects=True, timeout=timeout_s) as client,
        client.stream("GET", url) as response,
    ):
        response.raise_for_status()
        with tmp.open("wb") as handle:
            for block in response.iter_bytes():
                handle.write(block)
    tmp.replace(dest)
    return dest


def fetch_annotations(
    cfg: CuadConfig,
    raw_dir: Path,
    zip_path: Path | None = None,
    annotations_path: Path | None = None,
) -> Path:
    """Place CUADv1.json in ``raw_dir``: from a local file, from CUAD_v1.zip, or from GitHub."""
    target = raw_dir / "CUADv1.json"
    if target.exists():
        return target
    raw_dir.mkdir(parents=True, exist_ok=True)
    if annotations_path is not None:
        target.write_bytes(annotations_path.read_bytes())
        return target
    if zip_path is not None:
        with zipfile.ZipFile(zip_path) as zf:
            member = next(
                (
                    n
                    for n in zf.namelist()
                    if Path(n).name.lower() in ("cuad_v1.json", "cuadv1.json")
                ),
                None,
            )
            if member is not None:
                target.write_bytes(zf.read(member))
                return target
    archive = download_file(cfg.github_zip_url, raw_dir / "cuad_data.zip")
    with zipfile.ZipFile(archive) as zf:
        member = next(n for n in zf.namelist() if n.endswith("CUADv1.json"))
        target.write_bytes(zf.read(member))
    return target


def select_sample(titles: list[str], size: int, seed: int) -> list[str]:
    """Deterministic sample: seeded draw from the sorted title list."""
    ordered = sorted(titles)
    return sorted(random.Random(seed).sample(ordered, min(size, len(ordered))))


def build_manifest(titles: list[str]) -> list[ManifestEntry]:
    entries = [ManifestEntry(doc_id=slugify_title(t), title=t) for t in titles]
    ids = [e.doc_id for e in entries]
    if len(set(ids)) != len(ids):
        raise ValueError("doc_id collision in sample; adjust slugify_title")
    return entries


def write_manifest(entries: list[ManifestEntry], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [e.model_dump() for e in entries]
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def read_manifest(path: Path) -> list[ManifestEntry]:
    return [ManifestEntry.model_validate(e) for e in json.loads(path.read_text(encoding="utf-8"))]


def extract_pdfs(
    zip_path: Path, entries: list[ManifestEntry], out_dir: Path
) -> tuple[list[ManifestEntry], list[str]]:
    """Pull the sampled contracts' PDFs out of CUAD_v1.zip (matched by file-name stem == title)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = {e.title.casefold(): e for e in entries}
    wanted_slug = {slugify_title(e.title): e for e in entries}
    found: dict[str, str] = {}
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            if not name.lower().endswith(".pdf"):
                continue
            stem = Path(name).stem
            entry = wanted.get(stem.casefold()) or wanted_slug.get(slugify_title(stem))
            if entry is None or entry.doc_id in found:
                continue
            dest = out_dir / f"{entry.doc_id}.pdf"
            dest.write_bytes(zf.read(name))
            found[entry.doc_id] = dest.as_posix()  # same manifest on every OS
    updated = [
        e.model_copy(
            update={"pdf": found.get(e.doc_id), "pdf_source": "cuad" if e.doc_id in found else None}
        )
        for e in entries
    ]
    missing = [e.title for e in updated if e.pdf is None]
    return updated, missing
