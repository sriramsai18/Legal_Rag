from __future__ import annotations

import json
import struct
import zipfile
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import httpx
import pytest

from legalrag.cli import main
from legalrag.config import CuadConfig
from legalrag.doctor import run_doctor
from legalrag.errors import ConfigError
from legalrag.ingest.download_cuad import fetch_annotations
from legalrag.local_models import (
    format_params,
    read_gguf,
    render_table,
    resolve_local_model,
    safetensors_parameters,
    scan_all,
    scan_hf_cache,
    scan_ollama,
)
from legalrag.retrieval.dense import SentenceTransformerEmbedder
from tests.conftest import make_settings

BYTES = {"F32": 4, "F16": 2, "BF16": 2}
REF_BYTES = len("abc123")  # the refs/main file also occupies disk


def write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int]]]) -> int:
    header: dict[str, object] = {"__metadata__": {"format": "pt"}}
    offset, params = 0, 0
    for name, (dtype, shape) in tensors.items():
        count = 1
        for dim in shape:
            count *= dim
        size = count * BYTES[dtype]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
        params += count
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * offset)
    return params


def write_gguf(
    path: Path, kv: list[tuple[str, int, object]], tensors: list[tuple[str, list[int], int]]
) -> None:
    def s(text: str) -> bytes:
        raw = text.encode()
        return struct.pack("<Q", len(raw)) + raw

    out = bytearray(b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", len(tensors), len(kv)))
    for key, vtype, value in kv:
        out += s(key) + struct.pack("<I", vtype)
        if vtype == 8:
            out += s(str(value))
        elif vtype == 4:
            out += struct.pack("<I", int(value))  # type: ignore[call-overload]
        elif vtype == 9:
            element_type, items = cast("tuple[int, list[Any]]", value)
            out += struct.pack("<IQ", element_type, len(items))
            for item in items:
                out += s(item) if element_type == 8 else struct.pack("<f", item)
    for name, dims, ggml_type in tensors:
        out += s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        out += struct.pack("<IQ", ggml_type, 0)
    path.write_bytes(bytes(out) + b"\0" * 64)


def symlinks_available(directory: Path) -> bool:
    """Windows refuses symlinks without Developer Mode; the HF cache then stores plain files."""
    probe = directory / "symlink_probe"
    try:
        probe.symlink_to(directory)
    except OSError:
        return False
    probe.unlink()
    return True


def make_hf_repo(
    cache: Path, repo: str, files: dict[str, bytes | str], symlinks: bool = True
) -> Path:
    """Fake Hugging Face cache entry. ``symlinks=False`` mimics Windows without symlink support:
    files live in snapshots/ and blobs/ stays empty."""
    root = cache / ("models--" + repo.replace("/", "--"))
    snap = root / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (root / "refs").mkdir()
    (root / "refs" / "main").write_text("abc123")
    (root / "blobs").mkdir()
    for name, content in files.items():
        data = content.encode() if isinstance(content, str) else content
        if symlinks and symlinks_available(cache):
            blob = root / "blobs" / f"blob_{name}"
            blob.write_bytes(data)
            (snap / name).symlink_to(blob)
        else:
            (snap / name).write_bytes(data)
    return snap


def test_safetensors_count_is_exact_and_reports_dominant_dtype(tmp_path: Path) -> None:
    expected = write_safetensors(
        tmp_path / "m.safetensors", {"a": ("F16", [10, 20]), "b": ("F16", [5]), "c": ("F32", [3])}
    )
    assert safetensors_parameters([tmp_path / "m.safetensors"]) == (expected, "F16") == (208, "F16")


def test_truncated_safetensors_raises(tmp_path: Path) -> None:
    (tmp_path / "x.safetensors").write_bytes(b"123")
    with pytest.raises(ValueError, match="truncated"):
        safetensors_parameters([tmp_path / "x.safetensors"])


def test_hf_cache_embedding_model_is_described_and_matched_to_spec(tmp_path: Path) -> None:
    params = write_safetensors(tmp_path / "w", {"w": ("F32", [100, 50])})
    weights = (tmp_path / "w").read_bytes()
    make_hf_repo(
        tmp_path,
        "BAAI/bge-small-en-v1.5",
        {
            "model.safetensors": weights,
            "modules.json": "[]",
            "config.json": json.dumps(
                {"architectures": ["BertModel"], "model_type": "bert", "hidden_size": 384}
            ),
        },
    )
    (model,) = scan_hf_cache(tmp_path)
    assert model.name == "BAAI/bge-small-en-v1.5" and model.parameters == params == 5000
    assert model.precision == "F32" and model.format == "safetensors"
    assert model.role_hint == "embedding model (sentence-transformers)"
    assert model.spec_match == "embeddings (spec default)" and model.details["hidden_size"] == 384
    config_text = json.dumps(
        {"architectures": ["BertModel"], "model_type": "bert", "hidden_size": 384}
    )
    assert model.size_bytes == len(weights) + len("[]") + len(config_text) + REF_BYTES


@pytest.mark.parametrize("symlinks", [True, False])
def test_size_is_real_disk_usage_in_both_cache_layouts(tmp_path: Path, symlinks: bool) -> None:
    if symlinks and not symlinks_available(tmp_path):
        pytest.skip("symlinks need Developer Mode on Windows")
    make_hf_repo(
        tmp_path,
        "org/m",
        {"pytorch_model.bin": b"\0" * 5000, "config.json": "{}"},
        symlinks=symlinks,
    )
    (model,) = scan_hf_cache(tmp_path)
    assert model.size_bytes == 5002 + REF_BYTES  # each file once; not 0 when blobs/ is empty


def test_roles_are_inferred_from_architectures_and_shards_are_summed(tmp_path: Path) -> None:
    a = write_safetensors(tmp_path / "s1", {"x": ("BF16", [1000])})
    b = write_safetensors(tmp_path / "s2", {"y": ("BF16", [500])})
    make_hf_repo(
        tmp_path,
        "Qwen/Qwen2.5-1.5B-Instruct",
        {
            "model-00001-of-00002.safetensors": (tmp_path / "s1").read_bytes(),
            "model-00002-of-00002.safetensors": (tmp_path / "s2").read_bytes(),
            "config.json": json.dumps({"architectures": ["Qwen2ForCausalLM"]}),
        },
    )
    make_hf_repo(
        tmp_path,
        "BAAI/bge-reranker-base",
        {
            "model.safetensors": (tmp_path / "s1").read_bytes(),
            "config.json": json.dumps({"architectures": ["XLMRobertaForSequenceClassification"]}),
        },
    )
    by_name = {m.name: m for m in scan_hf_cache(tmp_path)}
    assert by_name["Qwen/Qwen2.5-1.5B-Instruct"].parameters == a + b == 1500
    assert by_name["Qwen/Qwen2.5-1.5B-Instruct"].role_hint == "LLM (text generation)"
    assert by_name["Qwen/Qwen2.5-1.5B-Instruct"].spec_match == "LoRA base (spec default)"
    assert (
        by_name["BAAI/bge-reranker-base"].role_hint
        == "classifier / cross-encoder (reranker or NLI)"
    )


def test_pytorch_bin_is_estimated_and_labelled_as_estimate(tmp_path: Path) -> None:
    make_hf_repo(
        tmp_path,
        "some/old-model",
        {
            "pytorch_model.bin": b"\0" * 4000,
            "config.json": json.dumps({"torch_dtype": "float16"}),
        },
    )
    (model,) = scan_hf_cache(tmp_path)
    assert model.parameters == 2000 and "estimated" in model.parameters_how


def test_incomplete_download_is_reported_not_crashed_on(tmp_path: Path) -> None:
    (tmp_path / "models--org--broken" / "blobs").mkdir(parents=True)
    (model,) = scan_hf_cache(tmp_path)
    assert model.name == "org/broken" and model.parameters is None
    assert "incomplete" in model.parameters_how


GGUF_KV: list[tuple[str, int, object]] = [
    ("general.architecture", 8, "llama"),
    ("general.file_type", 4, 15),
    ("llama.context_length", 4, 32768),
    ("llama.block_count", 4, 28),
    ("tokenizer.ggml.tokens", 9, (8, ["a", "bb", "ccc"])),
]


def test_gguf_header_gives_exact_params_quantisation_and_context(tmp_path: Path) -> None:
    write_gguf(
        tmp_path / "m.gguf", GGUF_KV, [("tok_embd", [1000, 64], 12), ("blk.0.w", [64, 64], 14)]
    )
    info = read_gguf(tmp_path / "m.gguf")
    assert info.parameters == 1000 * 64 + 64 * 64 == 68096
    assert info.quantization == "Q4_K_M"
    assert (
        info.metadata["llama.context_length"] == 32768
        and "tokenizer.ggml.tokens" not in info.metadata
    )


def test_gguf_numeric_arrays_are_skipped_without_losing_sync(tmp_path: Path) -> None:
    kv: list[tuple[str, int, object]] = [
        ("general.architecture", 8, "llama"),
        ("tokenizer.ggml.scores", 9, (6, [0.5, 1.5, 2.5, 3.5])),  # float32 array, like real vocabs
        ("llama.block_count", 4, 7),  # must still parse correctly after the array
    ]
    write_gguf(tmp_path / "m.gguf", kv, [("t", [10, 10], 1)])
    info = read_gguf(tmp_path / "m.gguf")
    assert info.metadata["llama.block_count"] == 7 and info.parameters == 100


def test_gguf_without_file_type_falls_back_to_dominant_tensor_type(tmp_path: Path) -> None:
    write_gguf(
        tmp_path / "m.gguf",
        [("general.architecture", 8, "llama")],
        [("a", [100, 100], 8), ("b", [10], 0)],
    )
    assert read_gguf(tmp_path / "m.gguf").quantization == "Q8_0"


def test_ollama_store_is_scanned_through_manifest_and_blob(tmp_path: Path) -> None:
    root = tmp_path / "models"
    (root / "blobs").mkdir(parents=True)
    write_gguf(root / "blobs" / "sha256-abc", GGUF_KV, [("t", [2000, 100], 12)])
    manifest = root / "manifests" / "registry.ollama.ai" / "library" / "qwen2.5" / "1.5b"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps(
            {
                "config": {
                    "size": 10,
                    "mediaType": "application/vnd.docker.container.image.v1+json",
                },
                "layers": [
                    {
                        "mediaType": "application/vnd.ollama.image.model",
                        "digest": "sha256:abc",
                        "size": 900,
                    }
                ],
            }
        )
    )
    (model,) = scan_ollama(root)
    assert (model.name, model.source, model.parameters, model.precision) == (
        "qwen2.5:1.5b",
        "ollama",
        200000,
        "Q4_K_M",
    )
    assert model.size_bytes == 910 and model.details["context_length"] == 32768


def test_unreadable_gguf_is_reported_with_reason(tmp_path: Path) -> None:
    (tmp_path / "bad.gguf").write_bytes(b"NOPE" + b"\0" * 40)
    (model,) = scan_all([tmp_path], include_default=False)
    assert model.parameters is None and "unreadable GGUF" in model.parameters_how


def test_resolve_local_model_finds_cache_entries_and_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    snap = make_hf_repo(tmp_path / "hub", "BAAI/bge-small-en-v1.5", {"config.json": "{}"})
    assert resolve_local_model("BAAI/bge-small-en-v1.5") == snap
    assert resolve_local_model(str(tmp_path)) == tmp_path
    assert resolve_local_model("nobody/nothing") is None


def test_offline_embedder_fails_fast_and_points_to_list_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    with pytest.raises(ConfigError, match="list-models"):
        SentenceTransformerEmbedder("nobody/nothing", "", 8, offline=True)


def test_scan_all_dedupes_and_respects_no_default(tmp_path: Path) -> None:
    make_hf_repo(tmp_path, "org/m", {"config.json": "{}"})
    assert len(scan_all([tmp_path, tmp_path], include_default=False)) == 1
    assert scan_all([tmp_path / "missing"], include_default=False) == []


def test_format_params() -> None:
    assert [format_params(n) for n in (None, 950, 33_400_000, 1_543_714_304)] == [
        "?",
        "950",
        "33.4M",
        "1.54B",
    ]


def test_cli_list_models_json_and_table(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_gguf(tmp_path / "tiny.gguf", GGUF_KV, [("t", [1000, 1000], 14)])
    assert main(["list-models", "--no-default", "--path", str(tmp_path), "--json"]) == 0
    (entry,) = json.loads(capsys.readouterr().out)
    assert entry["parameters"] == 1_000_000 and entry["precision"] == "Q4_K_M"
    assert main(["list-models", "--no-default", "--path", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "tiny" in out and "1.0M" in out and "Spec defaults found: 0/5" in out


def test_doctor_flags_missing_pieces_without_crashing(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    settings.embedding.backend = "hashing"
    with patch("legalrag.doctor.httpx.get", side_effect=httpx.ConnectError("refused")):
        checks = run_doctor(settings)
    by_name = {c.name: c for c in checks}
    assert by_name["Python"].status == "OK"
    assert by_name["LLM endpoint"].status == "WARN" and by_name["Manifest"].status == "WARN"
    assert by_name["Index"].status == "WARN"
    settings.embedding.backend = "sentence_transformers"
    settings.embedding.offline = True
    with (
        patch("legalrag.doctor.httpx.get", side_effect=httpx.ConnectError("refused")),
        patch("legalrag.doctor.resolve_local_model", return_value=None),
    ):
        checks = run_doctor(settings)
    assert {c.name: c for c in checks}["Embedding model"].status == "FAIL"


def test_annotations_can_come_from_the_zenodo_zip_or_a_local_file(tmp_path: Path) -> None:
    cfg = CuadConfig(github_zip_url="http://invalid", zenodo_zip_url="http://invalid")
    archive = tmp_path / "CUAD_v1.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("CUAD_v1/CUAD_v1.json", '{"data": []}')
        zf.writestr("CUAD_v1/full_contract_pdf/Part_I/x/A.pdf", b"%PDF")
    target = fetch_annotations(cfg, tmp_path / "raw1", zip_path=archive)
    assert target.read_text() == '{"data": []}'
    local = tmp_path / "mine.json"
    local.write_text('{"data": [1]}')
    assert (
        fetch_annotations(cfg, tmp_path / "raw2", annotations_path=local).read_text()
        == '{"data": [1]}'
    )


def test_cli_download_fails_cleanly_when_offline_without_zip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = tmp_path / "s.yaml"
    cfg.write_text(
        f"paths: {{data_dir: '{(tmp_path / 'd').as_posix()}'}}\n"
        "cuad: {github_zip_url: 'http://invalid.invalid/x.zip', zenodo_zip_url: 'http://invalid.invalid/y.zip'}\n"
    )
    assert main(["download", "--config", str(cfg)]) == 2
    assert "--zip" in capsys.readouterr().err


def test_non_text_models_are_not_labelled_embedding_capable(tmp_path: Path) -> None:
    w = b"\0" * 100
    for repo, cfg in {
        "openai/clip-vit-base-patch32": {"architectures": ["CLIPModel"], "model_type": "clip"},
        "sesame/csm-1b": {"architectures": ["CsmForConditionalGeneration"], "model_type": "csm"},
        "depth-anything/small": {
            "architectures": ["DepthAnythingForDepthEstimation"],
            "model_type": "depth_anything",
        },
    }.items():
        make_hf_repo(tmp_path, repo, {"pytorch_model.bin": w, "config.json": json.dumps(cfg)})
    roles = {m.name: m.role_hint for m in scan_hf_cache(tmp_path)}
    assert all(r is not None and r.startswith("other") for r in roles.values()), roles


def test_causal_lm_recognised_from_model_type_even_without_architectures(tmp_path: Path) -> None:
    make_hf_repo(
        tmp_path,
        "google/gemma-3-1b-it",
        {"pytorch_model.bin": b"\0" * 10, "config.json": '{"model_type": "gemma3_text"}'},
    )
    (model,) = scan_hf_cache(tmp_path)
    assert model.role_hint == "LLM (text generation)"


def test_config_with_a_utf8_bom_is_still_read(tmp_path: Path) -> None:
    make_hf_repo(
        tmp_path,
        "org/bom",
        {"pytorch_model.bin": b"\0" * 10, "config.json": "\ufeff" + '{"model_type": "llama"}'},
    )
    (model,) = scan_hf_cache(tmp_path)
    assert model.role_hint == "LLM (text generation)"


def test_bge_style_encoder_without_modules_json_gets_a_pooling_warning(tmp_path: Path) -> None:
    make_hf_repo(
        tmp_path,
        "BAAI/bge-base-en-v1.5",
        {
            "model.safetensors": b"\0" * 8,
            "config.json": json.dumps({"architectures": ["BertModel"], "model_type": "bert"}),
        },
    )
    (model,) = scan_hf_cache(tmp_path)
    assert model.role_hint is not None and model.role_hint.startswith("text encoder")
    assert "CLS pooling" in str(model.details["note"])


def test_snapshot_without_config_or_weights_is_flagged_incomplete(tmp_path: Path) -> None:
    make_hf_repo(tmp_path, "TinyLlama/x", {"tokenizer.json": "{}"})
    (model,) = scan_hf_cache(tmp_path)
    assert "incomplete download" in str(model.details["note"]) and model.parameters is None


def test_ollama_cloud_models_are_marked_remote_not_missing(tmp_path: Path) -> None:
    root = tmp_path / "models"
    for tag in ("cloud", "120b-cloud"):
        manifest = root / "manifests" / "registry.ollama.ai" / "library" / "kimi-k2.5" / tag
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(
            json.dumps(
                {
                    "layers": [
                        {
                            "mediaType": "application/vnd.ollama.image.params",
                            "digest": "sha256:x",
                            "size": 30,
                        }
                    ]
                }
            )
        )
    models = scan_ollama(root)
    assert len(models) == 2 and all(
        m.format == "remote" and "internet" in str(m.details["note"]) for m in models
    )
    assert all(m.role_hint == "remote (Ollama cloud)" for m in models)


def test_table_prints_notes_and_optionally_paths(tmp_path: Path) -> None:
    make_hf_repo(
        tmp_path,
        "BAAI/bge-base-en-v1.5",
        {
            "model.safetensors": b"\0" * 8,
            "config.json": json.dumps({"architectures": ["BertModel"], "model_type": "bert"}),
        },
    )
    models = scan_hf_cache(tmp_path)
    assert "NOTES:" in render_table(models) and "PATHS:" not in render_table(models)
    assert "PATHS:" in render_table(models, show_paths=True)


def test_local_dir_without_modules_json_is_refused_to_avoid_wrong_pooling(tmp_path: Path) -> None:
    folder = tmp_path / "bge"
    folder.mkdir()
    (folder / "config.json").write_text("{}")
    with pytest.raises(ConfigError, match=r"modules\.json"):
        SentenceTransformerEmbedder(str(folder), "", 8)


def test_doctor_fails_on_embedding_dir_without_modules_json(tmp_path: Path) -> None:
    folder = tmp_path / "bge"
    folder.mkdir()
    settings = make_settings(tmp_path)
    settings.embedding.model_name = str(folder)
    with patch("legalrag.doctor.httpx.get", side_effect=httpx.ConnectError("refused")):
        checks = run_doctor(settings)
    assert {c.name: c for c in checks}["Embedding model"].status == "FAIL"
