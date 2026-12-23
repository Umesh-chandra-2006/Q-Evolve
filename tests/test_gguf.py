"""Tests for the GGUF factory. The build tests are skipped where llama.cpp is not built.

Setup: see qevolve/quantize/gguf.py.
"""

import json
import os
from collections import Counter
from importlib import util
from pathlib import Path

import pytest

from qevolve.io import read_model, sha256_path
from qevolve.quantize.gguf import (
    LLAMA_CPP,
    LLAMA_CPP_COMMIT,
    Fallback,
    GgufManifest,
    build_gguf,
    parse_fallbacks,
)

# Lines from a real llama-quantize log, plus the F16 case with the wording in llama-quant.cpp
SAMPLE_LOG = """\
version: 1.2.0-dev (build 1, commit 7b6f97f)
llama_model_loader: - type  f16:   15 tensors

warning: blk.0.attn_k.weight                  - ncols     64 not divisible by 256 (required for \
type    q4_K) -> falling back to    q5_0
warning: blk.1.attn_v.weight                  - ncols     64 not divisible by 256 (required for \
type    q6_K) -> falling back to    q8_0
warning: blk.1.ffn_up.weight                  - ncols     50 not divisible by 256 (required for \
type    q4_K) (WARNING: must use F16 due to unusual shape) -> falling back to     f16
[   1/  26] output_norm.weight                   - [    64,      1,      1,      1], type =    \
f32, size = 0.00 MiB
llama_model_quantize_impl: WARNING: 3 of 26 tensor(s) required fallback quantization
"""


def test_parser_reads_every_fallback() -> None:
    assert parse_fallbacks(SAMPLE_LOG) == [
        Fallback(tensor="blk.0.attn_k.weight", wanted="Q4_K", used="Q5_0"),
        Fallback(tensor="blk.1.attn_v.weight", wanted="Q6_K", used="Q8_0"),
        Fallback(tensor="blk.1.ffn_up.weight", wanted="Q4_K", used="F16"),
    ]


def test_parser_finds_nothing_in_a_clean_log() -> None:
    clean = [line for line in SAMPLE_LOG.splitlines() if "warning" not in line.lower()]
    assert parse_fallbacks("\n".join(clean)) == []


def test_parser_rejects_a_log_it_cannot_fully_read() -> None:
    with pytest.raises(ValueError, match="read 0 fallback lines, but the log reports 3"):
        parse_fallbacks(SAMPLE_LOG.replace("falling back to", "using"))


def require_llama_cpp(*targets: str) -> None:
    """Skip a test where the converter's packages or a llama.cpp program are missing.

    Only what is missing skips: a build from another commit still fails.
    """
    for package in ("sentencepiece", "torch", "transformers"):
        if util.find_spec(package) is None:
            pytest.skip(f"{package} is not installed")
    for target in targets:
        name = f"{target}.exe" if os.name == "nt" else target
        if not any((LLAMA_CPP / "build" / "bin").rglob(name)):
            pytest.skip(f"{target} is not built: see qevolve/quantize/gguf.py")


def save_tiny_model(path: Path) -> None:
    """Save a random Qwen2 whose layers are 64 wide, except the down layers, which are 256."""
    import sentencepiece
    import torch
    from safetensors.torch import save_file

    config = {
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "vocab_size": 320,
        "hidden_size": 64,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": True,
        "torch_dtype": "bfloat16",
    }
    shapes = {"embed_tokens.weight": (320, 64), "norm.weight": (64,)}
    for layer in ("layers.0", "layers.1"):
        for name, rows in {"q_proj": 64, "k_proj": 32, "v_proj": 32}.items():
            shapes[f"{layer}.self_attn.{name}.weight"] = (rows, 64)
            shapes[f"{layer}.self_attn.{name}.bias"] = (rows,)
        shapes[f"{layer}.self_attn.o_proj.weight"] = (64, 64)
        shapes[f"{layer}.mlp.gate_proj.weight"] = (256, 64)
        shapes[f"{layer}.mlp.up_proj.weight"] = (256, 64)
        shapes[f"{layer}.mlp.down_proj.weight"] = (64, 256)
        shapes[f"{layer}.input_layernorm.weight"] = (64,)
        shapes[f"{layer}.post_attention_layernorm.weight"] = (64,)
    rng = torch.Generator().manual_seed(0)
    weights = {
        f"model.{name}": (0.02 * torch.randn(shape, generator=rng)).to(torch.bfloat16)
        for name, shape in shapes.items()
    }
    path.mkdir()
    (path / "config.json").write_text(json.dumps(config))
    save_file(weights, path / "model.safetensors", metadata={"format": "pt"})
    with (path / "tokenizer.model").open("wb") as file:
        sentencepiece.SentencePieceTrainer.train(
            sentence_iterator=iter(["the cat sat on the mat", "a dog ran to the park"]),
            model_writer=file,
            vocab_size=300,
            hard_vocab_limit=False,
            byte_fallback=True,
            minloglevel=2,
        )


@pytest.fixture(scope="module")
def merged(tmp_path_factory: pytest.TempPathFactory) -> Path:
    require_llama_cpp("llama-quantize")
    path = tmp_path_factory.mktemp("gguf") / "merged"
    save_tiny_model(path)
    return path


@pytest.fixture(scope="module")
def built(merged: Path) -> Path:
    out_dir = merged.parent / "files"
    build_gguf(merged, out_dir)
    return out_dir


def test_build_writes_four_files_and_a_valid_manifest(merged: Path, built: Path) -> None:
    manifest = read_model(built / "manifest.json", GgufManifest)
    assert manifest.llama_cpp_commit == LLAMA_CPP_COMMIT
    assert manifest.source_sha256 == sha256_path(merged)
    assert {file.format: (file.path, file.flags) for file in manifest.files} == {
        "fp16_gguf": ("model-f16.gguf", ["--outtype", "f16"]),
        "q8_0": ("model-q8_0.gguf", []),
        "q4_k_m": ("model-q4_k_m.gguf", []),
        "q4_0": ("model-q4_0.gguf", ["--pure"]),
    }
    for file in manifest.files:
        assert (built / file.path).read_bytes()[:4] == b"GGUF"
        assert file.sha256 == sha256_path(built / file.path)
        assert file.size_bytes == (built / file.path).stat().st_size
        assert (built / file.log).stat().st_size > 0
    names = {"manifest.json", "logs", *(file.path for file in manifest.files)}
    assert {path.name for path in built.iterdir()} == names


def test_manifest_records_real_types_and_fallbacks(built: Path) -> None:
    manifest = read_model(built / "manifest.json", GgufManifest)
    files = {file.format: file for file in manifest.files}
    # 1 embedding and 7 matrices a layer; 3 norms and 6 biases stay in F32
    assert files["fp16_gguf"].tensor_types == {"F16": 15, "F32": 11}
    assert files["q8_0"].tensor_types == {"Q8_0": 15, "F32": 11}
    assert files["q4_0"].tensor_types == {"Q4_0": 15, "F32": 11}
    assert files["q8_0"].fallbacks == files["q4_0"].fallbacks == []

    # Q4_K and Q6_K need rows of 256, so only the two down layers get them
    mixed = files["q4_k_m"]
    assert mixed.tensor_types == {"Q5_0": 11, "Q8_0": 2, "Q4_K": 1, "Q6_K": 1, "F32": 11}
    assert {item.tensor for item in mixed.fallbacks} == {
        f"blk.{layer}.{name}.weight"
        for layer in (0, 1)
        for name in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up")
    }
    # llama-quantize picks Q8_0 for the embedding itself and does not log that as a fallback
    used = Counter(item.used for item in mixed.fallbacks)
    assert used == {"Q5_0": 11, "Q8_0": 1}


def test_rebuild_gives_the_same_bytes(merged: Path, built: Path) -> None:
    before = read_model(built / "manifest.json", GgufManifest)
    assert build_gguf(merged, built) == before


def test_failed_build_leaves_no_manifest(tmp_path: Path) -> None:
    require_llama_cpp("llama-quantize")
    (tmp_path / "merged").mkdir()
    (tmp_path / "merged" / "config.json").write_text('{"architectures": ["NoSuchModel"]}')
    out_dir = tmp_path / "files"
    out_dir.mkdir()
    (out_dir / "manifest.json").write_text("left over from an earlier build")
    with pytest.raises(RuntimeError, match="f16.log"):
        build_gguf(tmp_path / "merged", out_dir)
    assert "NoSuchModel" in (out_dir / "logs" / "f16.log").read_text(encoding="utf-8")
    assert [path.name for path in out_dir.iterdir()] == ["logs"]


def test_missing_llama_cpp_is_a_clear_error(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="no llama.cpp checkout"):
        build_gguf(tmp_path, tmp_path / "files", llama_cpp=tmp_path)


def test_a_format_that_is_not_gguf_is_refused(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="formats must be from"):
        build_gguf(tmp_path, tmp_path / "files", formats=["awq_w4a16"])
