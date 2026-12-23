"""Tests for the llm-compressor formats.

llm-compressor is Linux only here, so most tests replace the one function that calls it. The last
test builds both formats for real and runs only where the gpu group is installed.
"""

import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager
from importlib import metadata, util
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from safetensors.numpy import save_file

from qevolve.contracts import Format
from qevolve.evaluate.runners import ChatClient
from qevolve.evaluate.stub import stub_server
from qevolve.evaluate.tasks import Source
from qevolve.io import read_model, sha256_path
from qevolve.quantize import llmcompressor as factory
from qevolve.quantize.llmcompressor import (
    MANIFEST,
    RECIPES,
    LlmCompressorManifest,
    build_llmcompressor,
    check_loads,
    read_calibration,
    write_calibration,
)

VERSIONS = {"llmcompressor": "0.15.0", "compressed-tensors": "0", "transformers": "0", "torch": "0"}


def save_calibration(path: Path, n: int = 256) -> Path:
    lines = [
        json.dumps({"messages": [{"role": "user", "content": f"the cat sat {i}"}]}) + "\n"
        for i in range(n)
    ]
    path.write_text("".join(lines), encoding="utf-8", newline="\n")
    return path


@pytest.fixture
def calibration(tmp_path: Path) -> Path:
    return save_calibration(tmp_path / "calibration.jsonl")


@pytest.fixture
def merged(tmp_path: Path) -> Path:
    path = tmp_path / "merged"
    path.mkdir()
    (path / "config.json").write_text("{}")
    return path


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Replace llm-compressor with a stand-in and record what it is asked to do."""
    seen: list[dict[str, Any]] = []

    def compress(
        merged_dir: Path, samples: list[Any], recipe: dict[str, Any], out_dir: Path, log: Path
    ) -> None:
        seen.append({"samples": samples, "recipe": recipe})
        out_dir.mkdir()
        (out_dir / "config.json").write_text(json.dumps(recipe))
        weights = {"q": np.zeros((2, 4), np.int8), "norm": np.zeros(4, np.float16)}
        save_file(weights, out_dir / "model.safetensors")
        log.write_text("done")

    monkeypatch.setattr(factory, "_compress", compress)
    monkeypatch.setattr(factory, "_tool_versions", lambda: VERSIONS)
    return seen


def test_build_writes_both_formats_and_a_valid_manifest(
    merged: Path, calibration: Path, tmp_path: Path, calls: list[dict[str, Any]]
) -> None:
    out_dir = tmp_path / "files"
    returned = build_llmcompressor(merged, calibration, out_dir)
    manifest = read_model(out_dir / MANIFEST, LlmCompressorManifest)
    assert manifest == returned
    assert manifest.source_sha256 == sha256_path(merged)
    assert manifest.tool_versions == VERSIONS
    assert [file.format for file in manifest.files] == ["awq_w4a16", "w8a8"]
    for file, call in zip(manifest.files, calls, strict=True):
        folder = out_dir / file.path
        assert file.sha256 == sha256_path(folder)
        assert file.size_bytes == sum(item.stat().st_size for item in folder.iterdir())
        assert file.recipe == call["recipe"] == RECIPES[file.format]
        assert file.tensor_types == {"I8": 1, "F16": 1}
        assert (out_dir / file.log).read_text() == "done"
    assert {path.name for path in out_dir.iterdir()} == {MANIFEST, "logs", "awq_w4a16", "w8a8"}


def test_manifest_holds_the_calibration_hash(
    merged: Path, calibration: Path, tmp_path: Path, calls: list[dict[str, Any]]
) -> None:
    first = build_llmcompressor(merged, calibration, tmp_path / "a")
    assert first.calibration_sha256 == hashlib.sha256(calibration.read_bytes()).hexdigest()
    assert first.calibration_samples == 256
    assert calls[0]["samples"] == calls[1]["samples"] == read_calibration(calibration)

    calibration.write_bytes(calibration.read_bytes().replace(b"sat 7", b"ran 7", 1))
    second = build_llmcompressor(merged, calibration, tmp_path / "b")
    assert second.calibration_sha256 != first.calibration_sha256


@pytest.mark.parametrize("n", [0, 255, 257])
def test_calibration_file_must_have_256_samples(
    n: int, merged: Path, tmp_path: Path, calls: list[dict[str, Any]]
) -> None:
    calibration = save_calibration(tmp_path / "wrong.jsonl", n)
    with pytest.raises(ValueError, match=f"has {n} samples, not 256"):
        build_llmcompressor(merged, calibration, tmp_path / "files")
    assert calls == []


def test_one_format_can_be_built_alone(
    merged: Path, calibration: Path, tmp_path: Path, calls: list[dict[str, Any]]
) -> None:
    manifest = build_llmcompressor(merged, calibration, tmp_path / "files", ["awq_w4a16"])
    assert [file.format for file in manifest.files] == ["awq_w4a16"]
    with pytest.raises(ValueError, match="formats must be from"):
        build_llmcompressor(merged, calibration, tmp_path / "files", ["q8_0"])


def test_failed_build_leaves_no_manifest(
    merged: Path,
    calibration: Path,
    tmp_path: Path,
    calls: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_dir = tmp_path / "files"
    build_llmcompressor(merged, calibration, out_dir)

    def fail(*args: Any) -> None:
        raise RuntimeError("out of memory")

    monkeypatch.setattr(factory, "_compress", fail)
    with pytest.raises(RuntimeError, match="out of memory"):
        build_llmcompressor(merged, calibration, out_dir)
    assert not (out_dir / MANIFEST).exists()


def test_another_llmcompressor_version_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(metadata, "version", lambda name: "0.16.0")
    with pytest.raises(RuntimeError, match="llmcompressor is 0.16.0, but the pin is 0.15.0"):
        factory._tool_versions()


def test_calibration_file_is_the_same_every_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [
        {"prompt": "p", "messages": [{"content": f"caf\u00e9 {i}", "role": "user"}]}
        for i in range(300)
    ]
    raw = tmp_path / "raw.parquet"
    pq.write_table(pa.Table.from_pylist(rows), raw)
    source = Source(raw.name, "http://unused.invalid", sha256_path(raw))
    monkeypatch.setattr(factory, "ULTRACHAT", source)

    first, again, other = (tmp_path / name for name in ("first", "again", "other"))
    digest = write_calibration(first, seed=0, data_dir=tmp_path)
    assert digest == sha256_path(first)
    assert write_calibration(again, seed=0, data_dir=tmp_path) == digest
    assert write_calibration(other, seed=1, data_dir=tmp_path) != digest
    contents = [sample[0]["content"] for sample in read_calibration(first)]
    assert len(set(contents)) == 256
    assert set(contents) <= {row["messages"][0]["content"] for row in rows}


@pytest.mark.parametrize(
    ("text", "finish", "works"),
    [("1, 2, 3", "length", True), ("1", "stop", False), ("  ", "length", False)],
)
def test_loader_check_serves_each_file_and_asks_for_5_tokens(
    text: str,
    finish: str,
    works: bool,
    merged: Path,
    calibration: Path,
    tmp_path: Path,
    calls: list[dict[str, Any]],
) -> None:
    out_dir = tmp_path / "files"
    build_llmcompressor(merged, calibration, out_dir)
    served: list[tuple[Path, Format]] = []
    limits: list[int] = []

    def reply(body: dict[str, Any]) -> tuple[str, str]:
        limits.append(body["max_tokens"])
        return text, finish

    @contextmanager
    def connect(model: Path, fmt: Format, log: Path) -> Iterator[ChatClient]:
        served.append((model, fmt))
        with stub_server(reply) as url:
            yield ChatClient(url, "vllm")

    if works:
        check_loads(out_dir, connect)
        assert served == [(out_dir / "awq_w4a16", "awq_w4a16"), (out_dir / "w8a8", "w8a8")]
        assert limits == [5, 5]
    else:
        with pytest.raises(RuntimeError, match="did not generate 5 tokens"):
            check_loads(out_dir, connect)


def save_tiny_model(path: Path) -> None:
    """Save a random Qwen2, 128 wide so that groups of 128 fit, and a word-level tokenizer."""
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    config = Qwen2Config(
        vocab_size=320,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        tie_word_embeddings=True,
    )
    with torch.random.fork_rng():
        torch.manual_seed(0)
        model = Qwen2ForCausalLM(config).to(torch.bfloat16)
    model.save_pretrained(path)
    words = ["<unk>", "<eos>", "user", "the", "cat", "sat", *map(str, range(256))]
    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, "<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="<unk>", eos_token="<eos>", pad_token="<eos>"
    )
    fast.chat_template = "{% for m in messages %}{{ m.role }} {{ m.content }}<eos>{% endfor %}"
    fast.save_pretrained(path)


@pytest.mark.skipif(util.find_spec("llmcompressor") is None, reason="needs the gpu group (Linux)")
def test_real_build_quantizes_every_layer(
    tmp_path: Path, calibration: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    if not torch.cuda.is_available():  # AWQ pins memory, which only speeds up copies to a GPU
        monkeypatch.setattr(torch.Tensor, "pin_memory", lambda tensor: tensor)
    save_tiny_model(tmp_path / "merged")
    out_dir = tmp_path / "files"
    manifest = build_llmcompressor(tmp_path / "merged", calibration, out_dir)
    files = {file.format: file for file in manifest.files}
    configs = {
        fmt: json.loads((out_dir / fmt / "config.json").read_text())["quantization_config"]
        for fmt in files
    }
    for fmt, file in files.items():
        assert configs[fmt]["ignore"] == ["lm_head"]
        assert (out_dir / fmt / "tokenizer.json").is_file()
        assert (out_dir / file.log).stat().st_size > 0
    [awq] = configs["awq_w4a16"]["config_groups"].values()
    assert (awq["weights"]["num_bits"], awq["weights"]["group_size"]) == (4, 128)
    assert awq["input_activations"] is None
    [w8a8] = configs["w8a8"]["config_groups"].values()
    assert (w8a8["weights"]["num_bits"], w8a8["input_activations"]["num_bits"]) == (8, 8)
    # 7 matrices in each of the 2 layers; AWQ packs the weights and the zero points
    assert files["w8a8"].tensor_types["I8"] == 14
    assert files["awq_w4a16"].tensor_types["I32"] == 28
