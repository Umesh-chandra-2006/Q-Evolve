"""Tests for the matched-noise controls, on random tiny weights."""

import json
from pathlib import Path

import numpy as np
import pytest
from gguf import GGUFReader
from gguf.quants import dequantize
from test_gguf import require_llama_cpp, save_tiny_model
from test_quantize import save_candidate

from qevolve.evaluate.harness import check_files
from qevolve.io import read_model
from qevolve.quantize.gguf import build_gguf
from qevolve.quantize.matched_noise import (
    KINDS,
    MANIFEST,
    NoiseManifest,
    build_control,
    control_run_id,
    gaussian,
    rounding_error,
    shuffled,
)


@pytest.fixture
def weights() -> np.ndarray:
    """Rows of very different size, so that the error is not spread evenly."""
    rng = np.random.default_rng(0)
    values = rng.normal(0, 0.02, (64, 96)) * np.linspace(0.1, 10, 64)[:, None]
    return values.astype(np.float16).astype(np.float32)


def test_shuffling_keeps_the_same_error_values(weights: np.ndarray) -> None:
    error = rounding_error(weights)
    noise = shuffled(error, 0, "layer")
    assert not np.array_equal(noise, error)
    assert np.array_equal(np.sort(noise, axis=None), np.sort(error, axis=None))


def test_gaussian_noise_has_the_size_of_the_error(weights: np.ndarray) -> None:
    error = rounding_error(weights)
    noise = gaussian(error, 0, "layer")
    assert np.linalg.norm(noise) == pytest.approx(np.linalg.norm(error), rel=1e-4)
    assert noise.std() == pytest.approx(error.std(), rel=0.01)
    assert len(np.unique(noise)) > len(np.unique(error)) / 2  # not a copy of the error
    assert not np.any(gaussian(np.zeros((2, 32), np.float32), 0, "layer"))


@pytest.mark.parametrize("make", [shuffled, gaussian])
def test_the_seed_and_the_layer_decide_the_noise(make, weights: np.ndarray) -> None:
    error = rounding_error(weights)
    first = make(error, 1, "a")
    assert np.array_equal(first, make(error, 1, "a"))
    assert not np.array_equal(first, make(error, 2, "a"))
    assert not np.array_equal(first, make(error, 1, "b"))


def test_a_control_keeps_the_run_id_format() -> None:
    assert control_run_id("A0-q05-s1-r05", "shuffled") == "A0shuffled-q05-s1-r05"


def _gguf_tensors(path: Path) -> dict[str, np.ndarray]:
    # llama-quantize writes every tensor with four dimensions
    return {t.name: dequantize(t.data, t.tensor_type).squeeze() for t in GGUFReader(path).tensors}


def test_controls_match_the_real_q4_0_file(tmp_path: Path) -> None:
    require_llama_cpp("llama-quantize")
    run_dir = tmp_path / "A0-tiny-s1-r05"
    run_dir.mkdir()
    save_tiny_model(run_dir / "merged")
    save_candidate(run_dir)
    build_gguf(run_dir / "merged", run_dir / "files", formats=["q4_0"])
    original = _gguf_tensors(run_dir / "files" / "model-f16.gguf")
    quantized = _gguf_tensors(run_dir / "files" / "model-q4_0.gguf")
    matrices = {name for name, tensor in original.items() if tensor.ndim == 2}
    for name in matrices:  # our error is the error of the file that ships, bit for bit
        error = quantized[name] - original[name]
        assert np.array_equal(rounding_error(original[name]), error), name

    for kind in KINDS:
        manifest = build_control(run_dir, kind, seed=3)
        out_dir = tmp_path / f"A0{kind}-tiny-s1-r05"
        assert manifest.run_id == out_dir.name
        check_files(manifest, out_dir)  # evaluate() accepts it
        assert [file.format for file in manifest.files] == ["fp16_gguf"]
        assert json.loads(manifest.tool_versions["matched_noise"]) == {
            "control": True,
            "kind": kind,
            "seed": 3,
        }
        record = read_model(out_dir / MANIFEST, NoiseManifest)
        assert (record.control, record.kind, record.source_run_id) == (True, kind, run_dir.name)
        assert len(record.layers) == len(matrices) == 15
        for layer in record.layers:
            assert layer.noise_norm == pytest.approx(layer.error_norm, rel=0.01), layer.layer

        noisy = _gguf_tensors(out_dir / "files" / "model-f16.gguf")
        assert noisy.keys() == original.keys()
        for name, tensor in original.items():
            if name not in matrices:
                assert np.array_equal(noisy[name], tensor)
                continue
            real = np.linalg.norm(quantized[name] - tensor)
            assert np.linalg.norm(noisy[name] - tensor) == pytest.approx(real, rel=0.01), name
