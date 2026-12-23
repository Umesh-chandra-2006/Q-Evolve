"""Tests for the Quantize stage.

The first test builds real GGUF files and is skipped where llama.cpp is not built. The others
replace the tools with stand-ins, because AWQ and W8A8 need a GPU.
"""

import shutil
import sys
from collections.abc import Collection
from pathlib import Path

import pytest
from test_gguf import require_llama_cpp, save_tiny_model
from test_llmcompressor import VERSIONS, save_calibration
from typer.testing import CliRunner

from qevolve.contracts import Artifact, Candidate, Format, QuantManifest
from qevolve.evaluate.harness import check_files
from qevolve.io import read_model, sha256_path, write_json_atomic
from qevolve.quantize import llmcompressor, stage
from qevolve.quantize.gguf import LLAMA_CPP_COMMIT, GgufFile, GgufManifest
from qevolve.quantize.stage import quantize

ALL: list[Format] = ["fp16_st", "fp16_gguf", "q8_0", "q4_k_m", "q4_0", "awq_w4a16", "w8a8"]


def save_candidate(run_dir: Path) -> Candidate:
    """Write candidate.json and adapter/ for the merged/ folder that is already there."""
    (run_dir / "adapter").mkdir()
    (run_dir / "adapter" / "adapter.bin").write_bytes(b"adapter")
    candidate = Candidate(
        run_id=run_dir.name,
        parent_cert="0" * 64,
        adapter_sha256=sha256_path(run_dir / "adapter"),
        pool_sha256="1" * 64,
        merged=Artifact(path="merged", sha256=sha256_path(run_dir / "merged"), format="fp16_st"),
    )
    write_json_atomic(run_dir / "candidate.json", candidate)
    return candidate


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    path = tmp_path / "A0-tiny-s1-r03"
    (path / "merged").mkdir(parents=True)
    (path / "merged" / "config.json").write_text("{}")
    save_candidate(path)
    return path


def read_candidate(run_dir: Path) -> Candidate:
    return read_model(run_dir / "candidate.json", Candidate)


@pytest.fixture
def tools(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace llama.cpp and llm-compressor with stand-ins; return what runs, in order."""
    ran: list[str] = []

    def build_gguf(merged: Path, out_dir: Path, formats: Collection[Format]) -> GgufManifest:
        ran.append("gguf")
        (out_dir / "logs").mkdir(parents=True, exist_ok=True)
        files = []
        for fmt in ("fp16_gguf", *formats):
            path = out_dir / f"model-{fmt}.gguf"
            path.write_bytes(fmt.encode())
            files.append(
                GgufFile(
                    path=path.name,
                    format=fmt,
                    sha256=sha256_path(path),
                    size_bytes=path.stat().st_size,
                    flags=[],
                    tensor_types={fmt.upper(): 1},
                    fallbacks=[],
                    log="logs/x.log",
                )
            )
        return GgufManifest(
            source_sha256=sha256_path(merged), llama_cpp_commit=LLAMA_CPP_COMMIT, files=files
        )

    def compress(merged: Path, samples: list, recipe: dict, out_dir: Path, log: Path) -> None:
        out_dir.mkdir()
        (out_dir / "config.json").write_text(str(recipe))

    def run_logged(command: list[str], log: Path) -> str:
        """Run the real command line of qevolve.quantize.llmcompressor, but in this process."""
        assert command[:3] == [sys.executable, "-m", "qevolve.quantize.llmcompressor"]
        assert log.parent.is_dir()
        ran.append("llm-compressor")
        CliRunner().invoke(llmcompressor.app, command[3:], catch_exceptions=False)
        return ""

    monkeypatch.setattr(stage, "build_gguf", build_gguf)
    monkeypatch.setattr(stage, "run_logged", run_logged)
    monkeypatch.setattr(stage, "tool_versions", lambda: VERSIONS)
    monkeypatch.setattr(stage, "write_calibration", save_calibration)
    monkeypatch.setattr(llmcompressor, "tool_versions", lambda: VERSIONS)
    monkeypatch.setattr(llmcompressor, "_compress", compress)
    return ran


def test_real_gguf_files_are_ready_for_evaluate(tmp_path: Path) -> None:
    require_llama_cpp("llama-quantize")
    run_dir = tmp_path / "A0-tiny-s1-r00"
    run_dir.mkdir()
    save_tiny_model(run_dir / "merged")
    manifest = quantize(save_candidate(run_dir), ["q4_0", "q8_0"], run_dir)

    check_files(manifest, run_dir)  # what evaluate() checks before it starts
    assert [(file.format, file.path) for file in manifest.files] == [
        ("fp16_st", "merged"),
        ("fp16_gguf", "files/model-f16.gguf"),
        ("q8_0", "files/model-q8_0.gguf"),
        ("q4_0", "files/model-q4_0.gguf"),
    ]
    assert not (run_dir / "files" / "model-q4_k_m.gguf").exists()  # nobody asked for it
    assert manifest.tensor_types == {
        "fp16_gguf": {"F16": 15, "F32": 11},
        "q8_0": {"Q8_0": 15, "F32": 11},
        "q4_0": {"Q4_0": 15, "F32": 11},
    }
    assert manifest.tool_versions == {"llama.cpp": LLAMA_CPP_COMMIT}
    assert manifest.calibration_sha256 is None


def test_every_format_is_in_the_manifest(run_dir: Path, tmp_path: Path, tools: list[str]) -> None:
    candidate = read_candidate(run_dir)
    manifest = quantize(candidate, ALL[::-1], run_dir)
    assert read_model(run_dir / "quant_manifest.json", QuantManifest) == manifest
    check_files(manifest, run_dir)
    assert manifest.run_id == run_dir.name
    assert [file.format for file in manifest.files] == ALL  # the order asked for does not matter
    assert manifest.files[0] == candidate.merged
    assert manifest.tensor_types.keys() == set(ALL) - {"fp16_st"}
    assert manifest.tool_versions == {"llama.cpp": LLAMA_CPP_COMMIT, **VERSIONS}
    standard = save_calibration(tmp_path / "standard.jsonl")
    assert manifest.calibration_sha256 == sha256_path(standard)
    assert tools == ["gguf", "llm-compressor"]


def test_both_references_are_always_there(run_dir: Path, tools: list[str]) -> None:
    manifest = quantize(read_candidate(run_dir), ["w8a8"], run_dir)
    assert [file.format for file in manifest.files] == ["fp16_st", "fp16_gguf", "w8a8"]


def test_another_calibration_file_can_be_used(
    run_dir: Path, tmp_path: Path, tools: list[str]
) -> None:
    calibration = save_calibration(tmp_path / "other.jsonl")
    calibration.write_bytes(calibration.read_bytes().replace(b"cat", b"dog"))
    manifest = quantize(read_candidate(run_dir), ["awq_w4a16"], run_dir, calibration)
    assert manifest.calibration_sha256 == sha256_path(calibration)
    assert calibration.is_file()


@pytest.mark.parametrize("name", ["candidate.json", "merged", "adapter"])
def test_a_missing_input_names_the_stage_to_run(run_dir: Path, tools: list[str], name: str) -> None:
    candidate = read_candidate(run_dir)
    path = run_dir / name
    shutil.rmtree(path) if path.is_dir() else path.unlink()
    with pytest.raises(FileNotFoundError, match=rf"quantize needs .*{name}.*run evolve first"):
        quantize(candidate, ["q8_0"], run_dir)
    assert tools == []


def test_changed_inputs_are_refused(run_dir: Path, tools: list[str]) -> None:
    candidate = read_candidate(run_dir)
    other = candidate.model_copy(update={"run_id": "A0-tiny-s1-r04"})
    with pytest.raises(ValueError, match="is not the candidate passed"):
        quantize(other, ["q8_0"], run_dir)
    (run_dir / "merged" / "config.json").write_text('{"changed": true}')
    with pytest.raises(ValueError, match="merged has SHA-256"):
        quantize(candidate, ["q8_0"], run_dir)
    assert tools == []


def test_an_unknown_format_is_refused(run_dir: Path, tools: list[str]) -> None:
    with pytest.raises(ValueError, match=r"unknown formats \['awq'\]"):
        quantize(read_candidate(run_dir), ["q8_0", "awq"], run_dir)  # type: ignore[list-item]
    assert tools == []


def test_a_missing_llm_compressor_stops_before_any_build(
    run_dir: Path, tools: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing() -> None:
        raise ModuleNotFoundError("llmcompressor is not installed")

    monkeypatch.setattr(stage, "tool_versions", missing)
    with pytest.raises(ModuleNotFoundError, match="llmcompressor is not installed"):
        quantize(read_candidate(run_dir), ["q8_0", "awq_w4a16"], run_dir)
    assert tools == []


def test_a_failed_rebuild_leaves_no_manifest(
    run_dir: Path, tools: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    candidate = read_candidate(run_dir)
    quantize(candidate, ["q8_0", "w8a8"], run_dir)

    def fail(command: list[str], log: Path) -> str:
        raise RuntimeError("exited with 1")

    monkeypatch.setattr(stage, "run_logged", fail)
    with pytest.raises(RuntimeError, match="exited with 1"):
        quantize(candidate, ["q8_0", "w8a8"], run_dir)
    assert not (run_dir / "quant_manifest.json").exists()
