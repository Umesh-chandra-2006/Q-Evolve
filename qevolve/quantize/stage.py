"""The Quantize stage: turn a candidate into every requested file and quant_manifest.json."""

import sys
import tempfile
from collections.abc import Collection
from pathlib import Path
from typing import get_args

from qevolve.contracts import Artifact, Candidate, Format, QuantManifest
from qevolve.io import read_model, sha256_path, write_json_atomic
from qevolve.quantize.gguf import QUANTIZED, build_gguf, run_logged
from qevolve.quantize.llmcompressor import (
    MANIFEST,
    RECIPES,
    LlmCompressorManifest,
    tool_versions,
    write_calibration,
)


def _check_candidate(candidate: Candidate, out_dir: Path) -> None:
    """Raise unless the run folder holds this candidate and its merged weights are unchanged."""
    needed = [out_dir / "candidate.json", out_dir / candidate.merged.path]
    if candidate.adapter_sha256 is not None:
        needed.append(out_dir / "adapter")
    for path in needed:
        if not path.exists():
            raise FileNotFoundError(f"quantize needs {path}, which is missing: run evolve first")
    if read_model(out_dir / "candidate.json", Candidate) != candidate:
        raise ValueError(f"{out_dir / 'candidate.json'} is not the candidate passed to quantize")
    if (found := sha256_path(out_dir / candidate.merged.path)) != candidate.merged.sha256:
        raise ValueError(
            f"{candidate.merged.path} has SHA-256 {found}, but the candidate says "
            f"{candidate.merged.sha256}"
        )


def _build_for_vllm(
    merged: Path, formats: list[Format], files_dir: Path, calibration: Path | None
) -> LlmCompressorManifest:
    """Run llm-compressor in its own process, so that the GPU is empty again when it ends."""
    (files_dir / "logs").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="qevolve-calibration-") as folder:
        if calibration is None:
            calibration = Path(folder) / "calibration.jsonl"
            write_calibration(calibration)
        command = [
            *(sys.executable, "-m", "qevolve.quantize.llmcompressor", "build"),
            *(str(merged), str(calibration), str(files_dir), "--formats", ",".join(formats)),
        ]
        run_logged(command, files_dir / "logs" / "llmcompressor.log")
    return read_model(files_dir / MANIFEST, LlmCompressorManifest)


def quantize(
    candidate: Candidate,
    formats: Collection[Format],
    out_dir: Path,
    calibration: Path | None = None,
) -> QuantManifest:
    """Build the requested formats of a candidate and return the manifest.

    `out_dir` is the run folder that holds candidate.json and merged/; artifact paths are relative
    to it. Writes files/ and then quant_manifest.json, whose presence proves that the stage
    finished. The manifest always starts with both FP16 references, asked for or not. Files left
    in files/ by an earlier run with more formats are not in it.

    AWQ and W8A8 need a GPU and the calibration file; None means the standard one, the same bytes
    for every arm, round and model. Flags, recipes and fallbacks are in the manifests in files/.
    """
    out_dir = Path(out_dir)
    if unknown := set(formats) - set(get_args(Format)):
        raise ValueError(f"unknown formats {sorted(unknown)}: choose from {get_args(Format)}")
    _check_candidate(candidate, out_dir)
    for_vllm = [fmt for fmt in RECIPES if fmt in formats]
    if for_vllm:
        tool_versions()  # raises now, not after the GGUF files are built
    (out_dir / "quant_manifest.json").unlink(missing_ok=True)

    merged, files_dir = out_dir / candidate.merged.path, out_dir / "files"
    gguf = build_gguf(merged, files_dir, formats=[fmt for fmt in QUANTIZED if fmt in formats])
    built = [*gguf.files]
    versions = {"llama.cpp": gguf.llama_cpp_commit}
    calibration_sha256 = None
    if for_vllm:
        compressed = _build_for_vllm(merged, for_vllm, files_dir, calibration)
        built += compressed.files
        versions |= compressed.tool_versions
        calibration_sha256 = compressed.calibration_sha256

    manifest = QuantManifest(
        run_id=candidate.run_id,
        files=[
            candidate.merged,
            *(
                Artifact(path=f"files/{file.path}", sha256=file.sha256, format=file.format)
                for file in built
            ),
        ],
        tensor_types={file.format: file.tensor_types for file in built},
        tool_versions=versions,
        calibration_sha256=calibration_sha256,
    )
    write_json_atomic(out_dir / "quant_manifest.json", manifest)
    return manifest
