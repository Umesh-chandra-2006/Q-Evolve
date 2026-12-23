"""Matched-noise controls: is a drop after Q4_0 due to its rounding, or to any noise of that size?

For one run, build two FP16 checkpoints from its merged weights:

- shuffled: the Q4_0 rounding error of each layer, with its values shuffled inside the layer
- gaussian: Gaussian noise with the same mean square as that error, layer by layer

    uv run python -m qevolve.quantize.matched_noise runs/A0-q05-s1-r05

Each control becomes a run of its own, with "shuffled" or "gaussian" added to the arm, so that
evaluate() works on it. It is served as an F16 GGUF file, because Q4_0 runs on llama.cpp too.
Compare its fp16_gguf rows with the fp16_gguf and q4_0 rows of the original run.
"""

import json
import shutil
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import typer
from gguf import GGMLQuantizationType
from gguf.quants import dequantize
from gguf.quants import quantize as gguf_quantize
from numpy.typing import NDArray

from qevolve.contracts import Artifact, Candidate, Frozen, QuantManifest
from qevolve.io import atomic_path, read_model, sha256_path, write_json_atomic
from qevolve.quantize.gguf import build_gguf

Kind = Literal["shuffled", "gaussian"]
KINDS: tuple[Kind, ...] = ("shuffled", "gaussian")
MANIFEST = "matched_noise.json"

Array = NDArray[np.float32]


class LayerNoise(Frozen):
    """Euclidean norms of one layer: the Q4_0 error, and the noise that the checkpoint holds."""

    layer: str
    error_norm: float
    noise_norm: float


class NoiseManifest(Frozen):
    """What matched_noise.json holds. Its presence marks a run as a control."""

    control: Literal[True] = True
    kind: Kind
    source_run_id: str
    source_sha256: str  # the merged checkpoint of the original run
    seed: int
    layers: list[LayerNoise]


def rounding_error(weights: Array) -> Array:
    """Return Q4_0(weights) - weights, for weights that F16 can hold, as in the GGUF source."""
    quantized = gguf_quantize(weights, GGMLQuantizationType.Q4_0)
    return dequantize(quantized, GGMLQuantizationType.Q4_0).reshape(weights.shape) - weights


def _generator(seed: int, layer: str) -> np.random.Generator:
    """Return a generator per layer, so that the order of the layers does not matter."""
    return np.random.default_rng([seed, zlib.crc32(layer.encode())])


def shuffled(error: Array, seed: int, layer: str) -> Array:
    """Return the same error values in a random order."""
    return _generator(seed, layer).permutation(error.reshape(-1)).reshape(error.shape)


def gaussian(error: Array, seed: int, layer: str) -> Array:
    """Return Gaussian noise, scaled so that its norm equals that of the error."""
    noise = _generator(seed, layer).standard_normal(error.shape, dtype=np.float32)
    norm = np.linalg.norm(noise)
    return noise * np.float32(np.linalg.norm(error) / norm) if norm else noise


_MAKE: dict[Kind, Callable[[Array, int, str], Array]] = {
    "shuffled": shuffled,
    "gaussian": gaussian,
}


def write_noisy_checkpoint(merged: Path, out_dir: Path, kind: Kind, seed: int) -> list[LayerNoise]:
    """Copy a merged checkpoint with noise in every matrix that the Q4_0 file quantizes.

    Those are all two-dimensional weights: with --pure the token embedding is one of them, and
    in Qwen2.5-0.5B and 1.5B it is the output layer too. They are saved as F16. The other tensors
    stay as they are.
    """
    import torch  # only the dev and gpu groups have it
    from safetensors.torch import load_file, save_file

    layers: list[LayerNoise] = []
    with atomic_path(out_dir) as tmp:
        shutil.copytree(merged, tmp, ignore=shutil.ignore_patterns("*.safetensors"))
        for path in sorted(merged.glob("*.safetensors")):
            tensors = load_file(path)
            for name, tensor in tensors.items():
                if tensor.ndim != 2:
                    continue
                weights = tensor.to(torch.float16).float().numpy()
                error = rounding_error(weights)
                noisy = torch.from_numpy(weights + _MAKE[kind](error, seed, name)).half()
                layers.append(
                    LayerNoise(
                        layer=name,
                        error_norm=float(np.linalg.norm(error)),
                        noise_norm=float(np.linalg.norm(noisy.float().numpy() - weights)),
                    )
                )
                tensors[name] = noisy
            save_file(tensors, tmp / path.name, metadata={"format": "pt"})
    if not layers:
        raise ValueError(f"{merged} has no matrices in safetensors files")
    return layers


def control_run_id(run_id: str, kind: Kind) -> str:
    """Return the run id of a control: A0-q05-s1-r05 becomes A0shuffled-q05-s1-r05."""
    arm, rest = run_id.split("-", 1)
    return f"{arm}{kind}-{rest}"


def build_control(run_dir: Path, kind: Kind, seed: int = 0) -> QuantManifest:
    """Build one control beside `run_dir`, ready for evaluate(), and return its manifest."""
    run_dir = Path(run_dir)
    candidate = read_model(run_dir / "candidate.json", Candidate)
    merged = run_dir / candidate.merged.path
    if (found := sha256_path(merged)) != candidate.merged.sha256:
        raise ValueError(f"{merged} has SHA-256 {found}, not {candidate.merged.sha256}")
    run_id = control_run_id(candidate.run_id, kind)
    out_dir = run_dir.parent / run_id
    (out_dir / "quant_manifest.json").unlink(missing_ok=True)

    layers = write_noisy_checkpoint(merged, out_dir / "merged", kind, seed)
    write_json_atomic(
        out_dir / MANIFEST,
        NoiseManifest(
            kind=kind,
            source_run_id=candidate.run_id,
            source_sha256=candidate.merged.sha256,
            seed=seed,
            layers=layers,
        ),
    )
    gguf = build_gguf(out_dir / "merged", out_dir / "files", formats=())
    manifest = QuantManifest(
        run_id=run_id,
        files=[
            Artifact(path=f"files/{file.path}", sha256=file.sha256, format=file.format)
            for file in gguf.files
        ],
        tensor_types={file.format: file.tensor_types for file in gguf.files},
        tool_versions={
            "llama.cpp": gguf.llama_cpp_commit,
            "matched_noise": json.dumps({"control": True, "kind": kind, "seed": seed}),
        },
        calibration_sha256=None,
    )
    write_json_atomic(out_dir / "quant_manifest.json", manifest)
    return manifest


def main(
    run_dirs: Annotated[list[Path], typer.Argument(help="Run folders with merged/.")],
    seed: Annotated[int, typer.Option(help="Seed of the noise.")] = 0,
) -> None:
    """Build both controls of every run given. Needs no GPU."""
    for run_dir in run_dirs:
        for kind in KINDS:
            print(f"Built {run_dir.parent / build_control(run_dir, kind, seed).run_id}")


if __name__ == "__main__":
    typer.run(main)
