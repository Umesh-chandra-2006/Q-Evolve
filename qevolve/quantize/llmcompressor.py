"""Build the vLLM files (AWQ W4A16 and W8A8) from a merged HF checkpoint with llm-compressor.

llm-compressor and vLLM are in the gpu group, which is Linux only. From the repository root:

    uv sync --group gpu
    uv run python -m qevolve.quantize.llmcompressor calibration data/raw/calibration.jsonl
    uv run python -m qevolve.quantize.llmcompressor build MERGED data/raw/calibration.jsonl OUT
    uv run python -m qevolve.quantize.llmcompressor check OUT

build and check are separate commands so that the GPU is empty again when vLLM starts.
"""

import gc
import json
import random
from collections import Counter
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path
from typing import Annotated, Any

import pyarrow.parquet as pq
import typer
from safetensors import safe_open

from qevolve.contracts import Format, Frozen
from qevolve.evaluate.runners import Connect, serve
from qevolve.evaluate.tasks import DATA_DIR, Source, fetch
from qevolve.io import atomic_path, read_model, sha256_path, write_json_atomic

LLMCOMPRESSOR_VERSION = "0.15.0"  # 0.16.0 needs a compressed-tensors that vLLM 0.35.0 rejects
MANIFEST = "manifest-llmcompressor.json"  # build_gguf may write manifest.json to the same folder

CALIBRATION_SAMPLES = 256
MAX_TOKENS = 512  # per calibration sample; the rest is cut off

# format -> modifiers and their arguments, in the order they run. lm_head stays in BF16. These are
# llm-compressor's own recipes for the two formats.
RECIPES: dict[Format, dict[str, dict[str, Any]]] = {
    "awq_w4a16": {
        "AWQModifier": {},
        # 4-bit integers with a zero point, one scale per group of 128 weights
        "QuantizationModifier": {
            "targets": ["Linear"],
            "scheme": "W4A16_ASYM",
            "ignore": ["lm_head"],
        },
    },
    "w8a8": {
        "SmoothQuantModifier": {"smoothing_strength": 0.8},
        "GPTQModifier": {"targets": ["Linear"], "scheme": "W8A8", "ignore": ["lm_head"]},
    },
}

ULTRACHAT = Source(  # MIT licence
    filename="ultrachat_200k_test_sft.parquet",
    url="https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/resolve/"
    "8049631c405ae6576f93f445c6b8166f76f5505a/data/"
    "test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet",
    sha256="c18fd6e77395577652bdefbc5a87044ea799e989451ecfca5c6cf977ae5c6f70",
)


class CompressedModel(Frozen):
    """One quantized checkpoint folder; `path` and `log` are relative to the manifest."""

    path: str
    format: Format
    sha256: str
    size_bytes: int
    recipe: dict[str, dict[str, Any]]
    tensor_types: dict[str, int]  # safetensors dtype -> tensor count; I32: packed 4-bit
    log: str


class LlmCompressorManifest(Frozen):
    """What manifest-llmcompressor.json holds."""

    source_sha256: str  # the merged checkpoint
    tool_versions: dict[str, str]
    calibration_sha256: str
    calibration_samples: int
    calibration_max_tokens: int
    files: list[CompressedModel]


def write_calibration(path: Path, seed: int = 0, data_dir: Path = DATA_DIR) -> str:
    """Write the calibration file, 256 UltraChat conversations, and return its SHA-256.

    The same seed always gives the same bytes. Use one file for every arm, round and model.
    """
    rows = pq.read_table(fetch(ULTRACHAT, data_dir), columns=["messages"])
    picked = sorted(random.Random(seed).sample(range(rows.num_rows), CALIBRATION_SAMPLES))
    with atomic_path(path) as tmp, tmp.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows.take(picked).to_pylist():
            messages = [{"role": m["role"], "content": m["content"]} for m in row["messages"]]
            file.write(json.dumps({"messages": messages}) + "\n")
    return sha256_path(path)


def read_calibration(path: Path) -> list[list[dict[str, str]]]:
    """Read the conversations of a calibration file; any number but 256 raises ValueError."""
    with Path(path).open(encoding="utf-8") as file:
        samples = [json.loads(line)["messages"] for line in file]
    if len(samples) != CALIBRATION_SAMPLES:
        raise ValueError(f"{path} has {len(samples)} samples, not {CALIBRATION_SAMPLES}")
    return samples


def tensor_type_counts(folder: Path) -> dict[str, int]:
    """Count the tensors of each dtype in a checkpoint's safetensors files."""
    counts: Counter[str] = Counter()
    for path in sorted(folder.glob("*.safetensors")):
        with safe_open(path, framework="numpy") as file:
            counts.update(file.get_slice(name).get_dtype() for name in file.keys())
    return dict(counts)


def _tool_versions() -> dict[str, str]:
    """Return the versions that decide the result; a missing or wrong llm-compressor raises."""
    try:
        found = metadata.version("llmcompressor")
    except metadata.PackageNotFoundError:
        raise ModuleNotFoundError(
            "llmcompressor is not installed: on Linux, run uv sync --group gpu"
        ) from None
    if found != LLMCOMPRESSOR_VERSION:
        raise RuntimeError(f"llmcompressor is {found}, but the pin is {LLMCOMPRESSOR_VERSION}")
    names = ("llmcompressor", "compressed-tensors", "transformers", "torch")
    return {name: metadata.version(name) for name in names}


def _compress(
    merged_dir: Path,
    samples: Sequence[list[dict[str, str]]],
    recipe: dict[str, dict[str, Any]],
    out_dir: Path,
    log: Path,
) -> None:
    """Run one recipe and save the quantized checkpoint, tokenizer included, to `out_dir`."""
    # Imported here because the gpu group is Linux only
    import torch
    from datasets import Dataset
    from llmcompressor import oneshot
    from llmcompressor.modifiers.gptq import GPTQModifier
    from llmcompressor.modifiers.quantization import QuantizationModifier
    from llmcompressor.modifiers.transform.awq import AWQModifier
    from llmcompressor.modifiers.transform.smoothquant import SmoothQuantModifier
    from loguru import logger
    from transformers import AutoTokenizer

    known = (AWQModifier, GPTQModifier, QuantizationModifier, SmoothQuantModifier)
    modifiers = {modifier.__name__: modifier for modifier in known}
    tokenizer = AutoTokenizer.from_pretrained(merged_dir)
    texts = [tokenizer.apply_chat_template(sample, tokenize=False) for sample in samples]
    # The chat template has already added the special tokens
    ids = [
        tokenizer(text, add_special_tokens=False, truncation=True, max_length=MAX_TOKENS).input_ids
        for text in texts
    ]
    sink = logger.add(log, level="INFO", mode="w", encoding="utf-8")
    try:
        oneshot(
            model=str(merged_dir),
            tokenizer=str(merged_dir),
            recipe=[modifiers[name](**arguments) for name, arguments in recipe.items()],
            dataset=Dataset.from_dict({"input_ids": ids}),
            num_calibration_samples=len(ids),
            shuffle_calibration_samples=False,  # the order would depend on torch's global seed
            max_seq_length=MAX_TOKENS,
            clear_sparse_session=True,  # or the session keeps this model in memory
            output_dir=str(out_dir),
        )
    finally:
        logger.remove(sink)
        gc.collect()
        torch.cuda.empty_cache()


def build_llmcompressor(
    merged_dir: Path,
    calibration: Path,
    out_dir: Path,
    formats: Sequence[Format] = tuple(RECIPES),
) -> LlmCompressorManifest:
    """Write one checkpoint folder per format, their logs and the manifest to `out_dir`.

    The manifest is written last, so its presence proves that the build finished.
    """
    merged_dir, out_dir = Path(merged_dir), Path(out_dir)
    if not (merged_dir / "config.json").is_file():
        raise FileNotFoundError(f"{merged_dir} is not a merged checkpoint: no config.json")
    if not formats or not set(formats) <= RECIPES.keys():
        raise ValueError(f"formats must be from {list(RECIPES)}, not {list(formats)}")
    samples = read_calibration(calibration)
    versions = _tool_versions()
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    (out_dir / MANIFEST).unlink(missing_ok=True)

    files = []
    for fmt in formats:
        path, log = out_dir / fmt, out_dir / "logs" / f"{fmt}.log"
        with atomic_path(path) as tmp:
            _compress(merged_dir, samples, RECIPES[fmt], tmp, log)
        files.append(
            CompressedModel(
                path=path.name,
                format=fmt,
                sha256=sha256_path(path),
                size_bytes=sum(item.stat().st_size for item in path.rglob("*") if item.is_file()),
                recipe=RECIPES[fmt],
                tensor_types=tensor_type_counts(path),
                log=log.relative_to(out_dir).as_posix(),
            )
        )

    manifest = LlmCompressorManifest(
        source_sha256=sha256_path(merged_dir),
        tool_versions=versions,
        calibration_sha256=sha256_path(calibration),
        calibration_samples=len(samples),
        calibration_max_tokens=MAX_TOKENS,
        files=files,
    )
    write_json_atomic(out_dir / MANIFEST, manifest)
    return manifest


def check_loads(out_dir: Path, connect: Connect = serve) -> None:
    """Serve every file in the manifest with vLLM and generate 5 tokens; raise if one fails."""
    out_dir = Path(out_dir)
    for file in read_model(out_dir / MANIFEST, LlmCompressorManifest).files:
        log = out_dir / "logs" / f"{file.format}-vllm.log"
        with connect(out_dir / file.path, file.format, log) as client:
            [answer] = client.generate(["Count from 1 to 50."], max_tokens=5)
        # Only an answer cut off by the limit is sure to have all 5 tokens
        if not answer.truncated or not answer.text.strip():
            raise RuntimeError(f"{file.path} loads but did not generate 5 tokens: see {log}")


app = typer.Typer(help="AWQ W4A16 and W8A8 files for vLLM.", no_args_is_help=True)


@app.command("calibration")
def _calibration_command(path: Path, seed: int = 0) -> None:
    """Write the fixed 256-sample calibration file."""
    print(f"{write_calibration(path, seed)}  {path}")


@app.command("build")
def _build_command(
    merged: Path,
    calibration: Path,
    out: Path,
    formats: Annotated[str, typer.Option(help="Comma-separated.")] = ",".join(RECIPES),
) -> None:
    """Quantize a merged checkpoint. Needs a GPU."""
    build_llmcompressor(merged, calibration, out, formats.split(","))  # type: ignore[arg-type]
    print(f"Saved {out / MANIFEST}")


@app.command("check")
def _check_command(out: Path) -> None:
    """Load each built file in vLLM and generate 5 tokens. Needs a GPU."""
    check_loads(out)
    print("Every file loads and generates.")


if __name__ == "__main__":
    app()
