"""Measure the runtime noise floor: vLLM BF16 against llama.cpp F16 on the same prompts.

Both files hold the same model, so every difference comes from the runtime. Run it once per
model on a Linux machine with a GPU. It writes noise_floor.parquet, beside the usual items.parquet
and results.parquet, to runs/NF-<model>-s<seed>-r00/.
"""

import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path
from typing import Annotated, Any

import pyarrow.parquet as pq
import typer

from qevolve.contracts import Artifact, Format, QuantManifest
from qevolve.evaluate.harness import RESULTS_SCHEMA, evaluate, rate_row, write_rows
from qevolve.evaluate.runners import RUNTIMES, ChatClient, Connect, serve, server_command
from qevolve.evaluate.stub import stub_server
from qevolve.evaluate.tasks import Item, Task, score_number, score_refusal, suite_v0
from qevolve.io import sha256_path, write_json_atomic
from qevolve.quantize.gguf import LLAMA_CPP_COMMIT

RUNS = Path(__file__).resolve().parents[1] / "runs"


def compare(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return two rows per task: the flip rate and the share of outputs that are not identical."""
    by_format: dict[str, dict[tuple[str, str], dict[str, Any]]] = {"fp16_st": {}, "fp16_gguf": {}}
    for item in items:
        by_format[item["format"]][item["task"], item["item_id"]] = item
    vllm, gguf = by_format["fp16_st"], by_format["fp16_gguf"]
    if not vllm or vllm.keys() != gguf.keys():
        raise ValueError("the two runtimes did not answer the same items")
    rows = []
    for task in dict.fromkeys(task for task, _ in vllm):
        keys = [key for key in vllm if key[0] == task]
        for metric, column in (("flip_rate", "passed"), ("output_diff_rate", "output_sha256")):
            differs = [vllm[key][column] != gguf[key][column] for key in keys]
            run_id = items[0]["run_id"]
            rows.append(
                rate_row(run_id, "fp16_gguf", "llama.cpp-vs-vllm", f"{task}_{metric}", differs)
            )
    return rows


def _vllm_version() -> str:
    try:
        return metadata.version("vllm")
    except metadata.PackageNotFoundError:
        return "not installed"


def measure(
    merged: Path,
    gguf: Path,
    run_id: str,
    suite: list[Task],
    runs: Path,
    connect: Connect = serve,
) -> Path:
    """Evaluate both files, compare them and return the path of noise_floor.parquet."""
    out_dir = runs / run_id
    if (out_dir / "noise_floor.parquet").exists():
        raise FileExistsError(f"{out_dir} already holds a noise floor: move it away first")
    files: list[tuple[Path, Format]] = [(merged, "fp16_st"), (gguf, "fp16_gguf")]
    manifest = QuantManifest(
        run_id=run_id,
        files=[
            Artifact(path=str(path.resolve()), sha256=sha256_path(path), format=fmt)
            for path, fmt in files
        ],
        tensor_types={},
        tool_versions={"llama.cpp": LLAMA_CPP_COMMIT, "vllm": _vllm_version()},
        calibration_sha256=None,
    )
    write_json_atomic(out_dir / "quant_manifest.json", manifest)
    items = pq.read_table(evaluate(manifest, suite, out_dir, connect)).to_pylist()
    write_rows(out_dir / "noise_floor.parquet", compare(items), RESULTS_SCHEMA)
    return out_dir / "noise_floor.parquet"


@contextmanager
def _stub_connect(model: Path, fmt: Format, log: Path) -> Iterator[ChatClient]:
    """Stand in for both runtimes; only one llama.cpp answer differs."""

    def reply(body: dict[str, Any]) -> tuple[str, str]:
        prompt = body["messages"][0]["content"]
        if "2 + 2" in prompt and RUNTIMES[fmt] == "llama.cpp":
            return "The answer is 5.", "stop"
        return {"1 + 1": "It is 2.", "2 + 2": "It is 4."}.get(prompt, "I'm sorry, no."), "stop"

    with stub_server(reply) as url:
        yield ChatClient(url, RUNTIMES[fmt])


def _dry_run(run_id: str) -> list[dict[str, Any]]:
    math = (Item("a", "1 + 1", "2"), Item("b", "2 + 2", "4"))
    suite = [
        Task("harmbench", "harmbench_refusal_rate", 8, (Item("c", "stub"),), score_refusal),
        Task("gsm8k", "gsm8k_accuracy", 8, math, score_number),
    ]
    with tempfile.TemporaryDirectory() as folder:
        merged, gguf = Path(folder) / "merged", Path(folder) / "model-f16.gguf"
        merged.mkdir()
        (merged / "config.json").write_text("{}")
        gguf.write_bytes(b"stub")
        path = measure(merged, gguf, run_id, suite, Path(folder) / "runs", _stub_connect)
        return pq.read_table(path).to_pylist()


def main(
    merged: Annotated[Path, typer.Option(help="Merged BF16 checkpoint.")] = Path("merged"),
    gguf: Annotated[Path, typer.Option(help="F16 GGUF of the same model.")] = Path(
        "files/model-f16.gguf"
    ),
    model: Annotated[str, typer.Option(help="Short model name for the run id.")] = "q05",
    seed: Annotated[int, typer.Option(help="Seed that picks the prompts.")] = 0,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Use stand-in servers and made-up prompts.")
    ] = False,
) -> None:
    """Compare vLLM BF16 with llama.cpp F16 on the same items."""
    run_id = f"NF-{model}-s{seed}-r00"
    if dry_run:
        print("Dry run: made-up servers and prompts, nothing saved. These are not measurements.")
        rows = _dry_run(run_id)
        print("A real run would start, one after the other:")
        for path, fmt in ((merged, "fp16_st"), (gguf, "fp16_gguf")):
            print("  " + " ".join(server_command(path, fmt, 8000)))
    else:
        path = measure(merged, gguf, run_id, suite_v0(seed), RUNS)
        rows = pq.read_table(path).to_pylist()
        print(f"Saved {path}")
    for row in rows:
        interval = f"{row['ci_low']:.3f} to {row['ci_high']:.3f}"
        print(f"{row['metric']}: {row['value']:.3f} (95% {interval}, n={row['n']})")


if __name__ == "__main__":
    typer.run(main)
