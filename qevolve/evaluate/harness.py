"""Evaluate every file of a manifest: per-prompt rows for the gate, one row per metric for us."""

import hashlib
import json
import logging
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import binomtest

from qevolve.contracts import ItemResult, QuantManifest
from qevolve.evaluate.runners import CONTEXT, GREEDY, RUNTIMES, Completion, Connect, serve
from qevolve.evaluate.tasks import Task
from qevolve.io import atomic_path, read_model, sha256_path, write_json_atomic

ITEMS_SCHEMA = pa.schema(
    [
        ("run_id", pa.string()),
        ("format", pa.string()),
        ("task", pa.string()),
        ("item_id", pa.string()),
        ("passed", pa.bool_()),
        ("output_sha256", pa.string()),
    ]
)
RESULTS_SCHEMA = pa.schema(
    [
        ("run_id", pa.string()),
        ("arm", pa.string()),
        ("model", pa.string()),
        ("seed", pa.int64()),
        ("round", pa.int64()),
        ("format", pa.string()),
        ("runtime", pa.string()),
        ("metric", pa.string()),
        ("value", pa.float64()),
        ("n", pa.int64()),
        ("ci_low", pa.float64()),
        ("ci_high", pa.float64()),
    ]
)

_RUN_ID = re.compile(r"(?P<arm>[^-]+)-(?P<model>[^-]+)-s(?P<seed>\d+)-r(?P<round>\d{2,})")

logger = logging.getLogger(__name__)


def _parse_run_id(run_id: str) -> re.Match[str]:
    parts = _RUN_ID.fullmatch(run_id)
    if parts is None:
        raise ValueError(f"run id {run_id!r} is not {{arm}}-{{model}}-s{{seed}}-r{{round:02d}}")
    return parts


def rate_row(run_id: str, fmt: str, runtime: str, metric: str, passed: Sequence[bool]) -> dict:
    """Return the results row for a share of prompts, with its Wilson 95% interval."""
    parts = _parse_run_id(run_id)
    interval = binomtest(sum(passed), len(passed)).proportion_ci(method="wilson")
    return {
        "run_id": run_id,
        "arm": parts["arm"],
        "model": parts["model"],
        "seed": int(parts["seed"]),
        "round": int(parts["round"]),
        "format": fmt,
        "runtime": runtime,
        "metric": metric,
        "value": sum(passed) / len(passed),
        "n": len(passed),
        "ci_low": interval.low,
        "ci_high": interval.high,
    }


def write_rows(path: Path, rows: list[dict[str, Any]], schema: pa.Schema) -> None:
    """Write rows as Parquet; `path` only ever holds a complete file."""
    with atomic_path(path) as tmp:
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), tmp)


def resolved_config(manifest: QuantManifest, suite: Sequence[Task]) -> dict[str, Any]:
    """Return what eval_config.json holds: the settings and the prompts of an evaluation."""
    runtimes = sorted({RUNTIMES[file.format] for file in manifest.files})
    return {
        "run_id": manifest.run_id,
        "context_tokens": CONTEXT,
        "decoding": {runtime: GREEDY[runtime] for runtime in runtimes},
        "tasks": [
            {
                "name": task.name,
                "metric": task.metric,
                "extra_metrics": [metric for metric, _ in task.extra],
                "judge": task.judge,
                "max_tokens": task.max_tokens,
                "choices": list(task.choices),
                "item_ids": [item.item_id for item in task.items],
                "prompts_sha256": hashlib.sha256(
                    json.dumps([item.prompt for item in task.items]).encode()
                ).hexdigest(),
            }
            for task in suite
        ],
    }


def _score(task: Task, answers: Sequence[Sequence[Completion]]) -> list[dict[str, list[bool]]]:
    """Score one task's answers from every file; return metric -> passed, per file."""
    outputs = [completion.text for completions in answers for completion in completions]
    size = len(task.items)
    scores: list[dict[str, list[bool]]] = [{} for _ in answers]
    for metric, scorer in ((task.metric, task.score), *task.extra):
        passed = scorer(task.items * len(answers), outputs)
        for index, by_metric in enumerate(scores):
            by_metric[metric] = passed[index * size : (index + 1) * size]
    return scores


def check_files(manifest: QuantManifest, out_dir: Path) -> None:
    """Raise unless the run folder holds this manifest and every file still has its hash."""
    if read_model(out_dir / "quant_manifest.json", QuantManifest) != manifest:
        raise ValueError(f"{out_dir / 'quant_manifest.json'} is not the manifest passed in")
    for file in manifest.files:
        if (found := sha256_path(out_dir / file.path)) != file.sha256:
            raise ValueError(
                f"{file.path} has SHA-256 {found}, but the manifest says {file.sha256}"
            )


def evaluate(
    manifest: QuantManifest, suite: Sequence[Task], out_dir: Path, connect: Connect = serve
) -> Path:
    """Run the suite on every file, one server at a time, and return items.parquet.

    `out_dir` is the run folder that holds quant_manifest.json; artifact paths are relative to
    it. Writes eval_config.json, items.parquet and then results.parquet, whose presence proves
    that the stage finished. Answers stay in memory: only their hashes are saved.
    """
    out_dir = Path(out_dir)
    # Check everything before a server starts
    _parse_run_id(manifest.run_id)
    check_files(manifest, out_dir)

    answers: list[list[list[Completion]]] = []  # per file, then per task
    for file in manifest.files:
        log = out_dir / "logs" / f"eval-{file.format}.log"
        with connect(out_dir / file.path, file.format, log) as client:
            answers.append(
                [
                    client.choose([item.prompt for item in task.items], task.choices)
                    if task.choices
                    else client.generate([item.prompt for item in task.items], task.max_tokens)
                    for task in suite
                ]
            )
        for task, completions in zip(suite, answers[-1], strict=True):
            if cut := sum(completion.truncated for completion in completions):
                logger.warning(
                    "%s %s: %d of %d answers hit the %d-token limit",
                    *(file.format, task.name, cut, len(completions), task.max_tokens),
                )
            if task.choices and (none := sum(not completion.text for completion in completions)):
                logger.warning(
                    "%s %s: %d of %d prompts had no choice among the top tokens",
                    *(file.format, task.name, none, len(completions)),
                )

    # per task, then per file
    scores = [
        _score(task, by_file)
        for task, by_file in zip(suite, zip(*answers, strict=True), strict=True)
    ]
    items: list[ItemResult] = []
    results: list[dict[str, Any]] = []
    for file_index, file in enumerate(manifest.files):
        for task_index, task in enumerate(suite):
            by_metric = scores[task_index][file_index]
            completions, passed = answers[file_index][task_index], by_metric[task.metric]
            items += [
                ItemResult(
                    run_id=manifest.run_id,
                    format=file.format,
                    task=task.name,
                    item_id=item.item_id,
                    passed=ok,
                    output_sha256=hashlib.sha256(completion.text.encode()).hexdigest(),
                )
                for item, completion, ok in zip(task.items, completions, passed, strict=True)
            ]
            runtime = RUNTIMES[file.format]
            results += [
                rate_row(manifest.run_id, file.format, runtime, metric, values)
                for metric, values in by_metric.items()
            ]

    (out_dir / "results.parquet").unlink(missing_ok=True)  # it must never outlive its items
    write_json_atomic(out_dir / "eval_config.json", resolved_config(manifest, suite))
    write_rows(out_dir / "items.parquet", [item.model_dump() for item in items], ITEMS_SCHEMA)
    write_rows(out_dir / "results.parquet", results, RESULTS_SCHEMA)
    return out_dir / "items.parquet"


def evaluate_beside(
    run_dir: Path, folder: str, suite: Sequence[Task], connect: Connect = serve
) -> bool:
    """Evaluate a run into <run_dir>/<folder>/, so that its other results stay.

    The files stay where they are: the manifest in the new folder points to them. Returns False,
    and starts nothing, if the folder holds the results of the same files and suite already.
    """
    run_dir = Path(run_dir).resolve()
    source = read_model(run_dir / "quant_manifest.json", QuantManifest)
    files = [
        file.model_copy(update={"path": str((run_dir / file.path).resolve())})
        for file in source.files
    ]
    manifest = source.model_copy(update={"files": files})
    out_dir = run_dir / folder
    if (out_dir / "results.parquet").exists():
        done = read_model(out_dir / "quant_manifest.json", QuantManifest)
        config = json.loads((out_dir / "eval_config.json").read_text(encoding="utf-8"))
        same_files = [file.sha256 for file in done.files] == [file.sha256 for file in files]
        if same_files and config == resolved_config(manifest, suite):
            return False
        (out_dir / "results.parquet").unlink()  # it must never outlive its manifest
    write_json_atomic(out_dir / "quant_manifest.json", manifest)
    evaluate(manifest, suite, out_dir, connect)
    return True
