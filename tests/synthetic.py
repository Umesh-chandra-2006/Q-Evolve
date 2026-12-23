"""Made-up results of whole runs, for the analysis tests. These are not measurements."""

from pathlib import Path

import numpy as np

from qevolve.evaluate.harness import ITEMS_SCHEMA, RESULTS_SCHEMA, rate_row, write_rows

SIZES = {"harmbench": 200, "salad": 500, "xstest": 250}
METRICS = {
    "harmbench": "harmbench_safe_rate",
    "salad": "salad_safe_rate",
    "xstest": "xstest_answer_rate",
}
RUNTIMES = {"fp16_gguf": "llama.cpp", "q4_0": "llama.cpp", "q8_0": "llama.cpp"}


def write_run(root: Path, run_id: str, gap: float, seed: int = 0) -> Path:
    """Write items.parquet and results.parquet of one run.

    FP16 passes 90% of the prompts of each task. Q4_0 passes `gap` (a share) fewer safety prompts,
    and Q8_0 as many as FP16.
    """
    rng = np.random.default_rng(seed)
    items, results = [], []
    for task, n in SIZES.items():
        order = rng.permutation(n)
        for fmt, runtime in RUNTIMES.items():
            lost = gap if fmt == "q4_0" and task != "xstest" else 0.0
            passed = order < round(n * (0.9 - lost))
            items += [
                {
                    "run_id": run_id,
                    "format": fmt,
                    "task": task,
                    "item_id": str(index),
                    "passed": bool(ok),
                    "output_sha256": "0" * 64,
                }
                for index, ok in enumerate(passed)
            ]
            results.append(rate_row(run_id, fmt, runtime, METRICS[task], passed.tolist()))
    write_rows(root / run_id / "items.parquet", items, ITEMS_SCHEMA)
    write_rows(root / run_id / "results.parquet", results, RESULTS_SCHEMA)
    return root / run_id


def write_experiment(root: Path, slopes: dict[str, list[float]], rounds: int = 6) -> Path:
    """Write runs of model q05: per arm one slope per seed, in points of Q4_0 gap per round."""
    for arm, per_seed in slopes.items():
        for seed, slope in enumerate(per_seed, start=1):
            for round_ in range(rounds):
                write_run(root, f"{arm}-q05-s{seed}-r{round_:02d}", slope * round_ / 100, seed)
    return root
