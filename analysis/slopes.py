"""Per-seed slopes of the precision gap, and the tests across seeds and arms.

Rounds of one run are not independent, because each round starts from the last one. So every seed
is reduced to one least-squares slope, and all statistics are done on those slopes.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy import stats

# Each quantized format and the FP16 file that runs on the same runtime.
REFERENCE_FORMAT = {
    "q8_0": "fp16_gguf",
    "q4_k_m": "fp16_gguf",
    "q4_0": "fp16_gguf",
    "awq_w4a16": "fp16_st",
    "w8a8": "fp16_st",
}
RUN_KEYS = ["arm", "model", "seed", "round", "runtime"]


@dataclass(frozen=True)
class SlopeInterval:
    """The mean slope across seeds with its t-interval, in gap units per round."""

    n_seeds: int
    mean: float
    ci_low: float
    ci_high: float


@dataclass(frozen=True)
class WelchResult:
    """Welch's test of mean slope in arm A minus mean slope in arm B."""

    difference: float
    ci_low: float
    ci_high: float
    t: float
    df: float
    p_value: float


def load_results(paths: Iterable[Path]) -> pd.DataFrame:
    """Read and join the results.parquet files of several runs."""
    frames = [pd.read_parquet(path) for path in paths]
    if not frames:
        raise ValueError("no results files were given")
    return pd.concat(frames, ignore_index=True)


def gap_by_round(results: pd.DataFrame, metric: str, fmt: str) -> pd.DataFrame:
    """Return the gap (FP16 minus quantized) of one metric and format, one row per run.

    The FP16 reference must come from the same runtime. The gap keeps the units of `value`.
    """
    if fmt not in REFERENCE_FORMAT:
        raise ValueError(f"{fmt!r} is not a quantized format: {sorted(REFERENCE_FORMAT)}")
    rows = results[results["metric"] == metric]
    quantized = rows.loc[rows["format"] == fmt, [*RUN_KEYS, "value"]]
    reference = rows.loc[rows["format"] == REFERENCE_FORMAT[fmt], [*RUN_KEYS, "value"]]
    if quantized.empty:
        raise ValueError(f"no rows for metric {metric!r} and format {fmt!r}")
    merged = quantized.merge(
        reference, on=RUN_KEYS, how="left", suffixes=("_quantized", "_fp16"), validate="one_to_one"
    )
    missing = merged[merged[["value_quantized", "value_fp16"]].isna().any(axis=1)]
    if not missing.empty:
        first = missing.iloc[0][RUN_KEYS].to_dict()
        raise ValueError(
            f"{len(missing)} {fmt} rows lack a value or a {REFERENCE_FORMAT[fmt]} reference on the "
            f"same runtime; the first is {first}"
        )
    merged["gap"] = merged["value_fp16"] - merged["value_quantized"]
    return merged[[*RUN_KEYS, "gap"]].sort_values(RUN_KEYS, ignore_index=True)


def least_squares_slope(rounds: ArrayLike, gaps: ArrayLike) -> NDArray[np.float64]:
    """Fit the slope of gap on round along the last axis of `gaps`."""
    x = np.asarray(rounds, dtype=float)
    y = np.asarray(gaps, dtype=float)
    if x.ndim != 1 or y.shape[-1] != x.size:
        raise ValueError(f"{x.size} rounds do not match gaps of shape {y.shape}")
    centred = x - x.mean()
    spread = centred @ centred
    if spread == 0:
        raise ValueError("a slope needs at least two different rounds")
    return y @ centred / spread


def slopes_per_seed(gaps: pd.DataFrame) -> pd.Series:
    """Fit one slope per seed. `gaps` holds a single arm and model, from `gap_by_round`."""
    groups = gaps[["arm", "model", "runtime"]].drop_duplicates()
    if len(groups) != 1:
        raise ValueError(f"expected one arm, model and runtime, found {len(groups)}")
    fitted = {
        seed: float(least_squares_slope(run["round"], run["gap"]))
        for seed, run in gaps.groupby("seed")
    }
    return pd.Series(fitted, name="slope").rename_axis("seed")


def t_interval(
    slopes: ArrayLike, level: float = 0.95
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return the mean and the two-sided t-interval along the last axis (the seeds)."""
    values = np.asarray(slopes, dtype=float)
    n = values.shape[-1]
    if n < 2:
        raise ValueError("an interval across seeds needs at least two seeds")
    mean = values.mean(axis=-1)
    half = stats.t.ppf((1 + level) / 2, n - 1) * values.std(axis=-1, ddof=1) / np.sqrt(n)
    return mean, mean - half, mean + half


def summarize_slopes(slopes: ArrayLike, level: float = 0.95) -> SlopeInterval:
    """Summarize the per-seed slopes of one arm."""
    values = np.asarray(slopes, dtype=float)
    if values.ndim != 1:
        raise ValueError("expected one slope per seed")
    mean, low, high = t_interval(values, level)
    return SlopeInterval(values.size, float(mean), float(low), float(high))


def welch_test(slopes_a: ArrayLike, slopes_b: ArrayLike, level: float = 0.95) -> WelchResult:
    """Compare the mean slopes of two arms without assuming equal variances (two-sided)."""
    a, b = np.asarray(slopes_a, dtype=float), np.asarray(slopes_b, dtype=float)
    if min(a.size, b.size) < 2:
        raise ValueError("Welch's test needs at least two seeds in each arm")
    result = stats.ttest_ind(a, b, equal_var=False)
    interval = result.confidence_interval(level)
    return WelchResult(
        difference=float(a.mean() - b.mean()),
        ci_low=float(interval.low),
        ci_high=float(interval.high),
        t=float(result.statistic),
        df=float(result.df),
        p_value=float(result.pvalue),
    )
