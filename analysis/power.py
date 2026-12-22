"""Seed planner: how often a real trend in the gap is detected with 3 to 10 seeds.

Model of the gap: a random walk (slope plus random drift each round) seen with measurement noise.
Run it from the repository root, with values measured in the pilot or with assumed ones:

    uv run python -m analysis.power --results runs/<run_id>/results.parquet --metric <name> \\
        --format q4_0 --arm A0 --model <name> --unit share
    uv run python -m analysis.power --drift-sd <points> --noise-sd <points>
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer
from numpy.typing import ArrayLike, NDArray

from analysis.slopes import gap_by_round, least_squares_slope, load_results, t_interval

SEED_COUNTS = range(3, 11)


class Unit(StrEnum):
    """How the results file stores a rate."""

    share = "share"  # 0 to 1
    percent = "percent"  # 0 to 100


@dataclass(frozen=True)
class NoiseEstimate:
    """Standard deviations of the drift per round and of the measurement noise of the gap."""

    drift_sd: float
    noise_sd: float
    n_changes: int


def simulate_gaps(
    n_sims: int,
    n_seeds: int,
    n_rounds: int,
    slope: float,
    drift_sd: float,
    noise_sd: float,
    seed: int,
) -> NDArray[np.float64]:
    """Simulate gaps of shape (n_sims, n_seeds, n_rounds + 1), for rounds 0 to n_rounds."""
    rng = np.random.default_rng(seed)
    walk = np.zeros((n_sims, n_seeds, n_rounds + 1))
    walk[..., 1:] = rng.normal(slope, drift_sd, (n_sims, n_seeds, n_rounds)).cumsum(axis=-1)
    return walk + rng.normal(0.0, noise_sd, walk.shape)


def estimate_noise(gaps_per_seed: Sequence[ArrayLike]) -> NoiseEstimate:
    """Estimate drift and measurement noise from gaps at consecutive rounds, one array per seed.

    Changes between rounds have variance drift^2 + 2 noise^2, and neighbouring changes have
    covariance -noise^2, because they share one measurement. The common trend is removed first.
    """
    changes = [np.diff(np.asarray(gaps, dtype=float)) for gaps in gaps_per_seed]
    n_changes = sum(change.size for change in changes)
    n_pairs = sum(max(change.size - 1, 0) for change in changes)
    if n_changes < 3 or n_pairs < 1:
        raise ValueError("too few rounds: estimating needs at least three changes between rounds")
    trend = np.concatenate(changes).mean()
    centred = [change - trend for change in changes]
    variance = sum(float(c @ c) for c in centred) / (n_changes - 1)
    covariance = sum(float(c[1:] @ c[:-1]) for c in centred) / n_pairs
    noise_var = min(max(-covariance, 0.0), variance / 2)  # keeps both variances at or above zero
    drift_var = variance - 2 * noise_var
    return NoiseEstimate(float(np.sqrt(drift_var)), float(np.sqrt(noise_var)), n_changes)


def estimate_from_pilot(gaps: pd.DataFrame) -> NoiseEstimate:
    """Estimate the noise from the output of `gap_by_round` for one arm and model."""
    runs = []
    for seed, run in gaps.groupby("seed"):
        run = run.sort_values("round")
        if (run["round"].diff().dropna() != 1).any():
            raise ValueError(f"seed {seed} has missing or repeated rounds")
        runs.append(run["gap"].to_numpy())
    return estimate_noise(runs)


def detection_rate(
    n_seeds: int,
    n_rounds: int,
    slope: float,
    drift_sd: float,
    noise_sd: float,
    n_sims: int,
    seed: int,
) -> float:
    """Share of simulated experiments whose 95% interval lies wholly above zero."""
    gaps = simulate_gaps(n_sims, n_seeds, n_rounds, slope, drift_sd, noise_sd, seed)
    _, low, _ = t_interval(least_squares_slope(np.arange(n_rounds + 1), gaps))
    return float((low > 0).mean())


def detection_table(
    slopes: Sequence[float],
    n_rounds: int,
    drift_sd: float,
    noise_sd: float,
    n_sims: int,
    seed: int,
    seed_counts: Sequence[int] = SEED_COUNTS,
) -> pd.DataFrame:
    """Detection rate with one row per number of seeds and one column per true slope."""
    rates = {
        slope: [
            detection_rate(n, n_rounds, slope, drift_sd, noise_sd, n_sims, seed)
            for n in seed_counts
        ]
        for slope in slopes
    }
    return pd.DataFrame(rates, index=pd.Index(seed_counts, name="seeds"))


def format_table(table: pd.DataFrame) -> str:
    """Render the table as text, with slopes in points per round and rates in percent."""
    header = "seeds" + "".join(f"{f'slope {slope:g}':>12}" for slope in table.columns)
    rows = [f"{n:>5}" + "".join(f"{rate:>12.0%}" for rate in row) for n, *row in table.itertuples()]
    return "\n".join([header, *rows])


def main(
    results: Annotated[
        list[Path] | None, typer.Option(help="Pilot results.parquet; repeat")
    ] = None,
    metric: Annotated[str | None, typer.Option(help="Metric name in the results")] = None,
    fmt: Annotated[str, typer.Option("--format", help="Quantized format")] = "q4_0",
    arm: Annotated[str | None, typer.Option(help="Arm of the pilot")] = None,
    model: Annotated[str | None, typer.Option(help="Model of the pilot")] = None,
    unit: Annotated[Unit | None, typer.Option(help="How the results store rates")] = None,
    drift_sd: Annotated[float | None, typer.Option(min=0, help="Assumed drift, points")] = None,
    noise_sd: Annotated[float | None, typer.Option(min=0, help="Assumed noise, points")] = None,
    slope: Annotated[list[float] | None, typer.Option(help="True slope, points; repeat")] = None,
    rounds: Annotated[int, typer.Option(min=1, help="Rounds after round 0")] = 20,
    sims: Annotated[int, typer.Option(min=1, help="Simulated experiments per cell")] = 20_000,
    seed: Annotated[int, typer.Option(help="Random seed")] = 0,
) -> None:
    """Print the detection rate for 3 to 10 seeds."""
    assumed = drift_sd is not None and noise_sd is not None
    if results:
        if drift_sd is not None or noise_sd is not None:
            raise typer.BadParameter("give either --results or assumed values, not both")
        if not (metric and arm and model and unit):
            raise typer.BadParameter("--results needs --metric, --arm, --model and --unit")
        gaps = gap_by_round(load_results(results), metric, fmt)
        gaps = gaps[(gaps["arm"] == arm) & (gaps["model"] == model)]
        if gaps.empty:
            raise typer.BadParameter(f"no {fmt} rows for arm {arm!r} and model {model!r}")
        gaps = gaps.assign(gap=gaps["gap"] * (100 if unit is Unit.share else 1))
        estimate = estimate_from_pilot(gaps)
        drift_sd, noise_sd = estimate.drift_sd, estimate.noise_sd
        source = f"estimated from {estimate.n_changes} round-to-round changes"
        if estimate.n_changes < 30:
            source += "; ROUGH, so plan for a larger drift too"
    elif assumed:
        source = "ASSUMED, not measured"
    else:
        raise typer.BadParameter("give --results, or both --drift-sd and --noise-sd")
    table = detection_table(slope or [0.2, 0.3, 0.5], rounds, drift_sd, noise_sd, sims, seed)
    typer.echo(f"Drift {drift_sd:.2f} and noise {noise_sd:.2f} points per round ({source})")
    typer.echo(f"Rounds 0 to {rounds}, {sims} simulations per cell, random seed {seed}")
    typer.echo("Detected: the 95% t-interval across seeds lies above zero\n")
    typer.echo(format_table(table))


if __name__ == "__main__":
    typer.run(main)
