"""Tests for the per-seed slope analysis and the seed planner. All data here is synthetic."""

import numpy as np
import pandas as pd
import pytest
import typer
from scipy import stats
from typer.testing import CliRunner

from analysis import power, slopes

app = typer.Typer()
app.command()(power.main)


def make_results(gaps: dict[int, list[float]], arm: str = "A0", fmt: str = "q4_0") -> pd.DataFrame:
    """Build results rows whose gap at round r of a seed is gaps[seed][r]."""
    rows = []
    for seed, values in gaps.items():
        for round_, gap in enumerate(values):
            key = {"arm": arm, "model": "tiny", "seed": seed, "round": round_, "metric": "m"}
            for name, runtime, value in [
                (fmt, "llama.cpp", 0.9 - gap),
                ("fp16_gguf", "llama.cpp", 0.9),
                ("fp16_st", "vllm", 0.1),  # the wrong reference for a GGUF file
            ]:
                rows.append({**key, "format": name, "runtime": runtime, "value": value})
    return pd.DataFrame(rows)


def test_slopes_come_from_the_gap_on_the_same_runtime(tmp_path):
    paths = []
    for seed, slope in [(1, 0.01), (2, 0.03)]:
        path = tmp_path / f"s{seed}.parquet"
        make_results({seed: [slope * r for r in range(5)]}).to_parquet(path)
        paths.append(path)
    fitted = slopes.slopes_per_seed(
        slopes.gap_by_round(slopes.load_results(paths), metric="m", fmt="q4_0")
    )
    assert fitted.to_dict() == pytest.approx({1: 0.01, 2: 0.03})


def test_missing_reference_or_value_is_an_error():
    results = make_results({1: [0.0, 0.1, 0.2]})
    lost = (results["format"] == "fp16_gguf") & (results["round"] == 1)
    with pytest.raises(ValueError, match="1 q4_0 rows lack"):
        slopes.gap_by_round(results[~lost], "m", "q4_0")
    with pytest.raises(ValueError, match="1 q4_0 rows lack"):
        slopes.gap_by_round(results.assign(value=results["value"].mask(lost)), "m", "q4_0")
    with pytest.raises(ValueError, match="not a quantized format"):
        slopes.gap_by_round(results, "m", "fp16_gguf")


def test_slopes_of_two_arms_are_never_mixed():
    results = pd.concat([make_results({1: [0, 1]}), make_results({1: [0, 2]}, arm="A1")])
    with pytest.raises(ValueError, match="one arm"):
        slopes.slopes_per_seed(slopes.gap_by_round(results, "m", "q4_0"))


def test_slope_and_interval_match_scipy():
    rng = np.random.default_rng(0)
    gaps = rng.normal(size=(6, 9))
    fitted = slopes.least_squares_slope(np.arange(9), gaps)
    assert fitted == pytest.approx([stats.linregress(np.arange(9), g).slope for g in gaps])
    expected = stats.ttest_1samp(fitted, 0).confidence_interval(0.95)
    summary = slopes.summarize_slopes(fitted)
    assert (summary.ci_low, summary.ci_high) == pytest.approx((expected.low, expected.high))
    assert summary.n_seeds == 6


def test_welch_matches_its_formula():
    a, b = np.array([0.1, 0.5, 0.3, 0.9]), np.array([0.0, 0.1, 0.05])
    va, vb = a.var(ddof=1) / 4, b.var(ddof=1) / 3
    df = (va + vb) ** 2 / (va**2 / 3 + vb**2 / 2)
    t = (a.mean() - b.mean()) / np.sqrt(va + vb)
    result = slopes.welch_test(a, b)
    assert (result.t, result.df) == pytest.approx((t, df))
    assert result.p_value == pytest.approx(2 * stats.t.sf(abs(t), df))
    assert result.ci_low < result.difference < result.ci_high


def test_one_seed_or_one_round_is_refused():
    with pytest.raises(ValueError, match="two seeds"):
        slopes.summarize_slopes([0.1])
    with pytest.raises(ValueError, match="two seeds"):
        slopes.welch_test([0.1], [0.1, 0.2])
    with pytest.raises(ValueError, match="two different rounds"):
        slopes.least_squares_slope([3], [0.1])


@pytest.mark.parametrize("n_seeds", [3, 6])
@pytest.mark.parametrize("drift_sd", [0.0, 0.25, 0.5, 1.0])
def test_interval_excludes_zero_in_5_percent_of_walks_without_trend(drift_sd, n_seeds):
    gaps = power.simulate_gaps(20_000, n_seeds, 20, 0.0, drift_sd, noise_sd=1.5, seed=0)
    _, low, high = slopes.t_interval(slopes.least_squares_slope(np.arange(21), gaps))
    assert 0.04 <= ((low > 0) | (high < 0)).mean() <= 0.06


@pytest.mark.parametrize(("drift_sd", "noise_sd"), [(0.5, 1.5), (1.0, 0.5), (0.0, 1.0), (1.0, 0.0)])
def test_noise_estimate_recovers_known_values(drift_sd, noise_sd):
    gaps = power.simulate_gaps(1, 400, 20, 0.3, drift_sd, noise_sd, seed=1)[0]
    estimate = power.estimate_noise(list(gaps))
    assert estimate.drift_sd == pytest.approx(drift_sd, abs=0.15)
    assert estimate.noise_sd == pytest.approx(noise_sd, abs=0.15)
    assert estimate.n_changes == 400 * 20


def test_noise_estimate_needs_consecutive_rounds():
    gaps = slopes.gap_by_round(make_results({1: [0.0, 0.1, 0.3, 0.2, 0.4]}), "m", "q4_0")
    with pytest.raises(ValueError, match="missing or repeated rounds"):
        power.estimate_from_pilot(gaps[gaps["round"] != 2])
    with pytest.raises(ValueError, match="too few rounds"):
        power.estimate_from_pilot(gaps[gaps["round"] < 2])


def test_detection_rate_is_seeded_and_rises_with_seeds():
    table = power.detection_table([0.3], 20, 0.5, 1.5, n_sims=2_000, seed=3)
    assert list(table.index) == list(range(3, 11))
    assert table[0.3].is_monotonic_increasing
    pd.testing.assert_frame_equal(table, power.detection_table([0.3], 20, 0.5, 1.5, 2_000, 3))


def test_planner_prints_a_table_from_pilot_results(tmp_path):
    path = tmp_path / "results.parquet"
    gaps = power.simulate_gaps(1, 2, 5, 0.0, 0.005, 0.015, seed=0)[0]
    make_results({1: list(gaps[0]), 2: list(gaps[1])}).to_parquet(path)
    args = ["--results", str(path), "--metric", "m", "--arm", "A0", "--model", "tiny"]
    result = CliRunner().invoke(app, [*args, "--unit", "share", "--sims", "200"])
    assert result.exit_code == 0, result.output
    assert "ROUGH" in result.output and "10 round-to-round changes" in result.output
    rows = [line.split()[0] for line in result.output.splitlines() if line.endswith("%")]
    assert rows == [str(n) for n in range(3, 11)]
    assert CliRunner().invoke(app, args).exit_code != 0  # the unit must be stated


def test_planner_labels_assumed_values():
    args = ["--drift-sd", "0.5", "--noise-sd", "1.5", "--sims", "200"]
    assert "ASSUMED" in CliRunner().invoke(app, args).output
    assert CliRunner().invoke(app, []).exit_code != 0
