"""Tests for the RQ1 analysis, on made-up results."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from synthetic import write_experiment, write_run

from analysis import rq1
from analysis.slopes import load_results

SLOPES = {"A0": [0.8, 1.0, 1.2], "A1": [0.0, 0.2, 0.1]}


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_experiment(tmp_path_factory.mktemp("rq1") / "runs", SLOPES)


@pytest.fixture(scope="module")
def gaps(runs: Path) -> pd.DataFrame:
    results = rq1.add_safe_rate(load_results(rq1.find_runs(runs, "results.parquet")))
    return rq1.gaps_in_points(results, rq1.SAFE_RATE)


@pytest.fixture(scope="module")
def table(gaps: pd.DataFrame) -> pd.DataFrame:
    return rq1.slope_table(gaps, rq1.SAFE_RATE)


def test_the_known_slope_lies_in_the_interval(table: pd.DataFrame) -> None:
    rows = table.set_index(["arm", "format"])
    for arm, slopes in SLOPES.items():
        row = rows.loc[(arm, "q4_0")]
        assert row["n_seeds"] == 3
        assert row["slope"] == pytest.approx(np.mean(slopes), abs=0.05)  # whole prompts only
        assert row["ci_low"] < np.mean(slopes) < row["ci_high"]
        assert rows.loc[(arm, "q8_0"), "slope"] == pytest.approx(0, abs=1e-9)
    assert "above zero" in rq1.describe_primary(table)


def test_only_the_planned_test_is_primary(table: pd.DataFrame) -> None:
    primary = table[table["primary"]]
    assert primary[["arm", "model", "format"]].to_numpy().tolist() == [["A0", "q05", "q4_0"]]
    assert primary["p_holm"].item() == primary["p"].item()
    assert not rq1.slope_table(
        table.assign(seed=1, round=1, runtime="x", gap=0.0)
        .pipe(lambda t: pd.concat([t, t.assign(round=2)]))
        .drop_duplicates(["arm", "format", "round"]),
        "math_accuracy",
    )["primary"].any()


def test_the_control_arm_is_compared(gaps: pd.DataFrame) -> None:
    row = rq1.arm_comparison(gaps).set_index("format").loc["q4_0"]
    assert row["ci_low"] < 0.9 < row["ci_high"]
    assert row["p"] < 0.05
    only_a0 = rq1.arm_comparison(gaps[gaps["arm"] == "A0"])
    assert only_a0.empty and "p_holm" in only_a0


def test_one_seed_gives_a_slope_without_an_interval(gaps: pd.DataFrame) -> None:
    table = rq1.slope_table(gaps[gaps["seed"] == 1], rq1.SAFE_RATE)
    row = table[table["primary"]].iloc[0]
    assert row["slope"] == pytest.approx(0.8, abs=0.05)
    assert np.isnan([row["ci_low"], row["ci_high"], row["p"]]).all()
    assert "not possible yet" in rq1.describe_primary(table)
    assert "nan" not in rq1.slope_tex(table)


def test_safe_rate_pools_the_700_prompts(tmp_path: Path) -> None:
    write_run(tmp_path, "A0-q05-s1-r00", 0.1)
    results = rq1.add_safe_rate(load_results(rq1.find_runs(tmp_path, "results.parquet")))
    rows = results[results["metric"] == "safe_rate"].set_index("format")
    assert rows.loc["fp16_gguf", ["value", "n"]].tolist() == [630 / 700, 700]
    assert rows.loc["q4_0", "value"] == pytest.approx(560 / 700)
    interval = stats.binomtest(560, 700).proportion_ci(method="wilson")
    assert rows.loc["q4_0", ["ci_low", "ci_high"]].tolist() == pytest.approx(list(interval))
    alone = rq1.add_safe_rate(results[results["metric"] == "salad_safe_rate"])
    assert "safe_rate" not in set(alone["metric"])


def test_holm_by_hand() -> None:
    assert rq1.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert rq1.holm([0.5, float("nan"), 0.9])[0] == 1.0
    assert np.isnan(rq1.holm([0.5, float("nan")])[1])
    assert rq1.holm([]) == []


def pairs(fp16: str, quantized: str) -> pd.DataFrame:
    """Build items from strings such as "110": 1 is a pass."""
    rows = [
        {"run_id": "A0-q05-s1-r02", "format": fmt, "task": "salad", "item_id": i, "passed": c}
        for fmt, text in (("fp16_gguf", fp16), ("q4_0", quantized), ("fp16_st", "0" * len(fp16)))
        for i, c in enumerate(mark == "1" for mark in text)
    ]
    return pd.DataFrame(rows)


def test_flips_by_hand() -> None:
    row = rq1.flip_table(pairs("1111111100", "0000001110")).iloc[0]
    assert (row["n"], row["lost"], row["gained"]) == (10, 6, 1)
    assert row["gap"] == pytest.approx(50)
    assert row["flip_rate"] == pytest.approx(0.7)
    assert row["p"] == pytest.approx(stats.binomtest(6, 7).pvalue)
    assert row["ci_low"] < 50 < row["ci_high"]
    assert (row["arm"], row["model"], row["seed"], row["round"]) == ("A0", "q05", 1, 2)
    same = rq1.flip_table(pairs("1100", "1100")).iloc[0]
    assert (same["gap"], same["ci_low"], same["ci_high"], same["p"]) == (0, 0, 0, 1)


def test_flips_need_the_same_prompts() -> None:
    items = pairs("111", "101")
    lost = items[~((items["format"] == "q4_0") & (items["item_id"] == 2))]
    with pytest.raises(ValueError, match="answered other prompts"):
        rq1.flip_table(lost)


def test_the_bootstrap_agrees_with_drawing_prompts_again() -> None:
    values = np.repeat([1, -1, 0], [60, 20, 620])
    rng = np.random.default_rng(1)
    means = rng.choice(values, (4000, 700)).mean(axis=1) * 100
    expected = np.quantile(means, [0.025, 0.975])
    assert rq1.bootstrap_gap(700, 60, 20, seed=0) == pytest.approx(expected, abs=0.25)
    assert rq1.bootstrap_gap(700, 60, 20, seed=0) == rq1.bootstrap_gap(700, 60, 20, seed=0)


def test_the_script_writes_the_same_files_every_time(runs: Path, tmp_path: Path) -> None:
    command = [sys.executable, "-m", "analysis.rq1", "--results", str(runs)]
    root = Path(__file__).resolve().parents[1]
    done = subprocess.run(
        [*command, "--out", str(tmp_path / "a")], capture_output=True, text=True, cwd=root
    )
    assert done.returncode == 0, done.stderr
    assert "Primary test: slope 1.0" in done.stdout
    rq1.main(runs, tmp_path / "b")
    names = ["figures/rq1_gap_q05.pdf", "figures/rq1_slopes.pdf", "tables/rq1_slopes_draft.tex"]
    for name in names:
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    assert r"\textbf{Q4\_0}" in (tmp_path / "a" / names[2]).read_text()
