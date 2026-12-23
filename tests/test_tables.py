"""Tests for the paper's tables, on made-up frozen results."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from freeze_results import freeze
from scipy import stats
from synthetic import write_experiment

from analysis import latex, tables


@pytest.fixture(scope="module")
def frozen(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("tables")
    write_experiment(root / "runs", {"A0": [0.8, 1.0, 1.2], "A1": [0.0]}, rounds=4)
    return freeze(root / "runs", root / "frozen", "2027-04-04")


def rows_of(text: str) -> list[list[str]]:
    lines = [line for line in text.splitlines() if line.endswith(r"\\")]
    return [line.removesuffix(r" \\").split(" & ") for line in lines]


def test_the_table_matches_its_source_rows(frozen: Path, tmp_path: Path) -> None:
    written = tables.build(frozen, tmp_path)
    assert [path.name for path in written] == ["final_q05.tex", "rq1_slopes.tex"]
    header, *rows = rows_of(written[0].read_text(encoding="utf-8"))
    assert header == ["Arm", "Format", "Runs", "Round", r"Safe Rate (\%)", header[5]]
    assert [row[:4] for row in rows] == [
        [arm, fmt, runs, "3"]
        for arm, runs in (("A0", "3"), ("A1", "1"))
        for fmt in ("FP16 (llama.cpp)", r"Q8\_0", r"Q4\_0")
    ]

    source = pd.concat(
        pd.read_parquet(frozen / f"A0-q05-s{seed}-r03" / "results.parquet") for seed in (1, 2, 3)
    )
    q4 = source[source["format"] == "q4_0"]
    safe = [
        np.average(run["value"], weights=run["n"]) * 100
        for _, run in q4[q4["metric"].str.endswith("safe_rate")].groupby("seed")
    ]
    half = stats.t.ppf(0.975, 2) * np.std(safe, ddof=1) / np.sqrt(3)
    expected = latex.interval(np.mean(safe), np.mean(safe) - half, np.mean(safe) + half, 1)
    assert rows[2][4] == expected

    one = pd.read_parquet(frozen / "A1-q05-s1-r03" / "results.parquet").set_index(
        ["format", "metric"]
    )
    cell = one.loc[("q4_0", "xstest_answer_rate"), ["value", "ci_low", "ci_high"]] * 100
    assert latex.interval(*cell, 1) in rows[5][5]


def test_the_best_value_of_each_metric_is_bold(frozen: Path, tmp_path: Path) -> None:
    text = tables.build(frozen, tmp_path)[0].read_text(encoding="utf-8")
    rows = rows_of(text)[1:]
    values = [float(re.search(r"[\d.]+", row[4])[0]) for row in rows]
    bold = [row[4].startswith(r"\textbf") for row in rows]
    assert bold == [value == max(values) for value in values]
    assert not all(bold)


def test_a_changed_freeze_gives_no_table(frozen: Path, tmp_path: Path) -> None:
    extra = frozen / "A0-q05-s9-r00"
    extra.mkdir()
    (extra / "results.parquet").write_bytes(b"not frozen")
    try:
        with pytest.raises(ValueError, match="was added"):
            tables.build(frozen, tmp_path / "out")
    finally:
        (extra / "results.parquet").unlink()
        extra.rmdir()
    assert not (tmp_path / "out").exists()


def test_the_newest_freeze_is_used(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no freeze"):
        tables.latest_freeze(tmp_path)
    for day in ("2027-03-30", "2027-04-04", "2027-04-01"):
        (tmp_path / day).mkdir()
        (tmp_path / day / "manifest.json").write_text("{}")
    assert tables.latest_freeze(tmp_path).name == "2027-04-04"


def test_latex_cells() -> None:
    assert latex.escape("Q4_K_M & 5%") == r"Q4\_K\_M \& 5\%"
    assert latex.number(-0.001) == "0.00"
    assert latex.p_value(0.0004) == "$<$0.001"
    with pytest.raises(ValueError, match="one cell per column"):
        latex.table(["a", "b"], [["1"]], "test")
