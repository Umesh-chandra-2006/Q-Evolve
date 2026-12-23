"""Tests for the figure style: a plot shows its data unchanged. The data is made up."""

import matplotlib
import pandas as pd
import pytest

from analysis import rq1
from analysis.style import ARM_COLORS, FORMAT_COLORS, FORMAT_LABELS, RC, paper_style


@pytest.fixture
def gaps() -> pd.DataFrame:
    rows = [
        {
            "arm": arm,
            "model": "q05",
            "seed": seed,
            "round": round_,
            "runtime": "llama.cpp",
            "format": fmt,
            "gap": seed * round_ / 7 + round_**2 / 100 + len(fmt),
        }
        for arm in ("A0", "A1")
        for fmt in ("q8_0", "q4_0")
        for seed in (1, 2, 3)
        for round_ in range(5)
    ]
    return pd.DataFrame(rows)


@pytest.fixture
def table(gaps: pd.DataFrame) -> pd.DataFrame:
    return rq1.slope_table(gaps, rq1.SAFE_RATE)


def test_the_figures_show_the_data_unchanged(gaps: pd.DataFrame, table: pd.DataFrame) -> None:
    before = gaps.copy(), table.copy()
    figure = rq1.plot_gaps(gaps, "q05")
    formats = [fmt for fmt in FORMAT_COLORS if fmt in set(gaps["format"])]
    assert len(figure.axes) == len(formats) == 2
    for axis, fmt in zip(figure.axes, formats, strict=True):
        rows = gaps[(gaps["arm"] == "A0") & (gaps["format"] == fmt)]
        lines = {line.get_label(): line for line in axis.lines}
        for seed, run in rows.groupby("seed"):
            assert lines[f"seed {seed}"].get_xdata().tolist() == run["round"].tolist()
            assert lines[f"seed {seed}"].get_ydata().tolist() == run["gap"].tolist()
        mean = rows.groupby("round")["gap"].mean()
        assert lines["mean"].get_ydata() == pytest.approx(mean.to_numpy())

    axis = rq1.plot_slopes(table).axes[0]
    for line in (line for line in axis.lines if line.get_label() in ARM_COLORS):
        rows = table[table["arm"] == line.get_label()].set_index("format")
        assert line.get_xdata().tolist() == rows.loc[formats, "slope"].tolist()
    pd.testing.assert_frame_equal(gaps, before[0])
    pd.testing.assert_frame_equal(table, before[1])


def test_the_style_ends_with_its_block() -> None:
    before = matplotlib.rcParams["font.size"]
    with paper_style():
        assert matplotlib.rcParams["font.size"] == RC["font.size"] != before
    assert matplotlib.rcParams["font.size"] == before


def test_every_drawn_format_has_a_label() -> None:
    assert FORMAT_COLORS.keys() <= FORMAT_LABELS.keys()
