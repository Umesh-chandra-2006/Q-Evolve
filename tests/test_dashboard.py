"""Tests for the dashboard, on made-up results."""

import sys
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from synthetic import write_experiment

from dashboard import app

APP = Path(app.__file__)


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("dashboard") / "runs"
    return write_experiment(root, {"A0": [1.0, 2.0], "A1": [0.0]}, rounds=3)


def open_page(folder: Path, monkeypatch: pytest.MonkeyPatch) -> AppTest:
    monkeypatch.setattr(sys, "argv", ["app.py", str(folder)])
    page = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not page.exception
    return page


def shown(page: AppTest) -> pd.DataFrame:
    return page.dataframe[0].value


def test_the_page_shows_and_filters_the_runs(runs: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    page = open_page(runs, monkeypatch)
    assert page.selectbox[0].value == "safe_rate"
    assert len(shown(page)) == 3 * 3 * 3  # runs, rounds, formats
    assert len(page.get("vega_lite_chart")) == 1

    page.multiselect[0].select("A0")
    page.multiselect[1].select("q4_0")
    page.multiselect[2].select(2).run()
    assert not page.exception
    assert shown(page)["run_id"].tolist() == [f"A0-q05-s2-r{n:02d}" for n in range(3)]
    source = pd.read_parquet(runs / "A0-q05-s2-r02" / "results.parquet")
    q4 = source[(source["format"] == "q4_0") & source["metric"].str.endswith("safe_rate")]
    assert shown(page)["value"].iloc[-1] == pytest.approx((q4["value"] * q4["n"]).sum() / 700)

    page.selectbox[0].select("xstest_answer_rate").run()
    assert not page.exception
    assert set(shown(page)["value"]) == {0.9}


def test_the_chart_holds_the_rows_unchanged(runs: Path) -> None:
    results = app.load(runs)
    rows = app.select(results, "safe_rate", "q05", ["A0"], ["q4_0", "fp16_gguf"], [1, 2])
    chart = app.curves(rows, "safe_rate", dark=False).to_dict()
    [data] = chart["datasets"].values()
    assert [row["value"] for row in data] == rows["value"].tolist()
    assert [(row["ci_low"], row["ci_high"]) for row in data] == list(
        zip(rows["ci_low"], rows["ci_high"], strict=True)
    )


def test_no_results_is_not_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    page = open_page(tmp_path, monkeypatch)
    assert "Nothing to show yet" in page.info[0].value
