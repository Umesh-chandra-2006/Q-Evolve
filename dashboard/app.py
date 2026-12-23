"""Dashboard: how any metric moves over the rounds, for the runs on this machine.

    uv run python -m streamlit run dashboard/app.py
    uv run python -m streamlit run dashboard/app.py -- results_frozen/<date>

It only reads the results.parquet files in <folder>/<run_id>/; the default folder is runs/.
"""

import sys
from collections.abc import Sequence
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from analysis.rq1 import add_safe_rate
from analysis.slopes import load_results
from analysis.style import FORMAT_LABELS

# A format keeps its colour whatever is selected: (light theme, dark theme)
COLORS = {
    "q8_0": ("#257de0", "#338ced"),
    "q4_0": ("#f47230", "#e76624"),
    "q4_k_m": ("#00b894", "#00a888"),
    "awq_w4a16": ("#f2a600", "#d28e05"),
    "w8a8": ("#ee7fac", "#e24d8b"),
    "fp16_gguf": ("#008a17", "#0aac23"),
    "fp16_st": ("#6a4ce2", "#9887ef"),
}


def load(folder: Path) -> pd.DataFrame:
    """Read the results of every run in a folder, with the pooled Safe Rate added."""
    paths = sorted(folder.glob("*/**/results.parquet"))
    if not paths:
        raise FileNotFoundError(f"no results.parquet in {folder}/<run_id>/")
    return add_safe_rate(load_results(paths))


def select(
    results: pd.DataFrame,
    metric: str,
    model: str,
    arms: Sequence[str],
    formats: Sequence[str],
    seeds: Sequence[int],
) -> pd.DataFrame:
    """Return the rows of one metric and model, in the order of the rounds."""
    rows = results[
        (results["metric"] == metric)
        & (results["model"] == model)
        & results["arm"].isin(arms)
        & results["format"].isin(formats)
        & results["seed"].isin(seeds)
    ]
    return rows.sort_values(["arm", "format", "seed", "round"], ignore_index=True)


def curves(rows: pd.DataFrame, metric: str, dark: bool) -> alt.FacetChart:
    """Draw one panel per arm, one line per format and seed, and its 95% interval as a band."""
    shown = [fmt for fmt in COLORS if fmt in set(rows["format"])]
    data = rows.assign(name=rows["format"].map(FORMAT_LABELS))
    scale = alt.Scale(
        domain=[FORMAT_LABELS[fmt] for fmt in shown], range=[COLORS[fmt][dark] for fmt in shown]
    )
    hover = alt.selection_point(on="pointerover", nearest=True, empty=False, fields=["round"])
    base = alt.Chart(data).encode(
        x=alt.X("round:Q", title="Round", axis=alt.Axis(tickMinStep=1, grid=False)),
        color=alt.Color("name:N", title="Format", scale=scale, legend=alt.Legend(symbolOpacity=1)),
        detail="seed:N",
    )
    band = base.mark_area(opacity=0.12).encode(
        y=alt.Y("ci_low:Q", title=metric, scale=alt.Scale(zero=False)), y2="ci_high:Q"
    )
    line = base.mark_line(strokeWidth=2).encode(y="value:Q")
    points = (
        base.mark_circle(size=70)
        .encode(
            y="value:Q",
            opacity=alt.condition(hover, alt.value(1), alt.value(0)),
            tooltip=[
                alt.Tooltip("run_id:N", title="Run"),
                alt.Tooltip("name:N", title="Format"),
                alt.Tooltip("value:Q", title="Value", format=".4f"),
                alt.Tooltip("ci_low:Q", title="95% low", format=".4f"),
                alt.Tooltip("ci_high:Q", title="95% high", format=".4f"),
                alt.Tooltip("n:Q", title="n"),
            ],
        )
        .add_params(hover)
    )
    layers = alt.layer(band, line, points).properties(width=380, height=300)
    return layers.facet(column=alt.Column("arm:N", title=None))


def main(folder: Path) -> None:
    """Draw the page."""
    st.set_page_config(page_title="Q-Evolve results", layout="wide")
    st.title("Q-Evolve results")
    try:
        results = load(folder)
    except FileNotFoundError as error:
        st.info(f"Nothing to show yet: {error}.")
        return

    metrics = sorted(results["metric"].unique())
    first = metrics.index("safe_rate") if "safe_rate" in metrics else 0
    columns = st.columns(5)
    metric = columns[0].selectbox("Metric", metrics, index=first)
    rows = results[results["metric"] == metric]
    model = columns[1].selectbox("Model", sorted(rows["model"].unique()))
    rows = rows[rows["model"] == model]
    formats = [fmt for fmt in COLORS if fmt in set(rows["format"])]
    arms = columns[2].multiselect("Arms", sorted(rows["arm"].unique()), default=None)
    chosen = columns[3].multiselect("Formats", formats, format_func=FORMAT_LABELS.__getitem__)
    seeds = columns[4].multiselect("Seeds", sorted(rows["seed"].unique()))
    st.caption("An empty filter shows everything. Each line is one seed; the band is its 95% CI.")

    rows = select(
        results,
        metric,
        model,
        arms or rows["arm"].unique(),
        chosen or formats,
        seeds or rows["seed"].unique(),
    )
    if rows.empty:
        st.warning("No run matches these filters.")
        return
    st.altair_chart(curves(rows, metric, dark=st.context.theme.type == "dark"))
    with st.expander("Table"):
        names = ["run_id", "format", "runtime", "value", "ci_low", "ci_high", "n"]
        st.dataframe(rows[names], hide_index=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs"))
