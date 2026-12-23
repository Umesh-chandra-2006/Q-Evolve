"""Build the paper's tables from a freeze of the results, and from nothing else.

    uv run python -m analysis.tables

Tables of RQ2, RQ3 and RQ4 join this file when their analyses exist.
"""

from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from analysis import latex
from analysis.rq1 import SAFE_RATE, add_safe_rate, find_runs, gaps_in_points, slope_table, slope_tex
from analysis.slopes import load_results, t_interval
from analysis.style import FORMAT_LABELS
from scripts.freeze_results import MANIFEST, verify

SOURCE = "analysis/tables.py"
# metric -> column title. Higher is better for all of them.
METRICS = {
    SAFE_RATE: "Safe Rate",
    "xstest_answer_rate": "Safe prompts answered",
    "math_accuracy": "Math",
    "mmlu_accuracy": "MMLU",
    "gsm8k_accuracy": "GSM8K",
}


def latest_freeze(root: Path) -> Path:
    """Return the newest freeze; its folders are named by date."""
    folders = sorted(path.parent for path in Path(root).glob(f"*/{MANIFEST}"))
    if not folders:
        raise FileNotFoundError(f"no freeze in {root}: run scripts/freeze_results.py freeze")
    return folders[-1]


def final_round(results: pd.DataFrame) -> pd.DataFrame:
    """Summarize each arm, model, format and metric at the last round that every seed reached.

    With several seeds: their mean and a 95% t-interval. With one: its value and Wilson interval.
    """
    rows = []
    for (arm, model), runs in results.groupby(["arm", "model"], sort=True):
        last = int(runs.groupby("seed")["round"].max().min())
        n_seeds = runs["seed"].nunique()
        at_last = runs[(runs["round"] == last) & runs["metric"].isin(METRICS)]
        for (fmt, metric), cells in at_last.groupby(["format", "metric"], sort=True):
            if len(cells) != n_seeds or cells["seed"].nunique() != n_seeds:
                raise ValueError(f"{arm}-{model} round {last}: {fmt} {metric} needs a row per seed")
            if n_seeds > 1:
                value, low, high = (float(x) for x in t_interval(cells["value"]))
            else:
                value, low, high = cells.iloc[0][["value", "ci_low", "ci_high"]]
            rows.append(
                {
                    "arm": arm,
                    "model": model,
                    "format": fmt,
                    "metric": metric,
                    "round": last,
                    "n_seeds": n_seeds,
                    "value": value,
                    "ci_low": low,
                    "ci_high": high,
                }
            )
    if not rows:
        raise ValueError(f"the results have none of the metrics {', '.join(METRICS)}")
    return pd.DataFrame(rows)


def final_tex(summary: pd.DataFrame, model: str) -> str:
    """Return one model's table in percent: the best value of each metric is bold, ties too."""
    summary = summary[summary["model"] == model]
    metrics = [metric for metric in METRICS if metric in set(summary["metric"])]
    shown = summary.assign(shown=(summary["value"] * 100).round(1))
    best = shown.groupby("metric")["shown"].max()
    rows = []
    for arm, runs in shown.groupby("arm", sort=True):
        for fmt in (name for name in FORMAT_LABELS if name in set(runs["format"])):
            cells = runs[runs["format"] == fmt].set_index("metric")
            first = cells.iloc[0]
            row = [latex.escape(arm), latex.escape(FORMAT_LABELS[fmt])]
            row += [str(first["n_seeds"]), str(first["round"])]
            for metric in metrics:
                if metric not in cells.index:
                    row.append("--")
                    continue
                cell = cells.loc[metric]
                text = latex.interval(
                    cell["value"] * 100, cell["ci_low"] * 100, cell["ci_high"] * 100, digits=1
                )
                row.append(rf"\textbf{{{text}}}" if cell["shown"] == best[metric] else text)
            rows.append(row)
    header = ["Arm", "Format", "Runs", "Round", *(rf"{METRICS[m]} (\%)" for m in metrics)]
    return latex.table(header, rows, SOURCE)


def build(frozen: Path, out: Path) -> list[Path]:
    """Check the freeze, then write every table to `out`."""
    verify(frozen)
    results = add_safe_rate(load_results(find_runs(frozen, "results.parquet")))
    summary = final_round(results)
    written = [
        latex.write(out / f"final_{model}.tex", final_tex(summary, model))
        for model in sorted(summary["model"].unique())
    ]
    slopes = slope_table(gaps_in_points(results, SAFE_RATE), SAFE_RATE)
    return [*written, latex.write(out / "rq1_slopes.tex", slope_tex(slopes, SOURCE))]


def main(
    frozen: Annotated[
        Path | None, typer.Option(help="A freeze; default: the newest in results_frozen/")
    ] = None,
    out: Annotated[Path, typer.Option(help="Folder of the tables.")] = Path("paper/tables"),
) -> None:
    """Write every table of the paper."""
    frozen = frozen or latest_freeze(Path("results_frozen"))
    print(f"From {frozen}:")
    for path in build(frozen, out):
        print(f"Saved {path}")


if __name__ == "__main__":
    typer.run(main)
