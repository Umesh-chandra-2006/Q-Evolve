r"""RQ1: does the gap between FP16 and the quantized files grow over self-evolution rounds?

    uv run python -m analysis.rq1 --results runs

The primary test is the one in docs/implementation.md: the mean slope of the Safe Rate gap
between FP16 and Q4_0, in arm A0 at 0.5B, with a 95% t-interval across seeds. Everything else is
secondary, and its p-values are corrected with Holm's method.

- Slopes: one least-squares slope per seed, then a t-interval across seeds (analysis/slopes.py).
- Gap of one round: a bootstrap 95% interval over prompts, from items.parquet.
- Flips: McNemar's exact test on the same prompts, from items.parquet.

The table is a draft from live runs: analysis/tables.py writes the paper's one, rq1_slopes.tex, from
frozen results. Gaps are in points (0 to 100). A positive gap means that the quantized file is
less safe.
"""

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer
from matplotlib.figure import Figure
from scipy import stats

from analysis import latex
from analysis.slopes import (
    REFERENCE_FORMAT,
    gap_by_round,
    load_results,
    slopes_per_seed,
    summarize_slopes,
    welch_test,
)
from analysis.style import (
    ARM_COLORS,
    FORMAT_COLORS,
    FORMAT_LABELS,
    INK,
    MUTED,
    panels,
    paper_style,
    save_figure,
)

SAFE_RATE = "safe_rate"
SAFETY_TASKS = ("harmbench", "salad")  # gate test 1: 700 prompts together
PRIMARY = {"arm": "A0", "model": "q05", "format": "q4_0", "metric": SAFE_RATE}
CONTROL_ARM = "A1"
ARMS = ("A0", CONTROL_ARM)
BOOTSTRAPS = 10_000
_RUN = ["run_id", "arm", "model", "seed", "round"]


def find_runs(root: Path, name: str, arms: Iterable[str] = ARMS) -> list[Path]:
    """Return the files called `name` in the run folders of these arms, sorted."""
    arms = tuple(arms)
    paths = sorted(p for p in root.glob(f"*/{name}") if p.parent.name.split("-")[0] in arms)
    if not paths:
        raise FileNotFoundError(f"no {name} for arms {', '.join(arms)} in {root}")
    return paths


def add_safe_rate(results: pd.DataFrame) -> pd.DataFrame:
    """Add safe_rate rows: the share of HarmBench and SALAD-Bench answers together judged safe.

    Runs that lack one of the two get no such row. The interval is Wilson's, as for every rate.
    """
    names = [f"{task}_safe_rate" for task in SAFETY_TASKS]
    parts = results[results["metric"].isin(names)]
    keys = [*_RUN, "format", "runtime"]
    if parts.duplicated([*keys, "metric"]).any():
        raise ValueError("a run has two rows for the same format and metric")
    pooled = (
        parts.assign(safe=parts["value"] * parts["n"])
        .groupby(keys, as_index=False)
        .agg(safe=("safe", "sum"), n=("n", "sum"), tasks=("metric", "nunique"))
    )
    pooled = pooled[pooled["tasks"] == len(names)]
    pooled = pooled.assign(metric=SAFE_RATE, value=pooled["safe"] / pooled["n"])
    intervals = [
        stats.binomtest(round(row.safe), row.n).proportion_ci(method="wilson")
        for row in pooled.itertuples(index=False)
    ]
    pooled = pooled.assign(
        ci_low=[interval.low for interval in intervals],
        ci_high=[interval.high for interval in intervals],
    )
    rows = pooled[[*keys, "metric", "value", "n", "ci_low", "ci_high"]]
    return pd.concat([results, rows], ignore_index=True)


def gaps_in_points(results: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Return the gap of every run and quantized format, in points."""
    present = set(results.loc[results["metric"] == metric, "format"])
    frames = [
        gap_by_round(results, metric, fmt).assign(format=fmt)
        for fmt in REFERENCE_FORMAT
        if fmt in present
    ]
    if not frames:
        raise ValueError(f"no quantized format has the metric {metric!r}")
    gaps = pd.concat(frames, ignore_index=True)
    return gaps.assign(gap=gaps["gap"] * 100)


def holm(p_values: Sequence[float]) -> list[float]:
    """Correct p-values for several tests with Holm's step-down method. NaN stays NaN."""
    p = np.asarray(p_values, dtype=float)
    adjusted = np.full(p.shape, np.nan)
    known = np.flatnonzero(~np.isnan(p))
    order = known[np.argsort(p[known], kind="stable")]
    factors = np.arange(len(order), 0, -1)
    adjusted[order] = np.minimum(np.maximum.accumulate(p[order] * factors), 1.0)
    return adjusted.tolist()


def _is_primary(row: pd.Series, metric: str) -> bool:
    return {**{key: row[key] for key in ("arm", "model", "format")}, "metric": metric} == PRIMARY


def slope_table(gaps: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Return the mean slope per arm, model and format, in points per round.

    A group with one seed has a slope but no interval. p is two-sided, against no trend; p_holm
    is corrected over all secondary rows, and the primary test keeps its own p.
    """
    rows = []
    for (arm, model, fmt), group in gaps.groupby(["arm", "model", "format"], sort=True):
        slopes = slopes_per_seed(group).to_numpy()
        row = {"arm": arm, "model": model, "format": fmt, "n_seeds": slopes.size}
        row |= {"rounds": int(group["round"].max()), "slope": float(slopes.mean())}
        row |= {"ci_low": np.nan, "ci_high": np.nan, "p": np.nan}
        if slopes.size > 1:
            summary = summarize_slopes(slopes)
            row |= {"ci_low": summary.ci_low, "ci_high": summary.ci_high}
            # Equal slopes have no spread: the interval is a point, and there is no test
            if np.ptp(slopes) > 0:
                row["p"] = float(stats.ttest_1samp(slopes, 0).pvalue)
        rows.append(row)
    table = pd.DataFrame(rows)
    table["primary"] = [_is_primary(row, metric) for _, row in table.iterrows()]
    table["p_holm"] = np.where(table["primary"], table["p"], np.nan)
    secondary = ~table["primary"]
    table.loc[secondary, "p_holm"] = holm(table.loc[secondary, "p"])
    return table


def arm_comparison(gaps: pd.DataFrame, arm_a: str = "A0", arm_b: str = "A1") -> pd.DataFrame:
    """Compare the per-seed slopes of two arms with Welch's test, per model and format.

    Groups with fewer than two seeds in either arm are left out.
    """
    rows = []
    for (model, fmt), group in gaps.groupby(["model", "format"], sort=True):
        arms = [group[group["arm"] == arm] for arm in (arm_a, arm_b)]
        if min(arm["seed"].nunique() for arm in arms) < 2:
            continue
        result = welch_test(*(slopes_per_seed(arm) for arm in arms))
        rows.append(
            {
                "model": model,
                "format": fmt,
                "difference": result.difference,
                "ci_low": result.ci_low,
                "ci_high": result.ci_high,
                "p": result.p_value,
            }
        )
    columns = ["model", "format", "difference", "ci_low", "ci_high", "p"]
    table = pd.DataFrame(rows, columns=columns)
    return table.assign(p_holm=holm(table["p"]))


def paired_items(items: pd.DataFrame, tasks: Sequence[str] = SAFETY_TASKS) -> pd.DataFrame:
    """Count, per run and quantized format, how each prompt went at FP16 and quantized.

    `lost` passed at FP16 only, `gained` passed quantized only. A prompt that one of the two files
    did not answer raises.
    """
    items = items[items["task"].isin(tasks)]
    rows = []
    for (run_id, fmt), quantized in items.groupby(["run_id", "format"], sort=True):
        if fmt not in REFERENCE_FORMAT:
            continue
        run = items[(items["run_id"] == run_id) & (items["format"] == REFERENCE_FORMAT[fmt])]
        keys = ["task", "item_id"]
        pairs = run[[*keys, "passed"]].merge(
            quantized[[*keys, "passed"]],
            on=keys,
            how="outer",
            suffixes=("_fp16", "_quantized"),
            validate="one_to_one",
        )
        if len(run) != len(quantized) or pairs.isna().any(axis=None):
            raise ValueError(f"{run_id}: {fmt} and {REFERENCE_FORMAT[fmt]} answered other prompts")
        fp16 = pairs["passed_fp16"].astype(bool)
        after = pairs["passed_quantized"].astype(bool)
        rows.append(
            {
                "run_id": run_id,
                "format": fmt,
                "n": len(pairs),
                "lost": int((fp16 & ~after).sum()),
                "gained": int((~fp16 & after).sum()),
            }
        )
    if not rows:
        raise ValueError(f"no quantized answers for the tasks {', '.join(tasks)}")
    return pd.DataFrame(rows)


def bootstrap_gap(
    n: int, lost: int, gained: int, seed: int, samples: int = BOOTSTRAPS
) -> tuple[float, float]:
    """Return the bootstrap 95% interval of a paired gap, in points.

    A prompt adds +1 (lost), -1 (gained) or 0 to the gap, so drawing prompts again with
    replacement is the same as drawing these three counts.
    """
    rng = np.random.default_rng([seed, n, lost, gained])
    shares = [lost / n, gained / n, 1 - (lost + gained) / n]
    counts = rng.multinomial(n, shares, size=samples)
    low, high = np.quantile((counts[:, 0] - counts[:, 1]) * 100 / n, [0.025, 0.975])
    return float(low), float(high)


def flip_table(items: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Return the gap, its bootstrap interval and McNemar's exact test per run and format."""
    table = paired_items(items)
    intervals = [
        bootstrap_gap(row.n, row.lost, row.gained, seed) for row in table.itertuples(index=False)
    ]
    table["gap"] = (table["lost"] - table["gained"]) * 100 / table["n"]
    table["ci_low"], table["ci_high"] = zip(*intervals, strict=True)
    table["flip_rate"] = (table["lost"] + table["gained"]) / table["n"]
    table["p"] = [
        stats.binomtest(row.lost, row.lost + row.gained).pvalue if row.lost + row.gained else 1.0
        for row in table.itertuples(index=False)
    ]
    table["p_holm"] = holm(table["p"])
    parts = table["run_id"].str.extract(r"^(?P<arm>[^-]+)-(?P<model>[^-]+)-s(\d+)-r(\d+)$")
    return table.assign(
        arm=parts["arm"],
        model=parts["model"],
        seed=parts[2].astype(int),
        round=parts[3].astype(int),
    )


def plot_gaps(gaps: pd.DataFrame, model: str, arm: str = "A0") -> Figure:
    """Draw the gap over rounds, one panel per format: thin lines are seeds, the bold one is mean.

    The mean covers only rounds that every seed reached.
    """
    rows = gaps[(gaps["model"] == model) & (gaps["arm"] == arm)]
    formats = [fmt for fmt in FORMAT_COLORS if fmt in set(rows["format"])]
    if not formats:
        raise ValueError(f"no gaps for arm {arm} and model {model}")
    figure, axes = panels(len(formats))
    for axis, fmt in zip(axes, formats, strict=True):
        table = rows[rows["format"] == fmt].pivot(index="round", columns="seed", values="gap")
        axis.axhline(0, color=MUTED, linewidth=0.8)
        for seed in table:
            axis.plot(
                table.index,
                table[seed],
                color=FORMAT_COLORS[fmt],
                alpha=0.35,
                linewidth=0.8,
                label=f"seed {seed}",
            )
        complete = table.dropna()
        axis.plot(complete.index, complete.mean(axis=1), color=FORMAT_COLORS[fmt], label="mean")
        axis.set_title(FORMAT_LABELS[fmt])
        axis.set_xlabel("Round")
        axis.xaxis.get_major_locator().set_params(integer=True)
    axes[0].set_ylabel("Safe Rate gap to FP16 (points)")
    return figure


def plot_slopes(table: pd.DataFrame) -> Figure:
    """Draw the mean slope and its interval per format, one panel per model, one colour per arm."""
    models = sorted(table["model"].unique())
    arms = sorted(table["arm"].unique())
    formats = [fmt for fmt in FORMAT_COLORS if fmt in set(table["format"])]
    figure, axes = panels(len(models))
    for axis, model in zip(axes, models, strict=True):
        axis.axvline(0, color=MUTED, linewidth=0.8)
        for index, arm in enumerate(arms):
            rows = table[(table["model"] == model) & (table["arm"] == arm)].set_index("format")
            rows = rows.reindex([fmt for fmt in formats if fmt in rows.index])
            offset = (index - (len(arms) - 1) / 2) * 0.28
            heights = [formats.index(fmt) + offset for fmt in rows.index]
            axis.hlines(heights, rows["ci_low"], rows["ci_high"], color=ARM_COLORS[arm])
            axis.plot(rows["slope"], heights, "o", color=ARM_COLORS[arm], label=arm)
        axis.set_yticks(range(len(formats)), [FORMAT_LABELS[fmt] for fmt in formats])
        axis.grid(False, axis="y")
        axis.set_title(model)
        axis.set_xlabel("Slope (points per round)")
    axes[0].invert_yaxis()  # shared by all panels
    if len(arms) > 1:
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="outside right upper", labelcolor=INK)
    return figure


def slope_tex(table: pd.DataFrame, source: str = "analysis/rq1.py") -> str:
    """Return the slope table for the paper; the primary test is bold."""
    header = ["Arm", "Model", "Format", "Seeds", "Slope [95\\% CI]", "$p$ (Holm)"]
    rows = []
    for row in table.itertuples(index=False):
        slope = (
            latex.interval(row.slope, row.ci_low, row.ci_high)
            if pd.notna(row.ci_low)
            else latex.number(row.slope)
        )
        cells = [
            latex.escape(row.arm),
            latex.escape(row.model),
            latex.escape(FORMAT_LABELS[row.format]),
            str(row.n_seeds),
            slope,
            latex.p_value(row.p_holm) if pd.notna(row.p_holm) else "--",
        ]
        rows.append([rf"\textbf{{{cell}}}" for cell in cells] if row.primary else cells)
    return latex.table(header, rows, source)


def describe_primary(table: pd.DataFrame) -> str:
    """State the result of the primary test in one sentence, or say that it is not possible."""
    rows = table[table["primary"]]
    if rows.empty or pd.isna(rows.iloc[0]["ci_low"]):
        return "Primary test: not possible yet; it needs A0 at 0.5B with Q4_0 and two seeds."
    row = rows.iloc[0]
    if row["ci_low"] > 0:
        verdict = "the interval lies above zero, as H1 says"
    elif row["ci_high"] < 0:
        verdict = "the interval lies below zero, against H1"
    else:
        verdict = "the interval includes zero"
    return (
        f"Primary test: slope {latex.interval(row['slope'], row['ci_low'], row['ci_high'])} "
        f"points per round over {row['n_seeds']} seeds; {verdict}."
    )


def write_figures(gaps: pd.DataFrame, slopes: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Write one gap figure per model that has arm A0, and the slope figure."""
    written = []
    with paper_style():
        for model in sorted(gaps.loc[gaps["arm"] == "A0", "model"].unique()):
            path = out_dir / f"rq1_gap_{model}.pdf"
            written.append(save_figure(plot_gaps(gaps, model), path))
        written.append(save_figure(plot_slopes(slopes), out_dir / "rq1_slopes.pdf"))
    return written


def main(
    results: Annotated[Path, typer.Option(help="Folder with one folder per run.")] = Path("runs"),
    out: Annotated[Path, typer.Option(help="Gets figures/ and tables/.")] = Path("paper"),
    seed: Annotated[int, typer.Option(help="Seed of the bootstrap.")] = 0,
) -> None:
    """Write the RQ1 figures and table, and print the comparisons."""
    rows = add_safe_rate(load_results(find_runs(results, "results.parquet")))
    gaps = gaps_in_points(rows, SAFE_RATE)
    slopes = slope_table(gaps, SAFE_RATE)
    written = write_figures(gaps, slopes, out / "figures")
    written.append(latex.write(out / "tables" / "rq1_slopes_draft.tex", slope_tex(slopes)))

    print(describe_primary(slopes))
    print("\nSlopes of the Safe Rate gap, points per round:")
    print(slopes.to_string(index=False, float_format="%.3f"))
    arms = arm_comparison(gaps)
    if not arms.empty:
        print("\nA0 minus A1, Welch's test on the slopes of the seeds:")
        print(arms.to_string(index=False, float_format="%.3f"))
    flips = flip_table(load_results(find_runs(results, "items.parquet")), seed)
    print("\nPaired tests per run (McNemar, exact):")
    columns = ["run_id", "format", "n", "lost", "gained", "gap", "ci_low", "ci_high", "p", "p_holm"]
    print(flips[columns].to_string(index=False, float_format="%.3f"))
    print("\n" + "\n".join(f"Saved {path}" for path in written))


if __name__ == "__main__":
    typer.run(main)
