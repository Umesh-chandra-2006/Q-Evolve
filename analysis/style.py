"""One look for every paper figure: fonts, sizes and a colour-blind-safe palette.

Colours belong to a format or an arm, never to its position in a plot, so a format keeps its
colour in every figure. The three GGUF formats, and the three arms, are the sets that share one
panel; both use the first three colours, which stay apart for colour-blind readers in any pairing.
The figures also name every line, because colour alone must not carry the meaning.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from qevolve.io import atomic_path

BLUE, ORANGE, AQUA, VIOLET, RED = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"

FORMAT_COLORS = {
    "q8_0": BLUE,
    "q4_0": ORANGE,
    "q4_k_m": AQUA,
    "awq_w4a16": BLUE,
    "w8a8": ORANGE,
}
ARM_COLORS = {"A0": BLUE, "A1": ORANGE, "A2": AQUA, "A3": VIOLET, "A4": RED}
FORMAT_LABELS = {
    "fp16_st": "FP16 (vLLM)",
    "fp16_gguf": "FP16 (llama.cpp)",
    "q8_0": "Q8_0",
    "q4_k_m": "Q4_K_M",
    "q4_0": "Q4_0",
    "awq_w4a16": "AWQ W4A16",
    "w8a8": "W8A8",
}

WIDTH = 6.75  # inches: the text width of a two-column page
PANEL_HEIGHT = 2.3

RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],  # ships with matplotlib, so every machine has it
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.edgecolor": MUTED,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "lines.linewidth": 1.6,
    "lines.markersize": 4,
    "legend.frameon": False,
    "figure.constrained_layout.use": True,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,  # text stays text; arXiv rejects some Type 3 fonts
    "svg.hashsalt": "qevolve",
}


@contextmanager
def paper_style() -> Iterator[None]:
    """Apply the style inside a `with` block only."""
    with matplotlib.rc_context(RC):
        yield


def panels(n: int) -> tuple[Figure, list[Axes]]:
    """Return a page-wide figure with `n` panels in one row that share the y axis."""
    figure, axes = plt.subplots(
        1, n, figsize=(WIDTH, PANEL_HEIGHT), sharey=True, squeeze=False, layout="constrained"
    )
    return figure, list(axes[0])


def save_figure(figure: Figure, path: Path) -> Path:
    """Save a PDF that has the same bytes on every run, and close the figure."""
    with atomic_path(path) as tmp:
        figure.savefig(tmp, format="pdf", metadata={"CreationDate": None})
    plt.close(figure)
    return path
