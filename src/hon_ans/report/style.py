"""Shared figure styling."""

from __future__ import annotations

import math
from typing import Sequence

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]

DIVERGING_LOW = "#e34948"
DIVERGING_MID = "#f0efec"
DIVERGING_HIGH = "#2a78d6"

INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#8a8985"
GRID = "#e4e3df"
SURFACE = "#ffffff"

RC_PARAMS = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.edgecolor": GRID,
    "axes.linewidth": 0.8,
    "axes.labelcolor": INK_SECONDARY,
    "axes.titlecolor": INK_PRIMARY,
    "xtick.color": INK_MUTED,
    "ytick.color": INK_MUTED,
    "xtick.labelcolor": INK_SECONDARY,
    "ytick.labelcolor": INK_SECONDARY,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "lines.linewidth": 1.6,
    "lines.markersize": 4.0,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}

MARKERS = ["o", "s", "^", "D"]


def apply() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(RC_PARAMS)


def grid_shape(n_panels: int, max_cols: int = 3) -> tuple[int, int]:
    cols = min(max_cols, max(n_panels, 1))
    rows = math.ceil(n_panels / cols)
    return rows, cols


def diverging_cmap():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(
        "hon_diverging", [DIVERGING_LOW, DIVERGING_MID, DIVERGING_HIGH]
    )


def finish_panels(axes: Sequence, n_used: int) -> None:
    """Hide the unused cells of a grid so empty frames do not read as data."""
    for ax in axes[n_used:]:
        ax.set_visible(False)
