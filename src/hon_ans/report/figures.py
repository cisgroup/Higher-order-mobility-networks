"""Figures for the manuscript."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from hon_ans.report import style


def _save(fig, out_dir: Path, stem: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf = out_dir / f"{stem}.pdf"
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", dpi=200, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return pdf


def _panel_grid(labels: Sequence[str], panel_size: tuple[float, float] = (2.3, 1.9),
                sharey: bool = False):
    import matplotlib.pyplot as plt

    rows, cols = style.grid_shape(len(labels))
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(cols * panel_size[0], rows * panel_size[1]),
        sharex=True,
        sharey=sharey,
        squeeze=False,
    )
    flat = axes.ravel().tolist()
    return fig, flat, rows, cols


def _series_panel(ax, frame: pd.DataFrame, x: str, y: str, series_col: str,
                  series_order: Sequence[str], series_labels: dict[str, str]) -> None:
    for slot, key in enumerate(series_order):
        sub = frame[frame[series_col] == key].sort_values(x)
        if sub.empty:
            continue
        ax.plot(
            sub[x],
            sub[y],
            marker=style.MARKERS[slot % len(style.MARKERS)],
            color=style.SERIES[slot],
            label=series_labels.get(key, key),
            markeredgecolor=style.SURFACE,
            markeredgewidth=0.6,
        )


def _finalise(fig, axes, labels, n_used, xlabel, ylabel, legend_handles_from,
              rows, cols, orders, suptitle=None) -> None:
    style.finish_panels(axes, n_used)
    ticks = sorted({int(o) for o in orders}) or [1]
    lowest_in_column = {i % cols: i for i in range(n_used)}

    for i, ax in enumerate(axes[:n_used]):
        ax.set_title(labels[i], loc="left", pad=4)
        ax.set_xticks(ticks)
        ax.set_xlim(min(ticks) - 0.25, max(ticks) + 0.25)
        if i % cols == 0:
            ax.set_ylabel(ylabel)
        if lowest_in_column.get(i % cols) == i:
            ax.set_xlabel(xlabel)
            ax.tick_params(labelbottom=True)

    handles, legend_labels = legend_handles_from.get_legend_handles_labels()
    if len(handles) >= 2:
        fig.legend(
            handles,
            legend_labels,
            loc="lower center",
            ncol=len(handles),
            bbox_to_anchor=(0.5, -0.04),
        )
    if suptitle:
        fig.suptitle(suptitle, x=0.01, ha="left", fontsize=9, color=style.INK_PRIMARY)
    fig.tight_layout()


def centrality_figure(df: pd.DataFrame, measure: str, metric: str, out_dir: Path) -> Path | None:
    """One panel per dataset; attributed and non-attributed as the two series."""
    if df.empty:
        return None
    df = df[df["primary"]]
    if df.empty:
        return None

    labels = list(df.sort_values("dataset")["label"].unique())
    fig, axes, rows, cols = _panel_grid(labels, sharey=(metric == "kendall_tau"))
    last = None
    for i, label in enumerate(labels):
        ax = axes[i]
        _series_panel(
            ax,
            df[df["label"] == label],
            x="order",
            y=metric,
            series_col="variant",
            series_order=["attributed", "non_attributed"],
            series_labels={"attributed": "Attributed", "non_attributed": "Non-attributed"},
        )
        if metric == "kendall_tau":
            ax.axhline(0, color=style.INK_MUTED, linewidth=0.6, linestyle=":")
        last = ax

    ylabel = {"kendall_tau": "Kendall's $\\tau$", "kl_divergence": "KL divergence"}[metric]
    pretty = {"betweenness": "Betweenness centrality", "pagerank": "PageRank"}[measure]
    _finalise(fig, axes, labels, len(labels), "Order $k$", ylabel, last, rows, cols,
              df["order"], suptitle=f"{pretty} vs. empirical visitation frequency")
    stem = f"fig_{measure}_{'tau' if metric == 'kendall_tau' else 'kl'}"
    return _save(fig, out_dir, stem)


def prediction_figure(df: pd.DataFrame, metric: str, out_dir: Path) -> Path | None:
    """One panel per dataset; the fixed-order and backoff predictors as series."""
    if df.empty:
        return None
    labels = list(df.sort_values("dataset")["label"].unique())
    fig, axes, rows, cols = _panel_grid(labels)

    value_cols = {
        "accuracy": ("fixed_accuracy", "backoff_accuracy", "Accuracy"),
        "loss": ("fixed_cross_entropy", "backoff_cross_entropy", "Cross-entropy loss"),
    }[metric]
    fixed_col, backoff_col, ylabel = value_cols

    last = None
    for i, label in enumerate(labels):
        ax = axes[i]
        sub = df[df["label"] == label].sort_values("order")
        for slot, (col, name) in enumerate(((fixed_col, "Fixed order"), (backoff_col, "Backoff"))):
            ax.plot(
                sub["order"],
                sub[col],
                marker=style.MARKERS[slot],
                color=style.SERIES[slot],
                label=name,
                markeredgecolor=style.SURFACE,
                markeredgewidth=0.6,
            )
        if metric == "accuracy":
            ax.set_ylim(0, 1)
        last = ax

    _finalise(fig, axes, labels, len(labels), "Order $k$", ylabel, last, rows, cols,
              df["order"], suptitle=f"Next-step prediction {metric} on held-out trips")
    return _save(fig, out_dir, f"fig_prediction_{metric}")


def layer_growth_figure(df: pd.DataFrame, out_dir: Path) -> Path | None:
    """How the de Bruijn representation grows with order, per dataset."""
    if df.empty:
        return None
    labels = list(df.sort_values("dataset")["label"].unique())
    fig, axes, rows, cols = _panel_grid(labels)

    last = None
    for i, label in enumerate(labels):
        ax = axes[i]
        sub = df[df["label"] == label].sort_values("order")
        for slot, (col, name) in enumerate((("n_nodes", "Nodes"), ("n_edges", "Edges"))):
            ax.plot(
                sub["order"],
                sub[col],
                marker=style.MARKERS[slot],
                color=style.SERIES[slot],
                label=name,
                markeredgecolor=style.SURFACE,
                markeredgewidth=0.6,
            )
        ax.set_yscale("log")
        last = ax

    _finalise(fig, axes, labels, len(labels), "Order $k$", "Count (log)", last, rows, cols,
              df["order"], suptitle="Size of the $k$-th order de Bruijn representation")
    return _save(fig, out_dir, "fig_layer_growth")


def summary_heatmap(df: pd.DataFrame, measure: str, out_dir: Path) -> Path | None:
    """Dataset x order overview of Kendall's tau."""
    if df.empty:
        return None
    import matplotlib.pyplot as plt

    sub = df[(df["primary"]) & (df["variant"] == "attributed")]
    if sub.empty:
        return None
    matrix = sub.pivot_table(index="label", columns="order", values="kendall_tau", aggfunc="first")
    if matrix.empty:
        return None

    limit = float(np.nanmax(np.abs(matrix.to_numpy()))) or 1.0
    fig, ax = plt.subplots(
        figsize=(2.2 + 0.62 * matrix.shape[1], 0.42 * matrix.shape[0] + 1.3)
    )
    image = ax.imshow(
        matrix.to_numpy(),
        cmap=style.diverging_cmap(),
        vmin=-limit,
        vmax=limit,
        aspect="auto",
    )
    ax.set_xticks(range(matrix.shape[1]), [str(c) for c in matrix.columns])
    ax.set_yticks(range(matrix.shape[0]), list(matrix.index))
    ax.set_xlabel("Order $k$")
    ax.grid(False)
    for r in range(matrix.shape[0]):
        for c in range(matrix.shape[1]):
            value = matrix.to_numpy()[r, c]
            if not np.isnan(value):
                ax.text(c, r, f"{value:.2f}", ha="center", va="center", fontsize=7,
                        color=style.INK_PRIMARY)
    bar = fig.colorbar(image, ax=ax, shrink=0.85, pad=0.04)
    bar.set_label("Kendall's $\\tau$", labelpad=6)
    bar.outline.set_visible(False)
    pretty = {"betweenness": "Betweenness centrality", "pagerank": "PageRank"}[measure]
    ax.set_title(f"{pretty} (attributed) vs. visitation frequency", loc="left", pad=6)
    fig.tight_layout()
    return _save(fig, out_dir, f"fig_heatmap_{measure}_tau")


def build_figures(frames: dict[str, pd.DataFrame], out_dir: Path) -> list[Path]:
    style.apply()
    written: list[Path] = []
    for measure in ("betweenness", "pagerank"):
        for metric in ("kendall_tau", "kl_divergence"):
            path = centrality_figure(frames[measure], measure, metric, out_dir)
            if path:
                written.append(path)
        path = summary_heatmap(frames[measure], measure, out_dir)
        if path:
            written.append(path)
    for metric in ("accuracy", "loss"):
        path = prediction_figure(frames["prediction"], metric, out_dir)
        if path:
            written.append(path)
    path = layer_growth_figure(frames["layers"], out_dir)
    if path:
        written.append(path)
    return written
