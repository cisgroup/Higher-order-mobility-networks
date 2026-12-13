"""LaTeX and CSV tables for the manuscript."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def _write(df: pd.DataFrame, out_dir: Path, stem: str, caption: str, label: str,
           float_format: str = "%.3f", index: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{stem}.csv", index=index)
    latex = df.to_latex(
        index=index,
        float_format=float_format,
        caption=caption,
        label=label,
        escape=True,
        na_rep="--",
    )
    (out_dir / f"{stem}.tex").write_text(latex)


def dataset_table(frames: dict[str, pd.DataFrame], out_dir: Path) -> pd.DataFrame:
    """Corpus and network size per dataset -- the paper's data overview."""
    df = frames["datasets"]
    if df.empty:
        return df
    table = df[[
        "label", "source", "n_paths", "path_length_mean", "n_nodes", "n_edges",
        "avg_degree", "density", "avg_shortest_path_length", "global_efficiency",
    ]].copy()
    table.columns = [
        "Dataset", "Type", "Paths", "Mean length", "Nodes", "Edges",
        "Avg. degree", "Density", "Avg. distance", "Efficiency",
    ]
    _write(table, out_dir, "tab_datasets",
           "Trajectory corpora and the first-order networks they traverse.",
           "tab:datasets")
    return table


def order_table(frames: dict[str, pd.DataFrame], out_dir: Path) -> pd.DataFrame:
    """Selected order per dataset under each criterion."""
    order_df = frames["order"]
    pred = frames["prediction"]
    if order_df.empty:
        return order_df

    table = order_df[["label", "order_lrt", "order_aic", "order_bic"]].copy()
    if not pred.empty:
        best_loss = (pred.sort_values("backoff_cross_entropy")
                         .groupby("dataset", as_index=False).first()[["dataset", "order"]]
                         .rename(columns={"order": "order_heldout"}))
        table = (order_df.merge(best_loss, on="dataset", how="left")
                 [["label", "order_lrt", "order_aic", "order_bic", "order_heldout"]])

    table.columns = ["Dataset", "LRT", "AIC", "BIC", "Held-out loss"][: len(table.columns)]
    _write(table, out_dir, "tab_order",
           "Memory order selected by each criterion: the multi-order "
           "likelihood-ratio test, AIC, BIC, and held-out cross-entropy.",
           "tab:order", float_format="%.0f")
    return table


def centrality_table(frames: dict[str, pd.DataFrame], measure: str, out_dir: Path) -> pd.DataFrame:
    """Kendall's tau and KL divergence by order, for one centrality."""
    df = frames[measure]
    if df.empty:
        return df
    df = df[df["primary"]]
    if df.empty:
        return df

    table = df.pivot_table(
        index=["label", "order"],
        columns="variant",
        values=["kendall_tau", "kl_divergence"],
        aggfunc="first",
    )
    table.columns = [f"{metric}_{variant}" for metric, variant in table.columns]
    table = table.reset_index()
    ordered = [c for c in [
        "label", "order",
        "kl_divergence_non_attributed", "kl_divergence_attributed",
        "kendall_tau_non_attributed", "kendall_tau_attributed",
    ] if c in table.columns]
    table = table[ordered]
    table.columns = ["Dataset", "Order", "KL (non-attr.)", "KL (attr.)",
                     "tau (non-attr.)", "tau (attr.)"][: len(ordered)]

    pretty = {"betweenness": "betweenness centrality", "pagerank": "PageRank"}[measure]
    _write(table, out_dir, f"tab_{measure}",
           f"Higher-order {pretty} against empirical visitation frequency, "
           "by dataset and order.",
           f"tab:{measure}")
    return table


def prediction_table(frames: dict[str, pd.DataFrame], out_dir: Path) -> pd.DataFrame:
    """Next-step prediction loss and accuracy by dataset and order."""
    df = frames["prediction"]
    if df.empty:
        return df
    table = df[[
        "label", "order", "fixed_cross_entropy", "fixed_accuracy",
        "backoff_cross_entropy", "backoff_accuracy", "context_coverage",
    ]].copy()
    table["fixed_accuracy"] *= 100
    table["backoff_accuracy"] *= 100
    table["context_coverage"] *= 100
    table.columns = ["Dataset", "Order", "Loss (fixed)", "Acc. (fixed) [\\%]",
                     "Loss (backoff)", "Acc. (backoff) [\\%]", "Context coverage [\\%]"]
    _write(table, out_dir, "tab_prediction",
           "Next-step prediction on held-out trips, by dataset and order. "
           "Context coverage is the share of test contexts seen during training.",
           "tab:prediction")
    return table


def runtime_table(frames: dict[str, pd.DataFrame], out_dir: Path) -> pd.DataFrame:
    """Computational expense, in the manuscript's format."""
    blocks = []
    for measure in ("betweenness", "pagerank"):
        df = frames[measure]
        if df.empty:
            continue
        sub = df[df["primary"]][["label", "order", "variant", "runtime_seconds", "backend"]].copy()
        sub["measure"] = measure
        blocks.append(sub)
    if not blocks:
        return pd.DataFrame()

    combined = pd.concat(blocks, ignore_index=True)
    table = combined.pivot_table(
        index=["label", "order"],
        columns=["measure", "variant"],
        values="runtime_seconds",
        aggfunc="first",
    ).reset_index()
    table.columns = [c if isinstance(c, str) else "_".join(x for x in c if x) for c in table.columns]
    _write(table, out_dir, "tab_runtime",
           "Wall-clock cost in seconds of each centrality computation, by "
           "dataset and order.",
           "tab:runtime", float_format="%.4f")
    return table


def build_tables(frames: dict[str, pd.DataFrame], out_dir: Path) -> dict[str, pd.DataFrame]:
    return {
        "datasets": dataset_table(frames, out_dir),
        "order": order_table(frames, out_dir),
        "betweenness": centrality_table(frames, "betweenness", out_dir),
        "pagerank": centrality_table(frames, "pagerank", out_dir),
        "prediction": prediction_table(frames, out_dir),
        "runtime": runtime_table(frames, out_dir),
    }
