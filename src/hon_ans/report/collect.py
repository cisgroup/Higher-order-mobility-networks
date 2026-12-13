"""Loading the per-dataset result files into tidy data frames."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from hon_ans.config import DEFAULT_RESULTS_DIR, load_dataset


def _load(results_dir: Path, dataset: str, experiment: str) -> dict[str, Any] | None:
    path = results_dir / dataset / f"{experiment}.json"
    if not path.exists():
        return None
    with open(path) as fh:
        return json.load(fh)


def discover_datasets(results_dir: Path) -> list[str]:
    if not results_dir.exists():
        return []
    return sorted(p.name for p in results_dir.iterdir() if p.is_dir() and any(p.glob("*.json")))


def _label(dataset: str) -> str:
    try:
        return load_dataset(dataset).label
    except FileNotFoundError:
        return dataset


def datasets_frame(results_dir: Path, datasets: Iterable[str]) -> pd.DataFrame:
    """One row per dataset: corpus size and first-order network size."""
    rows = []
    for name in datasets:
        record = _load(results_dir, name, "describe")
        if record is None:
            continue
        res = record["results"]
        cfg = record["dataset_config"]
        paths, net = res["paths"], res["network"]
        rows.append(
            {
                "dataset": name,
                "label": cfg.get("label") or _label(name),
                "city": cfg.get("city", ""),
                "source": cfg.get("source", ""),
                "n_paths": paths["n_paths"],
                "n_tokens": paths["n_tokens"],
                "path_length_mean": paths["length_mean"],
                "path_length_median": paths["length_median"],
                "path_length_max": paths["length_max"],
                "n_nodes": net["n_nodes"],
                "n_edges": net["n_edges"],
                "avg_degree": net["avg_degree"],
                "density": net["density"],
                "avg_clustering": net["avg_clustering"],
                "diameter": net.get("diameter"),
                "diameter_lower_bound": net.get("diameter_lower_bound"),
                "avg_shortest_path_length": net.get("avg_shortest_path_length"),
                "global_efficiency": net.get("global_efficiency"),
                "distance_metrics_exact": net.get("distance_metrics_exact"),
            }
        )
    return pd.DataFrame(rows)


def order_frame(results_dir: Path, datasets: Iterable[str]) -> pd.DataFrame:
    """One row per dataset: the order chosen by each selection criterion."""
    rows = []
    for name in datasets:
        record = _load(results_dir, name, "order")
        if record is None:
            continue
        res = record["results"]
        lrt = res.get("likelihood_ratio", {})
        ic = res.get("information_criteria", {})
        rows.append(
            {
                "dataset": name,
                "label": _label(name),
                "order_lrt": lrt.get("estimated_order"),
                "lrt_subsampled": lrt.get("subsampled"),
                "lrt_error": lrt.get("error"),
                "order_aic": ic.get("best_order_aic"),
                "order_bic": ic.get("best_order_bic"),
            }
        )
    return pd.DataFrame(rows)


def layer_frame(results_dir: Path, datasets: Iterable[str]) -> pd.DataFrame:
    """One row per (dataset, order): how the de Bruijn representation grows."""
    rows = []
    for name in datasets:
        record = _load(results_dir, name, "order")
        if record is None:
            continue
        for order, stats in record["results"].get("layer_growth", {}).items():
            rows.append({"dataset": name, "label": _label(name), "order": int(order), **stats})
    return pd.DataFrame(rows)


def centrality_frame(results_dir: Path, datasets: Iterable[str], experiment: str) -> pd.DataFrame:
    """One row per (dataset, order, variant, projection) for a centrality."""
    rows = []
    for name in datasets:
        record = _load(results_dir, name, experiment)
        if record is None:
            continue
        res = record["results"]
        for order, entry in res.get("per_order", {}).items():
            for variant in ("non_attributed", "attributed"):
                block = entry.get(variant)
                if not block or "error" in block:
                    continue
                for projection in ("same_order", "first_order"):
                    comparison = block.get(projection)
                    if not comparison:
                        continue
                    rows.append(
                        {
                            "dataset": name,
                            "label": _label(name),
                            "measure": experiment,
                            "order": int(order),
                            "variant": variant,
                            "projection": projection,
                            "kendall_tau": comparison["kendall_tau"],
                            "kendall_pvalue": comparison["kendall_pvalue"],
                            "kl_divergence": comparison["kl_divergence"],
                            "n_compared": comparison["n_compared"],
                            "runtime_seconds": block.get("runtime_seconds"),
                            "backend": block.get("backend", "scipy"),
                            "exact": block.get("exact"),
                            "n_sources": block.get("n_sources"),
                            "layer_nodes": entry.get("layer_nodes"),
                            "layer_edges": entry.get("layer_edges"),
                            "primary": projection == res.get("primary_projection"),
                        }
                    )
    return pd.DataFrame(rows)


def prediction_frame(results_dir: Path, datasets: Iterable[str]) -> pd.DataFrame:
    """One row per (dataset, order) for next-step prediction."""
    rows = []
    for name in datasets:
        record = _load(results_dir, name, "prediction")
        if record is None:
            continue
        res = record["results"]
        for order, entry in res.get("per_order", {}).items():
            if entry.get("n_positions", 0) == 0:
                continue
            rows.append(
                {
                    "dataset": name,
                    "label": _label(name),
                    "order": int(order),
                    "n_positions": entry["n_positions"],
                    "fixed_cross_entropy": entry["fixed_cross_entropy"],
                    "fixed_accuracy": entry["fixed_accuracy"],
                    "backoff_cross_entropy": entry["backoff_cross_entropy"],
                    "backoff_accuracy": entry["backoff_accuracy"],
                    "context_coverage": entry["context_coverage"],
                    "mean_backoff_depth": entry["mean_backoff_depth"],
                    "runtime_seconds": entry.get("runtime_seconds"),
                }
            )
    return pd.DataFrame(rows)


def collect_all(results_dir: Path | None, datasets: Iterable[str] | None) -> dict[str, pd.DataFrame]:
    results_dir = Path(results_dir) if results_dir else DEFAULT_RESULTS_DIR
    names = list(datasets) if datasets else discover_datasets(results_dir)
    return {
        "datasets": datasets_frame(results_dir, names),
        "order": order_frame(results_dir, names),
        "layers": layer_frame(results_dir, names),
        "betweenness": centrality_frame(results_dir, names, "betweenness"),
        "pagerank": centrality_frame(results_dir, names, "pagerank"),
        "prediction": prediction_frame(results_dir, names),
    }
