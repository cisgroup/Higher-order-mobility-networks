"""Selecting the memory order of a path corpus."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from hon_ans.hon.model import PathIndex


def mon_dof_paths(model: Any, max_order: int) -> dict[int, int]:
    """pathpyG's degrees of freedom (assumption "paths"), counted without listing walks."""
    from scipy.sparse import csr_matrix

    data = model.layers[1].data
    n = int(data.num_nodes)
    edge_index = data.edge_index
    edge_index = edge_index.as_tensor() if hasattr(edge_index, "as_tensor") else edge_index
    src, dst = edge_index.cpu().numpy().astype(np.int64)
    adjacency = csr_matrix((np.ones(len(src)), (src, dst)), shape=(n, n))
    adjacency.sum_duplicates()
    adjacency.data[:] = 1.0

    dof, total = {}, n - 1
    walks = np.ones(n)
    for k in range(1, max_order + 1):
        walks = adjacency @ walks
        total += int(round(walks.sum())) - int(np.count_nonzero(walks))
        dof[k] = total
    return dof


def estimate_order_lrt(
    paths: Sequence[Sequence[str]],
    max_order: int = 5,
    significance_threshold: float = 0.01,
) -> dict[str, Any]:
    """Order selection by consecutive likelihood-ratio tests (Scholtes 2017)."""
    try:
        import pathpyG as pp
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise RuntimeError(
            "pathpyG is required for the likelihood-ratio order test; "
            "install the 'hon' extra or run in the `acs` conda environment"
        ) from exc
    from scipy.stats import chi2

    node_set = sorted({node for path in paths for node in path})
    mapping = pp.IndexMap(node_set)
    path_data = pp.PathData(mapping)
    path_data.append_walks([list(p) for p in paths], [1.0] * len(paths))

    model = pp.MultiOrderModel.from_PathData(path_data, max_order=max_order)
    log_likelihood = {k: float(model.get_mon_log_likelihood(path_data.data, max_order=k))
                      for k in range(1, max_order + 1)}
    dof = mon_dof_paths(model, max_order)

    per_order: dict[str, Any] = {}
    estimated = 1
    for k in range(2, max_order + 1):
        statistic = -2.0 * (log_likelihood[k - 1] - log_likelihood[k])
        dof_diff = dof[k] - dof[k - 1]
        p_value = float(1.0 - chi2.cdf(statistic, dof_diff))
        accepted = p_value < significance_threshold
        if accepted:
            estimated = k
        per_order[str(k)] = {
            "accepted": bool(accepted), "p_value": p_value, "lr_statistic": statistic,
            "dof": int(dof_diff), "critical_value": float(chi2.ppf(1 - significance_threshold, dof_diff)),
        }

    n_observations = sum(len(p) for p in paths)
    criteria = {
        str(k): {
            "log_likelihood": log_likelihood[k], "dof": int(dof[k]),
            "aic": 2.0 * dof[k] - 2.0 * log_likelihood[k],
            "bic": dof[k] * math.log(n_observations) - 2.0 * log_likelihood[k],
        }
        for k in range(1, max_order + 1)
    }

    layer_sizes = {
        str(k): {"n_nodes": int(model.layers[k].n), "n_edges": int(model.layers[k].m)}
        for k in sorted(model.layers)
    }
    return {
        "estimated_order": int(estimated),
        "significance_threshold": significance_threshold,
        "likelihood_ratio_tests": per_order,
        "multi_order_criteria": {
            "per_order": criteria,
            "n_observations": n_observations,
            "best_order_aic": int(min(criteria, key=lambda k: criteria[k]["aic"])),
            "best_order_bic": int(min(criteria, key=lambda k: criteria[k]["bic"])),
        },
        "pathpyg_layer_sizes": layer_sizes,
        "n_paths_used": len(paths),
    }


def _conditional_log_likelihood(
    index: PathIndex, order: int, offset: int
) -> tuple[float, int, int]:
    """Log-likelihood of the order-k model on positions at or beyond ``offset``."""
    width = order + 1
    lengths = index.path_lengths()

    grams = index.windows(width)
    if grams.shape[0] == 0:
        return 0.0, 0, 0

    n_per_path = np.maximum(lengths - width + 1, 0)
    within = np.arange(grams.shape[0]) - np.repeat(
        np.cumsum(n_per_path) - n_per_path, n_per_path
    )
    target_position = within + order
    keep = target_position >= offset
    grams = grams[keep]
    if grams.shape[0] == 0:
        return 0.0, 0, 0

    full, full_counts = np.unique(grams, axis=0, return_counts=True)
    ctx, ctx_inverse = np.unique(full[:, :order], axis=0, return_inverse=True)
    ctx_inverse = ctx_inverse.reshape(-1)
    ctx_totals = np.bincount(ctx_inverse, weights=full_counts, minlength=ctx.shape[0])

    probs = full_counts / ctx_totals[ctx_inverse]
    log_likelihood = float(np.sum(full_counts * np.log(probs)))
    n_observations = int(full_counts.sum())
    dof = int(full.shape[0] - ctx.shape[0])
    return log_likelihood, n_observations, dof


def information_criteria(index: PathIndex, max_order: int = 5) -> dict[str, Any]:
    """AIC and BIC of fixed-order Markov models, on a common evaluation set."""
    per_order: dict[str, Any] = {}
    for k in range(1, max_order + 1):
        log_likelihood, n_obs, dof = _conditional_log_likelihood(index, k, offset=max_order)
        aic = 2 * dof - 2 * log_likelihood
        bic = dof * math.log(n_obs) - 2 * log_likelihood if n_obs > 0 else float("nan")
        per_order[str(k)] = {
            "log_likelihood": log_likelihood,
            "n_observations": n_obs,
            "degrees_of_freedom": dof,
            "aic": aic,
            "bic": bic,
            "cross_entropy_in_sample": -log_likelihood / n_obs if n_obs else float("nan"),
        }

    valid = {k: v for k, v in per_order.items() if v["n_observations"] > 0}
    return {
        "per_order": per_order,
        "best_order_aic": int(min(valid, key=lambda k: valid[k]["aic"])) if valid else None,
        "best_order_bic": int(min(valid, key=lambda k: valid[k]["bic"])) if valid else None,
        "evaluation_offset": max_order,
    }


def layer_growth(layers: dict[int, Any]) -> dict[str, Any]:
    """How the de Bruijn representation grows with order."""
    return {
        str(k): {
            "n_nodes": layer.n,
            "n_edges": layer.m,
            "mean_out_degree": (layer.m / layer.n) if layer.n else 0.0,
        }
        for k, layer in sorted(layers.items())
    }
