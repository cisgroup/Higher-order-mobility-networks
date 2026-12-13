"""Evaluation metrics: rank agreement and distributional divergence."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import entropy, kendalltau


def minmax(values: np.ndarray) -> np.ndarray:
    """Scale to [0, 1]; a constant vector maps to all zeros."""
    values = np.asarray(values, dtype=np.float64)
    lo, hi = float(values.min()), float(values.max())
    if hi == lo:
        return np.zeros_like(values)
    return (values - lo) / (hi - lo)


def kl_divergence(x: np.ndarray, y: np.ndarray, bins: int = 50, epsilon: float = 1e-12) -> float:
    """D_KL(P||Q) between the histograms of two normalised score vectors."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size == 0 or y.size == 0:
        return float("nan")

    lo = min(float(x.min()), float(y.min()))
    hi = max(float(x.max()), float(y.max()))
    if hi == lo:
        return 0.0
    edges = np.linspace(lo, hi, bins)

    p, _ = np.histogram(x, bins=edges, density=True)
    q, _ = np.histogram(y, bins=edges, density=True)
    p = p + epsilon
    q = q + epsilon
    return float(entropy(p / p.sum(), q / q.sum()))


def compare(
    scores: np.ndarray,
    ground_truth: np.ndarray,
    bins: int = 50,
) -> dict[str, Any]:
    """Kendall's tau and KL divergence between a centrality and the ground truth."""
    scores = np.asarray(scores, dtype=np.float64)
    ground_truth = np.asarray(ground_truth, dtype=np.float64)
    if scores.shape != ground_truth.shape:
        raise ValueError(
            f"score/ground-truth length mismatch: {scores.shape} vs {ground_truth.shape}"
        )
    if scores.size < 2:
        return {"kendall_tau": float("nan"), "kendall_pvalue": float("nan"),
                "kl_divergence": float("nan"), "n_compared": int(scores.size)}

    tau, p_value = kendalltau(scores, ground_truth)
    return {
        "kendall_tau": float(tau) if tau == tau else float("nan"),
        "kendall_pvalue": float(p_value) if p_value == p_value else float("nan"),
        "kl_divergence": kl_divergence(minmax(scores), minmax(ground_truth), bins=bins),
        "n_compared": int(scores.size),
        "n_nonzero_scores": int(np.count_nonzero(scores)),
        "n_nonzero_ground_truth": int(np.count_nonzero(ground_truth)),
    }


def distribution_export(
    values: np.ndarray,
    grid: int = 100,
    lo: float = -1.0,
    hi: float = 1.0,
    max_sample: int | None = None,
    seed: int = 42,
) -> dict[str, list[float]]:
    """A Gaussian kernel density estimate of a score vector on a fixed grid."""
    from scipy.stats import gaussian_kde

    values = minmax(np.asarray(values, dtype=np.float64))
    x = np.linspace(lo, hi, grid)

    if values.size < 2 or float(values.std()) == 0.0:
        return {"x": x.tolist(), "density": np.zeros(grid).tolist()}

    if max_sample is not None and values.size > max_sample:
        values = np.random.default_rng(seed).choice(values, size=max_sample, replace=False)

    try:
        density = gaussian_kde(values)(x)
    except np.linalg.LinAlgError:
        return {"x": x.tolist(), "density": np.zeros(grid).tolist()}
    return {"x": x.tolist(), "density": density.tolist()}
