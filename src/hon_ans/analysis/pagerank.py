"""Higher-order PageRank (Eq. 8 and 9 of the manuscript)."""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp

from hon_ans.hon.model import HigherOrderNetwork


def _transition_matrix(layer: HigherOrderNetwork, weighted: bool) -> sp.csr_matrix:
    """Row-stochastic transition matrix of the layer."""
    src, dst = layer.edge_index
    weights = layer.edge_count.astype(np.float64) if weighted else np.ones(layer.m)
    matrix = sp.csr_matrix((weights, (src, dst)), shape=(layer.n, layer.n))

    row_sums = np.asarray(matrix.sum(axis=1)).ravel()
    inverse = np.zeros_like(row_sums)
    nonzero = row_sums > 0
    inverse[nonzero] = 1.0 / row_sums[nonzero]
    return sp.diags(inverse) @ matrix


def pagerank(
    layer: HigherOrderNetwork,
    weighted: bool,
    cfg,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Higher-order PageRank over the layer's nodes."""
    alpha = cfg.pagerank_alpha
    n = layer.n
    if n == 0:
        return np.zeros(0), {"converged": True, "iterations": 0}

    row_stochastic = _transition_matrix(layer, weighted)
    dangling = np.asarray(row_stochastic.sum(axis=1)).ravel() == 0
    transition = row_stochastic.T.tocsr()

    rank = np.full(n, 1.0 / n, dtype=np.float64)
    teleport = np.full(n, 1.0 / n, dtype=np.float64)

    converged = False
    iterations = 0
    for iterations in range(1, cfg.pagerank_max_iter + 1):
        dangling_mass = float(rank[dangling].sum())
        new_rank = alpha * (transition @ rank + dangling_mass * teleport) + (1 - alpha) * teleport
        delta = float(np.abs(new_rank - rank).sum())
        rank = new_rank
        if delta < cfg.pagerank_tol:
            converged = True
            break

    meta = {
        "weighted": weighted,
        "alpha": alpha,
        "iterations": iterations,
        "converged": converged,
        "n_dangling": int(dangling.sum()),
        "layer_nodes": layer.n,
        "layer_edges": layer.m,
    }
    return rank, meta
