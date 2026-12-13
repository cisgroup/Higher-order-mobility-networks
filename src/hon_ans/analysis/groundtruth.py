"""Empirical visitation frequencies, the ground truth of every comparison."""

from __future__ import annotations

import numpy as np

from hon_ans.hon.model import HigherOrderNetwork, PathIndex


def kgram_frequency(layer: HigherOrderNetwork, exclude_endpoints: bool = False) -> np.ndarray:
    """Occurrence count of every higher-order node of ``layer``."""
    if not exclude_endpoints:
        return layer.node_count.copy()

    index = layer.index
    order = layer.order
    grams = index.windows(order)
    if grams.shape[0] == 0:
        return np.zeros(layer.n, dtype=np.float64)

    lengths = index.path_lengths()
    n_per_path = np.maximum(lengths - order + 1, 0)
    within = np.arange(grams.shape[0]) - np.repeat(
        np.cumsum(n_per_path) - n_per_path, n_per_path
    )
    last_start = np.repeat(n_per_path - 1, n_per_path)
    interior = (within > 0) & (within < last_start)

    from hon_ans.hon.model import RowLookup

    lookup = RowLookup(layer.nodes)
    idx = lookup(grams[interior])
    return np.bincount(idx, minlength=layer.n).astype(np.float64)


def node_frequency(index: PathIndex, exclude_endpoints: bool = False) -> np.ndarray:
    """Visitation count of every first-order node, indexed by vocabulary code."""
    if not exclude_endpoints:
        return np.bincount(index.tokens, minlength=index.n_nodes).astype(np.float64)

    mask = np.ones(index.n_tokens, dtype=bool)
    starts = index.offsets[:-1]
    ends = index.offsets[1:] - 1
    mask[starts] = False
    mask[ends] = False
    return np.bincount(index.tokens[mask], minlength=index.n_nodes).astype(np.float64)


def project_to_first_order(
    layer: HigherOrderNetwork, scores: np.ndarray, n_first_order_nodes: int
) -> np.ndarray:
    """Aggregate higher-order scores onto first-order nodes, per Eq. (9)."""
    projected = np.zeros(n_first_order_nodes, dtype=np.float64)
    np.add.at(projected, layer.last_component(), scores)
    return projected
