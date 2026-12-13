"""Construction of the k-th order de Bruijn representation of a path corpus."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


@dataclass
class PathIndex:
    """Integer-encoded corpus: one flat token array plus per-path offsets."""

    vocabulary: np.ndarray
    tokens: np.ndarray
    offsets: np.ndarray

    @classmethod
    def from_paths(cls, paths: Sequence[Sequence[str]]) -> "PathIndex":
        lengths = np.fromiter((len(p) for p in paths), dtype=np.int64, count=len(paths))
        offsets = np.zeros(len(paths) + 1, dtype=np.int64)
        np.cumsum(lengths, out=offsets[1:])

        flat = np.empty(offsets[-1], dtype=object)
        pos = 0
        for path in paths:
            flat[pos : pos + len(path)] = path
            pos += len(path)

        vocabulary, codes = np.unique(flat, return_inverse=True)
        return cls(
            vocabulary=vocabulary,
            tokens=codes.astype(np.int32, copy=False),
            offsets=offsets,
        )

    @property
    def n_paths(self) -> int:
        return len(self.offsets) - 1

    @property
    def n_tokens(self) -> int:
        return int(self.offsets[-1])

    @property
    def n_nodes(self) -> int:
        return len(self.vocabulary)

    def path_lengths(self) -> np.ndarray:
        return np.diff(self.offsets)

    def windows(self, width: int) -> np.ndarray:
        """Every contiguous window of ``width`` tokens that lies inside one path."""
        lengths = self.path_lengths()
        n_per_path = np.maximum(lengths - width + 1, 0)
        total = int(n_per_path.sum())
        if total == 0:
            return np.empty((0, width), dtype=np.int32)

        path_of_window = np.repeat(np.arange(self.n_paths), n_per_path)
        within = np.arange(total) - np.repeat(np.cumsum(n_per_path) - n_per_path, n_per_path)
        starts = self.offsets[path_of_window] + within
        return self.tokens[starts[:, None] + np.arange(width)[None, :]]

    def subset(self, path_indices: Sequence[int]) -> "PathIndex":
        """A new index over a subset of the paths, sharing this vocabulary."""
        path_indices = np.asarray(path_indices, dtype=np.int64)
        lengths = self.path_lengths()[path_indices]
        offsets = np.zeros(len(path_indices) + 1, dtype=np.int64)
        np.cumsum(lengths, out=offsets[1:])

        tokens = np.empty(int(offsets[-1]), dtype=np.int32)
        for new_i, old_i in enumerate(path_indices):
            start, end = self.offsets[old_i], self.offsets[old_i + 1]
            tokens[offsets[new_i] : offsets[new_i + 1]] = self.tokens[start:end]

        return PathIndex(vocabulary=self.vocabulary, tokens=tokens, offsets=offsets)

    def decode(self, gram: Iterable[int]) -> tuple[str, ...]:
        return tuple(str(self.vocabulary[i]) for i in gram)


@dataclass
class HigherOrderNetwork:
    """A k-th order de Bruijn graph with observed transition counts."""

    order: int
    nodes: np.ndarray
    edge_index: np.ndarray
    edge_count: np.ndarray
    node_count: np.ndarray
    index: PathIndex

    @property
    def n(self) -> int:
        return int(self.nodes.shape[0])

    @property
    def m(self) -> int:
        return int(self.edge_index.shape[1])

    def node_labels(self) -> list[tuple[str, ...]]:
        """Higher-order node ids as tuples of original node identifiers."""
        vocab = self.index.vocabulary
        return [tuple(str(x) for x in vocab[row]) for row in self.nodes]

    def node_keys(self) -> list[str]:
        """Comma-joined string keys, matching the ground-truth n-gram keys."""
        vocab = self.index.vocabulary
        return [",".join(str(x) for x in vocab[row]) for row in self.nodes]

    def last_component(self) -> np.ndarray:
        """The first-order node each higher-order node currently sits on."""
        return self.nodes[:, -1]

    def transition_probabilities(self) -> np.ndarray:
        """Row-normalised edge weights, i.e. ``P(v_{k+1} | v_k,...,v_1)``."""
        out_strength = np.zeros(self.n, dtype=np.float64)
        np.add.at(out_strength, self.edge_index[0], self.edge_count)
        denom = out_strength[self.edge_index[0]]
        probs = np.zeros_like(self.edge_count)
        nonzero = denom > 0
        probs[nonzero] = self.edge_count[nonzero] / denom[nonzero]
        return probs

    def edge_weights(self, mode: str, epsilon: float = 1e-12) -> np.ndarray:
        """Edge weights under one of the conventions used in the manuscript."""
        if mode == "none":
            return np.ones(self.m, dtype=np.float64)
        if mode == "count":
            return self.edge_count.astype(np.float64, copy=True)
        if mode == "probability":
            return self.transition_probabilities()
        if mode == "cost":
            return -np.log(self.transition_probabilities() + epsilon)
        raise ValueError(f"unknown edge weight mode {mode!r}")

    def to_networkx(self, weight_mode: str = "count"):
        """A NetworkX DiGraph over integer node indices."""
        import networkx as nx

        g = nx.DiGraph()
        g.add_nodes_from(range(self.n))
        weights = self.edge_weights(weight_mode)
        src, dst = self.edge_index
        g.add_weighted_edges_from(zip(src.tolist(), dst.tolist(), weights.tolist()), weight="weight")
        return g


def _unique_rows(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distinct rows of a 2-D integer array, plus the inverse mapping."""
    if arr.shape[0] == 0:
        return np.empty((0, arr.shape[1]), dtype=arr.dtype), np.empty(0, dtype=np.int64)
    unique, inverse = np.unique(arr, axis=0, return_inverse=True)
    return unique, inverse.reshape(-1).astype(np.int64, copy=False)


def build_layer(index: PathIndex, order: int) -> HigherOrderNetwork:
    """Build the order-k de Bruijn graph of an encoded corpus."""
    if order < 1:
        raise ValueError("order must be at least 1")

    grams_k = index.windows(order)
    node_rows, node_inverse = _unique_rows(grams_k)
    node_count = np.bincount(node_inverse, minlength=node_rows.shape[0]).astype(np.float64)

    grams_k1 = index.windows(order + 1)
    if grams_k1.shape[0] == 0:
        return HigherOrderNetwork(
            order=order,
            nodes=node_rows,
            edge_index=np.empty((2, 0), dtype=np.int32),
            edge_count=np.empty(0, dtype=np.float64),
            node_count=node_count,
            index=index,
        )

    unique_k1, inverse_k1 = _unique_rows(grams_k1)
    counts_k1 = np.bincount(inverse_k1, minlength=unique_k1.shape[0]).astype(np.float64)

    src_rows = unique_k1[:, :order]
    dst_rows = unique_k1[:, 1:]

    lookup = RowLookup(node_rows)
    src_idx = lookup(src_rows)
    dst_idx = lookup(dst_rows)

    return HigherOrderNetwork(
        order=order,
        nodes=node_rows,
        edge_index=np.vstack([src_idx, dst_idx]).astype(np.int32, copy=False),
        edge_count=counts_k1,
        node_count=node_count,
        index=index,
    )


class RowLookup:
    """Map rows of an integer matrix to their index in a sorted reference table."""

    def __init__(self, reference: np.ndarray) -> None:
        self.width = reference.shape[1]
        self.keys = self.encode(reference)
        self.order = np.argsort(self.keys, kind="stable")
        self.sorted_keys = self.keys[self.order]

    @staticmethod
    def encode(rows: np.ndarray) -> np.ndarray:
        """Pack each row into one comparable key, exactly and without collisions."""
        rows = np.ascontiguousarray(rows, dtype=np.int32)
        if rows.shape[1] == 1:
            return rows[:, 0].astype(np.int64, copy=True)
        width_bytes = rows.dtype.itemsize * rows.shape[1]
        return rows.view(np.dtype((np.void, width_bytes))).ravel()

    def __call__(self, rows: np.ndarray) -> np.ndarray:
        idx = self.find(rows)
        if (idx < 0).any():
            raise KeyError("row not present in reference table")
        return idx.astype(np.int32, copy=False)

    def find(self, rows: np.ndarray) -> np.ndarray:
        """Row indices of ``rows``, or -1 where a row is absent."""
        if rows.shape[0] == 0:
            return np.empty(0, dtype=np.int64)
        keys = self.encode(rows)
        pos = np.searchsorted(self.sorted_keys, keys)
        idx = self.order[np.clip(pos, 0, max(len(self.order) - 1, 0))]
        valid = (pos < len(self.order)) & (self.keys[idx] == keys)
        return np.where(valid, idx, -1).astype(np.int64)


def build_layers(index: PathIndex, max_order: int) -> dict[int, HigherOrderNetwork]:
    """Build every layer from 1 to ``max_order``."""
    return {k: build_layer(index, k) for k in range(1, max_order + 1)}


def gram_counts(index: PathIndex, max_order: int) -> dict[int, int]:
    """Number of distinct j-grams for j = 1..max_order+1."""
    counts: dict[int, int] = {}
    for width in range(1, max_order + 2):
        grams = index.windows(width)
        if grams.shape[0] == 0:
            counts[width] = 0
            continue
        counts[width] = int(np.unique(grams, axis=0).shape[0])
    return counts
