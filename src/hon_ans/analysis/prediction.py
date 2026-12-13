"""Next-step prediction (Eq. 10 and 11 of the manuscript)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from hon_ans.hon.model import PathIndex, RowLookup

SMOOTHING = 1e-12


class FixedOrderMarkov:
    """Maximum-likelihood k-th order Markov model over integer-coded paths."""

    def __init__(self, order: int) -> None:
        self.order = order
        self.contexts: np.ndarray | None = None
        self.context_lookup: RowLookup | None = None
        self.pair_rows: np.ndarray | None = None
        self.pair_prob: np.ndarray | None = None
        self.pair_lookup: RowLookup | None = None
        self.best_token: np.ndarray | None = None

    def fit(self, index: PathIndex) -> "FixedOrderMarkov":
        grams = index.windows(self.order + 1)
        if grams.shape[0] == 0:
            self.contexts = np.empty((0, self.order), dtype=np.int32)
            self.context_lookup = RowLookup(self.contexts) if self.order else None
            self.pair_rows = np.empty((0, self.order + 1), dtype=np.int32)
            self.pair_prob = np.empty(0, dtype=np.float64)
            self.best_token = np.empty(0, dtype=np.int32)
            return self

        pairs, counts = np.unique(grams, axis=0, return_counts=True)
        contexts, ctx_inverse = np.unique(pairs[:, : self.order], axis=0, return_inverse=True)
        ctx_inverse = ctx_inverse.reshape(-1)
        totals = np.bincount(ctx_inverse, weights=counts, minlength=contexts.shape[0])

        self.contexts = contexts
        self.context_lookup = RowLookup(contexts)
        self.pair_rows = pairs
        self.pair_prob = counts / totals[ctx_inverse]
        self.pair_lookup = RowLookup(pairs)

        order_by_count = np.lexsort((-counts, ctx_inverse))
        sorted_ctx = ctx_inverse[order_by_count]
        block_starts = np.searchsorted(sorted_ctx, np.arange(contexts.shape[0]))
        self.best_token = pairs[order_by_count[block_starts], self.order].astype(np.int32)
        return self

    def context_index(self, contexts: np.ndarray) -> np.ndarray:
        """Row index of each query context, or -1 when it was never observed."""
        if self.contexts is None or self.contexts.shape[0] == 0:
            return np.full(contexts.shape[0], -1, dtype=np.int64)
        return self.context_lookup.find(contexts)

    def probability(self, grams: np.ndarray) -> np.ndarray:
        """P(next | context) for each (context, next) row; 0 when unobserved."""
        if self.pair_rows is None or self.pair_rows.shape[0] == 0:
            return np.zeros(grams.shape[0], dtype=np.float64)
        idx = self.pair_lookup.find(grams)
        out = np.zeros(grams.shape[0], dtype=np.float64)
        found = idx >= 0
        out[found] = self.pair_prob[idx[found]]
        return out

    def predict(self, contexts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Most likely next token per context, and whether the context was seen."""
        idx = self.context_index(contexts)
        seen = idx >= 0
        predictions = np.full(contexts.shape[0], -1, dtype=np.int32)
        predictions[seen] = self.best_token[idx[seen]]
        return predictions, seen


def _evaluation_positions(
    test_index: PathIndex, order: int, max_positions: int | None, seed: int
) -> np.ndarray:
    """The (order+1)-grams of the test set that will be scored."""
    grams = test_index.windows(order + 1)
    if max_positions is not None and grams.shape[0] > max_positions:
        rng = np.random.default_rng(seed)
        chosen = rng.choice(grams.shape[0], size=max_positions, replace=False)
        chosen.sort()
        grams = grams[chosen]
    return grams


def evaluate_order(
    train_index: PathIndex,
    test_index: PathIndex,
    order: int,
    max_positions: int | None,
    seed: int,
    models: dict[int, FixedOrderMarkov] | None = None,
) -> dict[str, Any]:
    """Cross-entropy loss and accuracy of both predictors at one order."""
    models = models if models is not None else {}
    for k in range(1, order + 1):
        if k not in models:
            models[k] = FixedOrderMarkov(k).fit(train_index)

    grams = _evaluation_positions(test_index, order, max_positions, seed)
    n = grams.shape[0]
    if n == 0:
        return {"n_positions": 0}

    contexts = grams[:, :order]
    truth = grams[:, order]

    model = models[order]
    probs = model.probability(grams)
    fixed_loss = float(np.mean(-np.log(np.maximum(probs, SMOOTHING))))
    predictions, seen = model.predict(contexts)
    fixed_accuracy = float(np.mean(predictions == truth))
    context_coverage = float(np.mean(seen))

    backoff_prob = probs.copy()
    backoff_pred = predictions.copy()
    resolved = seen.copy()
    backoff_depth = np.where(seen, order, 0).astype(np.int16)

    for k in range(order - 1, 0, -1):
        pending = ~resolved
        if not pending.any():
            break
        sub_model = models[k]
        sub_contexts = grams[pending, order - k : order]
        sub_grams = grams[pending, order - k :]
        sub_pred, sub_seen = sub_model.predict(sub_contexts)
        sub_prob = sub_model.probability(sub_grams)

        pending_idx = np.flatnonzero(pending)
        hit = pending_idx[sub_seen]
        backoff_pred[hit] = sub_pred[sub_seen]
        backoff_prob[hit] = sub_prob[sub_seen]
        backoff_depth[hit] = k
        resolved[hit] = True

    backoff_loss = float(np.mean(-np.log(np.maximum(backoff_prob, SMOOTHING))))
    backoff_accuracy = float(np.mean(backoff_pred == truth))

    return {
        "n_positions": int(n),
        "fixed_cross_entropy": fixed_loss,
        "fixed_accuracy": fixed_accuracy,
        "fixed_perplexity": math.exp(min(fixed_loss, 700)),
        "backoff_cross_entropy": backoff_loss,
        "backoff_accuracy": backoff_accuracy,
        "backoff_perplexity": math.exp(min(backoff_loss, 700)),
        "context_coverage": context_coverage,
        "mean_backoff_depth": float(backoff_depth.mean()),
        "n_train_contexts": int(model.contexts.shape[0]) if model.contexts is not None else 0,
    }
