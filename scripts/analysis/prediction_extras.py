#!/usr/bin/env python3
"""Next-step prediction: baselines, decision nodes and repeated splits."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from hon_ans.analysis.prediction import SMOOTHING, FixedOrderMarkov
from hon_ans.config import DEFAULT_RESULTS_DIR, load_dataset, load_experiment
from hon_ans.runner import Workspace


def split(index, seed: int, train_ratio: float):
    """Train/test split at the path level, as Workspace.split does."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(index.n_paths)
    cut = int(len(order) * train_ratio)
    return index.subset(order[:cut]), index.subset(order[cut:])


def first_order_tables(model: FixedOrderMarkov, n_nodes: int) -> dict[str, np.ndarray]:
    """Per node of the first-order model: its two most likely successors and its out-degree."""
    pairs, prob = model.pair_rows, model.pair_prob
    ctx = pairs[:, 0].astype(np.int64)
    by = np.lexsort((-prob, ctx))
    ctx_sorted, nxt_sorted, prob_sorted = ctx[by], pairs[by, 1], prob[by]
    first = np.flatnonzero(np.r_[True, ctx_sorted[1:] != ctx_sorted[:-1]])
    nodes = ctx_sorted[first]
    degree = np.diff(np.r_[first, len(ctx_sorted)])
    best = np.full(n_nodes, -1, dtype=np.int64)
    second = np.full(n_nodes, -1, dtype=np.int64)
    out_degree = np.zeros(n_nodes, dtype=np.int64)
    best[nodes] = nxt_sorted[first]
    two = degree >= 2
    second[nodes[two]] = nxt_sorted[first[two] + 1]
    out_degree[nodes] = degree
    return {"best": best, "second": second, "out_degree": out_degree}


def loss(prob: np.ndarray) -> float:
    return float(np.mean(-np.log(np.maximum(prob, SMOOTHING))))


def evaluate(train, test, order: int, models: dict[int, FixedOrderMarkov], tables: dict[str, np.ndarray]) -> dict[str, Any]:
    grams = test.windows(order + 1)
    n = grams.shape[0]
    if n == 0:
        return {"n_positions": 0}
    contexts, truth = grams[:, :order], grams[:, order]
    current = grams[:, order - 1].astype(np.int64)

    model = models[order]
    probs = model.probability(grams)
    predictions, seen = model.predict(contexts)
    backoff_prob, backoff_pred, resolved = probs.copy(), predictions.copy(), seen.copy()
    for k in range(order - 1, 0, -1):
        pending = ~resolved
        if not pending.any():
            break
        sub_pred, sub_seen = models[k].predict(grams[pending, order - k: order])
        sub_prob = models[k].probability(grams[pending, order - k:])
        hit = np.flatnonzero(pending)[sub_seen]
        backoff_pred[hit] = sub_pred[sub_seen]
        backoff_prob[hit] = sub_prob[sub_seen]
        resolved[hit] = True

    m1 = models[1]
    p1 = m1.probability(grams[:, order - 1:])
    pred1 = tables["best"][current]

    out: dict[str, Any] = {
        "n_positions": int(n),
        "fixed_accuracy": float(np.mean(predictions == truth)), "fixed_cross_entropy": loss(probs),
        "backoff_accuracy": float(np.mean(backoff_pred == truth)), "backoff_cross_entropy": loss(backoff_prob),
        "context_coverage": float(np.mean(seen)),
        "first_order_accuracy": float(np.mean(pred1 == truth)), "first_order_cross_entropy": loss(p1),
    }
    correct = {"fixed": predictions == truth, "backoff": backoff_pred == truth, "first_order": pred1 == truth}

    if order >= 2:
        previous = grams[:, order - 2].astype(np.int64)
        p_back = m1.probability(np.stack([current, previous], axis=1).astype(grams.dtype))
        pred_nb = np.where(tables["best"][current] == previous, tables["second"][current], tables["best"][current])
        rest = 1.0 - p_back
        p_nb = np.where((truth == previous) | (rest <= 0), 0.0, p1 / np.where(rest > 0, rest, 1.0))
        out["non_backtracking_accuracy"] = float(np.mean(pred_nb == truth))
        out["non_backtracking_cross_entropy"] = loss(p_nb)
        out["u_turn_share"] = float(np.mean(truth == previous))
        correct["non_backtracking"] = pred_nb == truth
        options = tables["out_degree"][current] - (p_back > 0)
    else:
        options = tables["out_degree"][current]

    decision = options >= 2
    out["decision_share"] = float(np.mean(decision))
    if decision.any():
        for name, ok in correct.items():
            out[f"decision_{name}_accuracy"] = float(np.mean(ok[decision]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2, 3, 4])
    ap.add_argument("--max-order", type=int, default=10)
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = ap.parse_args()

    cfg = load_experiment()
    ws = Workspace(load_dataset(args.dataset), cfg)
    index = ws.index
    train_ratio = ws.experiment.train_ratio
    started = time.time()
    runs = []
    for seed in args.seeds:
        t0 = time.time()
        train, test = split(index, seed, train_ratio)
        models = {k: FixedOrderMarkov(k).fit(train) for k in range(1, args.max_order + 1)}
        tables = first_order_tables(models[1], index.n_nodes)
        per_order = {str(k): evaluate(train, test, k, models, tables) for k in range(1, args.max_order + 1)}
        runs.append({"seed": seed, "n_train_paths": train.n_paths, "n_test_paths": test.n_paths, "per_order": per_order})
        r2 = per_order["2"]
        print(f"[{args.dataset}] seed {seed}: k=2 accuracy fixed {r2['fixed_accuracy']:.4f} first-order {r2['first_order_accuracy']:.4f} "
              f"non-backtracking {r2['non_backtracking_accuracy']:.4f}; decision share {r2['decision_share']:.3f} "
              f"[{time.time() - t0:.0f}s]", flush=True)

    summary: dict[str, Any] = {}
    for k in range(1, args.max_order + 1):
        entry = {}
        for key in runs[0]["per_order"][str(k)]:
            values = [run["per_order"][str(k)][key] for run in runs if key in run["per_order"][str(k)]]
            entry[key] = {"mean": float(np.mean(values)), "min": float(np.min(values)), "max": float(np.max(values))}
        summary[str(k)] = entry
    record = {"experiment": "prediction_extras", "dataset": args.dataset, "train_ratio": train_ratio,
              "configuration_seed": ws.experiment.seed, "seeds": args.seeds, "runs": runs, "summary": summary,
              "seconds": round(time.time() - started, 1)}
    out = args.results_dir / args.dataset / "prediction_extras.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1))
    print(f"wrote {out} in {record['seconds']} s")


if __name__ == "__main__":
    main()
