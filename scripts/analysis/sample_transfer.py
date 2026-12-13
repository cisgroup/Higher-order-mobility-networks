#!/usr/bin/env python3
"""Networks from a sample of the trips: predicted volumes and busiest nodes on the rest."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from hon_ans.analysis import groundtruth as gt
from hon_ans.analysis import metrics as mx
from hon_ans.analysis.betweenness_fo import first_order_betweenness
from hon_ans.config import DEFAULT_RESULTS_DIR, load_dataset, load_experiment
from hon_ans.experiments.betweenness_od import observed_od
from hon_ans.hon.model import build_layer
from hon_ans.runner import Workspace

VARIANTS = (("non_attributed", False), ("attributed", True))


def volume_metrics(predicted: np.ndarray, observed: np.ndarray) -> dict[str, float]:
    """Predicted against observed through-volume of every node."""
    total = observed.sum()
    used = observed > 0
    scaled = predicted * (total / predicted.sum()) if predicted.sum() > 0 else predicted
    within = np.abs(predicted[used] - observed[used]) <= 0.2 * observed[used]
    k = max(1, int(np.ceil(0.05 * np.count_nonzero(used))))
    top_observed = set(np.argsort(-observed, kind="stable")[:k].tolist())
    top_predicted = set(np.argsort(-predicted, kind="stable")[:k].tolist())
    return {
        "wape": float(np.abs(predicted - observed).sum() / total),
        "wape_scaled": float(np.abs(scaled - observed).sum() / total),
        "within_20_nodes": float(np.mean(within)),
        "within_20_volume": float(observed[used][within].sum() / total),
        "top5_overlap": float(len(top_observed & top_predicted) / k),
        "top5_size": int(k),
        "mass_ratio": float(predicted.sum() / total),
    }


def score(predicted: np.ndarray, visits: np.ndarray, through: np.ndarray, bins: int) -> dict[str, Any]:
    return {"visits": mx.compare(predicted, visits, bins=bins),
            "through": {"kendall_tau": mx.compare(predicted, through, bins=bins)["kendall_tau"],
                        **volume_metrics(predicted, through)}}


def heldout_prediction(train, test, orders) -> dict[str, Any]:
    """Next-step prediction of the held-out trips by the models of the other trips."""
    from hon_ans.analysis.prediction import SMOOTHING, FixedOrderMarkov
    models = {k: FixedOrderMarkov(k).fit(train) for k in range(1, max(orders) + 1)}
    out: dict[str, Any] = {}
    for order in orders:
        grams = test.windows(order + 1)
        truth = grams[:, order]
        probs = models[order].probability(grams)
        pred, seen = models[order].predict(grams[:, :order])
        back_prob, back_pred, resolved = probs.copy(), pred.copy(), seen.copy()
        for k in range(order - 1, 0, -1):
            pending = ~resolved
            if not pending.any():
                break
            sub_pred, sub_seen = models[k].predict(grams[pending, order - k: order])
            sub_prob = models[k].probability(grams[pending, order - k:])
            hit = np.flatnonzero(pending)[sub_seen]
            back_pred[hit], back_prob[hit], resolved[hit] = sub_pred[sub_seen], sub_prob[sub_seen], True
        out[str(order)] = {"n_positions": int(len(truth)), "coverage": float(np.mean(seen)),
                           "fixed_accuracy": float(np.mean(pred == truth)),
                           "fixed_cross_entropy": float(np.mean(-np.log(np.maximum(probs, SMOOTHING)))),
                           "backoff_accuracy": float(np.mean(back_pred == truth)),
                           "backoff_cross_entropy": float(np.mean(-np.log(np.maximum(back_prob, SMOOTHING))))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0])
    ap.add_argument("--orders", type=int, nargs="+", default=[1, 2, 3, 5, 10])
    ap.add_argument("--split", choices=("trips", "pairs"), default="trips",
                    help="split at random over trips, or over origin-destination pairs (held-out pairs)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--output", default="sample_transfer.json")
    args = ap.parse_args()

    cfg = load_experiment()
    ws = Workspace(load_dataset(args.dataset), cfg)
    index = ws.index
    bins = ws.experiment.kl_bins
    workers = args.workers or len(os.sched_getaffinity(0))
    started = time.time()
    out = args.results_dir / args.dataset / args.output
    out.parent.mkdir(parents=True, exist_ok=True)

    runs = []
    for fraction in args.fractions:
        t0 = time.time()
        if fraction < 1.0 and args.split == "pairs":
            ends = np.stack([index.tokens[index.offsets[:-1]], index.tokens[index.offsets[1:] - 1]], axis=1)
            pairs, pair_of_path = np.unique(ends, axis=0, return_inverse=True)
            pair_of_path = pair_of_path.reshape(-1)
            shuffled = np.random.default_rng(args.seed).permutation(len(pairs))
            kept = np.zeros(len(pairs), dtype=bool)
            kept[shuffled[: max(1, int(round(fraction * len(pairs))))]] = True
            in_sample = kept[pair_of_path]
            sample, rest = index.subset(np.flatnonzero(in_sample)), index.subset(np.flatnonzero(~in_sample))
        elif fraction < 1.0:
            order = np.random.default_rng(args.seed).permutation(index.n_paths)
            cut = max(1, int(round(fraction * index.n_paths)))
            sample, rest = index.subset(np.sort(order[:cut])), index.subset(np.sort(order[cut:]))
        else:
            sample = rest = index
        visits = gt.node_frequency(rest, exclude_endpoints=False)
        through = gt.node_frequency(rest, exclude_endpoints=True)
        o, d, c, round_trips = observed_od(rest)
        run: dict[str, Any] = {"fraction": fraction, "split": args.split, "seed": args.seed if fraction < 1.0 else None,
                               "sample_paths": sample.n_paths, "scored_paths": rest.n_paths,
                               "demand_pairs": int(len(c)), "demand_trips": float(c.sum()),
                               "round_trips_excluded": round_trips, "per_order": {}}
        if fraction < 1.0:
            factor = rest.n_paths / sample.n_paths
            naive = gt.node_frequency(sample, exclude_endpoints=True) * factor
            run["naive_scaled_sample"] = score(naive, visits, through, bins)
        for k in args.orders:
            t1 = time.time()
            layer = build_layer(sample, k)
            entry: dict[str, Any] = {"layer_nodes": layer.n, "layer_edges": layer.m}
            for variant, weighted in VARIANTS:
                scores, meta = first_order_betweenness(layer, weighted, seed=cfg.seed, workers=workers,
                                                       od_pairs=(o, d, c))
                entry[variant] = {**{key: meta[key] for key in ("n_od_pairs", "n_trips") if key in meta},
                                  **score(scores, visits, through, bins)}
            run["per_order"][str(k)] = entry
            a = entry["attributed"]["through"]
            print(f"[{args.dataset}] fraction {fraction:g} k={k:2d} attributed: tau {a['kendall_tau']:.3f} "
                  f"WAPE {a['wape']:.3f} within20(volume) {a['within_20_volume']:.3f} top5 {a['top5_overlap']:.3f} "
                  f"[{time.time() - t1:.0f}s]", flush=True)
            del layer
        if fraction < 1.0 and args.split == "pairs":
            run["prediction"] = heldout_prediction(sample, rest, args.orders)
            for k in args.orders:
                q = run["prediction"][str(k)]
                print(f"[{args.dataset}] held-out pairs k={k:2d} next step: coverage {q['coverage']:.3f} accuracy "
                      f"{q['fixed_accuracy']:.3f} (back-off {q['backoff_accuracy']:.3f})", flush=True)
        if fraction < 1.0:
            b = run["naive_scaled_sample"]["through"]
            print(f"[{args.dataset}] fraction {fraction:g} scaled sample usage: tau {b['kendall_tau']:.3f} "
                  f"WAPE {b['wape']:.3f} within20(volume) {b['within_20_volume']:.3f} top5 {b['top5_overlap']:.3f}", flush=True)
        run["seconds"] = round(time.time() - t0, 1)
        runs.append(run)
        record = {"experiment": "sample_transfer", "dataset": args.dataset, "orders": args.orders,
                  "definition": ("order-k networks built from a random sample of the trips; the OD demand of the other "
                                 "trips routed over them (OD-weighted first-order betweenness); scored against the node "
                                 "usage of the other trips. fraction 1.0: networks and scores from all trips."),
                  "runs": runs, "seconds": round(time.time() - started, 1)}
        out.write_text(json.dumps(record, indent=1))
    print(f"wrote {out} in {round(time.time() - started, 1)} s")


if __name__ == "__main__":
    main()
