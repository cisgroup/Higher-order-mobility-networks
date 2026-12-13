#!/usr/bin/env python3
"""Counterfactual demand: route one day's demand on another day's network."""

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
from hon_ans.runner import Workspace

VARIANTS = (("non_attributed", False), ("attributed", True))


def code_map(source_vocabulary: np.ndarray, target_vocabulary: np.ndarray) -> np.ndarray:
    """For every source code, the target code of the same node id, or -1."""
    position = {node: i for i, node in enumerate(target_vocabulary.tolist())}
    return np.array([position.get(node, -1) for node in source_vocabulary.tolist()], dtype=np.int64)


def onto(values: np.ndarray, target_of_source: np.ndarray, n_target: int) -> np.ndarray:
    """Scores indexed by source code, rewritten onto the target nodes (0 where absent)."""
    out = np.zeros(n_target, dtype=np.float64)
    keep = target_of_source >= 0
    out[target_of_source[keep]] = values[keep]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--network", required=True, help="corpus whose order-k networks route the trips")
    ap.add_argument("--demand", required=True, help="corpus whose OD demand is routed and whose visitation scores it")
    ap.add_argument("--max-order", type=int, default=10)
    ap.add_argument("--min-order", type=int, default=1)
    ap.add_argument("--workers", type=int, default=None, help="betweenness processes (default: every core)")
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = ap.parse_args()

    cfg = load_experiment()
    workers = args.workers or len(os.sched_getaffinity(0))
    started = time.time()

    net = Workspace(load_dataset(args.network), cfg)
    dem = Workspace(load_dataset(args.demand), cfg)
    net_index, dem_index = net.index, dem.index
    exclude = net.experiment.exclude_endpoints

    truth = gt.node_frequency(dem_index, exclude_endpoints=exclude)
    n_dem = dem_index.n_nodes
    dem_to_net = code_map(dem_index.vocabulary, net_index.vocabulary)
    net_to_dem = code_map(net_index.vocabulary, dem_index.vocabulary)

    o, d, c, round_trips = observed_od(dem_index)
    o_net, d_net = dem_to_net[o], dem_to_net[d]
    routable = (o_net >= 0) & (d_net >= 0)
    swap_od = (o_net[routable], d_net[routable], c[routable])
    static_od = observed_od(net_index)[:3]

    persistence = onto(gt.node_frequency(net_index, exclude_endpoints=exclude), net_to_dem, n_dem)

    print(f"[{args.network} -> {args.demand}] demand trips {c.sum():,.0f}, "
          f"{routable.mean():.1%} of pairs and {c[routable].sum() / c.sum():.1%} of trips have both "
          f"ends in the network corpus; {np.count_nonzero(dem_to_net >= 0):,} of {n_dem:,} demand nodes "
          f"observed there", flush=True)

    per_order: dict[str, Any] = {}
    for k in range(args.min_order, args.max_order + 1):
        t0 = time.time()
        layer = net.layer(k)
        entry: dict[str, Any] = {"layer_nodes": layer.n, "layer_edges": layer.m}
        for variant, weighted in VARIANTS:
            row: dict[str, Any] = {}
            for name, od in (("swap", swap_od), ("static", static_od)):
                scores, meta = first_order_betweenness(layer, weighted, seed=cfg.seed, workers=workers,
                                                       od_pairs=od)
                pred = onto(scores, net_to_dem, n_dem)
                row[name] = {**{key: meta[key] for key in ("n_od_pairs", "n_trips") if key in meta},
                             "routed_mass": float(scores.sum()),
                             "first_order": mx.compare(pred, truth, bins=cfg.kl_bins)}
            entry[variant] = row
        per_order[str(k)] = entry
        net.release_layer(k)
        tau = {v: (entry[v]["swap"]["first_order"]["kendall_tau"], entry[v]["static"]["first_order"]["kendall_tau"])
               for v, _ in VARIANTS}
        print(f"  k={k:2d}  tau swap/static  non-attr {tau['non_attributed'][0]:.3f}/{tau['non_attributed'][1]:.3f}"
              f"  attr {tau['attributed'][0]:.3f}/{tau['attributed'][1]:.3f}  [{time.time() - t0:.0f}s]", flush=True)

    in_sample = None
    path = args.results_dir / args.demand / "betweenness_od.json"
    if path.exists():
        r = json.loads(path.read_text())["results"]["per_order"]
        in_sample = {k: {v: r[k][v]["first_order"] for v, _ in VARIANTS if v in r[k]}
                     for k in r if args.min_order <= int(k) <= args.max_order}

    record = {
        "experiment": "demand_swap",
        "network": args.network,
        "demand": args.demand,
        "definition": ("OD-weighted first-order betweenness of the network corpus's order-k networks "
                       "with the demand corpus's OD demand, scored against the demand corpus's node visitation"),
        "demand_summary": {
            "trips": float(c.sum()), "pairs": int(len(c)), "round_trips_excluded": round_trips,
            "pairs_with_both_ends_in_network": int(routable.sum()),
            "trips_with_both_ends_in_network": float(c[routable].sum()),
            "demand_nodes": int(n_dem),
            "demand_nodes_observed_in_network": int(np.count_nonzero(dem_to_net >= 0)),
            "network_nodes": int(net_index.n_nodes),
        },
        "persistence": mx.compare(persistence, truth, bins=cfg.kl_bins),
        "per_order": per_order,
        "in_sample": in_sample,
        "seconds": round(time.time() - started, 1),
    }
    out = args.results_dir / args.demand / f"demand_swap_from_{args.network}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1))
    p = record["persistence"]
    print(f"persistence tau {p['kendall_tau']:.3f} KL {p['kl_divergence']:.3f}")
    print(f"wrote {out} in {record['seconds']} s")


if __name__ == "__main__":
    main()
