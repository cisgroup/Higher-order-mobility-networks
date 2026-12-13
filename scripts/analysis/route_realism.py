#!/usr/bin/env python3
"""Why probability-weighted routing loses to topology at order 1 and wins from order 2."""

from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from hon_ans.analysis import groundtruth as gt
from hon_ans.analysis.betweenness_fo import HOP_EPSILON, first_order_betweenness
from hon_ans.config import DEFAULT_RESULTS_DIR, load_dataset
from hon_ans.experiments.betweenness_od import observed_od
from hon_ans.hon.model import PathIndex, build_layer
from hon_ans.io.ngram import load_corpus


def gini(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    n, total = len(x), x.sum()
    if n == 0 or total == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * total))


def u_turns(seq) -> int:
    return sum(1 for i in range(len(seq) - 2) if seq[i] == seq[i + 2])


def route_stats(layer, weighted: bool, trips: list[np.ndarray]) -> dict:
    n = layer.n
    src, dst = (np.asarray(a) for a in layer.edge_index)
    if weighted:
        cost = -np.log(np.clip(layer.transition_probabilities(), 1e-300, 1.0)) + HOP_EPSILON
    else:
        cost = np.ones(layer.m)
    graph = csr_matrix((cost, (src, dst)), shape=(n, n))
    nodes = np.asarray(layer.nodes)
    first, last = nodes[:, 0], nodes[:, -1]
    starts_of: dict[int, np.ndarray] = {}
    for f in np.unique(first):
        starts_of[int(f)] = np.flatnonzero(first == f)
    ends_of: dict[int, np.ndarray] = {}
    for f in np.unique(last):
        ends_of[int(f)] = np.flatnonzero(last == f)

    ratios, jaccard, exact, turns, found = [], [], 0, [], 0
    for trip in trips:
        s, t = int(trip[0]), int(trip[-1])
        if s not in starts_of or t not in ends_of:
            continue
        dist, pred, origin = dijkstra(graph, indices=starts_of[s], min_only=True,
                                      return_predecessors=True)
        ends = ends_of[t]
        best = ends[np.argmin(dist[ends])]
        if not np.isfinite(dist[best]):
            continue
        chain = [best]
        while chain[-1] != origin[best] and pred[chain[-1]] >= 0:
            chain.append(pred[chain[-1]])
        chain.reverse()
        seq = list(nodes[chain[0]]) + [int(last[w]) for w in chain[1:]]
        found += 1
        obs = trip.tolist()
        ratios.append((len(seq) - 1) / max(len(obs) - 1, 1))
        a, b = set(seq), set(obs)
        jaccard.append(len(a & b) / len(a | b))
        exact += seq == obs
        turns.append(u_turns(seq))
    turns_arr = np.array(turns)
    return {
        "trips_routed": found,
        "hop_ratio_median": float(np.median(ratios)),
        "hop_ratio_mean": float(np.mean(ratios)),
        "jaccard_mean": float(np.mean(jaccard)),
        "exact_match_share": exact / found,
        "paths_with_u_turn_share": float(np.mean(turns_arr > 0)),
        "u_turns_per_path": float(turns_arr.mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--trips", type=int, default=2000)
    ap.add_argument("--orders", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--all-pairs-bc", action="store_true", help="also recompute all-pairs betweenness for the Gini")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    index = PathIndex.from_paths(load_corpus(load_dataset(args.dataset)).paths)
    paths = [index.tokens[index.offsets[i]:index.offsets[i + 1]] for i in range(index.n_paths)]
    observed_turns = np.array([u_turns(p.tolist()) for p in paths])
    eligible = [p for p in paths if len(p) >= 3 and p[0] != p[-1]]
    trips = random.Random(args.seed).sample(eligible, min(args.trips, len(eligible)))
    visits = gt.node_frequency(index, exclude_endpoints=False)
    od = observed_od(index)[:3]

    out = {"dataset": args.dataset, "n_trips_sampled": len(trips),
           "observed": {"paths_with_u_turn_share": float(np.mean(observed_turns > 0)),
                        "u_turns_per_path": float(observed_turns.mean()),
                        "visitation_gini": gini(visits)},
           "methods": {}}
    print(f"{args.dataset}: observed trips with a U-turn {out['observed']['paths_with_u_turn_share']:.4f}, "
          f"visitation Gini {out['observed']['visitation_gini']:.3f}", flush=True)
    for k in args.orders:
        layer = build_layer(index, k)
        for name, weighted in (("non_attributed", False), ("attributed", True)):
            t0 = time.perf_counter()
            r = route_stats(layer, weighted, trips)
            od_scores, _ = first_order_betweenness(layer, weighted, workers=args.workers, od_pairs=od)
            r["od_bc_gini"] = gini(od_scores)
            if args.all_pairs_bc:
                ap_scores, _ = first_order_betweenness(layer, weighted, workers=args.workers)
                r["all_pairs_bc_gini"] = gini(ap_scores)
            r["seconds"] = time.perf_counter() - t0
            out["methods"][f"k{k}_{name}"] = r
            print(f"  k={k} {name:14s} routed={r['trips_routed']:5d}  hop ratio med {r['hop_ratio_median']:.2f} "
                  f"mean {r['hop_ratio_mean']:.2f}  Jaccard {r['jaccard_mean']:.3f}  exact {r['exact_match_share']:.3f}  "
                  f"U-turn paths {r['paths_with_u_turn_share']:.3f}  OD-BC Gini {r['od_bc_gini']:.3f}"
                  + (f"  all-pairs Gini {r['all_pairs_bc_gini']:.3f}" if args.all_pairs_bc else "")
                  + f"  [{r['seconds']:.0f}s]", flush=True)
    (DEFAULT_RESULTS_DIR / args.dataset / "route_realism.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
