"""OD-weighted first-order betweenness from each order-k network."""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from hon_ans.analysis import groundtruth as gt
from hon_ans.analysis import metrics as mx
from hon_ans.analysis.betweenness_fo import first_order_betweenness
from hon_ans.provenance import timed
from hon_ans.runner import Workspace

VARIANTS = (("non_attributed", False), ("attributed", True))


def observed_od(index) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Trips per (origin, destination) in first-order codes, and the round trips left out."""
    origins = index.tokens[index.offsets[:-1]]
    destinations = index.tokens[index.offsets[1:] - 1]
    round_trips = int(np.count_nonzero(origins == destinations))
    keep = origins != destinations
    pairs, counts = np.unique(np.stack([origins[keep], destinations[keep]], axis=1),
                              axis=0, return_counts=True)
    return pairs[:, 0].astype(np.int64), pairs[:, 1].astype(np.int64), counts.astype(float), round_trips


def _default_workers() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def run(ws: Workspace) -> dict[str, Any]:
    cfg = ws.experiment
    ws.release_corpus()
    node_gt = gt.node_frequency(ws.index, exclude_endpoints=cfg.exclude_endpoints)
    origins, destinations, trips, round_trips = observed_od(ws.index)
    od = (origins, destinations, trips)
    workers = cfg.bc_workers or _default_workers()

    per_order: dict[str, Any] = {}
    for k in ws.orders:
        layer = ws.layer(k)
        entry: dict[str, Any] = {"layer_nodes": layer.n, "layer_edges": layer.m}
        for variant, weighted in VARIANTS:
            timings: dict[str, float] = {}
            try:
                with timed(timings, "seconds"):
                    scores, meta = first_order_betweenness(
                        layer, weighted, seed=cfg.seed, workers=workers, od_pairs=od
                    )
            except Exception as exc:
                entry[variant] = {"error": f"{type(exc).__name__}: {exc}"}
                continue
            entry[variant] = {
                **meta,
                "runtime_seconds": timings["seconds"],
                "first_order": mx.compare(scores, node_gt, bins=cfg.kl_bins),
                "score_distribution": mx.distribution_export(scores),
            }
        per_order[str(k)] = entry
        ws.release_layer(k)

    return {
        "inputs": ws.describe_inputs(),
        "definition": "OD-weighted first-order betweenness from order-k shortest paths",
        "primary_projection": "first_order",
        "od": {
            "n_trips": float(trips.sum()),
            "n_pairs": int(len(trips)),
            "n_origins": int(len(np.unique(origins))),
            "round_trips_excluded": round_trips,
        },
        "layer_sizes": {str(k): {"n_nodes": n, "n_edges": m}
                        for k, (n, m) in ws.layer_sizes.items()},
        "per_order": per_order,
        "node_frequency_distribution": mx.distribution_export(node_gt),
    }
