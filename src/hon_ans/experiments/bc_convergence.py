"""How many sampled sources betweenness centrality actually needs."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import kendalltau

from hon_ans.analysis import groundtruth as gt
from hon_ans.analysis import metrics as mx
from hon_ans.analysis.betweenness import betweenness_centrality
from hon_ans.provenance import timed
from hon_ans.runner import Workspace


def run(ws: Workspace, order: int | None = None) -> dict[str, Any]:
    """
    Args:
        order: which layer to test.  Defaults to the middle of the configured
            range, which is where the manuscript's optimal order falls and
            where the layer is large enough for sampling to matter."""
    cfg = ws.experiment
    order = order or max(1, (cfg.max_order + 1) // 2)
    layer = ws.layer(order)
    ground_truth = gt.kgram_frequency(layer, exclude_endpoints=cfg.exclude_endpoints)

    ladder = [int(x) for x in str(cfg.bc_convergence_sources).split(",") if x.strip()]
    ladder = sorted({n for n in ladder if n < layer.n})
    exact_affordable = layer.n * layer.m <= cfg.bc_exact_max_work
    if exact_affordable:
        ladder.append(None)

    rungs: list[dict[str, Any]] = []
    previous: np.ndarray | None = None
    for n_sources in ladder:
        timings: dict[str, float] = {}
        with timed(timings, "seconds"):
            scores, meta = betweenness_centrality(
                layer, weighted=True, cfg=cfg, n_sources=n_sources
            )
        rung = {
            "n_sources": meta["n_sources"],
            "exact": meta["exact"],
            "runtime_seconds": timings["seconds"],
            "vs_ground_truth": mx.compare(scores, ground_truth, bins=cfg.kl_bins),
        }
        if previous is not None:
            tau, _ = kendalltau(previous, scores)
            rung["tau_vs_previous_rung"] = float(tau) if tau == tau else float("nan")
        rungs.append(rung)
        previous = scores

    return {
        "inputs": ws.describe_inputs(),
        "order": order,
        "layer_nodes": layer.n,
        "layer_edges": layer.m,
        "exact_reference_available": exact_affordable,
        "rungs": rungs,
    }
