"""Higher-order PageRank across orders (manuscript Table 3)."""

from __future__ import annotations

from typing import Any

from hon_ans.analysis import groundtruth as gt
from hon_ans.analysis import metrics as mx
from hon_ans.analysis.pagerank import pagerank
from hon_ans.provenance import timed
from hon_ans.runner import Workspace


def run(ws: Workspace) -> dict[str, Any]:
    cfg = ws.experiment
    node_gt = gt.node_frequency(ws.index, exclude_endpoints=cfg.exclude_endpoints)

    per_order: dict[str, Any] = {}
    for k in ws.orders:
        layer = ws.layer(k)
        kgram_gt = gt.kgram_frequency(layer, exclude_endpoints=cfg.exclude_endpoints)
        entry: dict[str, Any] = {"layer_nodes": layer.n, "layer_edges": layer.m}

        for variant, weighted in (("non_attributed", False), ("attributed", True)):
            timings: dict[str, float] = {}
            try:
                with timed(timings, "seconds"):
                    scores, meta = pagerank(layer, weighted, cfg)
            except Exception as exc:
                entry[variant] = {"error": f"{type(exc).__name__}: {exc}"}
                continue

            projected = gt.project_to_first_order(layer, scores, ws.index.n_nodes)
            entry[variant] = {
                **meta,
                "runtime_seconds": timings["seconds"],
                "same_order": mx.compare(scores, kgram_gt, bins=cfg.kl_bins),
                "first_order": mx.compare(projected, node_gt, bins=cfg.kl_bins),
                "score_distribution": mx.distribution_export(projected),
            }

        per_order[str(k)] = entry
        ws.release_layer(k)

    return {
        "inputs": ws.describe_inputs(),
        "primary_projection": cfg.pagerank_projection,
        "per_order": per_order,
        "node_frequency_distribution": mx.distribution_export(node_gt),
    }
