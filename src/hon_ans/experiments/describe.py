"""Dataset and network description: the per-dataset overview table."""

from __future__ import annotations

from typing import Any

from hon_ans.io.network import (
    graph_from_corpus,
    load_network_file,
    network_metrics,
    path_length_histogram,
)
from hon_ans.provenance import timed
from hon_ans.runner import Workspace


def run(ws: Workspace) -> dict[str, Any]:
    cfg = ws.experiment
    timings: dict[str, float] = {}

    with timed(timings, "load_seconds"):
        corpus = ws.corpus

    with timed(timings, "graph_seconds"):
        graph = graph_from_corpus(corpus)

    with timed(timings, "metrics_seconds"):
        metrics = network_metrics(
            graph,
            n_sources=cfg.describe_sources,
            exact_max_nodes=cfg.describe_exact_max_nodes,
            seed=cfg.seed,
        )

    payload = {
        "inputs": ws.describe_inputs(),
        "paths": corpus.summary(),
        "network": metrics,
        "path_length_histogram": path_length_histogram(corpus),
    }

    if ws.dataset.network_file and ws.dataset.network_format:
        try:
            with timed(timings, "full_network_seconds"):
                full = load_network_file(ws.dataset.network_file, ws.dataset.network_format)
                payload["network_full"] = network_metrics(
                    full,
                    n_sources=cfg.describe_sources,
                    exact_max_nodes=cfg.describe_exact_max_nodes,
                    seed=cfg.seed,
                )
                payload["network_full"]["coverage_nodes"] = (
                    metrics["n_nodes"] / full.number_of_nodes() if full.number_of_nodes() else None
                )
                payload["network_full"]["coverage_edges"] = (
                    metrics["n_edges"] / full.number_of_edges() if full.number_of_edges() else None
                )
        except Exception as exc:
            payload["network_full"] = {"error": f"{type(exc).__name__}: {exc}"}

    payload["timings"] = timings
    return payload
