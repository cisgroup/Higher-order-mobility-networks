"""Optimal-order selection."""

from __future__ import annotations

from typing import Any

from hon_ans.hon.order import estimate_order_lrt, information_criteria, layer_growth
from hon_ans.provenance import timed
from hon_ans.runner import Workspace


def run(ws: Workspace, lrt_max_paths: int | None = None) -> dict[str, Any]:
    """
    Args:
        lrt_max_paths: the likelihood-ratio test goes through pathpyG, which
            holds the whole corpus as a tensor; above this many paths it is run
            on a reproducible subsample.  ``None`` (the default) tests the whole
            corpus.  A cap is not a neutral economy: the test's power grows
            with the number of observations, so a subsample selects a lower
            order (Jinan: 2 on 200,000 paths, 3 on all 1,073,319)."""
    cfg = ws.experiment
    timings: dict[str, float] = {}
    payload: dict[str, Any] = {"inputs": ws.describe_inputs()}

    with timed(timings, "layers_seconds"):
        layers = {k: ws.layer(k) for k in ws.orders}
    payload["layer_growth"] = layer_growth(layers)

    with timed(timings, "information_criteria_seconds"):
        payload["information_criteria"] = information_criteria(ws.index, cfg.max_order)

    corpus = ws.corpus
    paths = corpus.paths
    subsampled = False
    if lrt_max_paths is not None and len(paths) > lrt_max_paths:
        paths = corpus.subsample(lrt_max_paths, cfg.seed).paths
        subsampled = True

    try:
        with timed(timings, "likelihood_ratio_seconds"):
            lrt = estimate_order_lrt(paths, cfg.max_order, cfg.significance_threshold)
        lrt["subsampled"] = subsampled
        payload["likelihood_ratio"] = lrt
    except Exception as exc:
        payload["likelihood_ratio"] = {"error": f"{type(exc).__name__}: {exc}",
                                       "subsampled": subsampled}

    payload["timings"] = timings
    return payload
