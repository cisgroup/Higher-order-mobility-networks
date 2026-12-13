"""First-order betweenness from each order-k network (manuscript Eq. 7, Table 2)."""

from __future__ import annotations

import hashlib
import json
import os
import socket
from pathlib import Path
from typing import Any

import numpy as np

from hon_ans.analysis import groundtruth as gt
from hon_ans.analysis import metrics as mx
from hon_ans.analysis.betweenness_fo import first_order_betweenness
from hon_ans.config import DEFAULT_RESULTS_DIR
from hon_ans.provenance import timed
from hon_ans.runner import Workspace

VARIANTS = (("non_attributed", False), ("attributed", True))


def _default_workers() -> int:
    """Cores this process may use: on a cluster node, the job's allocation."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def _protocol(ws: Workspace) -> int | None:
    """Source count for every layer of this dataset; None means exact."""
    cfg = ws.experiment
    if cfg.bc_sources is not None:
        return cfg.bc_sources
    n_first_order = ws.index.n_nodes
    too_big = any(n_first_order * m > cfg.bc_fo_exact_max_work for _, m in ws.layer_sizes.values())
    return cfg.bc_fo_sources_large if too_big else None


def run(ws: Workspace) -> dict[str, Any]:
    cfg = ws.experiment
    ws.release_corpus()
    node_gt = gt.node_frequency(ws.index, exclude_endpoints=cfg.exclude_endpoints)
    n_sources = _protocol(ws)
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
                        layer, weighted, n_sources=n_sources, seed=cfg.seed, workers=workers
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
        "definition": "first-order betweenness from order-k shortest paths",
        "primary_projection": "first_order",
        "uniform_sources": n_sources,
        "layer_sizes": {str(k): {"n_nodes": n, "n_edges": m}
                        for k, (n, m) in ws.layer_sizes.items()},
        "per_order": per_order,
        "node_frequency_distribution": mx.distribution_export(node_gt),
    }


def _parse_shard(spec: str | None) -> tuple[int, int]:
    if not spec:
        raise ValueError("betweenness_fo_shard needs --bc-shard I/N")
    index, count = (int(x) for x in spec.split("/"))
    if not 0 <= index < count:
        raise ValueError(f"shard index must satisfy 0 <= I < N, got {spec!r}")
    return index, count


def shard_dir(ws: Workspace) -> Path:
    cfg = ws.experiment
    if cfg.bc_fo_shard_dir:
        return Path(os.path.expanduser(cfg.bc_fo_shard_dir))
    return DEFAULT_RESULTS_DIR / ws.dataset.name / "betweenness_fo_shards"


def _vocabulary_digest(ws: Workspace) -> str:
    """Fingerprint of the integer encoding, so shards from a different corpus
    (or a different encoding of it) can never be summed together."""
    h = hashlib.sha256()
    for token in ws.index.vocabulary:
        h.update(str(token).encode())
        h.update(b"\0")
    return h.hexdigest()


def run_shard(ws: Workspace) -> dict[str, Any]:
    """Raw first-order betweenness from every N-th origin, saved for merging."""
    cfg = ws.experiment
    if cfg.bc_sources is not None:
        raise ValueError("sharding is for exact betweenness; unset bc_sources")
    index, count = _parse_shard(cfg.bc_fo_shard)
    ws.release_corpus()
    workers = cfg.bc_workers or _default_workers()
    digest = _vocabulary_digest(ws)

    arrays: dict[str, np.ndarray] = {}
    per_order: dict[str, Any] = {}
    for k in ws.orders:
        layer = ws.layer(k)
        entry: dict[str, Any] = {"layer_nodes": layer.n, "layer_edges": layer.m}
        for variant, weighted in VARIANTS:
            timings: dict[str, float] = {}
            with timed(timings, "seconds"):
                scores, meta = first_order_betweenness(
                    layer, weighted, seed=cfg.seed, workers=workers, shard=(index, count)
                )
            arrays[f"k{k}_{variant}"] = scores
            entry[variant] = {**meta, "runtime_seconds": timings["seconds"]}
        per_order[str(k)] = entry
        ws.release_layer(k)

    payload = {
        "shard": [index, count],
        "host": socket.gethostname(),
        "workers": workers,
        "n_first_order": int(ws.index.n_nodes),
        "vocabulary_sha256": digest,
        "per_order": per_order,
    }
    out = shard_dir(ws)
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"shard_{index:04d}_of_{count:04d}"
    np.savez(f"{stem}.tmp.npz", **arrays)
    with open(f"{stem}.tmp.json", "w") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(f"{stem}.tmp.npz", f"{stem}.npz")
    os.replace(f"{stem}.tmp.json", f"{stem}.json")
    return {**payload, "shard_file": f"{stem}.npz"}


def merge(ws: Workspace) -> dict[str, Any]:
    """Sum all shards and score them exactly as :func:`run` scores its result."""
    cfg = ws.experiment
    src = shard_dir(ws)
    metas = [json.loads(p.read_text()) for p in sorted(src.glob("shard_*_of_*.json"))
             if ".tmp." not in p.name]
    if not metas:
        raise FileNotFoundError(f"no betweenness shards under {src}")
    counts = {m["shard"][1] for m in metas}
    if len(counts) != 1:
        raise ValueError(f"shards from different splits in {src}: N in {sorted(counts)}")
    count = counts.pop()
    present = {m["shard"][0] for m in metas}
    missing = sorted(set(range(count)) - present)
    if missing:
        raise ValueError(f"{len(missing)} of {count} shards missing in {src}: {missing[:20]}")

    ws.release_corpus()
    digest = _vocabulary_digest(ws)
    stale = [m["shard"][0] for m in metas if m["vocabulary_sha256"] != digest]
    if stale:
        raise ValueError(f"shards {stale[:20]} were computed on a different corpus encoding")
    node_gt = gt.node_frequency(ws.index, exclude_endpoints=cfg.exclude_endpoints)

    totals: dict[str, np.ndarray] = {}
    for m in metas:
        index = m["shard"][0]
        with np.load(src / f"shard_{index:04d}_of_{count:04d}.npz") as data:
            for key in data.files:
                totals[key] = totals[key] + data[key] if key in totals else data[key].copy()

    per_order: dict[str, Any] = {}
    for k in ws.orders:
        first = metas[0]["per_order"][str(k)]
        entry: dict[str, Any] = {"layer_nodes": first["layer_nodes"],
                                 "layer_edges": first["layer_edges"]}
        for variant, _ in VARIANTS:
            parts = [m["per_order"][str(k)][variant] for m in metas]
            n_sources = sum(p["n_sources"] for p in parts)
            n_total = parts[0]["n_sources_total"]
            if n_sources != n_total:
                raise ValueError(f"order {k} {variant}: shards cover {n_sources} of {n_total} origins")
            scores = totals[f"k{k}_{variant}"]
            meta = {key: value for key, value in parts[0].items()
                    if key not in {"shard", "n_sources", "workers", "runtime_seconds"}}
            entry[variant] = {
                **meta,
                "n_sources": n_sources,
                "exact": True,
                "shards": count,
                "workers": sorted({m["workers"] for m in metas}),
                "runtime_seconds": sum(p["runtime_seconds"] for p in parts),
                "runtime_seconds_longest_shard": max(p["runtime_seconds"] for p in parts),
                "first_order": mx.compare(scores, node_gt, bins=cfg.kl_bins),
                "score_distribution": mx.distribution_export(scores),
            }
        per_order[str(k)] = entry

    return {
        "inputs": ws.describe_inputs(),
        "definition": "first-order betweenness from order-k shortest paths",
        "primary_projection": "first_order",
        "uniform_sources": None,
        "layer_sizes": {str(k): {"n_nodes": n, "n_edges": m}
                        for k, (n, m) in ws.layer_sizes.items()},
        "per_order": per_order,
        "node_frequency_distribution": mx.distribution_export(node_gt),
        "sharded": {"count": count, "hosts": sorted({m["host"] for m in metas}),
                    "shard_dir": str(src)},
    }
