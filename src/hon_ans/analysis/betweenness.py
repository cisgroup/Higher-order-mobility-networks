"""Higher-order betweenness centrality (Eq. 7 of the manuscript)."""

from __future__ import annotations

import gc
import multiprocessing as mp
import os
import random
from typing import Any

import numpy as np

from hon_ans import backends
from hon_ans.hon.model import HigherOrderNetwork

_WORKER_GRAPH = None
_WORKER_WEIGHT: str | None = None


class _Unset:
    """Sentinel: `None` already means "exact", so it cannot mean "not given"."""


_UNSET = _Unset()


def _sample_sources(n_nodes: int, n_sources: int | None, seed: int) -> list[int] | None:
    """``None`` means every source (exact); otherwise a reproducible sample."""
    if n_sources is None or n_sources >= n_nodes:
        return None
    rng = random.Random(seed)
    return rng.sample(range(n_nodes), n_sources)


def _resolve_sources(layer: HigherOrderNetwork, cfg) -> int | None:
    """How many sources this layer should use, honouring the work budget."""
    requested = cfg.bc_sources
    if requested is None and layer.n * layer.m > cfg.bc_exact_max_work:
        return cfg.bc_sources_large
    return requested


def _networkx_betweenness(
    layer: HigherOrderNetwork, weighted: bool, n_sources: int | None, seed: int
) -> np.ndarray:
    import networkx as nx

    g = layer.to_networkx(weight_mode="cost" if weighted else "none")
    scores = nx.betweenness_centrality(
        g,
        k=n_sources,
        normalized=True,
        weight="weight" if weighted else None,
        seed=seed,
    )
    out = np.zeros(layer.n, dtype=np.float64)
    for node, value in scores.items():
        out[node] = value
    return out


def _init_worker(graph, weight: str | None) -> None:
    global _WORKER_GRAPH, _WORKER_WEIGHT
    _WORKER_GRAPH = graph
    _WORKER_WEIGHT = weight
    gc.disable()


def _chunk_betweenness(sources: list) -> np.ndarray:
    """Accumulate the Brandes contribution of one chunk of source nodes."""
    from networkx.algorithms.centrality.betweenness import (
        _accumulate_basic,
        _single_source_dijkstra_path_basic,
        _single_source_shortest_path_basic,
    )

    graph = _WORKER_GRAPH
    partial = dict.fromkeys(graph, 0.0)
    for source in sources:
        if _WORKER_WEIGHT is None:
            S, P, sigma, _ = _single_source_shortest_path_basic(graph, source)
        else:
            S, P, sigma, _ = _single_source_dijkstra_path_basic(graph, source, _WORKER_WEIGHT)
        partial, _ = _accumulate_basic(partial, S, P, sigma, source)

    out = np.zeros(len(graph), dtype=np.float64)
    for node, value in partial.items():
        out[node] = value
    return out


def _cgroup_available_bytes() -> int | None:
    """Memory left under this process's cgroup limit, or None if unlimited."""
    try:
        with open("/proc/self/cgroup") as fh:
            lines = fh.read().splitlines()
    except OSError:
        return None
    for line in lines:
        _, controllers, path = line.split(":", 2)
        if controllers == "":
            base = os.path.join("/sys/fs/cgroup", path.lstrip("/"))
            limit_file, usage_file = "memory.max", "memory.current"
        elif "memory" in controllers.split(","):
            base = os.path.join("/sys/fs/cgroup/memory", path.lstrip("/"))
            limit_file, usage_file = "memory.limit_in_bytes", "memory.usage_in_bytes"
        else:
            continue
        try:
            with open(os.path.join(base, limit_file)) as fh:
                limit = fh.read().strip()
            with open(os.path.join(base, usage_file)) as fh:
                usage = int(fh.read().strip())
        except (OSError, ValueError):
            continue
        if limit == "max" or int(limit) >= 1 << 60:
            return None
        return max(int(limit) - usage, 0)
    return None


def _available_bytes() -> int:
    """Memory the kernel believes is available right now, within any cgroup limit."""
    available = 0
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    available = int(line.split()[1]) * 1024
                    break
    except OSError:
        pass
    limited = _cgroup_available_bytes()
    if limited is not None:
        available = min(available, limited) if available else limited
    return available


def _rss_bytes() -> int:
    """Resident set size of this process."""
    try:
        with open("/proc/self/statm") as fh:
            return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, IndexError, ValueError):
        return 0


def _memory_safe_workers(requested: int, per_worker_bytes: int) -> int:
    """Cap the worker count so the pool cannot exhaust memory."""
    available = _available_bytes()
    if available <= 0 or per_worker_bytes <= 0:
        return requested
    affordable = int(available * 0.6 / per_worker_bytes)
    return max(1, min(requested, affordable))


def _parallel_betweenness(
    layer: HigherOrderNetwork,
    weighted: bool,
    n_sources: int | None,
    seed: int,
    workers: int,
) -> np.ndarray:
    """Exact or sampled betweenness, parallelised over source nodes."""
    from networkx.algorithms.centrality.betweenness import _rescale

    graph = layer.to_networkx(weight_mode="cost" if weighted else "none")
    weight = "weight" if weighted else None
    workers = _memory_safe_workers(workers, max(_rss_bytes(), 1))

    nodes = list(graph)
    if n_sources is None or n_sources >= len(nodes):
        sources = nodes
        k_for_rescale = None
    else:
        sources = random.Random(seed).sample(nodes, n_sources)
        k_for_rescale = n_sources

    workers = max(1, min(workers, len(sources)))
    n_chunks = min(len(sources), workers * 2)
    chunks = [sources[i::n_chunks] for i in range(n_chunks)]
    chunks = [c for c in chunks if c]

    if workers == 1:
        _init_worker(graph, weight)
        partials = [_chunk_betweenness(chunk) for chunk in chunks]
    else:
        context = mp.get_context("fork")
        gc.collect()
        gc.freeze()
        try:
            with context.Pool(workers, initializer=_init_worker,
                              initargs=(graph, weight)) as pool:
                partials = pool.map(_chunk_betweenness, chunks)
        finally:
            gc.unfreeze()

    summed = np.sum(partials, axis=0)

    rescaled = _rescale(
        dict(enumerate(summed.tolist())),
        len(graph),
        normalized=True,
        directed=graph.is_directed(),
        k=k_for_rescale,
        endpoints=False,
    )

    out = np.zeros(layer.n, dtype=np.float64)
    for node, value in rescaled.items():
        out[node] = value
    return out, workers


def _cugraph_betweenness(
    layer: HigherOrderNetwork, n_sources: int | None, seed: int
) -> np.ndarray:
    import cudf
    import cugraph

    src, dst = layer.edge_index
    edges = cudf.DataFrame({"src": src.astype("int32"), "dst": dst.astype("int32")})
    g = cugraph.Graph(directed=True)
    g.from_cudf_edgelist(edges, source="src", destination="dst", renumber=True)

    result = cugraph.betweenness_centrality(
        g, k=n_sources, normalized=True, random_state=seed
    )
    out = np.zeros(layer.n, dtype=np.float64)
    vertices = result["vertex"].to_numpy()
    values = result["betweenness_centrality"].to_numpy()
    out[vertices] = values
    return out


def betweenness_centrality(
    layer: HigherOrderNetwork,
    weighted: bool,
    cfg,
    seed: int | None = None,
    n_sources: int | None | _Unset = _UNSET,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Betweenness of every higher-order node, plus how it was computed."""
    seed = cfg.seed if seed is None else seed
    if isinstance(n_sources, _Unset):
        n_sources = _resolve_sources(layer, cfg)
    backend = backends.select_bc_backend(cfg.bc_backend, weighted)

    workers = cfg.bc_workers or (os.cpu_count() or 1)

    if backend == "cugraph":
        scores = _cugraph_betweenness(layer, n_sources, seed)
    elif backend == "parallel":
        if layer.n > cfg.bc_max_layer_nodes_cpu:
            raise RuntimeError(
                f"order-{layer.order} layer has {layer.n:,} nodes, above the "
                f"CPU backend's limit of {cfg.bc_max_layer_nodes_cpu:,}."
            )
        scores, workers = _parallel_betweenness(layer, weighted, n_sources, seed, workers)
    else:
        if layer.n > cfg.bc_max_layer_nodes_cpu:
            raise RuntimeError(
                f"order-{layer.order} layer has {layer.n:,} nodes, above the "
                f"CPU backend's limit of {cfg.bc_max_layer_nodes_cpu:,}. Run this "
                "dataset on a GPU node (cuGraph builds from the edge arrays "
                "directly), raise bc_max_layer_nodes_cpu, or cap the corpus with "
                "max_paths."
            )
        scores = _networkx_betweenness(layer, weighted, n_sources, seed)

    meta = {
        "backend": backend,
        "workers": workers if backend == "parallel" else 1,
        "weighted": weighted,
        "weight_mode": "cost" if weighted else "none",
        "n_sources": n_sources if n_sources is not None else layer.n,
        "exact": n_sources is None,
        "work": layer.n * layer.m,
        "seed": seed,
        "layer_nodes": layer.n,
        "layer_edges": layer.m,
    }
    return scores, meta
