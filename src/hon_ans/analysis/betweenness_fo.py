"""First-order betweenness centrality from higher-order shortest paths (Eq. 7)."""

from __future__ import annotations

import gc
import heapq
import multiprocessing as mp
import os
import random
from collections import deque
from typing import Any

import numpy as np

from dataclasses import replace

from hon_ans.analysis.betweenness import _memory_safe_workers, _rss_bytes
from hon_ans.hon.model import HigherOrderNetwork, build_layer

HOP_EPSILON = 1e-9

_W: dict[str, Any] = {}


def _build_state(layer: HigherOrderNetwork, weighted: bool) -> dict[str, Any]:
    """Plain-Python adjacency and lookup tables shared by every sweep."""
    n, k = layer.n, layer.order
    src, dst = layer.edge_index
    if weighted:
        probs = np.clip(layer.transition_probabilities(), 1e-300, 1.0)
        costs = (-np.log(probs) + HOP_EPSILON).tolist()
    else:
        costs = [1.0] * layer.m

    out_adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    in_adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for u, v, c in zip(src.tolist(), dst.tolist(), costs):
        out_adj[u].append((v, c))
        in_adj[v].append((u, c))

    nodes = layer.nodes
    starts_of: dict[int, list[int]] = {}
    for w, first in enumerate(nodes[:, 0].tolist()):
        starts_of.setdefault(first, []).append(w)
    ends_of: dict[int, list[int]] = {}
    for w, final in enumerate(nodes[:, -1].tolist()):
        ends_of.setdefault(final, []).append(w)

    return {
        "n": n,
        "k": k,
        "weighted": weighted,
        "out_adj": out_adj,
        "in_adj": in_adj,
        "last": nodes[:, -1].tolist(),
        "inner": nodes[:, 1:-1].tolist() if k > 2 else [[] for _ in range(n)],
        "starts_of": starts_of,
        "ends_of": ends_of,
        "n_first_order": layer.index.n_nodes,
    }


def _sweep(s: int, st: dict[str, Any], fo: np.ndarray) -> None:
    self_pairs = st["include_self_pairs"]
    """Add source ``s``'s contribution to the first-order scores ``fo``."""
    starts = st["starts_of"].get(s)
    if not starts:
        return
    od = st.get("od_weights")
    weight_of = od.get(s) if od is not None else None
    if od is not None and not weight_of:
        return
    n = st["n"]
    out_adj, in_adj, last, inner = st["out_adj"], st["in_adj"], st["last"], st["inner"]
    inf = float("inf")
    dist = [inf] * n
    sigma = [0.0] * n
    order: list[int] = []

    if st["weighted"]:
        done = [False] * n
        heap: list[tuple[float, int]] = []
        for w in starts:
            dist[w] = 0.0
            sigma[w] = 1.0
            heap.append((0.0, w))
        heapq.heapify(heap)
        while heap:
            dv, v = heapq.heappop(heap)
            if done[v] or dv > dist[v]:
                continue
            done[v] = True
            order.append(v)
            sv = sigma[v]
            for x, c in out_adj[v]:
                nd = dv + c
                dx = dist[x]
                if nd < dx:
                    dist[x] = nd
                    sigma[x] = sv
                    heapq.heappush(heap, (nd, x))
                elif nd == dx and not done[x]:
                    sigma[x] += sv
    else:
        queue = deque()
        for w in starts:
            dist[w] = 0.0
            sigma[w] = 1.0
            queue.append(w)
        while queue:
            v = queue.popleft()
            order.append(v)
            nd = dist[v] + 1.0
            sv = sigma[v]
            for x, _ in out_adj[v]:
                if dist[x] == inf:
                    dist[x] = nd
                    queue.append(x)
                if dist[x] == nd:
                    sigma[x] += sv

    best: dict[int, list[float]] = {}
    for w in order:
        t = last[w]
        if t == s and not self_pairs:
            continue
        entry = best.get(t)
        if entry is None or dist[w] < entry[0]:
            best[t] = [dist[w], sigma[w]]
        elif dist[w] == entry[0]:
            entry[1] += sigma[w]

    def tau(w: int) -> float:
        t = last[w]
        if t == s and t not in best:
            return 0.0
        n_st = 1.0 if weight_of is None else weight_of.get(t, 0.0)
        if n_st == 0.0:
            return 0.0
        entry = best[t]
        return n_st * sigma[w] / entry[1] if dist[w] == entry[0] else 0.0

    delta = [0.0] * n
    taus = {}
    for w in reversed(order):
        tw = tau(w)
        taus[w] = tw
        carry = tw + delta[w]
        if carry == 0.0:
            continue
        coeff = carry / sigma[w]
        dw = dist[w]
        for v, c in in_adj[w]:
            dv = dist[v]
            if dv != inf and dv + c == dw:
                delta[v] += sigma[v] * coeff

    revisits: list[tuple[int, int]] = []
    for w in order:
        d = delta[w]
        tw = taus[w]
        if d == 0.0 and tw == 0.0:
            continue
        lw = last[w]
        if d and lw != s:
            fo[lw] += d
        if dist[w] == 0.0:
            for c in inner[w]:
                if c == s:
                    continue
                fo[c] += d + (tw if c != lw else 0.0)
                if d and c in best and not (lw == c and dist[w] == best[c][0]):
                    revisits.append((w, c))

    if revisits:
        for c in {c for _, c in revisits}:
            lam = _paths_to_endpoints(st["ends_of"][c], best[c][0], dist, in_adj, inf)
            sigma_c = best[c][1]
            n_sc = 1.0 if weight_of is None else weight_of.get(c, 0.0)
            for w, cc in revisits:
                if cc == c:
                    fo[c] -= n_sc * lam.get(w, 0.0) / sigma_c


def _paths_to_endpoints(ends, d_t, dist, in_adj, inf) -> dict[int, float]:
    """Number of shortest-path DAG paths from each ancestor to t's tight endpoints."""
    lam: dict[int, float] = {}
    heap: list[tuple[float, int]] = []
    for w in ends:
        if dist[w] == d_t:
            lam[w] = 1.0
            heap.append((-d_t, w))
    heapq.heapify(heap)
    seen = set(lam)
    while heap:
        neg_dw, w = heapq.heappop(heap)
        dw = -neg_dw
        lw_count = lam[w]
        for v, c in in_adj[w]:
            dv = dist[v]
            if dv != inf and dv + c == dw:
                lam[v] = lam.get(v, 0.0) + lw_count
                if v not in seen:
                    seen.add(v)
                    heapq.heappush(heap, (-dv, v))
    return lam


def _init_worker(state: dict[str, Any]) -> None:
    _W["state"] = state
    gc.disable()


def _chunk(sources: list[int]) -> np.ndarray:
    st = _W["state"]
    fo = np.zeros(st["n_first_order"], dtype=np.float64)
    for s in sources:
        _sweep(s, st, fo)
    return fo


def _init_worker_numba(arrays: dict[str, Any], self_pairs: bool, od=None) -> None:
    _W["arrays"] = arrays
    _W["self_pairs"] = self_pairs
    _W["od"] = od
    gc.disable()


def _chunk_numba(sources: list[int]) -> np.ndarray:
    from hon_ans.analysis import _bc_fo_numba as nb

    return nb.run_chunk(np.asarray(sources, dtype=np.int64), _W["arrays"], _W["self_pairs"], _W.get("od"))


def _numba_available() -> bool:
    try:
        import numba  # noqa: F401
    except ImportError:
        return False
    return True


def first_order_betweenness(
    layer: HigherOrderNetwork,
    weighted: bool,
    n_sources: int | None = None,
    seed: int = 42,
    workers: int = 1,
    include_self_pairs: bool = False,
    shard: tuple[int, int] | None = None,
    engine: str = "auto",
    od_pairs: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Betweenness of every first-order node from order-k shortest paths."""
    if engine == "auto":
        engine = "numba" if _numba_available() else "python"
    if engine == "numba":
        from hon_ans.analysis import _bc_fo_numba as nb

        arrays = nb.build_arrays(layer, weighted, HOP_EPSILON)
        sources_all = arrays["sources_all"].tolist()
        n_first_order = arrays["n_first_order"]
        od = nb.od_csr(*od_pairs, n_first_order) if od_pairs is not None else None
    elif engine == "python":
        state = _build_state(layer, weighted)
        state["include_self_pairs"] = include_self_pairs
        sources_all = sorted(state["starts_of"])
        n_first_order = state["n_first_order"]
        if od_pairs is not None:
            weights: dict[int, dict[int, float]] = {}
            for o, d, c in zip(*(np.asarray(a).tolist() for a in od_pairs)):
                weights.setdefault(o, {})[d] = weights.get(o, {}).get(d, 0.0) + float(c)
            state["od_weights"] = weights
    else:
        raise ValueError(f"unknown engine {engine!r}; use 'auto', 'numba' or 'python'")
    if od_pairs is not None:
        origins = set(np.asarray(od_pairs[0]).tolist())
        sources_all = [s for s in sources_all if s in origins]
    if shard is not None:
        if n_sources is not None:
            raise ValueError("sampling and sharding are mutually exclusive")
        index, count = shard
        sources = sources_all[index::count]
        scale = 1.0
    elif n_sources is None or n_sources >= len(sources_all):
        sources = sources_all
        scale = 1.0
    else:
        sources = random.Random(seed).sample(sources_all, n_sources)
        scale = len(sources_all) / n_sources

    workers = max(1, min(workers, len(sources)))
    workers = _memory_safe_workers(workers, max(_rss_bytes(), 1))
    n_chunks = min(len(sources), workers * (8 if engine == "numba" else 2))
    chunks = [c for c in (sources[i::n_chunks] for i in range(n_chunks)) if c]

    if engine == "numba":
        init, initargs, work = _init_worker_numba, (arrays, include_self_pairs, od), _chunk_numba
        nb.run_chunk(np.empty(0, dtype=np.int64), arrays, include_self_pairs, od)
    else:
        init, initargs, work = _init_worker, (state,), _chunk

    if workers == 1:
        init(*initargs)
        try:
            partials = [work(c) for c in chunks]
        finally:
            gc.enable()
    else:
        gc.collect()
        gc.freeze()
        try:
            with mp.get_context("fork").Pool(workers, initializer=init, initargs=initargs) as pool:
                partials = pool.map(work, chunks)
        finally:
            gc.unfreeze()

    scores = np.sum(partials, axis=0) * scale if partials else np.zeros(n_first_order)
    meta = {
        "definition": "first-order betweenness from order-k shortest paths (Eq. 7)",
        "weighted": weighted,
        "n_sources": len(sources),
        "n_sources_total": len(sources_all),
        "exact": len(sources) == len(sources_all),
        "shard": list(shard) if shard is not None else None,
        "seed": seed,
        "workers": workers,
        "layer_nodes": layer.n,
        "layer_edges": layer.m,
        "hop_epsilon": HOP_EPSILON if weighted else 0.0,
        "include_self_pairs": include_self_pairs,
        "engine": engine,
        "od_weighted": od_pairs is not None,
    }
    if od_pairs is not None:
        meta["n_od_pairs"] = int(len(od_pairs[0]))
        meta["n_trips"] = float(np.sum(od_pairs[2]))
    return scores, meta


def with_topological_nodes(layer: HigherOrderNetwork) -> HigherOrderNetwork:
    """The layer with pathpy 2's node set: every k-gram the topology allows."""
    k = layer.order
    first = build_layer(layer.index, 1)
    successors: dict[int, list[int]] = {}
    for a, b in zip(*first.edge_index.tolist()):
        successors.setdefault(int(first.nodes[a, 0]), []).append(int(first.nodes[b, 0]))
    grams = [[v] for v in first.nodes[:, 0].tolist()]
    for _ in range(k - 1):
        grams = [g + [c] for g in grams for c in successors.get(g[-1], [])]
    have = {tuple(row) for row in layer.nodes.tolist()}
    extra = np.array([g for g in grams if tuple(g) not in have], dtype=np.int32).reshape(-1, k)
    return replace(
        layer,
        nodes=np.vstack([layer.nodes, extra]),
        node_count=np.concatenate([layer.node_count, np.zeros(len(extra))]),
    )
