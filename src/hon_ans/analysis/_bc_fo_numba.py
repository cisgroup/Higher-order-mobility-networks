"""Compiled sweep for first-order betweenness (see :mod:`.betweenness_fo`)."""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit

INF = np.inf


def build_arrays(layer: Any, weighted: bool, hop_epsilon: float) -> dict[str, Any]:
    """Flat CSR arrays holding what ``betweenness_fo._build_state`` holds."""
    n, k = layer.n, layer.order
    src, dst = (np.asarray(a, dtype=np.int64) for a in layer.edge_index)
    if weighted:
        probs = np.clip(layer.transition_probabilities(), 1e-300, 1.0)
        costs = -np.log(probs) + hop_epsilon
    else:
        costs = np.ones(layer.m, dtype=np.float64)
    costs = np.asarray(costs, dtype=np.float64)

    def csr(keys: np.ndarray, vals: np.ndarray, extra: np.ndarray | None, size: int):
        perm = np.argsort(keys, kind="stable")
        ptr = np.zeros(size + 1, dtype=np.int64)
        np.cumsum(np.bincount(keys, minlength=size), out=ptr[1:])
        return ptr, vals[perm].astype(np.int64), (extra[perm] if extra is not None else None)

    out_ptr, out_idx, out_cost = csr(src, dst, costs, n)
    in_ptr, in_idx, in_cost = csr(dst, src, costs, n)

    nodes = np.asarray(layer.nodes, dtype=np.int64)
    n_first_order = int(layer.index.n_nodes)
    w_ids = np.arange(n, dtype=np.int64)
    starts_ptr, starts_idx, _ = csr(nodes[:, 0], w_ids, None, n_first_order)
    ends_ptr, ends_idx, _ = csr(nodes[:, -1], w_ids, None, n_first_order)
    inner = nodes[:, 1:-1] if k > 2 else np.zeros((n, 0), dtype=np.int64)

    return {
        "n": n,
        "n_first_order": n_first_order,
        "weighted": weighted,
        "out_ptr": out_ptr, "out_idx": out_idx, "out_cost": out_cost,
        "in_ptr": in_ptr, "in_idx": in_idx, "in_cost": in_cost,
        "last": np.ascontiguousarray(nodes[:, -1]),
        "inner": np.ascontiguousarray(inner),
        "starts_ptr": starts_ptr, "starts_idx": starts_idx,
        "ends_ptr": ends_ptr, "ends_idx": ends_idx,
        "sources_all": np.flatnonzero(np.diff(starts_ptr) > 0).astype(np.int64),
    }


@njit(cache=True, inline="always")
def _less(d1, n1, d2, n2):
    return d1 < d2 or (d1 == d2 and n1 < n2)


@njit(cache=True)
def _push(hd, hn, size, d, node):
    i = size
    hd[i] = d
    hn[i] = node
    while i > 0:
        parent = (i - 1) >> 1
        if _less(hd[i], hn[i], hd[parent], hn[parent]):
            hd[i], hd[parent] = hd[parent], hd[i]
            hn[i], hn[parent] = hn[parent], hn[i]
            i = parent
        else:
            break
    return size + 1


@njit(cache=True)
def _pop(hd, hn, size):
    d, node = hd[0], hn[0]
    size -= 1
    if size > 0:
        hd[0] = hd[size]
        hn[0] = hn[size]
        i = 0
        while True:
            left = 2 * i + 1
            if left >= size:
                break
            child = left
            right = left + 1
            if right < size and _less(hd[right], hn[right], hd[left], hn[left]):
                child = right
            if _less(hd[child], hn[child], hd[i], hn[i]):
                hd[i], hd[child] = hd[child], hd[i]
                hn[i], hn[child] = hn[child], hn[i]
                i = child
            else:
                break
    return d, node, size


@njit(cache=True)
def chunk(
    sources, weighted, self_pairs, n, n_first_order,
    out_ptr, out_idx, out_cost, in_ptr, in_idx, in_cost,
    last, inner, starts_ptr, starts_idx, ends_ptr, ends_idx,
    od, w_ptr, w_idx, w_val,
):
    """First-order scores summed over ``sources``; one sweep per source."""
    fo = np.zeros(n_first_order, dtype=np.float64)
    wt = np.zeros(n_first_order if od else 1)
    width = inner.shape[1]
    n_edges = out_idx.shape[0]

    dist = np.full(n, INF)
    sigma = np.zeros(n)
    delta = np.zeros(n)
    taus = np.zeros(n)
    done = np.zeros(n, dtype=np.bool_)
    order = np.empty(n, dtype=np.int64)
    queue = np.empty(n, dtype=np.int64)
    hd = np.empty(n_edges + n + 1)
    hn = np.empty(n_edges + n + 1, dtype=np.int64)
    best_d = np.full(n_first_order, INF)
    best_s = np.zeros(n_first_order)
    lam = np.zeros(n)
    seen = np.zeros(n, dtype=np.bool_)
    lam_touched = np.empty(n, dtype=np.int64)
    c_done = np.zeros(n_first_order, dtype=np.bool_)

    for s in sources:
        s0, s1 = starts_ptr[s], starts_ptr[s + 1]
        if s0 == s1:
            continue
        q0, q1 = 0, 0
        if od:
            q0, q1 = w_ptr[s], w_ptr[s + 1]
            if q0 == q1:
                continue
            for j in range(q0, q1):
                wt[w_idx[j]] = w_val[j]
        n_order = 0

        if weighted:
            size = 0
            for j in range(s0, s1):
                w = starts_idx[j]
                dist[w] = 0.0
                sigma[w] = 1.0
                size = _push(hd, hn, size, 0.0, w)
            while size > 0:
                dv, v, size = _pop(hd, hn, size)
                if done[v] or dv > dist[v]:
                    continue
                done[v] = True
                order[n_order] = v
                n_order += 1
                sv = sigma[v]
                for e in range(out_ptr[v], out_ptr[v + 1]):
                    x = out_idx[e]
                    nd = dv + out_cost[e]
                    dx = dist[x]
                    if nd < dx:
                        dist[x] = nd
                        sigma[x] = sv
                        size = _push(hd, hn, size, nd, x)
                    elif nd == dx and not done[x]:
                        sigma[x] += sv
        else:
            head = 0
            tail = 0
            for j in range(s0, s1):
                w = starts_idx[j]
                dist[w] = 0.0
                sigma[w] = 1.0
                queue[tail] = w
                tail += 1
            while head < tail:
                v = queue[head]
                head += 1
                order[n_order] = v
                n_order += 1
                nd = dist[v] + 1.0
                sv = sigma[v]
                for e in range(out_ptr[v], out_ptr[v + 1]):
                    x = out_idx[e]
                    if dist[x] == INF:
                        dist[x] = nd
                        queue[tail] = x
                        tail += 1
                    if dist[x] == nd:
                        sigma[x] += sv

        for i in range(n_order):
            w = order[i]
            t = last[w]
            if t == s and not self_pairs:
                continue
            if dist[w] < best_d[t]:
                best_d[t] = dist[w]
                best_s[t] = sigma[w]
            elif dist[w] == best_d[t]:
                best_s[t] += sigma[w]

        for i in range(n_order - 1, -1, -1):
            w = order[i]
            t = last[w]
            if t == s and best_d[t] == INF:
                tw = 0.0
            elif dist[w] == best_d[t]:
                tw = (wt[t] * sigma[w]) / best_s[t] if od else sigma[w] / best_s[t]
            else:
                tw = 0.0
            taus[w] = tw
            carry = tw + delta[w]
            if carry == 0.0:
                continue
            coeff = carry / sigma[w]
            dw = dist[w]
            for e in range(in_ptr[w], in_ptr[w + 1]):
                v = in_idx[e]
                dvv = dist[v]
                if dvv != INF and dvv + in_cost[e] == dw:
                    delta[v] += sigma[v] * coeff

        rv_w = np.empty((s1 - s0) * width, dtype=np.int64)
        rv_c = np.empty((s1 - s0) * width, dtype=np.int64)
        n_rv = 0
        for i in range(n_order):
            w = order[i]
            d = delta[w]
            tw = taus[w]
            if d == 0.0 and tw == 0.0:
                continue
            lw = last[w]
            if d != 0.0 and lw != s:
                fo[lw] += d
            if dist[w] == 0.0:
                for j in range(width):
                    c = inner[w, j]
                    if c == s:
                        continue
                    fo[c] += d + (tw if c != lw else 0.0)
                    if d != 0.0 and best_d[c] != INF and not (lw == c and dist[w] == best_d[c]):
                        rv_w[n_rv] = w
                        rv_c[n_rv] = c
                        n_rv += 1

        for r in range(n_rv):
            c = rv_c[r]
            if c_done[c]:
                continue
            c_done[c] = True
            d_t = best_d[c]
            size = 0
            n_lam = 0
            for j in range(ends_ptr[c], ends_ptr[c + 1]):
                w = ends_idx[j]
                if dist[w] == d_t:
                    lam[w] = 1.0
                    seen[w] = True
                    lam_touched[n_lam] = w
                    n_lam += 1
                    size = _push(hd, hn, size, -d_t, w)
            while size > 0:
                neg_dw, w, size = _pop(hd, hn, size)
                dw = -neg_dw
                lw_count = lam[w]
                for e in range(in_ptr[w], in_ptr[w + 1]):
                    v = in_idx[e]
                    dvv = dist[v]
                    if dvv != INF and dvv + in_cost[e] == dw:
                        lam[v] += lw_count
                        if not seen[v]:
                            seen[v] = True
                            lam_touched[n_lam] = v
                            n_lam += 1
                            size = _push(hd, hn, size, -dvv, v)
            sigma_c = best_s[c]
            for r2 in range(n_rv):
                if rv_c[r2] == c:
                    if od:
                        fo[c] -= (wt[c] * lam[rv_w[r2]]) / sigma_c
                    else:
                        fo[c] -= lam[rv_w[r2]] / sigma_c
            for j in range(n_lam):
                w = lam_touched[j]
                lam[w] = 0.0
                seen[w] = False
        for r in range(n_rv):
            c_done[rv_c[r]] = False

        for i in range(n_order):
            w = order[i]
            dist[w] = INF
            sigma[w] = 0.0
            delta[w] = 0.0
            taus[w] = 0.0
            done[w] = False
            best_d[last[w]] = INF
            best_s[last[w]] = 0.0
        for j in range(q0, q1):
            wt[w_idx[j]] = 0.0

    return fo


_NO_OD = (np.zeros(1, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64))


def od_csr(origins: np.ndarray, destinations: np.ndarray, counts: np.ndarray, n_first_order: int):
    """Observed trips per (origin, destination), as CSR rows indexed by origin."""
    origins = np.asarray(origins, dtype=np.int64)
    perm = np.argsort(origins, kind="stable")
    ptr = np.zeros(n_first_order + 1, dtype=np.int64)
    np.cumsum(np.bincount(origins, minlength=n_first_order), out=ptr[1:])
    return (ptr, np.asarray(destinations, dtype=np.int64)[perm],
            np.asarray(counts, dtype=np.float64)[perm])


def run_chunk(sources: np.ndarray, arrays: dict[str, Any], self_pairs: bool, od=None) -> np.ndarray:
    a = arrays
    w_ptr, w_idx, w_val = od if od is not None else _NO_OD
    return chunk(
        np.asarray(sources, dtype=np.int64), a["weighted"], self_pairs, a["n"], a["n_first_order"],
        a["out_ptr"], a["out_idx"], a["out_cost"], a["in_ptr"], a["in_idx"], a["in_cost"],
        a["last"], a["inner"], a["starts_ptr"], a["starts_idx"], a["ends_ptr"], a["ends_idx"],
        od is not None, w_ptr, w_idx, w_val,
    )
