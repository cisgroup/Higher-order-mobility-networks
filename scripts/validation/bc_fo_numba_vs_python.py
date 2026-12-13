#!/usr/bin/env python3
"""Check the compiled first-order betweenness sweep against the Python one."""

from __future__ import annotations

import argparse
import random
import time

import numpy as np

from hon_ans.analysis import _bc_fo_numba as nb
from hon_ans.analysis import betweenness_fo as py
from hon_ans.config import load_dataset
from hon_ans.hon.model import PathIndex, build_layer
from hon_ans.io.ngram import load_corpus


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--sources", type=int, default=0, help="sources per layer; 0 = all")
    ap.add_argument("--orders", default="1,2,3,4,5")
    ap.add_argument("--self-pairs", action="store_true")
    args = ap.parse_args()

    worst = 0.0
    for name in args.datasets:
        index = PathIndex.from_paths(load_corpus(load_dataset(name)).paths)
        for k in (int(x) for x in args.orders.split(",")):
            layer = build_layer(index, k)
            for weighted in (False, True):
                state = py._build_state(layer, weighted)
                state["include_self_pairs"] = args.self_pairs
                arrays = nb.build_arrays(layer, weighted, py.HOP_EPSILON)
                sources = sorted(state["starts_of"])
                assert sources == arrays["sources_all"].tolist()
                if args.sources and args.sources < len(sources):
                    sources = sorted(random.Random(k).sample(sources, args.sources))

                py._init_worker(state)
                t0 = time.perf_counter()
                ref = py._chunk(sources)
                t_py = time.perf_counter() - t0

                nb.run_chunk(np.asarray(sources[:1]), arrays, args.self_pairs)
                t0 = time.perf_counter()
                got = nb.run_chunk(np.asarray(sources), arrays, args.self_pairs)
                t_nb = time.perf_counter() - t0

                scale = max(float(np.abs(ref).max()), 1e-300)
                diff = float(np.abs(got - ref).max()) / scale
                worst = max(worst, diff)
                print(f"{name:24s} k={k} {'attr' if weighted else 'topo'}  sources={len(sources):6d}  "
                      f"max rel diff={diff:.2e}  python {t_py:7.2f}s  numba {t_nb:6.3f}s  "
                      f"x{t_py / max(t_nb, 1e-9):6.1f}", flush=True)
    print(f"worst relative difference: {worst:.2e}")
    if worst > 1e-9:
        raise SystemExit("MISMATCH")


if __name__ == "__main__":
    main()
