#!/usr/bin/env python3
"""Bayesian optimal order (Petrovic & Scholtes, WWW '22) on this study's corpora."""

from __future__ import annotations

import argparse
import json
import sys
import time

from hon_ans.config import DEFAULT_RESULTS_DIR, load_dataset
from hon_ans.io.ngram import load_corpus


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--code", required=True, help="directory holding the Zenodo release")
    ap.add_argument("--max-order", type=int, default=6)
    ap.add_argument("--fractions", type=float, nargs="+", default=[1.0])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--alpha0", type=float, default=1.0)
    args = ap.parse_args()

    sys.path.insert(0, args.code)
    import bayes_multi_order_model_1 as bmon  # noqa: E402  (authors' code)
    from constraint import NetworkConstraint  # noqa: E402
    from paths import Paths  # noqa: E402

    corpus = load_corpus(load_dataset(args.dataset))
    out = DEFAULT_RESULTS_DIR / args.dataset / "bayes_order.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    record = json.loads(out.read_text()) if out.exists() else {"dataset": args.dataset, "runs": []}
    record["source"] = "Petrovic & Scholtes (2022), WWW '22, code doi:10.5281/zenodo.4809434"
    record["runs"] = [r for r in record["runs"] if r["fraction"] not in args.fractions]

    for fraction in args.fractions:
        started = time.perf_counter()
        sub = corpus.subsample(round(fraction * len(corpus.paths)), args.seed) if fraction < 1.0 else corpus
        paths = Paths()
        nodes, edges = set(), set()
        for p in sub.paths:
            t = tuple(p)
            paths.add_path(t)
            nodes.update(t)
            edges.update(zip(t[:-1], t[1:]))
        constraint = NetworkConstraint(nodes, edges, mode="performance")
        log_evidence, seconds = {}, {}
        for k in range(args.max_order + 1):
            t0 = time.perf_counter()
            model = bmon.BayesMultiOrderNetworkModel(nodes, k, alpha_0=args.alpha0, constraint=constraint)
            log_evidence[k] = model.loglh_paths(paths)
            seconds[k] = time.perf_counter() - t0
        optimal = 0
        for k in range(1, args.max_order + 1):
            if all(log_evidence[k] >= log_evidence[j] for j in range(k)):
                optimal = k
        n_transitions = sum(len(p) - 1 for p in sub.paths)
        run = {
            "fraction": fraction, "seed": args.seed if fraction < 1.0 else 0,
            "n_paths": len(sub.paths), "n_nodes": len(nodes), "n_edges": len(edges),
            "transitions_per_node": n_transitions / len(nodes),
            "log_evidence": log_evidence, "optimal_order": optimal,
            "probability_of_orders": bmon.probability_of_orders(log_evidence),
            "seconds_per_order": seconds, "seconds": time.perf_counter() - started,
        }
        record["runs"].append(run)
        out.write_text(json.dumps(record, indent=1))
        gaps = " ".join(f"{k}:{log_evidence[k] - log_evidence[k - 1]:+.0f}" for k in range(1, args.max_order + 1))
        print(f"{args.dataset} fraction={fraction:.2f} T={run['transitions_per_node']:.0f} "
              f"optimal={optimal}  dlogZ {gaps}  [{run['seconds']:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
