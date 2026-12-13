#!/usr/bin/env python3
"""How the likelihood-ratio order depends on the amount of data in one corpus."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from scipy.stats import chi2

from hon_ans.config import DEFAULT_RESULTS_DIR, load_dataset
from hon_ans.io.ngram import load_corpus


def lrt_profile(paths, max_order: int, alpha: float) -> dict:
    """The likelihood-ratio test of hon_ans (pathpyG likelihoods and degrees of freedom)."""
    from hon_ans.hon.order import estimate_order_lrt

    r = estimate_order_lrt(paths, max_order=max_order, significance_threshold=alpha)
    return {"selected_order": r["estimated_order"], "tests": r["likelihood_ratio_tests"],
            "n_transitions": int(sum(len(p) - 1 for p in paths)),
            "n_nodes": len({v for p in paths for v in p})}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.1, 0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--max-order", type=int, default=10)
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--output", default="lrt_sample_size.json",
                    help="file name under results/<dataset>/ (use another name for further seeds, "
                         "so that the published file stays as it is)")
    args = ap.parse_args()

    corpus = load_corpus(load_dataset(args.dataset))
    out = DEFAULT_RESULTS_DIR / args.dataset / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    runs = []
    for fraction in args.fractions:
        for seed in (args.seeds if fraction < 1.0 else [0]):
            started = time.perf_counter()
            n = round(fraction * len(corpus.paths))
            paths = corpus.subsample(n, seed).paths if fraction < 1.0 else corpus.paths
            r = lrt_profile(paths, args.max_order, args.alpha)
            r.update({"fraction": fraction, "seed": seed, "n_paths": len(paths),
                      "transitions_per_node": r["n_transitions"] / r["n_nodes"],
                      "seconds": time.perf_counter() - started})
            runs.append(r)
            ratios = " ".join(f"k{k}:{t['lr_statistic'] / t['critical_value']:.2f}" for k, t in r["tests"].items())
            print(f"fraction={fraction:.2f} seed={seed} paths={len(paths):7d} "
                  f"trans/node={r['transitions_per_node']:7.0f} selected={r['selected_order']}  "
                  f"LR/critical {ratios}  [{r['seconds']:.0f}s]", flush=True)
            out.write_text(json.dumps({"dataset": args.dataset, "max_order": args.max_order,
                                       "alpha": args.alpha, "runs": runs}, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
