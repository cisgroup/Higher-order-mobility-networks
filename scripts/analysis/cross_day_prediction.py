#!/usr/bin/env python3
"""Is the behaviour at intersections preserved from one day to another?"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from hon_ans.analysis.prediction import SMOOTHING, FixedOrderMarkov
from hon_ans.config import DEFAULT_RESULTS_DIR, load_dataset
from hon_ans.hon.model import PathIndex
from hon_ans.io.ngram import load_corpus


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="corpus whose trips the models are built from")
    ap.add_argument("--test", required=True, help="corpus whose trips are predicted")
    ap.add_argument("--max-order", type=int, default=10)
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = ap.parse_args()

    started = time.time()
    a = load_corpus(load_dataset(args.model)).paths
    b = load_corpus(load_dataset(args.test)).paths
    index = PathIndex.from_paths(list(a) + list(b))
    model_day = index.subset(np.arange(len(a)))
    test_day = index.subset(np.arange(len(a), len(a) + len(b)))

    models = {k: FixedOrderMarkov(k).fit(model_day) for k in range(1, args.max_order + 1)}
    own = {k: FixedOrderMarkov(k).fit(test_day) for k in range(1, args.max_order + 1)}
    per_order = {}
    for order in range(1, args.max_order + 1):
        grams = test_day.windows(order + 1)
        contexts, truth = grams[:, :order], grams[:, order]
        probs = models[order].probability(grams)
        pred, seen = models[order].predict(contexts)
        own_pred, _ = own[order].predict(contexts)
        back_prob, back_pred, resolved = probs.copy(), pred.copy(), seen.copy()
        for k in range(order - 1, 0, -1):
            pending = ~resolved
            if not pending.any():
                break
            sub_pred, sub_seen = models[k].predict(grams[pending, order - k: order])
            sub_prob = models[k].probability(grams[pending, order - k:])
            hit = np.flatnonzero(pending)[sub_seen]
            back_pred[hit], back_prob[hit], resolved[hit] = sub_pred[sub_seen], sub_prob[sub_seen], True
        per_order[str(order)] = {
            "n_positions": int(len(truth)),
            "coverage": float(np.mean(seen)),
            "same_choice": float(np.mean(pred[seen] == own_pred[seen])),
            "fixed_accuracy": float(np.mean(pred == truth)),
            "fixed_cross_entropy": float(np.mean(-np.log(np.maximum(probs, SMOOTHING)))),
            "backoff_accuracy": float(np.mean(back_pred == truth)),
            "backoff_cross_entropy": float(np.mean(-np.log(np.maximum(back_prob, SMOOTHING)))),
        }
        r = per_order[str(order)]
        print(f"[{args.model} -> {args.test}] k={order:2d} coverage {r['coverage']:.3f} same choice {r['same_choice']:.3f} "
              f"accuracy {r['fixed_accuracy']:.3f} (back-off {r['backoff_accuracy']:.3f})", flush=True)

    record = {"experiment": "cross_day_prediction", "model": args.model, "test": args.test,
              "model_paths": len(a), "test_paths": len(b), "per_order": per_order,
              "seconds": round(time.time() - started, 1)}
    out = args.results_dir / args.test / f"cross_day_prediction_from_{args.model}.json"
    out.write_text(json.dumps(record, indent=1))
    print(f"wrote {out} in {record['seconds']} s")


if __name__ == "__main__":
    main()
