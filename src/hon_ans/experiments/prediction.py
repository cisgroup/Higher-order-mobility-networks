"""Next-step prediction across orders (manuscript Table 5)."""

from __future__ import annotations

from typing import Any

from hon_ans.analysis.prediction import FixedOrderMarkov, evaluate_order
from hon_ans.provenance import timed
from hon_ans.runner import Workspace


def run(ws: Workspace) -> dict[str, Any]:
    cfg = ws.experiment
    train_index, test_index = ws.split

    models: dict[int, FixedOrderMarkov] = {}
    per_order: dict[str, Any] = {}
    for k in ws.orders:
        timings: dict[str, float] = {}
        with timed(timings, "seconds"):
            result = evaluate_order(
                train_index,
                test_index,
                order=k,
                max_positions=cfg.max_eval_positions,
                seed=cfg.seed,
                models=models,
            )
        per_order[str(k)] = {**result, "runtime_seconds": timings["seconds"]}

    return {
        "inputs": ws.describe_inputs(),
        "train_ratio": cfg.train_ratio,
        "n_train_paths": train_index.n_paths,
        "n_test_paths": test_index.n_paths,
        "max_eval_positions": cfg.max_eval_positions,
        "per_order": per_order,
    }
