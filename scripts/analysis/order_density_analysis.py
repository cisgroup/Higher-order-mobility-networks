#!/usr/bin/env python3
"""Why the selected order depends on transitions per node: evidence against complexity."""

from __future__ import annotations

import json
import math

import numpy as np

from hon_ans.config import DEFAULT_RESULTS_DIR

DATASETS = [
    ("sioux_falls", "Sioux Falls", "simulated"),
    ("jinan", "Jinan", "observed"),
    ("shenzhen_20201104", "Shenzhen I", "observed"),
    ("shenzhen_20210416", "Shenzhen II", "observed"),
    ("shenzhen_20210824", "Shenzhen III", "observed"),
    ("matsim_kelheim_25pct", "Kelheim", "simulated"),
    ("matsim_vulkaneifel_25pct", "Vulkaneifel", "simulated"),
    ("matsim_lausitz_10pct", "Lausitz", "simulated"),
    ("matsim_leipzig_10pct", "Leipzig", "simulated"),
]


def analyse(runs: list[dict]) -> dict:
    full = next(r for r in runs if r["fraction"] == 1.0)
    T_full, N, n_nodes = full["transitions_per_node"], full["n_transitions"], full["n_nodes"]
    orders = sorted(int(k) for k in full["tests"])
    out = {"T_full": T_full, "selected_full": full["selected_order"], "orders": {}}
    for k in orders:
        t = full["tests"][str(k)]
        g = t["lr_statistic"] / (2 * N)
        c = t["critical_value"] / n_nodes
        predicted = c / (2 * g) if g > 0 else math.inf
        pts = [(r["transitions_per_node"], r["tests"][str(k)]["lr_statistic"] / r["tests"][str(k)]["critical_value"])
               for r in runs if str(k) in r["tests"] and r["tests"][str(k)]["lr_statistic"] > 0]
        fit = None
        if len(pts) >= 3:
            lx = np.log([p[0] for p in pts]); ly = np.log([p[1] for p in pts])
            b, a = np.polyfit(lx, ly, 1)
            fit = {"slope": float(b), "threshold": float(math.exp(-a / b)) if b > 0 else math.inf,
                   "ratio_full": t["lr_statistic"] / t["critical_value"]}
        out["orders"][k] = {"gain_per_transition": g, "complexity_per_node": c,
                            "threshold_predicted": predicted, "fit": fit, "accepted_full": t["accepted"]}
    return out


def main() -> None:
    summary = {}
    for dataset, label, kind in DATASETS:
        path = DEFAULT_RESULTS_DIR / dataset / "lrt_sample_size.json"
        if not path.exists():
            print(f"{label:13s} (no sample-size runs yet)")
            continue
        runs = json.loads(path.read_text())["runs"]
        if not any(r["fraction"] == 1.0 for r in runs):
            print(f"{label:13s} (sample-size runs still in progress)")
            continue
        res = analyse(runs)
        res.update({"label": label, "kind": kind,
                    "curve": sorted({(round(r["transitions_per_node"]), r["selected_order"], r["fraction"]) for r in runs})})
        summary[dataset] = res
        curve = "  ".join(f"{int(f*100)}%:{o}@{T}" for T, o, f in res["curve"])
        print(f"\n{label} ({kind})  full T={res['T_full']:.0f}  selected={res['selected_full']}   curve {curve}")
        print("   k   gain/transition   complexity/node   T* predicted   T* from fit   fit slope   x/crit at 100%")
        for k, o in res["orders"].items():
            f = o["fit"] or {}
            print(f"   {k}   {o['gain_per_transition']:13.2e}   {o['complexity_per_node']:13.2f}   "
                  f"{o['threshold_predicted']:12.0f}   {f.get('threshold', float('nan')):11.0f}   "
                  f"{f.get('slope', float('nan')):9.2f}   {f.get('ratio_full', float('nan')):12.2f}")
    out = DEFAULT_RESULTS_DIR / "order_density_analysis.json"
    out.write_text(json.dumps(summary, indent=1, default=float))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
