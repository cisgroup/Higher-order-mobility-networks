#!/usr/bin/env python3
"""Check first-order betweenness against pathpy 2, node by node."""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from hon_ans.analysis.betweenness_fo import first_order_betweenness, with_topological_nodes
from hon_ans.hon.model import PathIndex, build_layer

SIOUX_FALLS = Path.home() / "Documents/HOR4ML/code/ACS_code_tidyup_pub/data/processed/ngram/path_in_node.ngram"

PATHPY2 = r"""
import json, sys
import pathpy as pp
pp.utils.Log.set_min_severity(pp.utils.Severity.ERROR)
ngram, orders, out = sys.argv[1], [int(k) for k in sys.argv[2].split(',')], sys.argv[3]
paths = pp.Paths.read_file(ngram, frequency=False)
res = {}
for k in orders:
    net = pp.Network.from_paths(paths) if k == 1 else pp.HigherOrderNetwork(paths, k=k)
    res[k] = {str(v): float(x) for v, x in pp.algorithms.centralities.betweenness(net).items()}
json.dump(res, open(out, 'w'))
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ngram", type=Path, default=SIOUX_FALLS)
    ap.add_argument("--paths", type=int, default=400, help="first N trips")
    ap.add_argument("--orders", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--pathpy2-python", default=str(Path.home() / "anaconda3/envs/pathpy2/bin/python"))
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        subset = Path(tmp) / "subset.ngram"
        lines = [l for l in open(args.ngram) if l.strip()][: args.paths]
        subset.write_text("".join(lines))
        ref_file = Path(tmp) / "pathpy2.json"
        subprocess.run([args.pathpy2_python, "-c", PATHPY2, str(subset),
                        ",".join(map(str, args.orders)), str(ref_file)], check=True)
        ref = json.loads(ref_file.read_text())

    paths = [l.strip().split(",") for l in lines]
    index = PathIndex.from_paths([p for p in paths if len(p) >= 2])
    vocab = [str(v) for v in index.vocabulary]

    ok = True
    for k in args.orders:
        layer = build_layer(index, k)
        if k > 1:
            layer = with_topological_nodes(layer)
        scores, _ = first_order_betweenness(layer, weighted=False, include_self_pairs=k > 1)
        mine = {vocab[i]: float(scores[i]) for i in range(len(vocab))}
        theirs = ref[str(k)]
        keys = set(mine) | set(theirs)
        worst = max(abs(mine.get(v, 0.0) - theirs.get(v, 0.0)) for v in keys)
        bad = sum(1 for v in keys if abs(mine.get(v, 0.0) - theirs.get(v, 0.0)) > 1e-6)
        ok &= bad == 0
        print(f"k={k}: max|diff|={worst:.2e}  mismatches={bad}/{len(keys)}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
