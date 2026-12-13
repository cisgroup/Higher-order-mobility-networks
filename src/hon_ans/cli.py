"""Command line entry point."""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

from hon_ans import backends
from hon_ans.config import available_datasets, load_dataset, load_experiment
from hon_ans.experiments import DEFAULT_SEQUENCE, OUTPUT_NAME, REGISTRY
from hon_ans.provenance import write_result
from hon_ans.runner import Workspace


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hon-ans", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("env", help="report the detected hardware and library versions")
    sub.add_parser("datasets", help="list the configured datasets")

    run = sub.add_parser("run", help="run experiments on one dataset")
    run.add_argument("--dataset", "-d", required=True, help="dataset name or config path")
    run.add_argument(
        "--experiment",
        "-e",
        action="append",
        choices=sorted(REGISTRY),
        help="experiment to run; repeatable. Default: all, in dependency order",
    )
    run.add_argument("--all", action="store_true", help="run every experiment (the default)")
    run.add_argument("--config", help="experiment config file (default: configs/experiment.yaml)")
    run.add_argument("--results-dir", help="where to write result JSON (default: results/)")
    run.add_argument("--max-paths", type=int, help="read at most this many paths (smoke tests)")
    run.add_argument("--max-order", type=int, help="override the highest de Bruijn order")
    run.add_argument("--min-order", type=int,
                     help="compute only orders from this one up and merge them into the existing result")
    run.add_argument(
        "--bc-shard",
        metavar="I/N",
        help="with -e betweenness_fo_shard: sweep every N-th origin starting at the I-th",
    )
    run.add_argument(
        "--bc-shard-dir",
        help="where betweenness shards are written and merged from "
        "(default: results/<dataset>/betweenness_fo_shards)",
    )
    run.add_argument(
        "--bc-workers",
        type=int,
        help="processes for betweenness (default: every core this job may use)",
    )
    run.add_argument(
        "--bc-sources",
        type=int,
        help="sampled sources for betweenness centrality; 0 means exact",
    )
    run.add_argument(
        "--bc-backend",
        choices=["auto", "cugraph", "networkx"],
        help="force a betweenness backend instead of auto-detecting",
    )
    run.add_argument(
        "--continue-on-error",
        action="store_true",
        help="keep going when one experiment fails, instead of stopping",
    )

    agg = sub.add_parser("aggregate", help="build cross-dataset tables and figures")
    agg.add_argument("--results-dir", help="where the result JSON lives (default: results/)")
    agg.add_argument("--out-dir", help="where to write tables and figures (default: figures/)")
    agg.add_argument("--datasets", nargs="*", help="restrict to these datasets")
    agg.add_argument("--no-figures", action="store_true", help="write tables only")

    return parser


def _cmd_env() -> int:
    info = backends.describe()
    print(json.dumps(info, indent=2))
    if not info["gpu_available"]:
        print(
            "\nNo usable GPU detected: betweenness centrality will run on the CPU "
            "via NetworkX.\nIf this machine has an NVIDIA card, check that the "
            "kernel module is loaded (`lsmod | grep nvidia`);\nunder Secure Boot a "
            "DKMS-built driver must be signed with an enrolled MOK.",
            file=sys.stderr,
        )
    return 0


def _cmd_datasets() -> int:
    names = available_datasets()
    if not names:
        print("no dataset configs found under configs/datasets/", file=sys.stderr)
        return 1
    width = max(len(n) for n in names)
    for name in names:
        cfg = load_dataset(name)
        exists = "ok " if cfg.resolved_path_file().exists() else "MISSING"
        print(f"{name:<{width}}  {exists}  {cfg.source:<10} {cfg.label}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    dataset = load_dataset(args.dataset)
    experiment = load_experiment(args.config)

    if args.max_paths is not None:
        dataset.max_paths = args.max_paths
    cli_overrides = {}
    if args.max_order is not None:
        cli_overrides["max_order"] = args.max_order
    if args.min_order is not None:
        cli_overrides["min_order"] = args.min_order
    if args.bc_sources is not None:
        cli_overrides["bc_sources"] = None if args.bc_sources == 0 else args.bc_sources
    if args.bc_backend is not None:
        cli_overrides["bc_backend"] = args.bc_backend
    if args.bc_shard is not None:
        cli_overrides["bc_fo_shard"] = args.bc_shard
    if args.bc_shard_dir is not None:
        cli_overrides["bc_fo_shard_dir"] = args.bc_shard_dir
    if args.bc_workers is not None:
        cli_overrides["bc_workers"] = args.bc_workers
    if cli_overrides:
        experiment = experiment.merged_with(cli_overrides)

    names = args.experiment or DEFAULT_SEQUENCE
    results_dir = Path(args.results_dir) if args.results_dir else None

    ws = Workspace(dataset, experiment)
    failures = 0
    for name in names:
        print(f"[{dataset.name}] {name} ...", flush=True)
        started = time.perf_counter()
        try:
            payload = REGISTRY[name](ws)
        except Exception:
            failures += 1
            traceback.print_exc()
            if not args.continue_on_error:
                return 1
            continue
        out_name = OUTPUT_NAME.get(name, name)
        if name == "betweenness_fo_shard":
            index, count = payload["shard"]
            out_name = f"{name}_{index:04d}_of_{count:04d}"
        if ws.experiment.min_order > 1:
            payload = _merge_orders(dataset.name, out_name, payload, results_dir)
        path = write_result(dataset, ws.experiment, out_name, payload, results_dir)
        print(f"[{dataset.name}] {name} done in {time.perf_counter() - started:.1f}s -> {path}",
              flush=True)

        errors = _collect_errors(payload)
        if errors:
            failures += 1
            print(
                f"[{dataset.name}] {name}: {len(errors)} sub-result(s) failed; "
                f"first: {errors[0]}",
                file=sys.stderr,
                flush=True,
            )

    return 1 if failures else 0


def _merge_orders(dataset: str, name: str, payload: dict, results_dir) -> dict:
    """Add newly computed orders to an existing result instead of replacing it."""
    from hon_ans.provenance import read_result

    try:
        previous = read_result(dataset, name, results_dir)["results"]
    except FileNotFoundError:
        return payload
    merged = dict(payload)
    for key in ("per_order", "layer_sizes"):
        if key in payload and key in previous:
            combined = {**previous[key], **payload[key]}
            merged[key] = dict(sorted(combined.items(), key=lambda item: int(item[0])))
    merged["orders_merged_from_previous_run"] = sorted(
        set(previous.get("per_order", {})) - set(payload.get("per_order", {})), key=int)
    return merged


def _collect_errors(payload: object, path: str = "") -> list[str]:
    """Every ``error`` string an experiment recorded instead of a result."""
    found: list[str] = []
    if isinstance(payload, dict):
        for key, value in payload.items():
            here = f"{path}.{key}" if path else str(key)
            if key == "error" and isinstance(value, str):
                found.append(f"{path or key}: {value}")
            else:
                found.extend(_collect_errors(value, here))
    elif isinstance(payload, list):
        for i, value in enumerate(payload):
            found.extend(_collect_errors(value, f"{path}[{i}]"))
    return found


def _cmd_aggregate(args: argparse.Namespace) -> int:
    from hon_ans.report import build_report

    build_report(
        results_dir=Path(args.results_dir) if args.results_dir else None,
        out_dir=Path(args.out_dir) if args.out_dir else None,
        datasets=args.datasets or None,
        figures=not args.no_figures,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "env":
        return _cmd_env()
    if args.command == "datasets":
        return _cmd_datasets()
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "aggregate":
        return _cmd_aggregate(args)
    raise AssertionError(f"unhandled command {args.command!r}")


if __name__ == "__main__":
    raise SystemExit(main())
