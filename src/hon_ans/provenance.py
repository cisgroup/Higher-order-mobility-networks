"""Result files that can say where they came from."""

from __future__ import annotations

import json
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from hon_ans import backends
from hon_ans.config import DEFAULT_RESULTS_DIR, REPO_ROOT


def git_state() -> dict[str, Any]:
    def _git(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", *args],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=15,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain")
    return {
        "commit": commit,
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(status) if status is not None else None,
    }


@contextmanager
def timed(store: dict[str, Any], key: str) -> Iterator[None]:
    """Record the wall-clock seconds spent inside the block under ``key``."""
    start = time.perf_counter()
    try:
        yield
    finally:
        store[key] = time.perf_counter() - start


def result_path(dataset: str, experiment: str, results_dir: Path | None = None) -> Path:
    base = Path(results_dir) if results_dir else DEFAULT_RESULTS_DIR
    out = base / dataset
    out.mkdir(parents=True, exist_ok=True)
    return out / f"{experiment}.json"


def write_result(
    dataset_cfg: Any,
    experiment_cfg: Any,
    experiment: str,
    payload: dict[str, Any],
    results_dir: Path | None = None,
) -> Path:
    """Serialise one experiment's output with its full provenance block."""
    record = {
        "experiment": experiment,
        "dataset": dataset_cfg.name,
        "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git_state(),
        "environment": backends.describe(),
        "dataset_config": dataset_cfg.to_dict(),
        "experiment_config": experiment_cfg.to_dict(),
        "results": payload,
    }
    path = result_path(dataset_cfg.name, experiment, results_dir)
    with open(path, "w") as fh:
        json.dump(record, fh, indent=2, default=_fallback)
    return path


def read_result(dataset: str, experiment: str, results_dir: Path | None = None) -> dict[str, Any]:
    path = result_path(dataset, experiment, results_dir)
    with open(path) as fh:
        return json.load(fh)


def _fallback(obj: Any) -> Any:
    """Make numpy scalars and Path objects JSON-serialisable."""
    if hasattr(obj, "item"):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    raise TypeError(f"cannot serialise {type(obj).__name__}")
