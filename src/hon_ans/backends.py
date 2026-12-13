"""Compute-backend detection and selection."""

from __future__ import annotations

import functools
import importlib
import platform
import shutil
import subprocess
from typing import Any


@functools.lru_cache(maxsize=1)
def gpu_available() -> bool:
    """True when an NVIDIA GPU is visible *and* usable from Python."""
    if shutil.which("nvidia-smi") is None:
        return False
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            timeout=15,
            text=True,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0 and bool(proc.stdout.strip())


@functools.lru_cache(maxsize=1)
def gpu_names() -> list[str]:
    if not gpu_available():
        return []
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        capture_output=True,
        timeout=15,
        text=True,
    )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


@functools.lru_cache(maxsize=None)
def have_module(name: str) -> bool:
    try:
        importlib.import_module(name)
    except Exception:
        return False
    return True


def cugraph_usable() -> bool:
    """cuGraph needs both the package and a live device."""
    return gpu_available() and have_module("cugraph") and have_module("cudf")


def select_bc_backend(requested: str, weighted: bool) -> str:
    """Resolve ``bc_backend`` to a concrete backend name."""
    if requested not in {"auto", "cugraph", "networkx", "parallel"}:
        raise ValueError(f"unknown bc_backend {requested!r}")
    if requested == "parallel":
        return "parallel"
    if requested == "cugraph":
        if weighted:
            raise ValueError(
                "cugraph betweenness centrality does not support edge weights; "
                "use bc_backend='networkx' for the attributed variant"
            )
        if not cugraph_usable():
            raise RuntimeError(
                "bc_backend='cugraph' requested but no usable GPU was found "
                f"(gpu_available={gpu_available()}, cugraph={have_module('cugraph')})"
            )
        return "cugraph"
    if requested == "networkx":
        return "networkx"
    if not weighted and cugraph_usable():
        return "cugraph"
    return "parallel"


def describe() -> dict[str, Any]:
    """A snapshot of the compute environment, stored with every result file."""
    info: dict[str, Any] = {
        "host": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "gpu_available": gpu_available(),
        "gpus": gpu_names(),
    }
    for mod in ("numpy", "scipy", "networkx", "pandas", "torch", "pathpyG", "cugraph"):
        if have_module(mod):
            try:
                info[f"{mod}_version"] = importlib.import_module(mod).__version__
            except AttributeError:
                info[f"{mod}_version"] = "unknown"
    if have_module("torch"):
        import torch

        info["torch_cuda_available"] = bool(torch.cuda.is_available())
    return info
