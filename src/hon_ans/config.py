"""Configuration objects for datasets and experiments."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
DATASET_DIR = CONFIG_DIR / "datasets"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results"
DEFAULT_FIGURE_DIR = REPO_ROOT / "figures"


def _coerce(value: Any, annotation: Any) -> Any:
    """Coerce a config value to the type its dataclass field declares."""
    if value is None:
        return None
    text = str(annotation)
    if "bool" in text and not isinstance(value, bool):
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)
    if "float" in text and not isinstance(value, float):
        return float(value)
    if "int" in text and not isinstance(value, (int, bool)):
        return int(value)
    return value


def _coerce_fields(instance: Any) -> None:
    for field_info in fields(instance):
        current = getattr(instance, field_info.name)
        if isinstance(current, (dict, list)):
            continue
        setattr(instance, field_info.name, _coerce(current, field_info.type))


@dataclass
class DatasetConfig:
    """Where one trajectory corpus lives and how to read it."""

    name: str
    path_file: str
    label: str = ""
    source: str = "simulation"
    city: str = ""
    citation: str = ""
    delimiter: str = ","
    min_length: int = 2
    max_paths: int | None = None
    network_file: str | None = None
    network_format: str | None = None
    overrides: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _coerce_fields(self)
        self.path_file = os.path.expanduser(self.path_file)
        if self.network_file:
            self.network_file = os.path.expanduser(self.network_file)
        if not self.label:
            self.label = self.name.replace("_", " ").title()

    def resolved_path_file(self) -> Path:
        p = Path(self.path_file)
        if not p.is_absolute():
            p = REPO_ROOT / p
        return p

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExperimentConfig:
    """What to compute, and with which parameters."""

    max_order: int = 10
    min_order: int = 1
    significance_threshold: float = 0.01

    bc_sources: int | None = None
    bc_exact_max_work: float = 6.0e9
    bc_sources_large: int = 256
    bc_max_layer_nodes_cpu: int = 2_000_000
    bc_workers: int | None = None
    bc_fo_exact_max_work: float = float("inf")
    bc_fo_sources_large: int = 8192
    bc_fo_shard: str | None = None
    bc_fo_shard_dir: str | None = None
    bc_uniform_sources: bool = True
    bc_convergence_sources: str = "32,64,128,256,512,1024"
    bc_backend: str = "auto"

    pagerank_alpha: float = 0.85
    pagerank_tol: float = 1e-10
    pagerank_max_iter: int = 1000

    train_ratio: float = 0.5
    max_eval_positions: int | None = None

    kl_bins: int = 50
    bc_projection: str = "same_order"
    pagerank_projection: str = "first_order"
    exclude_endpoints: bool = False

    describe_sources: int = 500
    describe_exact_max_nodes: int = 5_000

    seed: int = 42

    def __post_init__(self) -> None:
        _coerce_fields(self)

    def merged_with(self, overrides: dict[str, Any]) -> "ExperimentConfig":
        """Return a copy with dataset-specific overrides applied."""
        data = asdict(self)
        unknown = set(overrides) - set(data)
        if unknown:
            raise ValueError(f"unknown experiment option(s): {sorted(unknown)}")
        data.update(overrides)
        return ExperimentConfig(**data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _read_yaml(path: Path) -> dict[str, Any]:
    with open(path) as fh:
        return yaml.safe_load(fh) or {}


def load_dataset(name_or_path: str) -> DatasetConfig:
    """Load a dataset config by bare name (``jinan``) or by file path."""
    candidate = Path(name_or_path)
    if not candidate.exists():
        candidate = DATASET_DIR / f"{name_or_path}.yaml"
    if not candidate.exists():
        available = sorted(p.stem for p in DATASET_DIR.glob("*.yaml"))
        raise FileNotFoundError(
            f"no dataset config for {name_or_path!r}; available: {', '.join(available)}"
        )
    data = _read_yaml(candidate)
    data.setdefault("name", candidate.stem)
    return DatasetConfig(**data)


def load_experiment(path: str | Path | None = None) -> ExperimentConfig:
    """Load the global experiment config, falling back to the packaged default."""
    path = Path(path) if path else CONFIG_DIR / "experiment.yaml"
    if not path.exists():
        return ExperimentConfig()
    return ExperimentConfig(**_read_yaml(path))


def available_datasets() -> list[str]:
    return sorted(p.stem for p in DATASET_DIR.glob("*.yaml"))
