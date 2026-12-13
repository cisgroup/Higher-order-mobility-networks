"""Shared fixtures: a tiny corpus with a known, planted memory structure."""

from __future__ import annotations

import numpy as np
import pytest

from hon_ans.config import DatasetConfig, ExperimentConfig
from hon_ans.hon.model import PathIndex
from hon_ans.io.ngram import PathCorpus, write_ngram


def _second_order_paths(n: int = 400, seed: int = 0) -> list[list[str]]:
    """Paths whose next step depends on the previous two, never on one alone."""
    rng = np.random.default_rng(seed)
    successor = {("a", "c"): "d", ("b", "c"): "e"}
    paths = []
    for _ in range(n):
        first = "a" if rng.random() < 0.5 else "b"
        path = ["s", first, "c", successor[(first, "c")], "f"]
        paths.append(path)
    return paths


@pytest.fixture
def planted_paths() -> list[list[str]]:
    return _second_order_paths()


@pytest.fixture
def planted_index(planted_paths) -> PathIndex:
    return PathIndex.from_paths(planted_paths)


@pytest.fixture
def planted_corpus(tmp_path, planted_paths) -> PathCorpus:
    path_file = write_ngram(planted_paths, tmp_path / "planted.ngram")
    return PathCorpus(name="planted", paths=planted_paths, source_file=path_file)


@pytest.fixture
def dataset_config(tmp_path, planted_paths) -> DatasetConfig:
    path_file = write_ngram(planted_paths, tmp_path / "planted.ngram")
    return DatasetConfig(name="planted", path_file=str(path_file))


@pytest.fixture
def experiment_config() -> ExperimentConfig:
    return ExperimentConfig(max_order=3, bc_sources=None, max_eval_positions=None)
