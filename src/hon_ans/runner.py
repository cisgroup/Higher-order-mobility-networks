"""Shared state for one dataset, so a run builds each expensive object once."""

from __future__ import annotations

from functools import cached_property
from typing import Any

import numpy as np

from hon_ans.config import DatasetConfig, ExperimentConfig
from hon_ans.hon.model import HigherOrderNetwork, PathIndex, build_layer, gram_counts
from hon_ans.io.ngram import PathCorpus, load_corpus


class Workspace:
    """A loaded dataset together with the layers and splits derived from it."""

    def __init__(self, dataset: DatasetConfig, experiment: ExperimentConfig) -> None:
        self.dataset = dataset
        self.experiment = experiment.merged_with(dataset.overrides)
        self._layers: dict[int, HigherOrderNetwork] = {}

    @cached_property
    def corpus(self) -> PathCorpus:
        return load_corpus(self.dataset)

    @cached_property
    def index(self) -> PathIndex:
        return PathIndex.from_paths(self.corpus.paths)

    def layer(self, order: int) -> HigherOrderNetwork:
        if order not in self._layers:
            self._layers[order] = build_layer(self.index, order)
        return self._layers[order]

    def release_layer(self, order: int) -> None:
        """Drop a layer once its experiments are done, to cap peak memory."""
        self._layers.pop(order, None)

    @cached_property
    def split(self) -> tuple[PathIndex, PathIndex]:
        """Train/test split at the path level, sharing one vocabulary."""
        rng = np.random.default_rng(self.experiment.seed)
        order = rng.permutation(self.index.n_paths)
        cut = int(len(order) * self.experiment.train_ratio)
        return self.index.subset(order[:cut]), self.index.subset(order[cut:])

    @property
    def orders(self) -> range:
        return range(self.experiment.min_order, self.experiment.max_order + 1)

    @cached_property
    def layer_sizes(self) -> dict[int, tuple[int, int]]:
        """(nodes, edges) of every layer, without building any of them."""
        counts = gram_counts(self.index, self.experiment.max_order)
        return {k: (counts.get(k, 0), counts.get(k + 1, 0)) for k in self.orders}

    @cached_property
    def bc_sources(self) -> int | None:
        """Source count to use for betweenness on *every* layer of this dataset."""
        cfg = self.experiment
        if cfg.bc_sources is not None:
            return cfg.bc_sources
        if not cfg.bc_uniform_sources:
            return None
        too_big = any(n * m > cfg.bc_exact_max_work for n, m in self.layer_sizes.values())
        return cfg.bc_sources_large if too_big else None

    @cached_property
    def _inputs(self) -> dict[str, Any]:
        return {
            "path_file": str(self.corpus.source_file),
            **self.corpus.summary(),
        }

    def describe_inputs(self) -> dict[str, Any]:
        """What was actually read, for the head of every result file."""
        return dict(self._inputs)

    def release_corpus(self) -> None:
        """Drop the raw trajectories once they are integer-encoded."""
        import gc

        self._inputs
        self.index
        self.__dict__.pop("corpus", None)
        gc.collect()
