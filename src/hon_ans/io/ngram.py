"""Reading ``.ngram`` trajectory files."""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np


@dataclass
class PathCorpus:
    """A multiset of observed paths over one network."""

    name: str
    paths: list[list[str]]
    source_file: Path
    n_skipped: int = 0
    truncated: bool = False

    def __len__(self) -> int:
        return len(self.paths)

    def __iter__(self) -> Iterator[list[str]]:
        return iter(self.paths)

    @property
    def nodes(self) -> set[str]:
        return {node for path in self.paths for node in path}

    def lengths(self) -> np.ndarray:
        """Path lengths in number of nodes."""
        return np.fromiter((len(p) for p in self.paths), dtype=np.int64, count=len(self.paths))

    def n_tokens(self) -> int:
        return int(self.lengths().sum())

    def edges(self) -> Counter:
        """Traversal counts of every observed first-order edge."""
        counts: Counter = Counter()
        for path in self.paths:
            for a, b in zip(path, path[1:]):
                counts[(a, b)] += 1
        return counts

    def split(self, train_ratio: float, seed: int) -> tuple[list[list[str]], list[list[str]]]:
        """Shuffle and split at the path level."""
        rng = random.Random(seed)
        order = list(range(len(self.paths)))
        rng.shuffle(order)
        cut = int(len(order) * train_ratio)
        train = [self.paths[i] for i in order[:cut]]
        test = [self.paths[i] for i in order[cut:]]
        return train, test

    def subsample(self, n: int, seed: int) -> "PathCorpus":
        if n >= len(self.paths):
            return self
        rng = random.Random(seed)
        sampled = rng.sample(self.paths, n)
        return PathCorpus(
            name=self.name,
            paths=sampled,
            source_file=self.source_file,
            n_skipped=self.n_skipped,
            truncated=True,
        )

    def summary(self) -> dict[str, float | int]:
        lengths = self.lengths()
        return {
            "n_paths": len(self.paths),
            "n_skipped_lines": self.n_skipped,
            "truncated": self.truncated,
            "n_distinct_nodes": len(self.nodes),
            "n_tokens": int(lengths.sum()),
            "length_min": int(lengths.min()) if len(lengths) else 0,
            "length_p10": float(np.percentile(lengths, 10)) if len(lengths) else 0.0,
            "length_median": float(np.median(lengths)) if len(lengths) else 0.0,
            "length_mean": float(lengths.mean()) if len(lengths) else 0.0,
            "length_p90": float(np.percentile(lengths, 90)) if len(lengths) else 0.0,
            "length_max": int(lengths.max()) if len(lengths) else 0,
            "length_std": float(lengths.std()) if len(lengths) else 0.0,
        }


def iter_paths(
    path_file: str | Path,
    delimiter: str = ",",
    min_length: int = 2,
) -> Iterator[list[str]]:
    """Stream paths from a ``.ngram`` file without holding the file in memory."""
    with open(path_file) as fh:
        for line in fh:
            tokens = [t.strip() for t in line.strip().split(delimiter)]
            tokens = [t for t in tokens if t]
            if len(tokens) >= min_length:
                yield tokens


def load_corpus(cfg) -> PathCorpus:
    """Read a corpus described by a :class:`~hon_ans.config.DatasetConfig`."""
    path_file = cfg.resolved_path_file()
    if not path_file.exists():
        raise FileNotFoundError(f"path file for dataset {cfg.name!r} not found: {path_file}")

    paths: list[list[str]] = []
    n_skipped = 0
    truncated = False
    with open(path_file) as fh:
        for line in fh:
            tokens = [t.strip() for t in line.strip().split(cfg.delimiter)]
            tokens = [t for t in tokens if t]
            if len(tokens) < cfg.min_length:
                n_skipped += 1
                continue
            paths.append(tokens)
            if cfg.max_paths is not None and len(paths) >= cfg.max_paths:
                truncated = True
                break

    return PathCorpus(
        name=cfg.name,
        paths=paths,
        source_file=path_file,
        n_skipped=n_skipped,
        truncated=truncated,
    )


def write_ngram(paths: Iterable[Sequence[str]], out_file: str | Path, delimiter: str = ",") -> Path:
    """Write paths back out in ``.ngram`` form (used by tests and fixtures)."""
    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w") as fh:
        for path in paths:
            fh.write(delimiter.join(str(t) for t in path) + "\n")
    return out_file
