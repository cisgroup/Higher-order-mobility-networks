"""The first-order network implied by an observed corpus, and its metrics."""

from __future__ import annotations

import csv
import gzip
import random
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from hon_ans.io.ngram import PathCorpus


def graph_from_corpus(corpus: PathCorpus, weighted: bool = True) -> nx.DiGraph:
    """The directed first-order network traversed by the corpus."""
    g = nx.DiGraph()
    for path in corpus:
        for a, b in zip(path, path[1:]):
            if weighted and g.has_edge(a, b):
                g[a][b]["weight"] += 1.0
            else:
                g.add_edge(a, b, weight=1.0)
    return g


def _sampled_distance_metrics(g: nx.DiGraph, n_sources: int, seed: int) -> dict[str, Any]:
    """Diameter, mean distance and global efficiency from sampled sources."""
    nodes = list(g.nodes)
    rng = random.Random(seed)
    sources = nodes if n_sources >= len(nodes) else rng.sample(nodes, n_sources)
    exact = len(sources) == len(nodes)

    longest = 0
    total_distance = 0.0
    total_inverse = 0.0
    n_reachable_pairs = 0
    n_ordered_pairs = len(nodes) * (len(nodes) - 1)

    for s in sources:
        lengths = nx.single_source_shortest_path_length(g, s)
        for target, d in lengths.items():
            if target == s:
                continue
            longest = max(longest, d)
            total_distance += d
            total_inverse += 1.0 / d
            n_reachable_pairs += 1

    n_sampled_ordered = len(sources) * (len(nodes) - 1)
    return {
        "diameter": longest if exact else None,
        "diameter_lower_bound": longest,
        "avg_shortest_path_length": total_distance / n_reachable_pairs if n_reachable_pairs else None,
        "global_efficiency": total_inverse / n_sampled_ordered if n_sampled_ordered else None,
        "reachable_pair_fraction": n_reachable_pairs / n_sampled_ordered if n_sampled_ordered else None,
        "distance_metrics_exact": exact,
        "distance_metrics_n_sources": len(sources),
        "n_ordered_pairs": n_ordered_pairs,
    }


def network_metrics(
    g: nx.DiGraph,
    n_sources: int = 500,
    exact_max_nodes: int = 5_000,
    seed: int = 42,
) -> dict[str, Any]:
    """The metrics table of the manuscript, computed for any size of network."""
    n = g.number_of_nodes()
    m = g.number_of_edges()
    metrics: dict[str, Any] = {
        "n_nodes": n,
        "n_edges": m,
        "avg_degree": (m / n) if n else 0.0,
        "density": nx.density(g) if n > 1 else 0.0,
        "avg_clustering": nx.average_clustering(g) if n else 0.0,
        "n_weakly_connected_components": nx.number_weakly_connected_components(g),
        "largest_wcc_fraction": (
            len(max(nx.weakly_connected_components(g), key=len)) / n if n else 0.0
        ),
    }
    sources = n if n <= exact_max_nodes else n_sources
    metrics.update(_sampled_distance_metrics(g, sources, seed))
    return metrics


def edge_traversal_counts(corpus: PathCorpus) -> dict[tuple[str, str], int]:
    return dict(corpus.edges())


def path_length_histogram(corpus: PathCorpus, bins: int = 50) -> dict[str, list[float]]:
    """Path-length distribution, exported for the figure in the manuscript."""
    lengths = corpus.lengths()
    counts, edges = np.histogram(lengths, bins=bins)
    return {
        "bin_left": edges[:-1].tolist(),
        "bin_right": edges[1:].tolist(),
        "count": counts.tolist(),
    }


def load_network_file(path: str | Path, fmt: str) -> nx.DiGraph:
    """Read the *full* road network topology, including untraversed links."""
    path = Path(path)
    if fmt == "matsim":
        return _read_matsim_network(path)
    if fmt == "edge_csv":
        return _read_edge_csv(path)
    raise ValueError(f"unknown network format {fmt!r}")


def _read_matsim_network(path: Path) -> nx.DiGraph:
    """MATSim ``network.xml``: ``<node id>`` elements and ``<link from to>``."""
    graph = nx.DiGraph()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as handle:
        for _, element in ET.iterparse(handle, events=("end",)):
            if element.tag == "node":
                graph.add_node(element.get("id"))
                element.clear()
            elif element.tag == "link":
                graph.add_edge(
                    element.get("from"),
                    element.get("to"),
                    length=float(element.get("length", 0.0) or 0.0),
                )
                element.clear()
    return graph


def _read_edge_csv(path: Path) -> nx.DiGraph:
    """Edge list of the Jinan/Shenzhen corpora: ``Origin,Destination,...``."""
    graph = nx.DiGraph()
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        source_key = _first_present(reader.fieldnames or [], ("Origin", "origin", "from", "source"))
        target_key = _first_present(
            reader.fieldnames or [], ("Destination", "destination", "to", "target")
        )
        length_key = _first_present(reader.fieldnames or [], ("Length", "length"), required=False)
        for row in reader:
            attrs = {}
            if length_key and row.get(length_key):
                try:
                    attrs["length"] = float(row[length_key])
                except ValueError:
                    pass
            graph.add_edge(row[source_key], row[target_key], **attrs)
    return graph


def _first_present(names: list[str], candidates: tuple[str, ...], required: bool = True) -> str | None:
    for candidate in candidates:
        if candidate in names:
            return candidate
    if required:
        raise ValueError(f"none of {candidates} found among columns {names}")
    return None
