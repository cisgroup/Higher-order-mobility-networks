"""The de Bruijn construction must match Eq. (4)-(6) exactly."""

from __future__ import annotations

import numpy as np
import pytest

from hon_ans.hon.model import PathIndex, RowLookup, build_layer


def test_windows_never_cross_path_boundaries():
    index = PathIndex.from_paths([["a", "b", "c"], ["x", "y"]])
    windows = index.windows(2)
    decoded = {tuple(index.decode(row)) for row in windows}
    assert decoded == {("a", "b"), ("b", "c"), ("x", "y")}
    assert ("c", "x") not in decoded


def test_first_order_layer_is_the_observed_graph():
    layer = build_layer(PathIndex.from_paths([["a", "b", "c"], ["a", "b", "d"]]), 1)
    keys = layer.node_keys()
    edges = {(keys[s], keys[t]) for s, t in zip(*layer.edge_index.tolist())}
    assert edges == {("a", "b"), ("b", "c"), ("b", "d")}
    assert dict(zip(keys, layer.node_count.astype(int))) == {"a": 2, "b": 2, "c": 1, "d": 1}


def test_second_order_separates_contexts(planted_index):
    layer = build_layer(planted_index, 2)
    keys = layer.node_keys()
    edges = {(keys[s], keys[t]) for s, t in zip(*layer.edge_index.tolist())}
    assert ("a,c", "c,d") in edges
    assert ("b,c", "c,e") in edges
    assert ("a,c", "c,e") not in edges


def test_transition_probabilities_are_row_stochastic():
    layer = build_layer(PathIndex.from_paths([["a", "b"], ["a", "c"], ["a", "b"]]), 1)
    probs = layer.transition_probabilities()
    out_of_a = probs[layer.edge_index[0] == 0]
    assert pytest.approx(out_of_a.sum()) == 1.0
    assert sorted(out_of_a) == [pytest.approx(1 / 3), pytest.approx(2 / 3)]


def test_cost_weights_are_negative_log_probabilities():
    layer = build_layer(PathIndex.from_paths([["a", "b"], ["a", "c"], ["a", "b"]]), 1)
    probs = layer.transition_probabilities()
    cost = layer.edge_weights("cost")
    assert np.allclose(cost, -np.log(probs + 1e-12))
    assert cost[np.argmax(probs)] == cost.min()


def test_subset_shares_the_vocabulary():
    index = PathIndex.from_paths([["a", "b"], ["c", "d"]])
    first = index.subset([0])
    assert first.vocabulary is index.vocabulary
    assert first.n_paths == 1
    assert index.decode(first.tokens) == ("a", "b")


@pytest.mark.parametrize("width", [1, 2, 3, 5])
def test_row_lookup_round_trips_and_reports_misses(width):
    rows = np.unique(
        np.random.default_rng(1).integers(0, 30, size=(2000, width)).astype(np.int32), axis=0
    )
    lookup = RowLookup(rows)
    assert np.array_equal(lookup(rows), np.arange(len(rows)))
    absent = np.full((1, width), 999, dtype=np.int32)
    assert lookup.find(absent)[0] == -1
