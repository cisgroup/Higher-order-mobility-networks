"""Ground truth, metrics, PageRank, betweenness and prediction."""

from __future__ import annotations

import numpy as np
import pytest

from hon_ans.analysis import groundtruth as gt
from hon_ans.analysis import metrics as mx
from hon_ans.analysis.betweenness import betweenness_centrality
from hon_ans.analysis.pagerank import pagerank
from hon_ans.analysis.prediction import FixedOrderMarkov, evaluate_order
from hon_ans.hon.model import PathIndex, build_layer


def test_kgram_frequency_counts_every_occurrence(planted_index):
    layer = build_layer(planted_index, 2)
    counts = gt.kgram_frequency(layer)
    keys = layer.node_keys()
    total = sum(c for k, c in zip(keys, counts) if k.endswith(",c"))
    assert total == planted_index.n_paths


def test_excluding_endpoints_drops_first_and_last(planted_index):
    counted = gt.node_frequency(planted_index, exclude_endpoints=False)
    interior = gt.node_frequency(planted_index, exclude_endpoints=True)
    assert counted.sum() - interior.sum() == 2 * planted_index.n_paths
    assert (interior <= counted).all()


def test_projection_preserves_total_mass(planted_index):
    layer = build_layer(planted_index, 3)
    scores = np.random.default_rng(0).random(layer.n)
    projected = gt.project_to_first_order(layer, scores, planted_index.n_nodes)
    assert pytest.approx(projected.sum()) == scores.sum()


def test_kl_divergence_is_zero_for_identical_distributions():
    values = np.random.default_rng(0).random(500)
    assert mx.kl_divergence(values, values) == pytest.approx(0.0, abs=1e-12)


def test_compare_detects_perfect_and_inverted_rankings():
    truth = np.arange(50, dtype=float)
    assert mx.compare(truth, truth)["kendall_tau"] == pytest.approx(1.0)
    assert mx.compare(-truth, truth)["kendall_tau"] == pytest.approx(-1.0)


def test_pagerank_sums_to_one_and_favours_a_sink(experiment_config):
    index = PathIndex.from_paths([["a", "z"], ["b", "z"], ["c", "z"], ["a", "z"]])
    layer = build_layer(index, 1)
    scores, meta = pagerank(layer, weighted=True, cfg=experiment_config)
    assert meta["converged"]
    assert pytest.approx(scores.sum(), rel=1e-9) == 1.0
    assert layer.node_keys()[int(np.argmax(scores))] == "z"


def test_pagerank_weighting_changes_the_answer(experiment_config):
    index = PathIndex.from_paths([["a", "b"]] * 20 + [["a", "c"]])
    layer = build_layer(index, 1)
    weighted, _ = pagerank(layer, weighted=True, cfg=experiment_config)
    unweighted, _ = pagerank(layer, weighted=False, cfg=experiment_config)
    keys = layer.node_keys()
    b, c = keys.index("b"), keys.index("c")
    assert weighted[b] > weighted[c]
    assert unweighted[b] == pytest.approx(unweighted[c])


def test_betweenness_finds_the_bridge(experiment_config):
    index = PathIndex.from_paths([["a", "m", "z"], ["b", "m", "y"], ["c", "m", "x"]])
    layer = build_layer(index, 1)
    scores, meta = betweenness_centrality(layer, weighted=False, cfg=experiment_config)
    assert meta["exact"]
    assert layer.node_keys()[int(np.argmax(scores))] == "m"


def test_fixed_order_model_recovers_planted_transitions(planted_index):
    model = FixedOrderMarkov(2).fit(planted_index)
    context = np.array([[planted_index.vocabulary.tolist().index("a"),
                         planted_index.vocabulary.tolist().index("c")]], dtype=np.int32)
    prediction, seen = model.predict(context)
    assert seen[0]
    assert str(planted_index.vocabulary[prediction[0]]) == "d"


def test_second_order_beats_first_on_a_second_order_process(planted_index):
    train = planted_index.subset(range(0, 300))
    test = planted_index.subset(range(300, planted_index.n_paths))
    models: dict[int, FixedOrderMarkov] = {}
    first = evaluate_order(train, test, 1, None, seed=0, models=models)
    second = evaluate_order(train, test, 2, None, seed=0, models=models)
    assert second["fixed_accuracy"] > first["fixed_accuracy"]
    assert second["fixed_cross_entropy"] < first["fixed_cross_entropy"]
    assert second["fixed_accuracy"] == pytest.approx(1.0)


def test_backoff_never_loses_to_the_fixed_predictor(planted_index):
    train = planted_index.subset(range(0, 300))
    test = planted_index.subset(range(300, planted_index.n_paths))
    models: dict[int, FixedOrderMarkov] = {}
    for order in (1, 2, 3):
        result = evaluate_order(train, test, order, None, seed=0, models=models)
        assert result["backoff_accuracy"] >= result["fixed_accuracy"] - 1e-12


def test_first_order_bc_at_order_one_is_ordinary_betweenness():
    import networkx as nx

    from hon_ans.analysis.betweenness_fo import first_order_betweenness

    index = PathIndex.from_paths([["a", "m", "z"], ["b", "m", "y"], ["c", "m", "x"], ["a", "m", "y"]])
    layer = build_layer(index, 1)
    scores, meta = first_order_betweenness(layer, weighted=False)
    g = nx.DiGraph()
    g.add_edges_from(zip(*layer.edge_index.tolist()))
    ref = nx.betweenness_centrality(g, normalized=False)
    for node in range(layer.n):
        assert scores[layer.nodes[node, 0]] == pytest.approx(ref.get(node, 0.0))
    assert meta["exact"]


def test_first_order_bc_credits_the_expanded_path():
    """At order 2, the only shortest path a->d is a,b,c,d: b and c are credited."""
    from hon_ans.analysis.betweenness_fo import first_order_betweenness

    index = PathIndex.from_paths([["a", "b", "c", "d"]])
    layer = build_layer(index, 2)
    scores, _ = first_order_betweenness(layer, weighted=False)
    vocab = [str(v) for v in index.vocabulary]
    by_name = dict(zip(vocab, scores))
    assert by_name["b"] == pytest.approx(2.0)
    assert by_name["c"] == pytest.approx(2.0)
    assert by_name["a"] == 0.0 and by_name["d"] == 0.0


def test_first_order_bc_respects_memory(planted_index):
    """With second-order memory, a->c->e never happens, so at order 2 the
    detour through c is credited only on the paths the memory allows."""
    from hon_ans.analysis.betweenness_fo import first_order_betweenness

    first, _ = first_order_betweenness(build_layer(planted_index, 1), weighted=False)
    second, _ = first_order_betweenness(build_layer(planted_index, 2), weighted=False)
    vocab = [str(v) for v in planted_index.vocabulary]
    c = vocab.index("c")
    assert second[c] < first[c]


def test_first_order_bc_sampling_is_reproducible(planted_index):
    from hon_ans.analysis.betweenness_fo import first_order_betweenness

    layer = build_layer(planted_index, 2)
    one, m1 = first_order_betweenness(layer, weighted=True, n_sources=3, seed=7)
    two, m2 = first_order_betweenness(layer, weighted=True, n_sources=3, seed=7)
    assert not m1["exact"]
    assert (one == two).all()


def test_first_order_bc_shards_sum_to_exact(planted_index):
    """Shards partition the origins, so their raw scores add up to the exact
    result -- which is what lets one corpus be split across cluster jobs."""
    from hon_ans.analysis.betweenness_fo import first_order_betweenness

    layer = build_layer(planted_index, 2)
    for weighted in (False, True):
        exact, meta = first_order_betweenness(layer, weighted=weighted)
        parts = [first_order_betweenness(layer, weighted=weighted, shard=(i, 3)) for i in range(3)]
        assert sum(m["n_sources"] for _, m in parts) == meta["n_sources_total"]
        np.testing.assert_allclose(sum(s for s, _ in parts), exact, rtol=1e-12, atol=1e-12)


def test_first_order_bc_self_pairs_only_add_cycles():
    """A loop a->b->c->a: excluding s=t pairs, nothing is a cycle interior;
    including them, every node is interior to the other two nodes' cycles."""
    from hon_ans.analysis.betweenness_fo import first_order_betweenness

    index = PathIndex.from_paths([["a", "b", "c", "a", "b", "c", "a"]])
    layer = build_layer(index, 2)
    without, _ = first_order_betweenness(layer, weighted=False)
    with_cycles, _ = first_order_betweenness(layer, weighted=False, include_self_pairs=True)
    assert (with_cycles >= without - 1e-12).all()
    assert with_cycles.sum() > without.sum()


def _od(index, triples):
    vocab = [str(v) for v in index.vocabulary]
    o, d, c = zip(*((vocab.index(a), vocab.index(b), n) for a, b, n in triples))
    return np.array(o), np.array(d), np.array(c, dtype=float)


@pytest.mark.parametrize("engine", ["python", "numba"])
def test_od_betweenness_credits_interior_of_observed_pairs(engine):
    """One trip a->d along a-b-c-d credits b and c once; endpoints never."""
    from hon_ans.analysis.betweenness_fo import first_order_betweenness

    index = PathIndex.from_paths([["a", "b", "c", "d"]])
    vocab = [str(v) for v in index.vocabulary]
    scores, meta = first_order_betweenness(
        build_layer(index, 1), weighted=False, engine=engine, od_pairs=_od(index, [("a", "d", 1)])
    )
    assert meta["od_weighted"] and meta["n_sources"] == 1
    assert scores[vocab.index("b")] == pytest.approx(1.0)
    assert scores[vocab.index("c")] == pytest.approx(1.0)
    assert scores[vocab.index("a")] == 0.0 and scores[vocab.index("d")] == 0.0


@pytest.mark.parametrize("engine", ["python", "numba"])
def test_od_betweenness_splits_trips_over_tied_paths(engine):
    """Two trips a->d over two equally short routes credit each middle node once."""
    from hon_ans.analysis.betweenness_fo import first_order_betweenness

    index = PathIndex.from_paths([["a", "b", "d"], ["a", "c", "d"]])
    vocab = [str(v) for v in index.vocabulary]
    scores, _ = first_order_betweenness(
        build_layer(index, 1), weighted=False, engine=engine, od_pairs=_od(index, [("a", "d", 2)])
    )
    assert scores[vocab.index("b")] == pytest.approx(1.0)
    assert scores[vocab.index("c")] == pytest.approx(1.0)


def test_od_betweenness_with_unit_demand_is_betweenness(planted_index):
    from hon_ans.analysis.betweenness_fo import first_order_betweenness

    n = planted_index.n_nodes
    pairs = np.array([(o, d) for o in range(n) for d in range(n) if o != d])
    od = (pairs[:, 0], pairs[:, 1], np.ones(len(pairs)))
    for k in (1, 2, 3):
        layer = build_layer(planted_index, k)
        for weighted in (False, True):
            for engine in ("python", "numba"):
                plain, _ = first_order_betweenness(layer, weighted, engine=engine)
                weighted_od, _ = first_order_betweenness(layer, weighted, engine=engine, od_pairs=od)
                np.testing.assert_allclose(weighted_od, plain, rtol=1e-12, atol=1e-12)


def test_od_betweenness_engines_agree(planted_index):
    from hon_ans.analysis.betweenness_fo import first_order_betweenness

    rng = np.random.default_rng(3)
    n = planted_index.n_nodes
    pairs = np.array([(o, d) for o in range(n) for d in range(n) if o != d])
    keep = rng.random(len(pairs)) < 0.5
    od = (pairs[keep, 0], pairs[keep, 1], rng.integers(1, 9, keep.sum()).astype(float))
    for k in (1, 2, 3):
        layer = build_layer(planted_index, k)
        for weighted in (False, True):
            ref, _ = first_order_betweenness(layer, weighted, engine="python", od_pairs=od)
            got, _ = first_order_betweenness(layer, weighted, engine="numba", od_pairs=od)
            np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)
