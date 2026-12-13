"""One module per experiment of the manuscript."""

from hon_ans.experiments import (
    bc_convergence,
    betweenness,
    betweenness_fo,
    betweenness_od,
    describe,
    order,
    pagerank,
    prediction,
)

REGISTRY = {
    "describe": describe.run,
    "order": order.run,
    "betweenness": betweenness.run,
    "pagerank": pagerank.run,
    "prediction": prediction.run,
    "bc_convergence": bc_convergence.run,
    "betweenness_fo": betweenness_fo.run,
    "betweenness_fo_shard": betweenness_fo.run_shard,
    "betweenness_fo_merge": betweenness_fo.merge,
    "betweenness_od": betweenness_od.run,
}

OUTPUT_NAME = {"betweenness_fo_merge": "betweenness_fo"}

DEFAULT_SEQUENCE = ["describe", "order", "prediction", "pagerank", "betweenness_fo"]

OPTIONAL = ["bc_convergence", "betweenness", "betweenness_fo_shard", "betweenness_fo_merge", "betweenness_od"]

__all__ = ["REGISTRY", "DEFAULT_SEQUENCE", "OPTIONAL", "OUTPUT_NAME"]
