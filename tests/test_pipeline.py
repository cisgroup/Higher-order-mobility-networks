"""Config loading, the workspace, and an end-to-end run over a tiny corpus."""

from __future__ import annotations

import json

import pytest

from dataclasses import fields

from hon_ans.config import ExperimentConfig, available_datasets, load_dataset, load_experiment
from hon_ans.experiments import DEFAULT_SEQUENCE, REGISTRY
from hon_ans.provenance import write_result
from hon_ans.runner import Workspace


def test_every_shipped_dataset_config_loads():
    names = available_datasets()
    assert names, "no dataset configs are shipped"
    for name in names:
        cfg = load_dataset(name)
        assert cfg.name == name
        assert cfg.label
        assert cfg.source in {"simulation", "empirical"}


def test_shipped_experiment_config_loads():
    cfg = load_experiment()
    assert cfg.max_order >= 1
    assert 0 < cfg.train_ratio < 1


def test_loaded_config_fields_have_their_declared_types():
    """YAML 1.1 reads `1.5e8` as a string, and a threshold that arrives as text
    makes every later comparison raise. Guard every numeric field, not just the
    one that bit us."""
    cfg = load_experiment()
    for field_info in fields(cfg):
        value = getattr(cfg, field_info.name)
        if value is None or isinstance(value, (dict, list)):
            continue
        annotation = str(field_info.type)
        if "bool" in annotation:
            assert isinstance(value, bool), f"{field_info.name} = {value!r}"
        elif "float" in annotation:
            assert isinstance(value, float), f"{field_info.name} = {value!r}"
        elif "int" in annotation:
            assert isinstance(value, int), f"{field_info.name} = {value!r}"


def test_dataset_overrides_keep_their_declared_types():
    cfg = load_experiment()
    for name in available_datasets():
        merged = cfg.merged_with(load_dataset(name).overrides)
        assert isinstance(merged.bc_exact_max_work, float), name
        assert isinstance(merged.max_order, int), name


def test_overrides_reject_unknown_options():
    with pytest.raises(ValueError, match="unknown experiment option"):
        ExperimentConfig().merged_with({"not_a_real_option": 1})


def test_workspace_applies_dataset_overrides(dataset_config, experiment_config):
    dataset_config.overrides = {"seed": 7}
    ws = Workspace(dataset_config, experiment_config)
    assert ws.experiment.seed == 7
    assert experiment_config.seed == 42


def test_split_is_disjoint_and_reproducible(dataset_config, experiment_config):
    train, test = Workspace(dataset_config, experiment_config).split
    assert train.n_paths + test.n_paths == Workspace(dataset_config, experiment_config).index.n_paths
    again, _ = Workspace(dataset_config, experiment_config).split
    assert (again.tokens == train.tokens).all()


@pytest.mark.parametrize("experiment", DEFAULT_SEQUENCE)
def test_each_experiment_runs_and_serialises(
    experiment, dataset_config, experiment_config, tmp_path, monkeypatch
):
    if experiment == "order":
        pytest.importorskip("pathpyG")
    ws = Workspace(dataset_config, experiment_config)
    payload = REGISTRY[experiment](ws)
    assert payload

    path = write_result(dataset_config, ws.experiment, experiment, payload, tmp_path)
    record = json.loads(path.read_text())
    assert record["experiment"] == experiment
    assert record["dataset"] == dataset_config.name
    assert "git" in record and "environment" in record
    assert record["experiment_config"]["max_order"] == experiment_config.max_order


def test_report_builds_from_written_results(dataset_config, experiment_config, tmp_path):
    from hon_ans.report import build_report

    ws = Workspace(dataset_config, experiment_config)
    for experiment in ("describe", "prediction", "pagerank", "betweenness"):
        write_result(
            dataset_config, ws.experiment, experiment, REGISTRY[experiment](ws), tmp_path
        )

    out_dir = tmp_path / "figures"
    report = build_report(results_dir=tmp_path, out_dir=out_dir, figures=False)
    assert not report["frames"]["prediction"].empty
    assert (out_dir / "tab_prediction.tex").exists()
    assert (out_dir / "tab_prediction.csv").exists()
