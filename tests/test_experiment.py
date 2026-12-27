from dataclasses import asdict

import numpy as np
import pytest

from fedhar.experiment import (
    Config,
    compare,
    resume_experiment,
    run_experiment,
    run_lock,
    summarize_runs,
)
from fedhar.model import Predictor
from fedhar.storage import read_json


@pytest.mark.parametrize(
    "options",
    [
        {"rounds": 0},
        {"hidden": -1},
        {"seed": -1},
        {"fraction": 0},
        {"dropout": 1.1},
        {"mu": -1},
        {"learning_rate": float("nan")},
        {"batch_size": True},
        {"algorithm": "unknown"},
        {"algorithm": "centralized", "dropout": 0.5},
    ],
)
def test_config_validation(options):
    with pytest.raises(ValueError):
        Config(**options).validate()


def test_resume_exactly_matches_uninterrupted(dataset, tmp_path):
    config = Config(rounds=5, fraction=0.5, dropout=0.2, hidden=8)

    def interrupt(record):
        if record["round"] == 2:
            raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        run_experiment(dataset, tmp_path / "interrupted", config, progress=interrupt)
    assert (tmp_path / "interrupted/checkpoint.npz").exists()
    resumed = resume_experiment(dataset, tmp_path / "interrupted", 5)
    full = run_experiment(dataset, tmp_path / "full", config)
    assert resumed["test"] == full["test"]
    assert resumed["selected_round"] == full["selected_round"]
    for a, b in zip(
        Predictor.load(tmp_path / "interrupted/model.npz").weights,
        Predictor.load(tmp_path / "full/model.npz").weights,
    ):
        np.testing.assert_array_equal(a, b)
    assert resumed["estimated_update_bytes"] == full["estimated_update_bytes"]


def test_resume_rejects_changed_config_data_or_rounds(dataset, tmp_path):
    run = tmp_path / "run"
    run_experiment(dataset, run, Config(rounds=2))
    with pytest.raises(ValueError, match="configuration"):
        run_experiment(dataset, run, Config(rounds=3, learning_rate=0.1), resume=True)
    with pytest.raises(ValueError, match="less"):
        resume_experiment(dataset, run, 1)
    dataset.x[0, 0] += 1
    with pytest.raises(ValueError, match="dataset"):
        resume_experiment(dataset, run, 3)


def test_test_labels_cannot_change_selected_model(dataset, tmp_path):
    a = run_experiment(dataset, tmp_path / "a", Config(rounds=3))
    dataset.y[dataset.split == "test"] = (dataset.y[dataset.split == "test"] + 1) % 6
    b = run_experiment(dataset, tmp_path / "b", Config(rounds=3))
    assert a["validation"] == b["validation"]
    assert a["selected_round"] == b["selected_round"]
    assert a["test"]["accuracy"] != b["test"]["accuracy"]
    for x, y in zip(
        Predictor.load(tmp_path / "a/model.npz").weights,
        Predictor.load(tmp_path / "b/model.npz").weights,
    ):
        np.testing.assert_array_equal(x, y)


def test_all_clients_drop_rounds_are_preserved(dataset, tmp_path):
    result = run_experiment(dataset, tmp_path / "run", Config(rounds=3, dropout=1))
    assert result["selected_round"] == 0
    assert result["estimated_update_bytes"] == result["examples_processed"] == 0
    assert all(r["skipped"] for r in result["history"])


def test_no_overwrite_and_writer_lock(dataset, tmp_path):
    run = tmp_path / "run"
    with run_lock(run):
        with pytest.raises(ValueError, match="locked"):
            run_experiment(dataset, run, Config(rounds=1))
    run_experiment(dataset, run, Config(rounds=1))
    before = (run / "model.npz").read_bytes()
    with pytest.raises(ValueError, match="already exists"):
        run_experiment(dataset, run, Config(rounds=1))
    assert (run / "model.npz").read_bytes() == before


def test_comparison_and_safe_participant_paths(dataset, tmp_path):
    dataset.subjects = dataset.subjects.astype("U100")
    dataset.subjects[dataset.subjects == dataset.client_ids[0]] = "../../elsewhere"
    result = compare(dataset, tmp_path / "comparison", Config(rounds=2, hidden=4))
    assert set(result["results"]) == {
        "centralized",
        "fedavg",
        "fedprox",
        "majority",
        "local-only mean",
    }
    assert len(list((tmp_path / "comparison/local-models").glob("*.npz"))) == 6
    assert (tmp_path / "comparison/report.html").exists()
    assert not (tmp_path / "elsewhere").exists()
    assert (
        result["results"]["centralized"]["examples_processed"]
        == result["results"]["fedavg"]["examples_processed"]
    )
    with pytest.raises(ValueError, match="exists"):
        compare(dataset, tmp_path / "comparison", Config(rounds=1))


def test_summary_checks_identity_and_seeds(dataset, tmp_path):
    for seed in (1, 2):
        run_experiment(dataset, tmp_path / str(seed), Config(rounds=1, seed=seed))
    summary = summarize_runs([tmp_path / "1", tmp_path / "2"], tmp_path / "summary.json")
    assert summary["macro_f1_sample_std"] >= 0
    assert read_json(tmp_path / "summary.json")["seeds"] == [1, 2]
    with pytest.raises(ValueError, match="duplicate"):
        summarize_runs([tmp_path / "1", tmp_path / "1"], tmp_path / "summary.json")
    run_experiment(dataset, tmp_path / "3", Config(**{**asdict(Config()), "rounds": 2, "seed": 3}))
    with pytest.raises(ValueError, match="configuration"):
        summarize_runs([tmp_path / "1", tmp_path / "3"], tmp_path / "summary.json")
