import numpy as np
import pytest

from fedhar.federation import Update, aggregate
from fedhar.metrics import classification_metrics
from fedhar.model import (
    Predictor,
    fit_local,
    initialize,
    loss_gradient,
    normalization,
    probabilities,
)


@pytest.mark.parametrize("hidden", [0, 4])
def test_gradient_matches_finite_difference(hidden):
    rng = np.random.default_rng(42)
    x, y = rng.normal(size=(5, 3)), np.array([0, 1, 2, 1, 0])
    weights = initialize(3, 3, hidden)
    _, gradients = loss_gradient(x, y, weights)
    for w, g in zip(weights, gradients):
        for index in np.ndindex(w.shape):
            original = w[index]
            w[index] = original + 1e-6
            upper = loss_gradient(x, y, weights)[0]
            w[index] = original - 1e-6
            lower = loss_gradient(x, y, weights)[0]
            w[index] = original
            assert g[index] == pytest.approx((upper - lower) / 2e-6, abs=1e-7)


@pytest.mark.parametrize("hidden", [0, 8])
def test_tiny_fixture_learns(hidden):
    x = np.array([[-2, -1], [-1, -2], [1, 2], [2, 1]], dtype=float)
    y = np.array([0, 0, 1, 1])
    initial = initialize(2, 2, hidden)
    learned = fit_local(x, y, initial, 80, 4, 0.1, 4)
    assert np.array_equal(probabilities(x, learned).argmax(1), y)
    assert loss_gradient(x, y, learned)[0] < 0.05


def test_fedprox_penalty_restricts_drift():
    rng = np.random.default_rng(12)
    x, y = rng.normal(size=(20, 3)), np.arange(20) % 2
    initial = initialize(3, 2)
    vanilla = fit_local(x, y, initial, 10, 4, 0.05, 3)
    proximal = fit_local(x, y, initial, 10, 4, 0.05, 3, mu=2)

    def norm(weights):
        return sum(np.linalg.norm(a - b) for a, b in zip(weights, initial))

    assert norm(proximal) < norm(vanilla)


def test_weighted_aggregation_not_equal_average():
    base = [np.zeros((2, 2)), np.zeros(2)]
    updates = [
        Update("a", 1, 1, [np.ones((2, 2)), np.ones(2)]),
        Update("b", 1, 3, [np.full((2, 2), 5.0), np.full(2, 5.0)]),
    ]
    result = aggregate(updates, base, 1)
    assert np.all(result[0] == 4) and np.all(result[1] == 4)
    assert np.all(base[0] == 0)


@pytest.mark.parametrize(
    "case", ["empty", "duplicate", "round", "count", "boolean", "shape", "nan", "architecture"]
)
def test_invalid_updates_rejected(case):
    base = [np.zeros((2, 2)), np.zeros(2)]
    update = Update("a", 1, 1, [w.copy() for w in base])
    updates = [update]
    if case == "empty":
        updates = []
    elif case == "duplicate":
        updates.append(update)
    elif case == "round":
        update.round = 0
    elif case == "count":
        update.examples = 0
    elif case == "boolean":
        update.examples = True
    elif case == "shape":
        update.weights[0] = np.zeros(3)
    elif case == "nan":
        update.weights[0][0, 0] = np.nan
    else:
        update.weights.pop()
    with pytest.raises(ValueError):
        aggregate(updates, base, 1)


def test_metrics_hand_computed():
    m = classification_metrics(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), 2)
    assert m["accuracy"] == 0.75
    assert m["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 2)
    assert m["confusion_matrix"] == [[1, 1], [0, 2]]


def test_constant_feature_and_model_roundtrip(dataset, tmp_path):
    x, _ = dataset.rows("train")
    mean, scale = normalization(np.ones((4, 2)))
    assert np.all(scale == 1)
    mean, scale = normalization(x)
    model = Predictor(
        initialize(x.shape[1], 6), mean, scale, dataset.feature_names, dataset.class_names, {}
    )
    model.save(tmp_path / "model.npz")
    restored = Predictor.load(tmp_path / "model.npz")
    np.testing.assert_array_equal(model.predict_proba(x[:5]), restored.predict_proba(x[:5]))
    with pytest.raises(ValueError, match="order"):
        restored.predict(x[:5], list(reversed(dataset.feature_names)))
    with pytest.raises(ValueError, match="features"):
        restored.predict(x[:5, :-1])
    with pytest.raises(ValueError, match="NaN"):
        restored.predict(np.full_like(x[:5], np.nan))


def test_corrupt_model_rejected(dataset):
    d = len(dataset.feature_names)
    model = Predictor(
        initialize(d, 6), np.zeros(d), np.zeros(d), dataset.feature_names, dataset.class_names, {}
    )
    with pytest.raises(ValueError, match="scale"):
        model.validate()
