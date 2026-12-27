"""A compact, auditable neural classifier and safe prediction artifacts."""

import json
from dataclasses import dataclass

import numpy as np

from .storage import write_npz


def initialize(features, classes, hidden=32, seed=42):
    rng = np.random.default_rng(seed)
    if hidden:
        return [
            rng.normal(0, 1 / np.sqrt(features), (features, hidden)),
            np.zeros(hidden),
            rng.normal(0, 1 / np.sqrt(hidden), (hidden, classes)),
            np.zeros(classes),
        ]
    return [np.zeros((features, classes)), np.zeros(classes)]


def probabilities(x, weights):
    hidden = np.tanh(x @ weights[0] + weights[1]) if len(weights) == 4 else x
    logits = hidden @ weights[-2] + weights[-1]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def loss_gradient(x, y, weights):
    p = probabilities(x, weights)
    loss = -np.log(np.maximum(p[np.arange(len(y)), y], 1e-300)).mean()
    delta = p.copy()
    delta[np.arange(len(y)), y] -= 1
    delta /= len(y)
    if len(weights) == 4:
        hidden = np.tanh(x @ weights[0] + weights[1])
        dh = (delta @ weights[2].T) * (1 - hidden**2)
        gradients = [x.T @ dh, dh.sum(axis=0), hidden.T @ delta, delta.sum(axis=0)]
    else:
        gradients = [x.T @ delta, delta.sum(axis=0)]
    return float(loss), gradients


def fit_local(x, y, initial, epochs, batch_size, learning_rate, seed, mu=0.0):
    weights = [w.copy() for w in initial]
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        order = rng.permutation(len(y))
        for start in range(0, len(y), batch_size):
            batch = order[start : start + batch_size]
            _, gradients = loss_gradient(x[batch], y[batch], weights)
            weights = [
                w - learning_rate * (g + mu * (w - base))
                for w, g, base in zip(weights, gradients, initial)
            ]
            if not all(np.isfinite(w).all() for w in weights):
                raise ValueError(
                    "Training diverged. Reduce --learning-rate and inspect feature ranges."
                )
    return weights


def normalization(x):
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-8] = 1.0
    return mean, scale


@dataclass
class Predictor:
    weights: list[np.ndarray]
    mean: np.ndarray
    scale: np.ndarray
    feature_names: list[str]
    class_names: list[str]
    metadata: dict

    def validate(self):
        d, k = len(self.feature_names), len(self.class_names)
        if d < 1 or k < 2 or len(set(self.feature_names)) != d or len(set(self.class_names)) != k:
            raise ValueError("Invalid model feature/class schema.")
        if self.mean.shape != (d,) or self.scale.shape != (d,) or np.any(self.scale <= 0):
            raise ValueError("Invalid model normalization shape or scale.")
        if len(self.weights) not in (2, 4) or self.weights[0].ndim != 2:
            raise ValueError("Unsupported model architecture.")
        shapes = (
            [(d, k), (k,)]
            if len(self.weights) == 2
            else [
                (d, self.weights[0].shape[1]),
                (self.weights[0].shape[1],),
                (self.weights[0].shape[1], k),
                (k,),
            ]
        )
        if [w.shape for w in self.weights] != shapes:
            raise ValueError("Model parameter shapes do not match its schema.")
        if not all(np.isfinite(a).all() for a in [self.mean, self.scale, *self.weights]):
            raise ValueError("Model contains nonfinite parameters.")
        return self

    def predict_proba(self, x, feature_names=None):
        self.validate()
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != len(self.feature_names) or len(x) == 0:
            raise ValueError(f"Expected a nonempty matrix with {len(self.feature_names)} features.")
        if not np.isfinite(x).all():
            raise ValueError("Prediction input contains NaN or infinity.")
        if feature_names is not None and list(feature_names) != self.feature_names:
            raise ValueError("Feature names/order differ from the trained model schema.")
        return probabilities((x - self.mean) / self.scale, self.weights)

    def predict(self, x, feature_names=None):
        return self.predict_proba(x, feature_names).argmax(axis=1)

    def save(self, path):
        self.validate()
        metadata = {**self.metadata, "format_version": 1, "weights_count": len(self.weights)}
        write_npz(
            path,
            **{f"w{i}": w for i, w in enumerate(self.weights)},
            mean=self.mean,
            scale=self.scale,
            feature_names=np.array(self.feature_names),
            class_names=np.array(self.class_names),
            metadata=np.array(json.dumps(metadata)),
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as a:
            meta = json.loads(str(a["metadata"]))
            if meta.get("format_version") != 1 or meta.get("weights_count") not in (2, 4):
                raise ValueError("Unsupported model artifact version.")
            predictor = cls(
                [a[f"w{i}"] for i in range(meta["weights_count"])],
                a["mean"],
                a["scale"],
                a["feature_names"].tolist(),
                a["class_names"].tolist(),
                meta,
            )
        return predictor.validate()
