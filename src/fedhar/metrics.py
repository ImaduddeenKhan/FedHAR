"""Metrics without an opaque evaluation dependency."""

import numpy as np


def classification_metrics(y, predictions, classes):
    y, predictions = np.asarray(y), np.asarray(predictions)
    if len(y) == 0 or y.shape != predictions.shape or y.ndim != 1:
        raise ValueError("Metrics require nonempty, aligned 1-D labels and predictions.")
    if any(
        not np.issubdtype(a.dtype, np.integer) or a.min() < 0 or a.max() >= classes
        for a in (y, predictions)
    ):
        raise ValueError("Metric labels must be integer indices within the class range.")
    confusion = np.zeros((classes, classes), dtype=np.int64)
    np.add.at(confusion, (y, predictions), 1)
    tp = np.diag(confusion).astype(float)
    support, predicted = confusion.sum(axis=1), confusion.sum(axis=0)
    precision = np.divide(tp, predicted, out=np.zeros(classes), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros(classes), where=support > 0)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(classes),
        where=(precision + recall) > 0,
    )
    return {
        "accuracy": float(tp.sum() / len(y)),
        "macro_f1": float(f1.mean()),
        "balanced_accuracy": float(recall[support > 0].mean()),
        "confusion_matrix": confusion.tolist(),
        "per_class": [
            {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i in range(classes)
        ],
    }


def evaluate(predictor, dataset, split="test"):
    if predictor.class_names != dataset.class_names:
        raise ValueError("Dataset class mapping differs from the model.")
    mask = dataset.split == split
    pred = predictor.predict(dataset.x[mask], dataset.feature_names)
    y, subjects = dataset.y[mask], dataset.subjects[mask]
    metrics = classification_metrics(y, pred, len(dataset.class_names))
    metrics["participants"] = {
        str(s): classification_metrics(
            y[subjects == s], pred[subjects == s], len(dataset.class_names)
        )
        for s in np.unique(subjects)
    }
    metrics["split"] = split
    metrics["rows"] = len(y)
    return metrics
