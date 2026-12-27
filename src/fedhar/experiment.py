"""Deterministic training, resumable rounds, validation selection and fair reporting."""

import csv
import io
import json
import math
import os
import platform
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from . import __version__
from .federation import Update, aggregate
from .metrics import classification_metrics, evaluate
from .model import Predictor, fit_local, initialize, normalization, probabilities
from .storage import atomic_bytes, read_json, write_json, write_npz


@dataclass(frozen=True)
class Config:
    algorithm: str = "fedavg"
    rounds: int = 30
    local_epochs: int = 2
    batch_size: int = 64
    learning_rate: float = 0.05
    hidden: int = 32
    fraction: float = 1.0
    dropout: float = 0.0
    mu: float = 0.01
    seed: int = 42

    def validate(self):
        if self.algorithm not in {"fedavg", "fedprox", "centralized"}:
            raise ValueError("Algorithm must be fedavg, fedprox, or centralized.")
        for key in ("rounds", "local_epochs", "batch_size", "hidden", "seed"):
            value = getattr(self, key)
            minimum = 0 if key in {"hidden", "seed"} else 1
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{key} must be an integer >= {minimum}.")
        for key in ("learning_rate", "fraction", "dropout", "mu"):
            if not np.isfinite(getattr(self, key)):
                raise ValueError(f"{key} must be finite.")
        if (
            self.learning_rate <= 0
            or not 0 < self.fraction <= 1
            or not 0 <= self.dropout <= 1
            or self.mu < 0
        ):
            raise ValueError(
                "Need learning_rate > 0, 0 < fraction <= 1, 0 <= dropout <= 1, mu >= 0."
            )
        if self.algorithm == "centralized" and (self.fraction != 1 or self.dropout != 0):
            raise ValueError(
                "Centralized training uses all training rows; fraction/dropout do not apply."
            )
        return self


def seed_for(seed, round_number, client_index=0):
    return int(np.random.SeedSequence([seed, round_number, client_index]).generate_state(1)[0])


def _save_checkpoint(path, current, best, meta):
    write_npz(
        path,
        **{f"current_{i}": w for i, w in enumerate(current)},
        **{f"best_{i}": w for i, w in enumerate(best)},
        metadata=np.array(json.dumps(meta)),
    )


def _load_checkpoint(path):
    with np.load(path, allow_pickle=False) as a:
        meta = json.loads(str(a["metadata"]))
        if meta.get("checkpoint_version") != 1:
            raise ValueError("Unsupported checkpoint version.")
        count = meta["weights_count"]
        return (
            [a[f"current_{i}"] for i in range(count)],
            [a[f"best_{i}"] for i in range(count)],
            meta,
        )


def _predictor(weights, mean, scale, dataset, config, round_number):
    return Predictor(
        weights,
        mean,
        scale,
        dataset.feature_names,
        dataset.class_names,
        {
            "algorithm": config.algorithm,
            "selected_round": round_number,
            "dataset_fingerprint": dataset.fingerprint(),
            "version": __version__,
            "representation": dataset.provenance.get("representation", "numeric features"),
            "normalization": "pooled-training-only statistics; simulation, not private aggregation",
        },
    )


def run_experiment(dataset, output, config=None, resume=False, progress=None):
    """Train and evaluate; callback receives each committed round. Resume may increase rounds only."""
    with run_lock(output), threadpool_limits(limits=1):
        return _run(dataset, Path(output), (config or Config()).validate(), resume, progress)


@contextmanager
def run_lock(output):
    """Prevent two writers. A process-kill can leave a lock; never silently steal it."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    path = output.parent / f".{output.name}.fedhar.lock"
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise ValueError(
            f"Run is locked: {path}. If its process has stopped, remove this lock before resuming."
        ) from exc
    try:
        with os.fdopen(descriptor, "w") as stream:
            stream.write(str(os.getpid()))
        yield
    finally:
        path.unlink(missing_ok=True)


def _run(dataset, output, config, resume, progress):
    dataset.validate()
    fingerprint = dataset.fingerprint()
    train_x, train_y = dataset.rows("train")
    val_x, val_y = dataset.rows("validation")
    mean, scale = normalization(train_x)
    x = (dataset.x - mean) / scale
    val_x = (val_x - mean) / scale
    current = initialize(x.shape[1], len(dataset.class_names), config.hidden, config.seed)
    clients = dataset.client_ids
    partitions = {
        s: np.flatnonzero((dataset.subjects == s) & (dataset.split == "train")) for s in clients
    }
    initial_metrics = classification_metrics(
        val_y, probabilities(val_x, current).argmax(1), len(dataset.class_names)
    )
    meta = {
        "checkpoint_version": 1,
        "weights_count": len(current),
        "config": asdict(config),
        "dataset_fingerprint": fingerprint,
        "completed_round": 0,
        "selected_round": 0,
        "best_score": initial_metrics["macro_f1"],
        "history": [],
        "elapsed_seconds": 0.0,
        "examples_processed": 0,
        "estimated_update_bytes": 0,
    }
    best = [w.copy() for w in current]
    if resume:
        if not (output / "checkpoint.npz").exists():
            raise ValueError("No checkpoint to resume. Start with 'fedhar train'.")
        current, best, meta = _load_checkpoint(output / "checkpoint.npz")
        expected = {k: v for k, v in meta["config"].items() if k != "rounds"}
        actual = {k: v for k, v in asdict(config).items() if k != "rounds"}
        if expected != actual or meta["dataset_fingerprint"] != fingerprint:
            raise ValueError("Resume rejected: dataset or training configuration changed.")
        if config.rounds < meta["completed_round"]:
            raise ValueError("Requested rounds cannot be less than the completed round.")
        _predictor(current, mean, scale, dataset, config, meta["completed_round"]).validate()
        _predictor(best, mean, scale, dataset, config, meta["selected_round"]).validate()
        meta["config"] = asdict(config)
    else:
        if output.exists():
            raise ValueError(
                f"Run directory already exists: {output}. Choose a new --output or use resume."
            )
        output.mkdir(parents=True)
        write_json(output / "dataset.json", dataset.summary())
        _save_checkpoint(output / "checkpoint.npz", current, best, meta)
    write_json(output / "config.json", asdict(config))
    run_start = time.perf_counter()
    previous_elapsed = meta["elapsed_seconds"]
    for round_number in range(meta["completed_round"] + 1, config.rounds + 1):
        started = time.perf_counter()
        rng = np.random.default_rng(seed_for(config.seed, round_number))
        if config.algorithm == "centralized":
            selected, successful = ["pooled"], ["pooled"]
            rows = np.flatnonzero(dataset.split == "train")
            current = fit_local(
                x[rows],
                dataset.y[rows],
                current,
                config.local_epochs,
                config.batch_size,
                config.learning_rate,
                seed_for(config.seed, round_number, 1),
            )
            processed = len(rows) * config.local_epochs
            transferred = 0
        else:
            selected = sorted(
                rng.choice(
                    clients, max(1, math.ceil(config.fraction * len(clients))), replace=False
                ).tolist()
            )
            successful = [s for s in selected if rng.random() >= config.dropout]
            updates = []
            for s in successful:
                rows = partitions[s]
                weights = fit_local(
                    x[rows],
                    dataset.y[rows],
                    current,
                    config.local_epochs,
                    config.batch_size,
                    config.learning_rate,
                    seed_for(config.seed, round_number, clients.index(s) + 1),
                    config.mu if config.algorithm == "fedprox" else 0.0,
                )
                updates.append(Update(s, round_number, len(rows), weights))
            if updates:
                current = aggregate(updates, current, round_number)
            processed = sum(len(partitions[s]) for s in successful) * config.local_epochs
            # Logical full-parameter upload + download for successful clients, not network measurement.
            transferred = 2 * sum(w.nbytes for w in current) * len(successful)
        val = classification_metrics(
            val_y, probabilities(val_x, current).argmax(1), len(dataset.class_names)
        )
        if val["macro_f1"] > meta["best_score"]:
            meta["best_score"], meta["selected_round"] = val["macro_f1"], round_number
            best = [w.copy() for w in current]
        record = {
            "round": round_number,
            "selected": selected,
            "successful": successful,
            "skipped": len(successful) == 0,
            "validation_macro_f1": val["macro_f1"],
            "validation_accuracy": val["accuracy"],
            "examples_processed": processed,
            "estimated_update_bytes": transferred,
            "seconds": time.perf_counter() - started,
        }
        meta["history"].append(record)
        meta["completed_round"] = round_number
        meta["examples_processed"] += processed
        meta["estimated_update_bytes"] += transferred
        meta["elapsed_seconds"] = previous_elapsed + time.perf_counter() - run_start
        _save_checkpoint(output / "checkpoint.npz", current, best, meta)
        if progress:
            progress(record)
    predictor = _predictor(best, mean, scale, dataset, config, meta["selected_round"])
    predictor.save(output / "model.npz")
    result = {
        "format_version": 1,
        "algorithm": config.algorithm,
        "config": asdict(config),
        "dataset": dataset.summary(),
        "selected_round": meta["selected_round"],
        "validation": evaluate(predictor, dataset, "validation"),
        "test": evaluate(predictor, dataset),
        "rounds_completed": meta["completed_round"],
        "examples_processed": meta["examples_processed"],
        "estimated_update_bytes": meta["estimated_update_bytes"],
        "training_seconds": meta["elapsed_seconds"],
        "history": meta["history"],
        "environment": {
            "fedhar": __version__,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "limitations": [
            "Single-process simulation: the host can access all partitions.",
            "No secure aggregation or differential privacy.",
            "Validation chooses a round; test is evaluated only after training.",
            "Update bytes are modeled float64 payloads, excluding protocol overhead.",
            "Feature normalization uses pooled training-only statistics.",
            "Activity recognition is not a medical measurement.",
        ],
    }
    write_json(output / "metrics.json", result)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(
        stream,
        fieldnames=[
            "round",
            "validation_macro_f1",
            "validation_accuracy",
            "examples_processed",
            "estimated_update_bytes",
            "seconds",
            "skipped",
        ],
    )
    writer.writeheader()
    writer.writerows({k: row[k] for k in writer.fieldnames} for row in meta["history"])
    atomic_bytes(output / "history.csv", stream.getvalue().encode())
    from .report import render_report

    render_report(result, output / "report.html")
    return result


def resume_experiment(dataset, output, rounds, progress=None):
    output = Path(output)
    _, _, meta = _load_checkpoint(output / "checkpoint.npz")
    config = Config(**{**meta["config"], "rounds": rounds})
    return run_experiment(dataset, output, config, resume=True, progress=progress)


def compare(dataset, output, config=None, progress=None):
    """Matched architecture/initialization across centralized, local-only, FedAvg and FedProx."""
    config = (config or Config()).validate()
    output = Path(output)
    if output.exists():
        raise ValueError(f"Comparison directory exists: {output}. Choose a new --output.")
    dataset.validate()
    output.mkdir(parents=True)
    results = {}
    for algorithm in ("centralized", "fedavg", "fedprox"):
        options = {**asdict(config), "algorithm": algorithm}
        if algorithm == "centralized":
            options.update(fraction=1.0, dropout=0.0)
        results[algorithm] = run_experiment(
            dataset, output / algorithm, Config(**options), progress=progress
        )
    train_x, train_y = dataset.rows("train")
    _, test_y = dataset.rows("test")
    majority = int(np.bincount(train_y).argmax())
    results["majority"] = {
        "test": classification_metrics(
            test_y, np.full_like(test_y, majority), len(dataset.class_names)
        ),
        "examples_processed": 0,
        "estimated_update_bytes": 0,
    }
    mean, scale = normalization(train_x)
    x = (dataset.x - mean) / scale
    val_x, val_y = dataset.rows("validation")
    val_x = (val_x - mean) / scale
    local = {}
    with threadpool_limits(limits=1):
        for s in dataset.client_ids:
            rows = np.flatnonzero((dataset.subjects == s) & (dataset.split == "train"))
            current = initialize(x.shape[1], len(dataset.class_names), config.hidden, config.seed)
            best, best_round = [w.copy() for w in current], 0
            best_score = classification_metrics(
                val_y, probabilities(val_x, current).argmax(1), len(dataset.class_names)
            )["macro_f1"]
            for round_number in range(1, config.rounds + 1):
                current = fit_local(
                    x[rows],
                    dataset.y[rows],
                    current,
                    config.local_epochs,
                    config.batch_size,
                    config.learning_rate,
                    seed_for(config.seed, round_number, dataset.client_ids.index(s) + 1),
                )
                score = classification_metrics(
                    val_y, probabilities(val_x, current).argmax(1), len(dataset.class_names)
                )["macro_f1"]
                if score > best_score:
                    best_score, best_round, best = score, round_number, [w.copy() for w in current]
            pred = _predictor(best, mean, scale, dataset, config, best_round)
            pred.metadata["algorithm"] = "local-only"
            pred.metadata["client_id"] = s
            # Participant IDs may be arbitrary CSV strings; never use them as file paths.
            pred.save(output / "local-models" / f"client-{dataset.client_ids.index(s):03d}.npz")
            local[s] = evaluate(pred, dataset)
    results["local-only mean"] = {
        "test": {
            key: float(np.mean([m[key] for m in local.values()]))
            for key in ("accuracy", "macro_f1", "balanced_accuracy")
        },
        "clients": local,
        "estimated_update_bytes": 0,
        "examples_processed": len(train_y) * config.local_epochs * config.rounds,
    }
    summary = {
        "format_version": 1,
        "kind": "comparison",
        "dataset": dataset.summary(),
        "config": asdict(config),
        "results": results,
        "methodology": "Same architecture and initialization; validation-selected checkpoints. "
        "Local-only is the unweighted mean of each training participant's model on the same unseen test people. "
        "All models use the same pooled-training normalization and shared research validation set. "
        "Equal rounds/epochs do not imply equal computation when participation/dropout differs; see examples processed. "
        "Centralized batches mix participants; federated updates do not.",
    }
    write_json(output / "comparison.json", summary)
    from .report import render_comparison

    render_comparison(summary, output / "report.html")
    return summary


def summarize_runs(paths, output):
    results = [read_json(Path(p) / "metrics.json") for p in paths]
    if not results:
        raise ValueError("Provide at least one run directory.")
    identity = {(r["algorithm"], r["dataset"]["fingerprint"]) for r in results}
    configs = [{k: v for k, v in r["config"].items() if k != "seed"} for r in results]
    if len(identity) != 1 or any(c != configs[0] for c in configs):
        raise ValueError(
            "Summary requires the same dataset and configuration, differing only by seed."
        )
    if len({r["config"]["seed"] for r in results}) != len(results):
        raise ValueError("Summary contains duplicate seeds.")
    scores = np.array([r["test"]["macro_f1"] for r in results])
    summary = {
        "runs": [str(p) for p in paths],
        "seeds": [r["config"]["seed"] for r in results],
        "macro_f1_mean": float(scores.mean()),
        "macro_f1_sample_std": float(scores.std(ddof=1)) if len(scores) > 1 else None,
        "note": "Variation across training seeds, not a population confidence interval.",
    }
    write_json(output, summary)
    return summary
