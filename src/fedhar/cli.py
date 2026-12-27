"""A small, discoverable CLI with actionable errors and no implicit downloads."""

import argparse
import csv
import io
import json
import platform
import sys
import urllib.error
import zipfile
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import __version__
from .data import Dataset, demo_dataset, import_csv, prepare_uci
from .experiment import Config, compare, resume_experiment, run_experiment, summarize_runs
from .metrics import evaluate
from .model import Predictor
from .report import rebuild_report
from .storage import atomic_bytes, read_json, write_json


def training_options(parser):
    parser.add_argument(
        "--config", type=Path, help="JSON training configuration; explicit flags override it"
    )
    for name in ("rounds", "local-epochs", "batch-size", "hidden", "seed"):
        parser.add_argument(f"--{name}", type=int, default=None)
    for name in ("learning-rate", "fraction", "dropout", "mu"):
        parser.add_argument(f"--{name}", type=float, default=None)
    parser.add_argument("--algorithm", choices=["fedavg", "fedprox", "centralized"], default=None)
    parser.add_argument("--quiet", action="store_true", help="Hide per-round progress")


def parser():
    root = argparse.ArgumentParser(
        prog="fedhar",
        description="Federated activity recognition, reproducible on a laptop.",
        epilog="Start offline: fedhar demo --output runs/demo\nNo GPU, account, or app required.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    root.add_argument("--version", action="version", version=f"FedHAR {__version__}")
    commands = root.add_subparsers(dest="command", required=True)
    demo = commands.add_parser(
        "demo", help="Run a complete offline comparison on clearly labeled synthetic data"
    )
    demo.add_argument("--output", type=Path, default=Path("runs/demo"))
    training_options(demo)
    data = commands.add_parser("data", help="Prepare or import a participant-partitioned dataset")
    sub = data.add_subparsers(dest="data_command", required=True)
    prepare = sub.add_parser("prepare", help="Explicitly download UCI HAR, or use a local archive")
    prepare.add_argument("--output", type=Path, default=Path("data/uci-har.npz"))
    prepare.add_argument("--cache", type=Path, default=Path("data/cache"))
    prepare.add_argument("--archive", type=Path)
    prepare.add_argument("--sha256", help="Expected archive digest for verified preparation")
    custom = sub.add_parser(
        "import", help="Import your CSV: participant, split, label, numeric features"
    )
    custom.add_argument("csv", type=Path)
    custom.add_argument("--output", type=Path, required=True)
    inspect = commands.add_parser(
        "inspect", help="Validate a dataset and print splits, labels and provenance"
    )
    inspect.add_argument("data", type=Path)
    for name in ("train", "compare"):
        p = commands.add_parser(
            name,
            help="Train one model"
            if name == "train"
            else "Compare pooled, local-only, FedAvg, FedProx and majority",
        )
        p.add_argument("--data", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
        training_options(p)
    resume = commands.add_parser(
        "resume", help="Resume a checkpoint with unchanged data/configuration"
    )
    resume.add_argument("run", type=Path)
    resume.add_argument("--data", type=Path, required=True)
    resume.add_argument(
        "--rounds", type=int, required=True, help="Total desired rounds, not additional rounds"
    )
    resume.add_argument("--quiet", action="store_true")
    evaluation = commands.add_parser(
        "evaluate", help="Evaluate an exported model against a prepared dataset"
    )
    evaluation.add_argument("model", type=Path)
    evaluation.add_argument("--data", type=Path, required=True)
    evaluation.add_argument("--split", choices=["validation", "test"], default="test")
    evaluation.add_argument("--output", type=Path)
    prediction = commands.add_parser(
        "predict", help="Predict CSV rows with exactly the model's feature header"
    )
    prediction.add_argument("model", type=Path)
    prediction.add_argument("csv", type=Path)
    prediction.add_argument("--output", type=Path, required=True)
    prediction.add_argument(
        "--threshold",
        type=float,
        default=0.0,
        help="Abstain below this uncalibrated probability (0–1)",
    )
    report = commands.add_parser("report", help="Rebuild an offline HTML report from saved results")
    report.add_argument("run", type=Path)
    summary = commands.add_parser(
        "summarize", help="Summarize same-config experiments across distinct seeds"
    )
    summary.add_argument("runs", nargs="+", type=Path)
    summary.add_argument("--output", type=Path, required=True)
    commands.add_parser(
        "doctor", help="Show installation/runtime information without network access"
    )
    return root


def build_config(args):
    values = read_json(args.config) if args.config else {}
    if not isinstance(values, dict):
        raise ValueError("Configuration must be a JSON object.")
    unknown = set(values) - set(asdict(Config()))
    if unknown:
        raise ValueError(f"Unknown configuration keys: {', '.join(sorted(unknown))}")
    if args.command == "demo":
        values = {"rounds": 8, **values}
    for key in asdict(Config()):
        value = getattr(args, key, None)
        if value is not None:
            values[key] = value
    return Config(**values).validate()


def progress(record):
    state = (
        "skipped (no clients available)"
        if record["skipped"]
        else f"{len(record['successful'])}/{len(record['selected'])} clients"
    )
    print(
        f"  round {record['round']:>3} | validation F1 {record['validation_macro_f1']:.3f} | {state}",
        file=sys.stderr,
    )


def fresh_file(path):
    if Path(path).exists():
        raise ValueError(f"Output already exists: {path}. Choose a new path to preserve your work.")


def predict_csv(model_path, csv_path, output, threshold=0.0):
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between zero and one.")
    fresh_file(output)
    model = Predictor.load(model_path)
    with Path(csv_path).open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.reader(stream))
    if not rows or rows[0] != model.feature_names:
        raise ValueError("CSV header must exactly match the model's feature names and order.")
    x = np.array([[float(v) for v in row] for row in rows[1:]])
    p = model.predict_proba(x, rows[0])
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(["row", "prediction", "max_probability", "abstained"])
    for i, scores in enumerate(p, 1):
        maximum = float(scores.max())
        abstained = maximum < threshold
        writer.writerow(
            [
                i,
                "uncertain" if abstained else model.class_names[int(scores.argmax())],
                maximum,
                abstained,
            ]
        )
    atomic_bytes(output, stream.getvalue().encode())


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "doctor":
            print(
                json.dumps(
                    {
                        "fedhar": __version__,
                        "python": platform.python_version(),
                        "numpy": np.__version__,
                        "platform": platform.platform(),
                        "execution": "CPU, single-process simulation",
                        "network_required": False,
                    },
                    indent=2,
                )
            )
        elif args.command == "data":
            fresh_file(args.output)
            if args.data_command == "prepare":
                print("Preparing UCI HAR (about 60 MB if not cached)...", file=sys.stderr)
                ds = prepare_uci(args.output, args.cache, args.archive, args.sha256)
            else:
                ds = import_csv(args.csv, args.output)
            print(
                f"Prepared {len(ds.y):,} rows, {len(ds.client_ids)} training clients: {args.output.resolve()}"
            )
            print(f'Next: fedhar inspect "{args.output}"')
        elif args.command == "inspect":
            print(json.dumps(Dataset.load(args.data).summary(), indent=2))
        elif args.command in {"demo", "train", "compare"}:
            config = build_config(args)
            ds = demo_dataset() if args.command == "demo" else Dataset.load(args.data)
            callback = None if args.quiet else progress
            if args.command == "demo":
                print(
                    "Synthetic offline demo: scores are NOT real-world HAR evidence.",
                    file=sys.stderr,
                )
            if args.command == "train":
                result = run_experiment(ds, args.output, config, progress=callback)
                print(f"Held-out test macro-F1: {result['test']['macro_f1']:.4f}")
            else:
                result = compare(ds, args.output, config, callback)
                print("\nMethod                 Test F1   Test accuracy")
                for name, run in result["results"].items():
                    print(
                        f"{name:<23}{run['test']['macro_f1']:>7.3f}{run['test']['accuracy']:>16.3f}"
                    )
            if args.command == "demo":
                ds.save(args.output / "dataset.npz")
                stream = io.StringIO(newline="")
                writer = csv.writer(stream)
                writer.writerow(ds.feature_names)
                writer.writerows(ds.rows("test")[0][:5])
                atomic_bytes(args.output / "sample.csv", stream.getvalue().encode())
            print(f"\nOpen report: {(args.output / 'report.html').resolve()}")
        elif args.command == "resume":
            result = resume_experiment(
                Dataset.load(args.data), args.run, args.rounds, None if args.quiet else progress
            )
            print(
                f"Completed {result['rounds_completed']} rounds. Test macro-F1: {result['test']['macro_f1']:.4f}"
            )
        elif args.command == "evaluate":
            result = evaluate(Predictor.load(args.model), Dataset.load(args.data), args.split)
            if args.output:
                fresh_file(args.output)
                write_json(args.output, result)
            print(json.dumps(result, indent=2))
        elif args.command == "predict":
            predict_csv(args.model, args.csv, args.output, args.threshold)
            print(
                f"Predictions saved: {args.output.resolve()} (probabilities are not calibrated confidence)"
            )
        elif args.command == "report":
            print(rebuild_report(args.run).resolve())
        elif args.command == "summarize":
            fresh_file(args.output)
            print(json.dumps(summarize_runs(args.runs, args.output), indent=2))
        return 0
    except KeyboardInterrupt:
        print(
            "\nInterrupted. Completed rounds are checkpointed; use 'fedhar resume' to continue.",
            file=sys.stderr,
        )
        return 130
    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        zipfile.BadZipFile,
        urllib.error.URLError,
    ) as exc:
        print(f"fedhar: {exc}", file=sys.stderr)
        print(
            "Use 'fedhar --help' for commands. Existing successful checkpoints are preserved.",
            file=sys.stderr,
        )
        return 2
