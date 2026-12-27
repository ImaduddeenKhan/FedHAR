import csv
import subprocess
import sys

from fedhar.cli import main
from fedhar.report import rebuild_report


def test_complete_cli_workflow(tmp_path, capsys):
    run = tmp_path / "demo"
    assert main(["demo", "--output", str(run), "--rounds", "2", "--quiet"]) == 0
    assert "NOT real-world" in capsys.readouterr().err
    assert main(["inspect", str(run / "dataset.npz")]) == 0
    assert (
        main(
            [
                "evaluate",
                str(run / "fedavg/model.npz"),
                "--data",
                str(run / "dataset.npz"),
                "--output",
                str(run / "evaluation.json"),
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "predict",
                str(run / "fedavg/model.npz"),
                str(run / "sample.csv"),
                "--output",
                str(run / "predictions.csv"),
                "--threshold",
                "1",
            ]
        )
        == 0
    )
    with (run / "predictions.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 5 and all(r["prediction"] == "uncertain" for r in rows)
    assert (
        main(
            [
                "resume",
                str(run / "fedavg"),
                "--data",
                str(run / "dataset.npz"),
                "--rounds",
                "3",
                "--quiet",
            ]
        )
        == 0
    )
    assert main(["report", str(run)]) == 0
    assert main(["doctor"]) == 0
    assert main(["demo", "--output", str(run), "--rounds", "1", "--quiet"]) == 2
    assert "Traceback" not in capsys.readouterr().err


def test_help_entrypoint():
    result = subprocess.run(
        [sys.executable, "-m", "fedhar", "--help"], capture_output=True, text=True
    )
    assert result.returncode == 0
    assert "demo" in result.stdout and "resume" in result.stdout


def test_invalid_config_actionable_error(tmp_path, capsys):
    config = tmp_path / "bad.json"
    config.write_text('{"rouds": 1}')
    assert main(["demo", "--output", str(tmp_path / "run"), "--config", str(config)]) == 2
    assert "Unknown configuration keys" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


def test_missing_dataset_error(tmp_path, capsys):
    assert main(["inspect", str(tmp_path / "missing.npz")]) == 2
    assert "Traceback" not in capsys.readouterr().err


def test_report_escapes_untrusted_labels(dataset, tmp_path):
    from fedhar.experiment import Config, run_experiment

    dataset.class_names[0] = '<script>alert("bad")</script>'
    run_experiment(dataset, tmp_path / "run", Config(rounds=1))
    report = rebuild_report(tmp_path / "run").read_text(encoding="utf-8")
    assert "<script>" not in report
    assert "&lt;script&gt;" in report
    assert "https://" not in report
