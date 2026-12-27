# Your first experiment

You need Python and a terminal, not machine-learning infrastructure. Install using the README's commands first.

## 1. Check the installation

```bash
python -m fedhar doctor
```

Use your virtual environment's Python. This prints versions and confirms the execution mode; it does not contact a server.

## 2. Try an offline example

```bash
python -m fedhar demo --output runs/my-first-experiment
```

Open `runs/my-first-experiment/report.html` by double-clicking it. The data is artificial. Compare the methods to understand the workflow, not to infer real-world accuracy.

## 3. Use the trained model

```bash
python -m fedhar predict runs/my-first-experiment/fedavg/model.npz runs/my-first-experiment/sample.csv --output my-predictions.csv
```

The CSV contains five predictions, their uncalibrated maximum probabilities, and whether a threshold caused abstention. The model artifact includes the expected feature ordering and preprocessing.

## 4. Understand the output

| File | Purpose |
|---|---|
| `report.html` | Human-readable comparison |
| `comparison.json` | Full machine-readable results |
| `fedavg/model.npz` | Selected model, labels and preprocessing |
| `fedavg/checkpoint.npz` | Resume training after interruption |
| `fedavg/history.csv` | Validation quality by round |
| `sample.csv` | Example inputs with the required feature header |

## 5. Move to real data

```bash
python -m fedhar data prepare --output data/uci-har.npz
python -m fedhar compare --data data/uci-har.npz --output runs/my-real-benchmark --config configs/benchmark.json
```

This explicitly downloads public data. The benchmark measures activity classification on unseen participants using published engineered features. It does not process raw phone sensor streams.

For your own data, use `python -m fedhar data import your-data.csv --output data/custom.npz`; see the README schema. Always assign participants to splits before creating overlapping windows. Do not reuse test results to choose hyperparameters.

Existing output? Pick a new directory. Interrupted training? See `python -m fedhar resume --help`. For more, run `python -m fedhar --help` or read the troubleshooting guide.
