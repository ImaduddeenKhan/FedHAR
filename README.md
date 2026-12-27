# FedHAR

[Download v0.1.0](https://github.com/ImaduddeenKhan/FedHAR/releases/tag/v0.1.0) · [First experiment](docs/FIRST_EXPERIMENT.md) · [Agent setup](AGENTS.md) · [Contribute](CONTRIBUTING.md)

<details>
<summary>Set up FedHAR with your coding agent</summary>

Open this repository in Codex, Cursor, Claude Code, or Copilot and paste:

> Read AGENTS.md, install FedHAR in a local virtual environment, and run the offline demo. Show me where to open the report and explain the difference between the centralized and federated results.

</details>

Star the repository on GitHub if you want to bookmark it and show support.

[![Tests and package](https://github.com/ImaduddeenKhan/FedHAR/actions/workflows/ci.yml/badge.svg)](https://github.com/ImaduddeenKhan/FedHAR/actions/workflows/ci.yml)

```bash
git clone https://github.com/ImaduddeenKhan/FedHAR.git
cd FedHAR
```

![Federated learning: participants train locally, send model updates, and receive an averaged model](docs/assets/federation.svg)

**Find out what you gain—and give up—by training activity models across separate participants.**

FedHAR is a lightweight Python library and command-line toolkit for reproducible federated human activity recognition. Run FedAvg and FedProx, compare them with pooled and local-only training, inspect failures by activity and participant, and export a model you can actually load and use.

**No app. No cloud account. No GPU.** The core depends only on NumPy and threadpoolctl. Reports are standalone HTML files that work offline.

> **Scope:** this release simulates clients in one process. Clients train on separate partitions, but the host can access all data. It is not a remote federation service and does not provide secure aggregation or differential privacy. The UCI model consumes published engineered features, not arbitrary raw phone samples.

## Try the complete workflow

Download or clone this repository, open a terminal in its root (the directory containing `pyproject.toml`), then choose your operating system. Python 3.10 or newer is required; Python 3.12 is the locally tested version.

**Windows PowerShell** — no activation or execution-policy changes needed:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install .
.venv\Scripts\python -m fedhar demo --output runs/demo
Start-Process runs/demo/report.html
```

**macOS / Linux:**

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
fedhar demo --output runs/demo
```

Open `runs/demo/report.html`. The demo compares **majority, local-only, centralized, FedAvg and FedProx** using artificial data. It demonstrates the workflow; its scores are not real-world evidence.

On Windows, use `.venv\Scripts\python -m fedhar` wherever the examples below say `fedhar`, or activate `.venv\Scripts\Activate.ps1`. The first installation needs internet; the demo works offline afterward. A small comparison should finish in seconds to a minute depending on your machine.

**Prefer a guided example?** Follow [your first experiment](docs/FIRST_EXPERIMENT.md). For an animated explanation with a pause control, open [the interactive walkthrough](docs/how-it-works.html) in your browser. GitHub may display SVG animation as a static image; all diagram labels remain readable.

```bash
fedhar predict runs/demo/fedavg/model.npz runs/demo/sample.csv --output predictions.csv
```

Already used `runs/demo`? Choose another output directory. FedHAR deliberately refuses to overwrite an experiment.

## Walk through your first experiment

The screenshots use the v0.1.0 release wheel and output from an actual run of the synthetic demo. Use the copyable commands above to follow along.

<details open>
<summary>1. Install and run the demo</summary>

![Windows commands for installing FedHAR and the demo output comparing five methods](docs/assets/walkthrough-quickstart.png)

</details>

<details open>
<summary>2. Read the comparison report</summary>

![FedHAR report showing macro-F1, accuracy, examples processed, and modeled update traffic for each method](docs/assets/walkthrough-report.png)

Start with **Macro-F1**, which gives each activity equal weight. Check **Accuracy** for the fraction of correct predictions and **Examples processed** for the amount of training work. **Modeled MiB** estimates model traffic for successful federated clients. The report leaves centralized data transfer outside that estimate.

Open the **FedAvg detailed report** from the comparison page to see which activities the model confuses and how it performs on each held-out participant. The synthetic scores illustrate the workflow. Run the UCI benchmark below to see results from recorded activity data.

</details>

## Run the real activity benchmark

```bash
# Explicit network operation: downloads about 60 MB from UCI.
fedhar data prepare --output data/uci-har.npz
fedhar inspect data/uci-har.npz

# Compare five methods using the same neural architecture and initial weights.
fedhar compare --data data/uci-har.npz --output runs/uci-comparison --config configs/benchmark.json
```

Open `runs/uci-comparison/report.html`. Each neural method also has a detailed report, exported model, metrics and checkpoint. The local-only result is the mean performance of individual participants' models on the same unseen test people; it is not an ensemble.

The official UCI test people remain untouched. Participants 5, 16 and 25 from the official training side form validation; the remaining 18 training participants are the clients. Checkpoints are selected by validation macro-F1. Test results are computed after training, not used to select a round.

To reuse a local archive or verify an expected digest:

```bash
fedhar data prepare --archive "UCI HAR Dataset.zip" --output data/har.npz --sha256 YOUR_EXPECTED_DIGEST
```

Without `--sha256`, the checksum is recorded for provenance, not independently verified. The downloader reads only expected ZIP members and never extracts arbitrary archive paths.

## Train, interrupt, resume

```bash
fedhar train --data data/uci-har.npz --output runs/fedavg-42 --rounds 30 --seed 42
fedhar train --data data/uci-har.npz --output runs/fedprox-42 --algorithm fedprox --mu 0.01 --fraction 0.6 --dropout 0.1

# --rounds means the final total, not additional rounds.
fedhar resume runs/fedavg-42 --data data/uci-har.npz --rounds 50
fedhar evaluate runs/fedavg-42/model.npz --data data/uci-har.npz
fedhar report runs/fedavg-42
```

Rounds are checkpointed atomically. Resume checks the full dataset identity and all training settings; only the total round count may change. Dropout and client selection are seeded per round, so a resumed run matches an uninterrupted one under the same numerical environment. A completely unavailable round keeps the previous model and records the skip.

If a process is forcibly killed, a `.RUNNAME.fedhar.lock` file may remain beside the run directory. Remove it **only after verifying that its owning process is no longer running**, then resume. Ordinary interrupts release the lock automatically.

## Bring your own participants

Supply a CSV with explicit participant, split and label columns plus numeric features:

```csv
participant,split,label,feature_a,feature_b
person_01,train,walking,0.4,0.9
person_02,train,sitting,0.1,0.2
person_03,validation,walking,0.3,0.8
person_04,test,sitting,0.2,0.1
```

This illustrates the schema; use enough examples for meaningful training. Every class must occur in training, at least two training participants are required, and no participant may appear in more than one split. Split participants/sessions **before** forming overlapping windows. Use additional participant cohorts for validation and test.

```bash
fedhar data import your-data.csv --output data/custom.npz
fedhar compare --data data/custom.npz --output runs/custom
```

Prediction CSVs contain **only feature columns in the exact saved order**. Labels map alphabetically for imported data; the mapping is stored in every model. Probability outputs are not calibrated confidence. `predict --threshold 0.8` can abstain, but it is not a guarantee of unfamiliar-activity detection.

## Use the Python API

```python
from fedhar.data import Dataset
from fedhar.experiment import Config, run_experiment
from fedhar.model import Predictor

data = Dataset.load("data/uci-har.npz")
result = run_experiment(data, "runs/python-api", Config(rounds=30, algorithm="fedprox"))
model = Predictor.load("runs/python-api/model.npz")
labels = model.predict(data.rows("test")[0][:5], data.feature_names)
print([model.class_names[i] for i in labels])
```

The aggregation primitive is public (`fedhar.federation.Update`, `aggregate`) and independent of the classifier. It validates round identity, unique clients, parameter shapes, finite weights, and example counts.

## What the report answers

- How does federated quality compare with local-only and pooled training?
- Which classes and unseen participants perform poorly?
- How did validation scores evolve, and which checkpoint was selected?
- How many examples were processed, and how large were the modeled update payloads?
- What data fingerprint, configuration and environment produced these results?

The communication estimate counts successful clients' full float64 model download/upload, not measured network traffic. Centralized data-upload cost is not modeled. Shared normalization uses pooled **training-only** statistics; this is explicitly a research convenience, not private federated preprocessing.

## Repeat across seeds

```bash
fedhar train --data data/uci-har.npz --output runs/seed42 --seed 42
fedhar train --data data/uci-har.npz --output runs/seed43 --seed 43
fedhar train --data data/uci-har.npz --output runs/seed44 --seed 44
fedhar summarize runs/seed42 runs/seed43 runs/seed44 --output seed-summary.json
```

The summary checks matching data/configurations and distinct seeds. Its standard deviation describes training-seed variation, not population uncertainty.

## Development and verification

```bash
python -m pip install -e ".[dev]"
ruff check .
ruff format --check .
pytest --cov=fedhar --cov-report=term-missing
python -m build
```

Tests cover numerical gradients, tiny-fixture learning, weighted aggregation, leakage rejection, archive parsing, model roundtrips, restart equivalence, dropout, non-overwriting outputs, report escaping and the end-to-end CLI. Tests run offline. A real-data benchmark is a separate evaluation, not a network-dependent unit test.

Runtime target: Python 3.10–3.13. Local verification and the checked-in CI matrix are described in [validation](docs/VALIDATION.md); a configured CI job is not evidence that it has already run on GitHub.

## Read more

- [Development plan](DEVELOPMENT_PLAN.md)
- [Methodology and architecture](docs/METHODOLOGY.md)
- [Model card and limitations](docs/MODEL_CARD.md)
- [Troubleshooting](docs/TROUBLESHOOTING.md)
- [Contribution guide](CONTRIBUTING.md)
- [GitHub release checklist](docs/RELEASING.md)
- [Security and data handling](SECURITY.md)
- [Third-party attribution](THIRD_PARTY_NOTICES.md)

New code is MIT licensed. UCI data retains its own attribution requirements. No code or weights were copied from the historical EdgeAISim or stress-detection implementations. Source is available on GitHub; no PyPI package has been published. Install from this repository.
