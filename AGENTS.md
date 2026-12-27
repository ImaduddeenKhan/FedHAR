# Working with FedHAR

FedHAR compares centralized, local-only and federated activity classification in a local simulator. Start in the directory containing `pyproject.toml`.

1. Create an environment with `python -m venv .venv` and activate it for your shell. On Windows PowerShell you can instead replace `python` below with `.venv\Scripts\python.exe`.
2. Install with `python -m pip install -e ".[dev]"`.
3. Run `python -m fedhar demo --output runs/agent-demo` and open its `report.html`. Use a new output directory on each run.
4. Before proposing changes, run `python -m ruff check .`, `python -m ruff format --check .`, and `python -m pytest --cov=fedhar`.

The CLI lives in `src/fedhar/cli.py`. Data contracts are in `data.py`, training in `experiment.py`, aggregation in `federation.py`, and HTML rendering in `report.py`. See [methodology](docs/METHODOLOGY.md) for evaluation rules.

Keep smoke tests offline and use synthetic fixtures. Download public UCI data only for an explicitly requested benchmark. Preserve participant-disjoint splits, train-only normalization, and validation-based checkpoint selection. Keep datasets, models, local runs and environments out of commits. Describe FedHAR as a local simulator.
