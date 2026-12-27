# Contributing

Start with the README's offline demo, then read the methodology. Contributions should improve a measurable user outcome: reliable data preparation, clearer errors, reproducible experiments, useful reporting, or validated learning behavior.

## Local setup

```bash
python -m venv .venv
# Activate the environment for your shell.
python -m pip install -e ".[dev]"
ruff check .
ruff format --check .
pytest --cov=fedhar
python -m build
```

Keep tests offline and deterministic. Use small synthetic fixtures for software tests; identify them as artificial. Do not check in environments, real participant data, credentials or large model artifacts.

## Pull requests

Explain the user-visible problem, the resulting behavior, how it was checked, and any changed evaluation assumptions. Preserve existing data and output files. Include numerical/reference tests for changes to optimization, aggregation, metrics, splitting or preprocessing. For a new algorithm, compare it against an existing baseline under declared budgets; do not claim superiority from one run.

For a dataset adapter, document origin, license, feature units, participant identities, split design, label meaning and leakage risks. For API changes, update the example and CLI help. New dependencies need a clear benefit relative to installation and maintenance cost.

Contributions are provided under this repository's license. Establish permission before contributing third-party code. Publication URLs and maintainer contact information should be configured when the repository is created; this local development copy does not invent them.
