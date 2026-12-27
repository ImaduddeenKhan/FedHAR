# Local validation evidence

Verified on Windows with Python 3.12.1, NumPy 2.5.5 and threadpoolctl 3.8.0. Exact development dependencies are in `requirements-tested.txt`; that file is a snapshot of this environment, not a universal cross-platform lock.

## Automated checks

- 64 tests passed after the release-readiness review; total statement coverage 93%.
- Ruff lint and formatting checks passed.
- Source distribution and wheel built successfully.
- Editable installation succeeded.
- A separate wheel-only virtual environment runs the offline CLI demo; source imports are disabled with Python's `-I` option.

The suite covers mathematical gradients, sample-weighted aggregation, FedProx drift, data leakage rejection, model export/import, checkpoint restart equivalence, unavailable rounds, safe report rendering and CLI workflows. Coverage is not a claim that every possible input or deployment is tested.

## Real UCI benchmark

Default 30 rounds, two local epochs, batch size 64, learning rate 0.05, hidden width 32, full participation, no dropout. Official test participants are held out; validation participants select the checkpoint. Source features are the published 561-dimensional representation.

| Method, seed 42 | Test macro-F1 | Test accuracy |
|---|---:|---:|
| Centralized | 0.928 | 0.927 |
| FedAvg | 0.925 | 0.926 |
| FedProx | 0.925 | 0.926 |
| Local-only mean | 0.778 | 0.785 |
| Majority | 0.051 | 0.182 |

FedAvg seeds 42, 43 and 44: mean test macro-F1 **0.926397**, sample standard deviation **0.001534**. This is variation across training seeds, not a population confidence interval. The configuration was not tuned against these final test scores.

Generated local evidence lives in `runs/uci-comparison`, `runs/uci-seed43`, `runs/uci-seed44` and `runs/uci-seed-summary.json`. These directories and downloaded data are excluded from source distributions and Git. Reproduce with the README commands; exact results can vary with numerical libraries.

## Not verified or not implemented

GitHub Actions is configured but has not been executed on a remote repository. Linux/Python-version matrix jobs and Docker are provided but not locally verified here. Reports have automated content/escaping checks; no browser-based visual acceptance test was completed. No remote-client federation, cryptographic aggregation, differential privacy, medical evaluation, live sensor inference or mobile application is implemented. This is an end-to-end local research toolkit.

Before public launch, set maintainer/private reporting contacts, run the CI matrix and container build, inspect release artifacts, and publish an actual versioned repository. No GitHub or PyPI publication has occurred.
