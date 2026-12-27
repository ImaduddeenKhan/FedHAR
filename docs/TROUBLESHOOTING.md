# Troubleshooting

**`fedhar` is not found:** activate the environment used for installation. `python -m fedhar --help` is equivalent to the console command.

**PowerShell blocks activation:** you can use `.venv\Scripts\python.exe -m fedhar ...` directly without changing execution policy.

**An output already exists:** choose a new run path, or use `resume` for an existing training checkpoint. The tool intentionally protects previous experiments.

**Resume says the configuration changed:** only total target rounds may change. Start a new run for a new learning rate, seed, dataset, fraction, or algorithm. Changing even one dataset value changes its fingerprint.

**A run is locked:** inspect the PID inside the lock file, verify that process has stopped, and only then remove the stale lock. This can happen after forced termination or power loss.

**Download is unavailable:** obtain the archive from the official UCI page on a connected machine, transfer it, and pass `data prepare --archive PATH`. The synthetic `demo` and test suite never require downloads. A failed download does not create a prepared dataset.

**CSV needs fields:** include `participant,split,label` and at least one numeric feature. Supported splits are exactly `train`, `validation`, `test`. Every participant must belong to exactly one split; at least two train participants and two classes are required. Do not fill unknown labels with a constant.

**Feature names/order differ:** use the exact header stored in `Predictor.load(path).feature_names`. UCI feature names are prefixed by their index to make repeated source names unique. Do not feed raw sensor channels to an engineered-feature model.

**A custom dataset scores poorly:** inspect labels, units, participant diversity and splits; compare with the centralized baseline. A local client may have few classes. Increasing rounds is not a substitute for good data, and the test set must not become your tuning set.

**Macro-F1 differs from accuracy:** F1 weights classes equally; accuracy weights rows equally. Per-client F1 uses all declared labels, even if some are absent. Read support counts and the methodology.

**Training diverged:** lower the learning rate and inspect feature scales or pathological outliers. Nonfinite values are rejected before fitting.

**FedProx looks like FedAvg:** small `mu`, few local steps or relatively similar clients can produce similar updates. Do not claim an improvement without measured evidence.

**Can I use real sensitive user data?** The local tool can process local files, but it does not create privacy boundaries between clients and the host. Use appropriately authorized data and do not present the simulator as a secure distributed deployment.
