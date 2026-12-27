# Methodology and architecture

## Why a lightweight local simulator?

This tool makes the learning experiment reproducible before introducing transport, device orchestration or privacy protocols. A client receives a common model, trains only on its own participant's rows, and returns parameters. The coordinator averages parameters by local example count. All computation occurs in one process: there is no isolation from the host.

NumPy keeps the math inspectable and installation small. This release has no dependency on Flower and does not claim Flower interoperability. It can serve as a reference implementation for a future tested adapter.

## Data

UCI HAR is used through its published 561 engineered features. Original preprocessing belongs to the dataset authors; this package does not reproduce a live sensor pipeline. UCI provides a participant-separated official train/test split. Validation uses participants 5, 16 and 25 from the training side, leaving 18 client partitions and nine test participants.

Additional z-score statistics are fitted exclusively on the final training rows. The same transform is used across all methods and saved in the model. For the simulation this uses pooled training statistics; a real federation would need a justified alternative. The local-only benchmark also receives that common transform and shared research validation set, so it is not an entirely isolated deployment baseline.

Imported CSVs must declare train/validation/test splits. The validator rejects participant overlap and classes missing from training. It cannot infer whether your features secretly encode labels, whether participant IDs are truthful, or whether windows were split incorrectly before import. Dataset provenance and domain review remain necessary.

## Classifier and optimization

Default: 561 → 32 tanh units → 6 softmax outputs for UCI, with cross-entropy and minibatch SGD. Dimensions adapt to custom data. `--hidden 0` selects a linear softmax classifier. Initialization, shuffles and participation are deterministic given seed and numerical environment. Features are normalized with stored mean and scale; constant features have scale one.

FedAvg averages full locally trained parameter arrays, weighted by local example count. FedProx adds `mu / 2 * ||w - round_start||²` to each client's objective. It penalizes both weights and biases. Each client starts from the same round parameters and has no persistent optimizer state.

The selected client count is `ceil(fraction * clients)`, with a minimum of one. Each selected client independently drops before training with probability `dropout`. An empty round leaves the model unchanged. Sampling is uniform over participants; the aggregate is sample-weighted among successful participants. No statement of robustness against malicious clients is made.

## Validation and baselines

Every round evaluates the common validation set. The highest validation macro-F1 selects the exported model, with earlier rounds winning ties. Round zero can be retained if initialization is best or all clients drop out. Test labels never affect normalization, updates or model selection.

Centralized training pools all training participants into shuffled batches. Local-only trains an independent model for every training participant, then evaluates each on the same held-out people; the headline is the unweighted mean of those models' metrics. It is not a voting ensemble. Majority predicts the most common training label.

Default comparisons share neural architecture, initialization, local epoch count and number of rounds. At full participation without dropout they process the same aggregate number of training examples, but optimizer steps and batching differ. Partial participation changes the budget; reports expose examples processed. No claim of equally tuned optimal algorithms is made.

## Metrics

Accuracy is the fraction of correct predictions. Macro-F1 is the mean F1 across all declared classes; an absent class contributes zero. Balanced accuracy averages recall over classes present in the evaluation subset. Per-participant macro-F1 uses the same global label set, so class support must be considered when interpreting custom data.

Reported probabilities are uncalibrated softmax values. An optional abstention threshold is a convenience, not a validated out-of-distribution detector. Cross-seed standard deviation is not a confidence interval over unseen people.

Modeled communication is `2 × model_array_bytes × successful_clients` per round, using float64 arrays. It excludes failed transfers, protocol headers, compression, encryption and setup. Centralized data movement and normalization-statistics exchange are not included. Training time is local wall time and must not be interpreted as distributed latency or energy.

## Artifacts and recovery

Each round atomically replaces a pickle-free checkpoint containing current parameters, best parameters, history, configuration and dataset fingerprint. Seeds are derived from round/client identifiers, so resume does not depend on an implicit mutable RNG state. Resume rejects changed configuration/data and permits an increased target round count.

An exclusive lock prevents concurrent writers. A hard process kill can leave a stale lock. Failed rounds do not replace the preceding committed checkpoint. Models include parameter shapes, exact feature/class order and normalization; prediction rejects mismatched schemas.

The HTML report is generated from metrics JSON, contains no JavaScript/CDN dependency, and escapes labels supplied by users. Run folders are intentionally not overwritten. Models are NPZ numeric arrays loaded with `allow_pickle=False`, never arbitrary pickled Python objects.

## Next integrations

Useful future work includes a tested Flower transport adapter, an alternative raw-signal dataset adapter, participant-bootstrap uncertainty, and resource-aware participation. Each needs its own evidence. Secure aggregation and differential privacy would use established implementations and explicit privacy accounting; they are not part of this release.

References: [UCI HAR](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones), [FedAvg paper](https://proceedings.mlr.press/v54/mcmahan17a.html), [FedProx paper](https://arxiv.org/abs/1812.06127).
