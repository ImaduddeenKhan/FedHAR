# Model card: FedHAR reference classifier

## Intended use

Research and engineering comparison of participant-partitioned activity classification. Model architectures are a small tanh MLP or linear softmax classifier. Each run exports its exact model, normalization, feature names, class names, training config and dataset fingerprint.

## Inputs and outputs

UCI models accept the dataset's 561 published engineered features, in the saved order, not raw accelerometer readings. Custom models accept their imported numeric feature schema. Outputs are activity class indices and uncalibrated probabilities. The default UCI labels are walking, upstairs, downstairs, sitting, standing and lying.

## Evaluation

Use validation participants to select checkpoints and the official held-out test participants for final reporting. Consult `metrics.json` and `report.html` for the model-specific performance and selected round. Synthetic demo results are not evidence of activity recognition in actual sensor data. Multi-seed variation and participant-level errors should accompany conclusions.

## Limitations

- The original benchmark is small and collected in controlled conditions with waist-mounted phones; generalization to bags, wrists, different devices, environments and populations is unestablished.
- The model cannot measure stress, sleep stages, cerebral blood flow, medical conditions, or mental state.
- Participant partitions are simulated in one process, without privacy guarantees.
- Shared training-only normalization and shared validation are experimental conveniences.
- A high probability is not proof of correctness or novelty detection.
- Model quality can differ substantially by class and person. Inspect confusion matrices and per-person scores.
- A checked-in test suite establishes specific software properties, not universal accuracy.

## Reproducibility

Run `fedhar doctor` and save the environment with results. Identical seeds/configuration should reproduce model parameters within the same numerical environment; BLAS/library/platform differences can change floating-point results. Release evidence names the environment actually tested.
