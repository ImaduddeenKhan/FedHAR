# FedHAR development plan

This plan supersedes the earlier mobile-app proposal. Deliver a Python library and CLI, not an app.

## User outcome

A researcher or engineer can answer: "How much predictive quality and communication do I trade when I train across separate participants rather than pool their activity records?" One offline demo explains the workflow; a real UCI HAR benchmark and a custom-CSV importer make it reusable. Reports must distinguish synthetic demonstrations from actual data and simulation from deployment.

## Delivery order

1. Package and data contracts: installable source layout, explicit downloads, participant-separated train/validation/test, provenance and finite-value checks. Never reuse the old single-label data.
2. Learning core: deterministic NumPy neural classifier, train-only normalization, FedAvg, FedProx, weighted aggregation and validation-selected checkpoints. No accelerator or large framework needed.
3. Experiment lifecycle: seeded participation/dropout, atomic restartable checkpoints, dataset/config identity checks, centralized/local/majority comparisons, communication accounting and held-out metrics.
4. Developer experience: offline demo, prepare/inspect/train/compare/resume/evaluate/predict/report/doctor commands; actionable errors; zero mandatory cloud accounts; safe exported artifacts.
5. Reusable API and custom data: explicit feature/class schema, participant isolation, useful import errors, predictable model loading.
6. Evidence: meaningful unit tests, tiny-fixture learning, numerical gradient check, restart equivalence, CLI end-to-end, real UCI run, wheel installation test and generated report inspection.
7. Repository handoff: quickstart, architecture, methodology, model card, security/contribution guidance, CI, Docker, examples, citation, license for new code, and third-party attribution. No GitHub publishing in this step.

## Scope boundaries

This version is a single-process federated-learning simulator. Each client optimizes only its partition, but the host process can access every partition. It is not a production remote-client service and offers neither secure aggregation nor differential privacy. Native aggregation avoids coupling a lightweight experimental tool to a deployment framework. Network transport and Flower interoperability can be future adapters, not untested promises.

Use the published 561-dimensional UCI representation initially. Do not pretend it is a raw-sensor streaming model. No stress/brain-health claims. Copy no old research implementation; reuse the client/aggregation concepts only.

## Acceptance

- A fresh environment can install the wheel and run the offline demo.
- Real UCI data can be prepared without unsafe ZIP extraction, with source checksum recorded and optional expected-checksum verification.
- Participant leakage and one-class/dummy training data fail validation.
- Tests establish gradient/aggregation correctness and exact interrupted/resumed learning equivalence.
- Validation selects models; final test data never selects a round.
- Comparison reports show predictive quality, per-participant/per-class outcomes, successful-update byte estimates and compute budgets, including caveats.
- No output silently overwrites an existing run, and errors preserve valid checkpoints.
- Reports are portable HTML with no CDN, telemetry or server dependency.
- Test/benchmark/package evidence and unresolved limitations are reported honestly.

## Performance and quality

Measure on the actual machine. Do not promise a fixed accuracy. Run real-data seeds with a fixed configuration, report dispersion, and preserve each run. FedAvg need not outperform centralized training. The synthetic fixture proves execution only.

## Reuse assessment

The previous federated folder contributes lifecycle ideas (receive weights, local fitting, weighted aggregation, checkpointing). Its model, preprocessing, saved weights and labels are replaced. EdgeAISim remains an untouched historical reference for later availability/energy simulation. Licensing of old code is therefore not inherited into this independently implemented package.
