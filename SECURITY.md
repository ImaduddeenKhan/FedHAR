# Security and privacy

FedHAR 0.1 is a local research simulator. It has no authentication boundary between simulated participants and the host, no remote service, no differential privacy, and no secure aggregation. It must not be marketed as a privacy-guaranteeing production federation.

NPZ loading disables pickle. Dataset archives are read by exact expected members, never blindly extracted. User-controlled strings are escaped in HTML. Only explicit dataset preparation uses a network connection. Logs and reports may contain participant identifiers and aggregate/per-participant scores; use pseudonymous identifiers and keep artifacts appropriately protected.

Numeric validation and bounded expected archive members do not make arbitrary hostile files safe from all memory-exhaustion conditions. Process only appropriately trusted, size-checked data/model files in resource-limited environments when necessary. Model updates in this simulator are locally generated; parameter-shape validation is not Byzantine robustness.

Before a hosted public release, enable GitHub private vulnerability reporting and set a maintained security contact. If private reporting is available, use it for sensitive reports. Otherwise request a private reporting channel without posting exploit payloads, secrets or personal data in a public issue. No private reporting endpoint is configured by this local implementation.

Please report affected versions, expected/observed behavior and a minimal nonsensitive reproducer. Future network/privacy integrations require a separately documented threat model and verification of established implementations.
