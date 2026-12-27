"""Validated FedAvg aggregation, independent of transport or learning framework."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Update:
    client_id: str
    round: int
    examples: int
    weights: list[np.ndarray]


def aggregate(updates, reference, round_number):
    if not updates:
        raise ValueError("Cannot aggregate an empty round.")
    seen = set()
    for u in updates:
        if not u.client_id or u.client_id in seen:
            raise ValueError("Duplicate or empty client ID in round.")
        seen.add(u.client_id)
        if u.round != round_number:
            raise ValueError("Stale or future client update.")
        if (
            isinstance(u.examples, bool)
            or not isinstance(u.examples, (int, np.integer))
            or u.examples <= 0
        ):
            raise ValueError("Client example count must be a positive integer.")
        if len(u.weights) != len(reference):
            raise ValueError("Client model architecture mismatch.")
        for candidate, expected in zip(u.weights, reference):
            if candidate.shape != expected.shape or not np.isfinite(candidate).all():
                raise ValueError("Client weights have incompatible shapes or nonfinite values.")
    total = sum(u.examples for u in updates)
    return [
        sum((u.examples / total) * u.weights[i] for u in updates) for i in range(len(reference))
    ]
