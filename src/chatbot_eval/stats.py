"""Small statistics in plain Python: Wilson intervals, Cohen's kappa and the sampling-weight helpers.

A leaf module: it imports nothing from the package, so `report` (metrics) and `calibration` (judge
versus human agreement) share one definition of each. Counts may be fractional so that a weighted
estimate can pass its effective sample size (`effective_sample_size`) where a count is expected.
No numpy or scipy: the sample sizes here are in the hundreds.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Hashable, Sequence

Z_95 = 1.96


def wilson_interval(successes: float, total: float, z: float = Z_95) -> list[float] | None:
    """The Wilson score interval [R29] for a proportion, or None when there is nothing to estimate."""
    if total <= 0:
        return None
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(max(0.0, proportion * (1 - proportion) + z * z / (4 * total)) / total) / denominator
    return [max(0.0, center - margin), min(1.0, center + margin)]


def effective_sample_size(weights: Sequence[float]) -> float:
    """Kish's effective sample size: how many equally weighted rows carry the same information."""
    squares = sum(weight * weight for weight in weights)
    return sum(weights) ** 2 / squares if squares > 0 else 0.0


def weighted_rate(
    hits: Sequence[bool], weights: Sequence[float], z: float = Z_95,
) -> dict:
    """A weighted proportion with a Wilson interval computed on the effective sample size.

    The interval is an approximation: it treats the weighted rows as that many equally weighted ones.
    """
    total = sum(weights)
    if total <= 0:
        return {"rate": None, "effective_n": 0.0, "interval_95": None}
    rate = sum(weight for hit, weight in zip(hits, weights) if hit) / total
    effective = effective_sample_size(weights)
    return {"rate": rate, "effective_n": effective, "interval_95": wilson_interval(rate * effective, effective, z)}


def cohen_kappa(
    first: Sequence[Hashable], second: Sequence[Hashable], weights: Sequence[float] | None = None,
    z: float = Z_95,
) -> dict:
    """Cohen's kappa between two labelings of the same rows, optionally weighted per row.

    ``kappa`` is None when chance agreement is already 1 (both raters used one single label), where
    the statistic is undefined. The interval uses the large-sample standard error
    sqrt(po(1-po) / (n(1-pe)^2)) with n the effective sample size, so a weighted kappa gets a wider
    interval than the same rows counted equally.
    """
    if len(first) != len(second) or (weights is not None and len(weights) != len(first)):
        raise ValueError("kappa needs equally long labelings (and weights)")
    row_weights = list(weights) if weights is not None else [1.0] * len(first)
    total = sum(row_weights)
    result = {
        "n": len(first), "effective_n": effective_sample_size(row_weights),
        "observed_agreement": None, "expected_agreement": None, "kappa": None, "interval_95": None,
    }
    if total <= 0:
        return result
    first_share: dict[Hashable, float] = defaultdict(float)
    second_share: dict[Hashable, float] = defaultdict(float)
    observed = 0.0
    for a, b, weight in zip(first, second, row_weights):
        first_share[a] += weight / total
        second_share[b] += weight / total
        if a == b:
            observed += weight / total
    expected = sum(first_share[label] * second_share.get(label, 0.0) for label in first_share)
    result.update(observed_agreement=observed, expected_agreement=expected)
    if expected >= 1:
        return result
    kappa = (observed - expected) / (1 - expected)
    result["kappa"] = kappa
    effective = result["effective_n"]
    if effective > 0:
        error = math.sqrt(max(0.0, observed * (1 - observed)) / (effective * (1 - expected) ** 2))
        result["interval_95"] = [max(-1.0, kappa - z * error), min(1.0, kappa + z * error)]
    return result
