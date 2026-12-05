"""Small statistics in plain Python: Wilson intervals, Cohen's kappa, paired comparison and sampling-weight helpers.

A leaf module: it imports nothing from the package, so `report` (metrics, run comparison) and `calibration` (judge
versus human agreement) share one definition of each. Counts may be fractional so that a weighted
estimate can pass its effective sample size (`effective_sample_size`) where a count is expected.
`mcnemar_exact` and `paired_difference` test and bound the change of a rate between two runs on the same questions;
`cluster_bootstrap_intervals` gives percentile intervals when whole clusters of rows are resampled together.
No numpy or scipy: the sample sizes here are in the hundreds.
"""
from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Hashable, Sequence

Z_95 = 1.96


def safe_rate(numerator: float, denominator: float) -> float | None:
    """``numerator / denominator``, or None when the denominator is zero (a rate with nothing to count)."""
    return numerator / denominator if denominator else None


def percent(value: float | None, unavailable: str = "n/a") -> str:
    """A rate as ``12.3%``, or ``unavailable`` for None (the caller names the missing value in its own language)."""
    return unavailable if value is None else f"{value:.1%}"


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


def mcnemar_exact(current_only: int, previous_only: int) -> float:
    """Two-sided exact McNemar test [R37] on the discordant pairs: the chance of a split this lopsided under no change.

    Only pairs that changed carry information, so the test is a binomial(b + c, 1/2) test; 1.0 when none changed.
    """
    changed = current_only + previous_only
    if changed == 0:
        return 1.0
    smaller = min(current_only, previous_only)
    tail = sum(math.comb(changed, k) for k in range(smaller + 1)) / 2**changed
    return min(1.0, 2 * tail)


def paired_difference(both: int, current_only: int, previous_only: int, neither: int, z: float = Z_95) -> dict:
    """Difference of two paired proportions (current minus previous) with Newcombe's method-10 interval [R38].

    ``both``, ``current_only``, ``previous_only`` and ``neither`` count the pairs by what happened in the two
    runs. The interval combines the two Wilson intervals through the correlation of the pairs, so
    two runs that mostly agree give a much narrower interval than treating them as independent samples.
    ``interval_95`` is None when there are no pairs.
    """
    pairs = both + current_only + previous_only + neither
    result = {"pairs": pairs, "delta": None, "interval_95": None}
    if pairs == 0:
        return result
    p_current = (both + current_only) / pairs
    p_previous = (both + previous_only) / pairs
    delta = p_current - p_previous
    result["delta"] = delta
    low_c, high_c = wilson_interval(both + current_only, pairs, z)
    low_p, high_p = wilson_interval(both + previous_only, pairs, z)
    marginals = (both + current_only) * (previous_only + neither) * (both + previous_only) * (current_only + neither)
    phi = 0.0
    if marginals > 0:
        cross = both * neither - current_only * previous_only
        correction = cross - pairs / 2 if cross > pairs / 2 else 0.0 if cross >= 0 else cross
        phi = correction / math.sqrt(marginals)
    lower_gap = math.sqrt(max(0.0, (p_current - low_c) ** 2 + (high_p - p_previous) ** 2
                              - 2 * phi * (p_current - low_c) * (high_p - p_previous)))
    upper_gap = math.sqrt(max(0.0, (high_c - p_current) ** 2 + (p_previous - low_p) ** 2
                              - 2 * phi * (high_c - p_current) * (p_previous - low_p)))
    result["interval_95"] = [max(-1.0, delta - lower_gap), min(1.0, delta + upper_gap)]
    return result


def cluster_bootstrap_intervals(
    tables: dict[str, dict[Hashable, tuple[int, int]]], *, iterations: int, seed: int, level: float = 0.95,
) -> dict[str, list[float] | None]:
    """Percentile bootstrap intervals for several rates, resampling whole clusters of rows (D42).

    ``tables[rate][cluster] = (hits, rows)``. Rows of one cluster (a question and its phrasings) move together, so
    the interval reflects how few independent clusters there are, which the row-level Wilson interval ignores.
    Every iteration draws one resample of all clusters and applies it to every rate, which keeps the rates
    consistent and makes the cost one pass per rate. A rate with no rows in a resample skips it; a rate with
    no rows at all, or ``iterations`` of 0, gives None. Seeded; the same input and seed give the same intervals.
    """
    result: dict[str, list[float] | None] = {name: None for name in tables}
    clusters = sorted({cluster for table in tables.values() for cluster in table}, key=str)
    if iterations <= 0 or not clusters:
        return result
    columns = {
        name: ([table.get(cluster, (0, 0))[0] for cluster in clusters], [table.get(cluster, (0, 0))[1] for cluster in clusters])
        for name, table in tables.items() if sum(rows for _, rows in table.values()) > 0
    }
    rng = random.Random(seed)
    draws: dict[str, list[float]] = {name: [] for name in columns}
    positions = range(len(clusters))
    for _ in range(iterations):
        picked = rng.choices(positions, k=len(clusters))
        for name, (hits, rows) in columns.items():
            denominator = sum(rows[i] for i in picked)
            if denominator:
                draws[name].append(sum(hits[i] for i in picked) / denominator)
    tail = (1 - level) / 2
    for name, values in draws.items():
        if values:
            values.sort()
            result[name] = [values[int(tail * (len(values) - 1))], values[int(math.ceil((1 - tail) * (len(values) - 1)))]]
    return result
