"""Largest-remainder apportionment: turn fractional shares into whole numbers that add up to a total.

`apportion` is the one rounding rule behind per-window goals (`evidence.window_goals`), per-type
targets (`quotas.allocate_type_targets`) and plan quotas (`planning`). A leaf module: it imports
nothing from the package, so planning, evidence and quotas can all use it without an import cycle.
"""
from __future__ import annotations

import math
from typing import Callable, Hashable, TypeVar

Key = TypeVar("Key", bound=Hashable)


def apportion(
    shares: dict[Key, float], total: int, *, tie_break: Callable[[Key], object] | None = None,
) -> dict[Key, int]:
    """Whole numbers for ``shares`` that sum to ``total``, assuming the shares sum to about ``total``.

    Each share is rounded down, then the units still missing go to the shares with the largest
    fractional part. Equal fractions are ordered by ``tie_break(key)`` (smaller first), then by the
    order of ``shares``.
    """
    counts = {key: math.floor(value) for key, value in shares.items()}
    order = sorted(
        shares, key=lambda key: (counts[key] - shares[key], tie_break(key) if tie_break else 0),
    )
    for key in order[: max(0, total - sum(counts.values()))]:
        counts[key] += 1
    return counts
