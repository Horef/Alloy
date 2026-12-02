"""Per-topic quota allocation for generation: weighted shares with a minimum and a share cap.

`allocate_quotas` splits a question budget over topics by weight within a per-topic minimum and a
maximum share; `allocate_graph_quotas` weights graph topics by their information content;
`allocate_type_targets` splits one window's goal over the question types its chunks can ground
(`unsupported_types`). Pure functions: `generator.py` calls them, nothing else does.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Callable

from .documents import Chunk
from .graph import GraphTopic
from .models import QuestionType, TopicCandidate


def allocate_quotas(
    topics: list[TopicCandidate],
    total: int,
    minimum: int,
    max_share: float,
    *,
    weight: Callable[[TopicCandidate], float] | None = None,
) -> dict[str, int]:
    if total <= 0 or not topics:
        return {}
    weight = weight or (lambda topic: topic.importance)
    # The share is a hard diversity cap. A requested minimum that is larger
    # than the cap is infeasible and must not silently weaken that cap; any
    # remaining capacity is reported by the caller's generation diagnostics.
    cap = max(0, math.ceil(total * max_share))
    quotas = {topic.name: 0 for topic in topics}
    ordered = sorted(topics, key=weight, reverse=True)
    remaining = total
    for topic in ordered:
        if remaining <= 0:
            break
        allocated = min(max(0, minimum), cap, remaining)
        quotas[topic.name] = allocated
        remaining -= allocated
    while remaining > 0:
        eligible = [topic for topic in topics if quotas[topic.name] < cap]
        if not eligible:
            break
        topic = max(eligible, key=lambda t: weight(t) / (quotas[t.name] + 1))
        quotas[topic.name] += 1
        remaining -= 1
    return quotas


def allocate_graph_quotas(
    topics: list[GraphTopic], total: int, minimum: int, max_share: float, weights: dict[str, float] | None = None,
) -> dict[str, int]:
    """Prevalence-weighted quota allocation for graph topics.

    Quotas are proportional to each topic's information content -- the summed ``weights`` of its
    nodes (information units), or its node count without weights -- within the minimum and share cap
    of ``allocate_quotas``. The coarse 1-5 ``importance`` bucket is not used: it oversampled small topics.
    """
    def weight(topic: GraphTopic) -> float:
        if weights is None:
            return max(1, len(topic.node_ids))
        return max(1.0, sum(weights.get(node_id, 1.0) for node_id in topic.node_ids))

    return allocate_quotas(topics, total, minimum, max_share, weight=weight)


def unsupported_types(chunks: list[Chunk]) -> set[str]:
    """Question types that ``chunks`` cannot ground: they cite too few chunks or files."""
    unsupported: set[str] = set()
    if len({chunk.file for chunk in chunks}) < 2:
        unsupported.add(QuestionType.CROSS_DOCUMENT.value)
    if not any(count >= 2 for count in Counter(chunk.file for chunk in chunks).values()):
        unsupported.add(QuestionType.DOCUMENT_WIDE.value)
    return unsupported


def allocate_type_targets(
    total: int,
    targets: tuple[tuple[str, float], ...],
    chunks: list[Chunk],
) -> Counter:
    if total <= 0 or not targets:
        return Counter()
    eligible = {name: weight for name, weight in targets if weight > 0 and name not in unsupported_types(chunks)}
    if not eligible or sum(eligible.values()) <= 0:
        eligible = {QuestionType.BASIC_KNOWLEDGE.value: 1.0}
    weight_total = sum(eligible.values())
    raw = {name: total * weight / weight_total for name, weight in eligible.items()}
    counts = Counter({name: math.floor(value) for name, value in raw.items()})
    remaining = total - sum(counts.values())
    for name in sorted(raw, key=lambda item: (raw[item] - counts[item], eligible[item]), reverse=True)[:remaining]:
        counts[name] += 1
    return counts
