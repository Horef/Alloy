"""The similarity bars that decide when two extracted rules are one rule, as data with the values they were tuned to (D90).

`RuleMatchBars` is read from the `[rule_merge]` config table, one key per field, and passed to
`rule_dedup.same_rule` / `consolidate_duplicates`. The defaults are the values tuned on the first two corpora in rounds
5 to 6b (D52, D56, D62, D77, D84): `rule_dedup` explains what each one guards against. They are task-scale numbers, so
another corpus may need other values; a replay of cached candidates through `extract_rules` (no model call) shows the
effect. A leaf module: it imports nothing from the package.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RuleMatchBars:
    same_consequence: float = 0.6  # consequences this similar are one outcome
    same_quote_consequence: float = 0.3  # a lower bar when two chunks quote the same sentence
    same_outcome: float = 0.35  # consequence plus the closing band's `otherwise`, when both copies state one
    same_outcome_floor: float = 0.25  # the consequences alone must still share this much, so a shared closing band never merges two rights
    same_band_outcome: float = 0.2  # a numeric band's consequence plus `otherwise`, when one copy only omits the other's details
    same_band_floor: float = 0.12  # the consequences alone must still share this much
    same_band_table: float = 0.15  # the same bar when the two files already share a merged band of this table (D77)
    same_file_quote_similarity: float = 0.3  # numeric band restated in another chunk of one file under a shared quote (D77)
    same_file_similarity: float = 0.4  # the same, with no shared quote: it then also needs `same_file_numbers` shared numbers
    same_file_numbers: int = 2
    same_split: float = 0.8  # each consequence is at least this contained in the other's `otherwise` (two sides of one split, D77)
    condition_stated: float = 0.25  # a condition counts as stated by a passage when this share of its stemmed tokens occur in it (D84)


DEFAULT_BARS = RuleMatchBars()
