# 10. Automatic sizing (`planning.py`)
Status: current (verified 2026-12-02)

Part of the Alloy design reference; index and invariants in [../ARCHITECTURE.md](../ARCHITECTURE.md).

Most users cannot say how many questions a corpus needs. `plan` measures it instead.

**Information units.** `information_units(text)` counts distinct statements: the text is split at
sentence terminators (not inside numbers like `5.5`), line breaks, list bullets, numbered items, and
table cell separators, and a piece counts if it has at least four words. This is a cheap, language-
agnostic proxy for "how many facts does this chunk state" *(inferred: no model call, stable across
runs)*.

**Per-topic canonical quota** is the larger of two rules:

- *Content rule:* each chunk with *u* units contributes `max(1, round(u × coverage_target /
  claims_per_question))`. Every chunk gets at least one question and dense chunks get more. With the
  defaults (0.35 coverage, 3.2 claims per question, measured on the project's corpora) a chunk with
  ten statements yields one question; thirty statements yield three.
- *Precision rule:* enough questions to estimate the topic's accuracy within ± `margin_of_error` at
  95% confidence in the worst case p = 0.5: `n = ⌈1.96² × 0.25 / E²⌉`, which is 25 for E = 0.20. The
  rule is capped at `max_topic_coverage` of the topic's units divided by claims per question, so a
  tiny topic is never asked for more questions than it has facts.

**Other budgets.** Variants are `variation_share` × canonical (with `ambiguous_share` of them
ambiguous). Boundary questions are sized so they are `boundary_share` of the final set, with at least
`min_boundary_per_topic` per topic, and are distributed by information units with the
largest-remainder (Hamilton) method. In `user_facing` mode every canonical and boundary question also
gets one natural phrasing.

**User-facing target.** Content-based quotas grow with the corpus: every chunk gets a question, so
a 3,575-chunk corpus was planned at about 12,000 questions. With `planning.user_facing_target` > 0
the planner picks the largest canonical total whose user-visible set (natural + ambiguous + broad in
`user_facing` mode, the whole set otherwise) stays within the target, by stepping the canonical
total up from one per topic, and redistributes it over topics in proportion to their content quotas
(largest remainder, at least one per topic). Boundary and variation budgets then follow from the
scaled canonical total as usual. The "every chunk is represented" rule no longer holds in that case.
A target above what the content supports does not inflate quotas: no topic is scaled past its
ceiling (`max_topic_coverage` of its statements at `claims_per_question` each), the plan's total is
capped at the sum of the ceilings, and a rationale line says the set is smaller than the target.

`estimated_model_calls` counts generation, the three verification calls per canonical question,
variations, boundary questions and, when broad questions are on, one call for the corpus-level
questions, one per topic and one grounding check per broad question (an upper bound, like the
broad total).

**Binding.** The plan stores a fingerprint of the topic partition (names plus node IDs) and the graph
settings that produced it. `generate --plan` re-applies those settings, rebuilds the graph, and
refuses the plan if the topics no longer match, so a plan can never silently apply quotas to
different topics. In theme mode the plan also pins the theme vocabulary (section 7.5). The
per-topic numbers are meant to be edited by hand; totals are recomputed.
