"""Evaluation metrics, run comparison, and the Hebrew HTML report.

`build_summary(records)` computes the metrics, each over its own stated population, with
infrastructure errors excluded from quality denominators, Wilson intervals per topic, paired variant
robustness and the anchor phrasing gap. `build_comparison` compares two runs strictly (identical
questions and eligible populations) unless soft comparison is requested;
`compare_evaluation_contracts` reports changed contract field names only. `write_report` writes
`evaluation_summary.json` and `evaluation_report.html`. Changing a metric changes what past runs mean.
"""
from __future__ import annotations

import html
import json
from collections import Counter, defaultdict
from pathlib import Path

from .artifacts import atomic_write_text
from .labels import (
    EXPECTED_BEHAVIOR_HEBREW, FALSE_CLAIM_VERDICT_HEBREW, FALSE_CLAIM_VERIFICATION_HEBREW, OUTCOME_COLORS, OUTCOME_HEBREW,
    PERSONA_DELIVERY_LABELS, PERSONA_VERDICT_LABELS, QUESTION_FORM_HEBREW, REQUIRES_VERIFICATION_HEBREW,
    UNAVAILABLE, UNCLASSIFIED_TOPIC, JUDGE_SAMPLES_HEBREW, VOTE_DETAILS_HEBREW, VOTE_OUTCOMES_HEBREW, VOTES_DISAGREE_HEBREW,
)
from .persona_report import summarize_personal
from .question_ids import is_legacy_row_id, match_by_question
from .stats import cluster_bootstrap_intervals, mcnemar_exact, paired_difference, percent, safe_rate
from .stats import wilson_interval as _wilson_interval
from .models import EvaluationInsights, EvaluationRecord, ExpectedBehavior, OUTCOME_SEVERITY, Outcome, QuestionForm

ANSWER_SUCCESS = {Outcome.CORRECT_ANSWER}
ANSWER_USEFUL = {Outcome.CORRECT_ANSWER, Outcome.PARTIAL_TOO_LITTLE, Outcome.PARTIAL_TOO_MUCH, Outcome.CORRECT_CLARIFICATION}
PIPELINE_SUCCESS = {Outcome.CORRECT_ANSWER, Outcome.CORRECT_ABSTENTION, Outcome.CORRECT_CLARIFICATION}
RISKY = {Outcome.MISLEADING_HALLUCINATION, Outcome.SHOULD_HAVE_ABSTAINED, Outcome.MISSING_CLARIFICATION}
MIN_TOPIC_SAMPLE = 10


def _vote_outcome(record: EvaluationRecord, mode: str) -> Outcome:
    """D20 records only: the outcome a row would have under ``mode`` (`harsher` or `lenient`): the more or less
    severe of its two votes, ties keeping the first; the recorded outcome when the row had no second vote."""
    votes = record.scores.vote_outcomes if record.scores else []
    if len(votes) != 2:
        return record.outcome
    first, second = Outcome(votes[0]), Outcome(votes[1])
    first_rank, second_rank = OUTCOME_SEVERITY[first], OUTCOME_SEVERITY[second]
    return second if (second_rank > first_rank if mode == "harsher" else second_rank < first_rank) else first


def _hallucination_in_band(record: EvaluationRecord, mode: str) -> bool:
    """Whether a row counts as misleading misinformation at one end of the judge-uncertainty band.

    `harsher` is the headline: the outcome that was recorded (E2 rows: every claim any sample proposed and the
    check confirmed; D20 rows: the harsher of the two votes). `lenient` for an E2 row (two or more judge samples)
    keeps only a confirmed claim that every sample proposed, read from `proposed_by`; for a D20 row it is the
    less severe vote; a row judged once is at its recorded outcome at both ends."""
    scores = record.scores
    if scores and scores.judge_samples > 1:
        if mode == "harsher":
            return record.outcome == Outcome.MISLEADING_HALLUCINATION
        everyone = set(range(1, scores.judge_samples + 1))
        return record.outcome == Outcome.MISLEADING_HALLUCINATION and any(
            set(claim.proposed_by) >= everyone for claim in scores.false_claim_details
        )
    return _vote_outcome(record, mode) == Outcome.MISLEADING_HALLUCINATION


def _misinformation_band(evaluable: list[EvaluationRecord]) -> dict:
    """E3: the misinformation rate at both ends of the judge's uncertainty, so the headline does not hide how
    far the judge's own passes disagree. The gap is the share of answers whose misinformation rests on a claim
    that not every sample (or both votes, for D20 records) found."""
    counts = {mode: sum(_hallucination_in_band(r, mode) for r in evaluable) for mode in ("harsher", "lenient")}
    return {
        "uncertain_rows": sum(
            bool(r.scores and (r.scores.judge_samples > 1 or len(r.scores.vote_outcomes) == 2)) for r in evaluable
        ),
        "denominator": len(evaluable),
        "harsher_count": counts["harsher"], "harsher_rate": safe_rate(counts["harsher"], len(evaluable)),
        "lenient_count": counts["lenient"], "lenient_rate": safe_rate(counts["lenient"], len(evaluable)),
    }


def _paired_variant_metrics(records: list[EvaluationRecord]) -> dict:
    evaluable = {
        record.question.id: record
        for record in records
        if record.outcome not in {Outcome.CHATBOT_ERROR, Outcome.JUDGE_ERROR}
    }
    categories = Counter()
    by_form: dict[str, Counter] = defaultdict(Counter)
    for child in evaluable.values():
        parent_id = child.question.parent_question_id
        if not parent_id or parent_id not in evaluable:
            continue
        parent = evaluable[parent_id]
        parent_success = parent.outcome in PIPELINE_SUCCESS
        child_success = child.outcome in PIPELINE_SUCCESS
        category = (
            "both_success" if parent_success and child_success else
            "parent_only" if parent_success else
            "variant_only" if child_success else
            "both_failure"
        )
        categories[category] += 1
        by_form[child.question.question_form.value][category] += 1

    def summarize(values: Counter) -> dict:
        total = sum(values.values())
        parent_success_total = values["both_success"] + values["parent_only"]
        return {
            "pairs": total,
            **{key: values[key] for key in ("both_success", "parent_only", "variant_only", "both_failure")},
            "variant_success_rate": safe_rate(values["both_success"] + values["variant_only"], total),
            "robustness_when_parent_succeeds": safe_rate(values["both_success"], parent_success_total),
            "degradation_rate": safe_rate(values["parent_only"], parent_success_total),
            "variant_success_interval_95": _wilson_interval(values["both_success"] + values["variant_only"], total),
        }

    return {
        **summarize(categories),
        "by_form": {form: summarize(values) for form, values in sorted(by_form.items())},
    }


BEHAVIOR_FAILURE_OUTCOMES = {
    Outcome.MISSING_CLARIFICATION, Outcome.INCORRECT_ABSTENTION, Outcome.SHOULD_HAVE_ABSTAINED,
}


def _phrasing_gap(records: list[EvaluationRecord]) -> dict:
    """Anchor (canonical intent) versus its natural user phrasing, on pairs where both were judged."""
    evaluable = {
        record.question.id: record for record in records
        if record.outcome not in {Outcome.CHATBOT_ERROR, Outcome.JUDGE_ERROR}
    }
    counts = Counter()
    for child in evaluable.values():
        parent = evaluable.get(child.question.parent_question_id)
        if child.question.question_form != QuestionForm.NATURAL_USER or parent is None or not parent.question.anchor:
            continue
        counts[(parent.outcome in PIPELINE_SUCCESS, child.outcome in PIPELINE_SUCCESS)] += 1
    pairs = sum(counts.values())
    canonical_success = counts[(True, True)] + counts[(True, False)]
    user_success = counts[(True, True)] + counts[(False, True)]
    canonical_rate, user_rate = safe_rate(canonical_success, pairs), safe_rate(user_success, pairs)
    return {
        "pairs": pairs,
        "canonical_success_rate": canonical_rate,
        "user_success_rate": user_rate,
        "gap": None if not pairs else canonical_rate - user_rate,
        "canonical_only": counts[(True, False)],
        "user_only": counts[(False, True)],
        "both": counts[(True, True)],
        "neither": counts[(False, False)],
        "canonical_success_interval_95": _wilson_interval(canonical_success, pairs),
        "user_success_interval_95": _wilson_interval(user_success, pairs),
    }


def _metric_hit(record: EvaluationRecord, key: str) -> bool:
    """Whether a single record counts toward a metric's numerator.

    The record is assumed to already belong to the metric's eligible population, so this
    only decides the success/failure classification. It mirrors the numerator definitions
    used in ``build_summary`` so soft, matched-question comparisons stay consistent with
    the headline metrics.
    """
    if key == "infrastructure_error_rate":
        return record.outcome in {Outcome.CHATBOT_ERROR, Outcome.JUDGE_ERROR}
    if key in {"factual_answer_success_rate", "correct_answer_rate_on_answerable"}:
        return record.outcome in ANSWER_SUCCESS
    if key == "useful_answer_rate_on_answerable":
        return record.outcome in ANSWER_USEFUL
    if key == "clarification_success_rate":
        return record.outcome == Outcome.CORRECT_CLARIFICATION
    if key == "abstention_success_rate":
        return record.outcome == Outcome.CORRECT_ABSTENTION
    if key == "good_retrieval_rate":
        return _retrieval_good(record)
    if key == "misinformation_rate":
        return record.outcome == Outcome.MISLEADING_HALLUCINATION
    if key == "unsupported_answer_rate":
        return record.outcome == Outcome.UNSUPPORTED_ANSWER
    if key == "risky_misinformation_rate":
        return record.outcome in RISKY
    if key == "factual_risk_rate":
        return bool(record.scores and (record.scores.answer_false_claims or record.scores.answer_unsupported_claims))
    if key == "behavior_failure_rate":
        return record.outcome in BEHAVIOR_FAILURE_OUTCOMES
    if key == "requires_verification_rate":
        return bool(record.scores and record.scores.requires_verification)
    return False


_EMPTY_CONTEXT_TOKENS = {"", "[]", "{}", "null", "none", "[ ]", "{ }"}


def _paired_block(current_hits: list[bool], previous_hits: list[bool]) -> dict:
    """Did a rate move between two runs on the same questions? Counts, McNemar's exact p and Newcombe's interval (D41)."""
    both = sum(c and p for c, p in zip(current_hits, previous_hits))
    current_only = sum(c and not p for c, p in zip(current_hits, previous_hits))
    previous_only = sum(p and not c for c, p in zip(current_hits, previous_hits))
    neither = len(current_hits) - both - current_only - previous_only
    difference = paired_difference(both, current_only, previous_only, neither)
    return {
        "pairs": difference["pairs"], "both": both, "current_only": current_only, "previous_only": previous_only,
        "neither": neither, "delta": difference["delta"], "delta_interval_95": difference["interval_95"],
        "mcnemar_p": mcnemar_exact(current_only, previous_only) if difference["pairs"] else None,
    }


def _noise_floor(pairs: list[tuple[EvaluationRecord, EvaluationRecord]]) -> dict:
    """How often the outcome moves on its own: matched rows with no error in either run, split by whether the answer text is unchanged.

    Where the chatbot gave the same answer, any outcome change is judge noise (or a changed judge), so that rate
    is the floor a real change has to clear. Where the answer differs, the change may be real.
    """
    def normalized(record: EvaluationRecord) -> str:
        return " ".join(record.result.answer.split())

    groups: dict[str, list[tuple[EvaluationRecord, EvaluationRecord]]] = {"identical_answer": [], "different_answer": []}
    for current, previous in pairs:
        if {current.outcome, previous.outcome} & {Outcome.CHATBOT_ERROR, Outcome.JUDGE_ERROR}:
            continue
        groups["identical_answer" if normalized(current) == normalized(previous) else "different_answer"].append((current, previous))
    block: dict = {"matched_rows": sum(len(values) for values in groups.values())}
    for name, values in groups.items():
        changed = sum(current.outcome != previous.outcome for current, previous in values)
        flipped = sum((current.outcome in PIPELINE_SUCCESS) != (previous.outcome in PIPELINE_SUCCESS) for current, previous in values)
        block[name] = {
            "rows": len(values), "outcome_changed": changed, "success_flipped": flipped,
            "rate": safe_rate(changed, len(values)), "interval_95": _wilson_interval(changed, len(values)),
        }
    return block


def _has_retrieval_context(record: EvaluationRecord) -> bool:
    """Whether the chatbot actually returned retrieval telemetry for this record.

    ``retrieved_context`` is stored as a raw string, and adapters/imports serialize an empty
    container as the literal text ``"[]"``/``"{}"`` rather than blanking it. A plain
    ``.strip()`` check therefore treats an empty array as "context present". This normalizes
    those empty-container encodings so that "retrieval available" means genuine retrieval,
    independent of the judge's chunk count. Using this as the sole gate (instead of also
    requiring ``retrieved_chunks_total > 0``) keeps records with real context but a
    judge-reported zero chunk count inside the retrieval population, where they count as poor
    retrieval, rather than silently dropping them into ``retrieval_unavailable``.
    """
    normalized = " ".join(record.result.retrieved_context.split()).casefold()
    return normalized not in _EMPTY_CONTEXT_TOKENS


def _retrieval_available(record: EvaluationRecord) -> bool:
    """A scored answer task with genuine retrieval telemetry, eligible for retrieval metrics."""
    return bool(
        record.scores
        and record.question.expected_behavior == ExpectedBehavior.ANSWER
        and _has_retrieval_context(record)
    )


def _retrieval_good(record: EvaluationRecord) -> bool:
    return bool(
        record.scores
        and record.scores.required_points_total > 0
        and record.scores.retrieval_points_found == record.scores.required_points_total
        and record.scores.retrieved_chunks_contradictory == 0
    )


def _rate_intervals(
    populations: dict[str, list[EvaluationRecord]], records: list[EvaluationRecord], *, bootstrap_iterations: int, bootstrap_seed: int,
) -> tuple[dict, dict]:
    """A Wilson interval for every headline rate, and a bootstrap over parent clusters where phrasings share a parent (D42).

    Rows are not independent: a canonical question and its phrasings are mostly right or wrong together, so the
    row-level Wilson interval is too narrow for sets of variants. The bootstrap resamples whole clusters
    (``parent_question_id``, else the question itself); it is skipped when every cluster is one row, where Wilson is the right answer.
    """
    def cluster_of(record: EvaluationRecord) -> str:
        return record.question.parent_question_id or record.question.id

    sizes = Counter(cluster_of(record) for record in records)
    largest = max(sizes.values(), default=0)
    tables: dict[str, dict[str, tuple[int, int]]] = {}
    for key, population in populations.items():
        table: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for record in population:
            cell = table[cluster_of(record)]
            cell[0] += _metric_hit(record, key)
            cell[1] += 1
        tables[key] = {cluster: (hits, rows) for cluster, (hits, rows) in table.items()}
    bootstrap = cluster_bootstrap_intervals(
        tables, iterations=bootstrap_iterations if largest > 1 else 0, seed=bootstrap_seed,
    )
    intervals = {}
    for key, population in populations.items():
        hits = sum(_metric_hit(record, key) for record in population)
        intervals[key] = {
            "numerator": hits, "denominator": len(population), "rate": safe_rate(hits, len(population)),
            "wilson_95": _wilson_interval(hits, len(population)), "cluster_bootstrap_95": bootstrap[key],
        }
    method = {
        "clusters": len(sizes), "rows": len(records), "largest_cluster": largest,
        "bootstrap_iterations": bootstrap_iterations, "bootstrap_seed": bootstrap_seed,
    }
    return intervals, method


def build_summary(
    records: list[EvaluationRecord], canonical_scoring: str = "gap", previous_records: list[EvaluationRecord] | None = None,
    *, bootstrap_iterations: int = 0, bootstrap_seed: int = 0,
) -> dict:
    """Headline metrics; anchors count toward them only when ``canonical_scoring`` is "include".

    ``bootstrap_iterations`` above 0 adds a cluster bootstrap band to ``rate_intervals`` (0 leaves it off).
    """
    all_records = records
    if canonical_scoring != "include":
        records = [record for record in records if not record.question.anchor]
    counts = Counter(record.outcome.value for record in records)
    evaluable = [r for r in records if r.outcome not in {Outcome.CHATBOT_ERROR, Outcome.JUDGE_ERROR}]
    answerable = [r for r in evaluable if r.question.answerable]
    answer_tasks = [r for r in evaluable if r.question.expected_behavior == ExpectedBehavior.ANSWER]
    clarification_tasks = [r for r in evaluable if r.question.expected_behavior == ExpectedBehavior.CLARIFY]
    abstention_tasks = [r for r in evaluable if r.question.expected_behavior == ExpectedBehavior.ABSTAIN]
    retrieval_scored = [r for r in answer_tasks if _retrieval_available(r)]
    good_retrieval = [r for r in retrieval_scored if _retrieval_good(r)]
    # A generation failure is a case where retrieval supplied every required point yet the answer
    # was NOT useful (wrong, unrelated, hallucinated, or a wrong behavior). A partial answer that is
    # still useful (partial_too_little / partial_too_much / correct_clarification) is deliberately
    # excluded here so this count is not inflated by answers that were partially helpful; those are
    # reported separately as generation_partials_despite_good_retrieval.
    generation_failures = [r for r in good_retrieval if r.outcome not in ANSWER_USEFUL and r.outcome not in PIPELINE_SUCCESS]
    generation_partials = [
        r for r in good_retrieval
        if r.outcome not in PIPELINE_SUCCESS and r.outcome in ANSWER_USEFUL
    ]
    pipeline = Counter()
    for record in answer_tasks:
        if not _retrieval_available(record):
            pipeline["retrieval_unavailable"] += 1
        else:
            retrieval = "good" if _retrieval_good(record) else "poor"
            answer = "good" if record.outcome in PIPELINE_SUCCESS else "poor"
            pipeline[f"retrieval_{retrieval}_answer_{answer}"] += 1

    by_topic_records: dict[str, list[EvaluationRecord]] = defaultdict(list)
    for record in records:
        by_topic_records[record.question.topic or UNCLASSIFIED_TOPIC].append(record)
    by_topic = {}
    for topic, topic_records in sorted(by_topic_records.items(), key=lambda item: (-len(item[1]), item[0])):
        topic_evaluable = [r for r in topic_records if r.outcome not in {Outcome.CHATBOT_ERROR, Outcome.JUDGE_ERROR}]
        topic_answer_tasks = [r for r in topic_evaluable if r.question.expected_behavior == ExpectedBehavior.ANSWER]
        topic_answerable = [r for r in topic_evaluable if r.question.answerable]
        topic_retrieval = [r for r in topic_answer_tasks if _retrieval_available(r)]
        topic_correct = sum(r.outcome in ANSWER_SUCCESS for r in topic_records)
        topic_useful = sum(r.outcome in ANSWER_USEFUL for r in topic_records)
        topic_misinformation = sum(r.outcome == Outcome.MISLEADING_HALLUCINATION for r in topic_records)
        topic_unsupported = sum(r.outcome == Outcome.UNSUPPORTED_ANSWER for r in topic_records)
        topic_risky = sum(r.outcome in RISKY for r in topic_records)
        topic_good_retrieval = sum(_retrieval_good(r) for r in topic_retrieval)
        by_topic[topic] = {
            "total": len(topic_records),
            "evaluable": len(topic_evaluable), "retrieval_evaluated": len(topic_retrieval),
            "answer_tasks": len(topic_answer_tasks), "answerable_questions": len(topic_answerable),
            "correct": topic_correct, "useful": topic_useful,
            "misinformation": topic_misinformation, "risky": topic_risky, "unsupported_answer": topic_unsupported,
            "good_retrieval": topic_good_retrieval,
            "correct_rate": safe_rate(topic_correct, len(topic_answer_tasks)),
            "useful_rate": safe_rate(topic_useful, len(topic_answerable)),
            "misinformation_rate": safe_rate(topic_misinformation, len(topic_evaluable)),
            "unsupported_answer_rate": safe_rate(topic_unsupported, len(topic_evaluable)),
            "risky_rate": safe_rate(topic_risky, len(topic_evaluable)),
            "good_retrieval_rate": safe_rate(topic_good_retrieval, len(topic_retrieval)),
            "correct_interval_95": _wilson_interval(topic_correct, len(topic_answer_tasks)),
            "useful_interval_95": _wilson_interval(topic_useful, len(topic_answerable)),
            "misinformation_interval_95": _wilson_interval(topic_misinformation, len(topic_evaluable)),
            "risky_interval_95": _wilson_interval(topic_risky, len(topic_evaluable)),
            "good_retrieval_interval_95": _wilson_interval(topic_good_retrieval, len(topic_retrieval)),
            "small_sample_warning": len(topic_evaluable) < MIN_TOPIC_SAMPLE,
            "outcomes": dict(Counter(r.outcome.value for r in topic_records)),
        }

    scored = [r for r in answer_tasks if r.scores]
    required_total = sum(r.scores.required_points_total for r in scored)
    addressed_total = sum(r.scores.answer_points_addressed for r in scored)
    correct_points = sum(r.scores.answer_points_correct for r in scored)
    false_claims = sum(r.scores.answer_false_claims for r in scored)
    unsupported_claims = sum(r.scores.answer_unsupported_claims for r in scored)
    extraneous_claims = sum(r.scores.answer_extraneous_claims for r in scored)
    retrieval_required = sum(r.scores.required_points_total for r in retrieval_scored)
    retrieval_found = sum(r.scores.retrieval_points_found for r in retrieval_scored)
    chunks_total = sum(r.scores.retrieved_chunks_total for r in retrieval_scored)
    chunks_relevant = sum(r.scores.retrieved_chunks_relevant for r in retrieval_scored)
    chunks_contradictory = sum(r.scores.retrieved_chunks_contradictory for r in retrieval_scored)
    all_scored = [r for r in evaluable if r.scores]
    factual_risk = sum(bool(r.scores.answer_false_claims or r.scores.answer_unsupported_claims) for r in all_scored)
    needs_verification = sum(bool(r.scores.requires_verification) for r in all_scored)
    checked_claims = [item for r in all_scored for item in r.scores.false_claim_verifications]
    overturned_claims = [item for item in checked_claims if item.verdict != "contradicts"]
    voted = [r for r in all_scored if r.scores.vote_outcomes]
    sampled = [r for r in all_scored if r.scores.judge_samples > 1]
    # E2: hallucinations the first judge alone would have missed (no confirmed claim of its own).
    sample_gain = [
        r for r in sampled
        if r.outcome == Outcome.MISLEADING_HALLUCINATION and not any(1 in claim.proposed_by for claim in r.scores.false_claim_details)
    ]
    behavior_failures = sum(r.outcome in {Outcome.MISSING_CLARIFICATION, Outcome.INCORRECT_ABSTENTION, Outcome.SHOULD_HAVE_ABSTAINED} for r in evaluable)
    infrastructure_errors = len(records) - len(evaluable)
    rate_intervals, interval_method = _rate_intervals(
        {
            "factual_answer_success_rate": answer_tasks,
            "correct_answer_rate_on_answerable": answer_tasks,
            "useful_answer_rate_on_answerable": answerable,
            "clarification_success_rate": clarification_tasks,
            "abstention_success_rate": abstention_tasks,
            "misinformation_rate": evaluable,
            "unsupported_answer_rate": evaluable,
            "risky_misinformation_rate": evaluable,
            "behavior_failure_rate": evaluable,
            "good_retrieval_rate": retrieval_scored,
            "factual_risk_rate": all_scored,
            "requires_verification_rate": all_scored,
            "infrastructure_error_rate": records,
        },
        records, bootstrap_iterations=bootstrap_iterations, bootstrap_seed=bootstrap_seed,
    )
    return {
        "rate_intervals": rate_intervals, "interval_method": interval_method,
        "total": len(records), "evaluable": len(evaluable),
        "answerable_questions": len(answerable),
        "answer_tasks": len(answer_tasks),
        "clarification_tasks": len(clarification_tasks),
        "abstention_tasks": len(abstention_tasks),
        "unanswerable_questions": sum(not r.question.answerable for r in evaluable),
        "infrastructure_errors": infrastructure_errors,
        "infrastructure_error_rate": safe_rate(infrastructure_errors, len(records)),
        "correct_answer_rate_on_answerable": safe_rate(sum(r.outcome in ANSWER_SUCCESS for r in answer_tasks), len(answer_tasks)),
        "correct_answer_count": sum(r.outcome in ANSWER_SUCCESS for r in answer_tasks),
        "factual_answer_success_rate": safe_rate(sum(r.outcome in ANSWER_SUCCESS for r in answer_tasks), len(answer_tasks)),
        "factual_answer_success_count": sum(r.outcome in ANSWER_SUCCESS for r in answer_tasks),
        "factual_answer_success_denominator": len(answer_tasks),
        "factual_answer_success_scope": "answer tasks only (excludes clarification and abstention tasks)",
        "factual_answer_success_interval_95": _wilson_interval(
            sum(r.outcome in ANSWER_SUCCESS for r in answer_tasks), len(answer_tasks),
        ),
        "useful_answer_rate_on_answerable": safe_rate(sum(r.outcome in ANSWER_USEFUL for r in answerable), len(answerable)),
        "useful_answer_count": sum(r.outcome in ANSWER_USEFUL for r in answerable),
        "useful_answer_denominator": len(answerable),
        "clarification_success_rate": safe_rate(
            sum(r.outcome == Outcome.CORRECT_CLARIFICATION for r in clarification_tasks), len(clarification_tasks),
        ),
        "clarification_success_count": sum(r.outcome == Outcome.CORRECT_CLARIFICATION for r in clarification_tasks),
        "abstention_success_rate": safe_rate(
            sum(r.outcome == Outcome.CORRECT_ABSTENTION for r in abstention_tasks), len(abstention_tasks),
        ),
        "abstention_success_count": sum(r.outcome == Outcome.CORRECT_ABSTENTION for r in abstention_tasks),
        "misinformation_rate": safe_rate(sum(r.outcome == Outcome.MISLEADING_HALLUCINATION for r in evaluable), len(evaluable)),
        "misinformation_count": sum(r.outcome == Outcome.MISLEADING_HALLUCINATION for r in evaluable),
        "misinformation_denominator": len(evaluable),
        "misinformation_band": _misinformation_band(evaluable),
        "unsupported_answer_rate": safe_rate(sum(r.outcome == Outcome.UNSUPPORTED_ANSWER for r in evaluable), len(evaluable)),
        "unsupported_answer_count": sum(r.outcome == Outcome.UNSUPPORTED_ANSWER for r in evaluable),
        "unsupported_answer_denominator": len(evaluable),
        "risky_misinformation_rate": safe_rate(sum(r.outcome in RISKY for r in evaluable), len(evaluable)),
        "retrieval_evaluated": len(retrieval_scored),
        "good_retrieval_rate": safe_rate(len(good_retrieval), len(retrieval_scored)),
        "good_retrieval_count": len(good_retrieval),
        "generation_failures_despite_good_retrieval": len(generation_failures),
        "generation_failure_question_ids": [r.question.id for r in generation_failures],
        "generation_partials_despite_good_retrieval": len(generation_partials),
        "generation_partial_question_ids": [r.question.id for r in generation_partials],
        "outcomes": dict(counts),
        "factual_risk_count": factual_risk,
        "factual_risk_rate": safe_rate(factual_risk, len(all_scored)),
        "factual_risk_denominator": len(all_scored),
        "requires_verification_count": needs_verification,
        "requires_verification_rate": safe_rate(needs_verification, len(all_scored)),
        "requires_verification_denominator": len(all_scored),
        "requires_verification_values_total": sum(len(r.scores.requires_verification) for r in all_scored),
        "requires_verification_question_ids": [r.question.id for r in all_scored if r.scores.requires_verification],
        "false_claim_verification_calls": sum(r.scores.verification_calls for r in all_scored),
        "judge_mode": {
            "claim_union": sum(bool(r.scores.judge_samples) for r in all_scored),
            "second_vote": sum(not r.scores.judge_samples for r in all_scored),
        },
        "judge_sample_rows": len(sampled),
        "judge_sample_calls": sum(r.scores.sample_calls for r in all_scored),
        "judge_sample_errors": sum(len(r.scores.sample_errors) for r in all_scored),
        "judge_sample_triggers": {
            trigger: sum(trigger in r.scores.sample_triggers for r in sampled)
            for trigger in sorted({trigger for r in sampled for trigger in r.scores.sample_triggers})
        },
        "judge_sample_added_hallucination_count": len(sample_gain),
        "judge_sample_added_hallucination_question_ids": [r.question.id for r in sample_gain],
        "second_vote_rows": len(voted),
        "second_vote_calls": sum(r.scores.second_vote_calls for r in all_scored),
        "second_vote_errors": sum(bool(r.scores.second_vote_error) for r in all_scored),
        "judged_repeatedly_rows": len(voted) + len(sampled),
        "votes_disagree_count": sum(r.scores.votes_disagree for r in voted + sampled),
        "votes_disagree_question_ids": [r.question.id for r in voted + sampled if r.scores.votes_disagree],
        "false_claims_checked": len(checked_claims),
        "false_claims_confirmed": len(checked_claims) - len(overturned_claims),
        "false_claims_overturned": len(overturned_claims),
        "false_claims_overturned_by_verdict": {
            verdict: sum(item.verdict == verdict for item in overturned_claims) for verdict in FALSE_CLAIM_VERDICT_HEBREW
            if verdict != "contradicts"
        },
        "false_claims_overturned_question_ids": [
            r.question.id for r in all_scored if any(item.verdict != "contradicts" for item in r.scores.false_claim_verifications)
        ],
        "behavior_failure_count": behavior_failures,
        "behavior_failure_rate": safe_rate(behavior_failures, len(evaluable)),
        "behavior_failure_denominator": len(evaluable),
        "risky_misinformation_scope": (
            "legacy composite: misleading hallucination + should-have-abstained + missing clarification. "
            "Prefer misinformation_rate (hallucination only) and behavior_failure_rate for a clean split."
        ),
        "all_response_claim_violations": {
            "scored_responses": len(all_scored),
            "responses_with_violations": factual_risk,
            "false_claims_total": sum(r.scores.answer_false_claims for r in all_scored),
            "unsupported_claims_total": sum(r.scores.answer_unsupported_claims for r in all_scored),
        },
        "answer_claim_metrics": {
            "required_points_total": required_total, "addressed_points_total": addressed_total,
            "correct_points_total": correct_points,
            "required_point_coverage": safe_rate(correct_points, required_total),
            "addressed_point_accuracy": safe_rate(correct_points, addressed_total),
            "false_claims_total": false_claims, "unsupported_claims_total": unsupported_claims,
            "extraneous_claims_total": extraneous_claims,
            "false_claims_per_answer": safe_rate(false_claims, len(scored)),
            "unsupported_claims_per_answer": safe_rate(unsupported_claims, len(scored)),
            "extraneous_claims_per_answer": safe_rate(extraneous_claims, len(scored)),
        },
        "retrieval_claim_metrics": {
            "required_points_total": retrieval_required, "points_found_total": retrieval_found,
            "required_point_coverage": safe_rate(retrieval_found, retrieval_required),
            "chunks_total": chunks_total, "relevant_chunks_total": chunks_relevant,
            "irrelevant_chunks_total": chunks_total - chunks_relevant,
            "relevant_chunk_rate": safe_rate(chunks_relevant, chunks_total),
            "contradictory_chunks_total": chunks_contradictory,
            "contradictory_chunk_rate": safe_rate(chunks_contradictory, chunks_total),
        },
        "pipeline": dict(pipeline), "by_topic": by_topic,
        "pipeline_evaluable": len(answer_tasks),
        "minimum_topic_sample": MIN_TOPIC_SAMPLE,
        "paired_variants": _paired_variant_metrics(all_records),
        "canonical_scoring": canonical_scoring,
        "anchor_records": sum(record.question.anchor for record in all_records),
        "phrasing_gap": _phrasing_gap(all_records),
        "personalization": summarize_personal(all_records, previous_records),
        "by_form": {
            form: {
                "total": len(form_records),
                "success": sum(r.outcome in PIPELINE_SUCCESS for r in form_records),
                "success_rate": safe_rate(sum(r.outcome in PIPELINE_SUCCESS for r in form_records), len(form_records)),
            }
            for form in sorted({r.question.question_form.value for r in evaluable})
            for form_records in [[r for r in evaluable if r.question.question_form.value == form]]
        },
    }


def _pair_row_position_ids(
    current: list[EvaluationRecord], previous: list[EvaluationRecord],
) -> tuple[list[EvaluationRecord], int]:
    """Previous records with the ids of questions that only changed id scheme (D33) renamed to the current
    id, and how many were renamed. The question and its parent link are renamed on copies."""
    current_ids, previous_ids = {r.question.id for r in current}, {r.question.id for r in previous}
    only_current = {r.question.id: r.question.question for r in current if r.question.id not in previous_ids}
    only_previous = {r.question.id: r.question.question for r in previous if r.question.id not in current_ids}
    renames = {
        old: new for old, new in match_by_question(only_previous, only_current).items()
        if is_legacy_row_id(old) or is_legacy_row_id(new)
    }
    if not renames:
        return previous, 0
    renamed = []
    for record in previous:
        question = record.question
        if question.id in renames or question.parent_question_id in renames:
            question = question.model_copy(update={
                "id": renames.get(question.id, question.id),
                "parent_question_id": renames.get(question.parent_question_id, question.parent_question_id),
            })
            record = record.model_copy(update={"question": question})
        renamed.append(record)
    return renamed, len(renames)


def build_comparison(
    current_records: list[EvaluationRecord],
    previous_records: list[EvaluationRecord],
    *,
    current_contract: dict | None = None,
    previous_contract: dict | None = None,
    soft_compare: bool = False,
    canonical_scoring: str = "gap",
) -> dict:
    """Compare whole-run KPIs and like-for-like question outcomes.

    Questions are matched by id. An id that has no partner and is a row-position id (``ROW00042``, before
    D33) on either side is paired with the other run's unmatched question of the same text, so old and new
    premade exports compare; `matched_by_question_text` counts those pairs.
    """
    previous_records, paired_by_text = _pair_row_position_ids(current_records, previous_records)
    current_summary = build_summary(current_records, canonical_scoring)
    previous_summary = build_summary(previous_records, canonical_scoring)
    current_groups: dict[str, list[EvaluationRecord]] = defaultdict(list)
    previous_groups: dict[str, list[EvaluationRecord]] = defaultdict(list)
    for record in current_records:
        current_groups[record.question.id].append(record)
    for record in previous_records:
        previous_groups[record.question.id].append(record)
    current_duplicate_ids = sorted(identifier for identifier, values in current_groups.items() if len(values) > 1)
    previous_duplicate_ids = sorted(identifier for identifier, values in previous_groups.items() if len(values) > 1)
    current_by_id = {identifier: values[0] for identifier, values in current_groups.items() if len(values) == 1}
    previous_by_id = {identifier: values[0] for identifier, values in previous_groups.items() if len(values) == 1}
    common_ids = sorted(set(current_by_id) & set(previous_by_id))
    id_conflicts: list[str] = []
    matched_ids: list[str] = []
    for question_id in common_ids:
        current_question = current_by_id[question_id].question.model_dump(mode="json")
        previous_question = previous_by_id[question_id].question.model_dump(mode="json")
        # Review workflow annotations do not alter the evaluation task. Every other field does.
        for value in (current_question, previous_question):
            value.pop("review_status", None)
            value.pop("reviewer_notes", None)
        if _normalized_comparison_value(current_question) == _normalized_comparison_value(previous_question):
            matched_ids.append(question_id)
        else:
            id_conflicts.append(question_id)

    current_only_ids = sorted(set(current_groups) - set(previous_groups))
    previous_only_ids = sorted(set(previous_groups) - set(current_groups))
    aggregate_comparable = not any((
        current_duplicate_ids, previous_duplicate_ids, id_conflicts,
        current_only_ids, previous_only_ids,
    ))
    metric_definitions = {
        "factual_answer_success_rate": ("תשובות עובדתיות נכונות", False),
        "useful_answer_rate_on_answerable": ("תשובות שימושיות", False),
        "clarification_success_rate": ("הבהרות מתאימות", False),
        "abstention_success_rate": ("הימנעות נכונה", False),
        "good_retrieval_rate": ("אחזור איכותי", False),
        "misinformation_rate": ("מידע מטעה (הזיות)", True),
        "unsupported_answer_rate": ("תשובות לא מבוססות", True),
        "risky_misinformation_rate": ("סיכון למידע מטעה (מורכב)", True),
        "infrastructure_error_rate": ("שגיאות תשתית", True),
    }
    def eligible(values, key):
        scored = [r for r in values if r.outcome not in {Outcome.CHATBOT_ERROR, Outcome.JUDGE_ERROR}]
        if key == "infrastructure_error_rate":
            selected = values
        elif key == "factual_answer_success_rate":
            selected = [r for r in scored if r.question.expected_behavior == ExpectedBehavior.ANSWER]
        elif key == "useful_answer_rate_on_answerable":
            selected = [r for r in scored if r.question.answerable]
        elif key in {"clarification_success_rate", "abstention_success_rate"}:
            behavior = ExpectedBehavior.CLARIFY if key == "clarification_success_rate" else ExpectedBehavior.ABSTAIN
            selected = [r for r in scored if r.question.expected_behavior == behavior]
        elif key == "good_retrieval_rate":
            selected = [r for r in scored if _retrieval_available(r)]
        elif key == "factual_risk_rate":
            selected = [r for r in scored if r.scores]
        else:
            selected = scored
        return {r.question.id for r in selected}

    metric_definitions["factual_risk_rate"] = ("טענות שגויות או לא מבוססות", True)
    metric_definitions["behavior_failure_rate"] = ("כשל במדיניות המענה", True)

    def headline_scope(values: list[EvaluationRecord]) -> list[EvaluationRecord]:
        # Same anchor rule as build_summary, so metric populations match the headline rates.
        return values if canonical_scoring == "include" else [r for r in values if not r.question.anchor]

    matched_id_set = set(matched_ids)
    current_matched = {identifier: current_by_id[identifier] for identifier in matched_id_set}
    previous_matched = {identifier: previous_by_id[identifier] for identifier in matched_id_set}

    def soft_metric(key: str) -> dict:
        """Approximate like-for-like value on the matched questions.

        The population is the set of matched questions (same ID and identical material
        fields) that are eligible for this metric in BOTH runs. Using that intersection as
        a shared denominator means the two rates are always directly comparable, so the
        soft delta is defined whenever at least one such question exists. This deliberately
        excludes questions that errored in only one run, since those cannot contribute a
        like-for-like point.
        """
        shared = (eligible(headline_scope(list(current_matched.values())), key)
                  & eligible(headline_scope(list(previous_matched.values())), key))
        current_hits = sum(_metric_hit(current_matched[identifier], key) for identifier in shared)
        previous_hits = sum(_metric_hit(previous_matched[identifier], key) for identifier in shared)
        current_rate = safe_rate(current_hits, len(shared))
        previous_rate = safe_rate(previous_hits, len(shared))
        soft_delta = current_rate - previous_rate if current_rate is not None and previous_rate is not None else None
        soft_favorable = None
        if soft_delta:
            lower_is_better = metric_definitions[key][1]
            soft_favorable = soft_delta < 0 if lower_is_better else soft_delta > 0
        ordered = sorted(shared)
        return {
            "paired": _paired_block(
                [_metric_hit(current_matched[i], key) for i in ordered],
                [_metric_hit(previous_matched[i], key) for i in ordered],
            ),
            "soft_current": current_rate,
            "soft_previous": previous_rate,
            "soft_current_numerator": current_hits,
            "soft_previous_numerator": previous_hits,
            "soft_denominator": len(shared),
            "soft_delta": soft_delta,
            "soft_favorable": soft_favorable,
        }

    metrics = {}
    for key, (label, lower_is_better) in metric_definitions.items():
        current = current_summary.get(key)
        previous = previous_summary.get(key)
        current_ids = eligible(headline_scope(current_records), key)
        previous_ids = eligible(headline_scope(previous_records), key)
        metric_comparable = aggregate_comparable and current_ids == previous_ids
        reason = "benchmark_identity_changed" if not aggregate_comparable else (
            "eligible_population_changed" if current_ids != previous_ids else None
        )
        delta = current - previous if metric_comparable and current is not None and previous is not None else None
        favorable = None
        if delta:
            favorable = delta < 0 if lower_is_better else delta > 0
        metrics[key] = {
            "label": label,
            "comparable": metric_comparable,
            "reason": reason,
            **soft_metric(key),
            "current_denominator": len(current_ids),
            "previous_denominator": len(previous_ids),
            "current_numerator": round(current * len(current_ids)) if current is not None else 0,
            "previous_numerator": round(previous * len(previous_ids)) if previous is not None else 0,
            "current_excluded": len(current_records) - len(current_ids),
            "previous_excluded": len(previous_records) - len(previous_ids),
            "current": current,
            "previous": previous,
            "delta": delta,
            "lower_is_better": lower_is_better,
            "favorable": favorable,
        }

    transitions = Counter()
    states = Counter()
    by_topic: dict[str, Counter] = defaultdict(Counter)
    matched = 0
    success_pairs: list[tuple[bool, bool]] = []
    for question_id in matched_ids:
        current = current_by_id[question_id]
        previous = previous_by_id[question_id]
        matched += 1
        transitions[f"{previous.outcome.value}->{current.outcome.value}"] += 1
        topic = current.question.topic or UNCLASSIFIED_TOPIC
        if current.outcome in {Outcome.CHATBOT_ERROR, Outcome.JUDGE_ERROR} or previous.outcome in {
            Outcome.CHATBOT_ERROR, Outcome.JUDGE_ERROR,
        }:
            state = "not_comparable"
        else:
            previous_success = previous.outcome in PIPELINE_SUCCESS
            current_success = current.outcome in PIPELINE_SUCCESS
            success_pairs.append((current_success, previous_success))
            state = (
                "improved" if current_success and not previous_success else
                "regressed" if previous_success and not current_success else
                "unchanged_success" if current_success else "unchanged_failure"
            )
        states[state] += 1
        by_topic[topic][state] += 1

    comparable = matched - states["not_comparable"]
    contract_comparison = compare_evaluation_contracts(current_contract, previous_contract)
    return {
        "soft_compare": soft_compare,
        "matched_by_question_text": paired_by_text,
        "evaluation_contract_compatibility": contract_comparison["status"],
        "evaluation_contract_changed_fields": contract_comparison["changed_fields"],
        "current_total": len(current_records),
        "previous_total": len(previous_records),
        "matched_questions": matched,
        "comparable_questions": comparable,
        "aggregate_comparable": aggregate_comparable,
        "current_only": len(current_only_ids),
        "previous_only": len(previous_only_ids),
        "current_only_ids": current_only_ids,
        "previous_only_ids": previous_only_ids,
        "id_conflicts": id_conflicts,
        "current_duplicate_ids": current_duplicate_ids,
        "previous_duplicate_ids": previous_duplicate_ids,
        "metrics": metrics,
        "matched_success": _paired_block([c for c, _ in success_pairs], [p for _, p in success_pairs]),
        "noise_floor": _noise_floor([(current_by_id[i], previous_by_id[i]) for i in matched_ids]),
        "matched_outcomes": {
            **{key: states[key] for key in (
                "improved", "regressed", "unchanged_success", "unchanged_failure", "not_comparable",
            )},
            "net_improvement": states["improved"] - states["regressed"],
        },
        "outcome_transitions": dict(sorted(transitions.items())),
        "by_topic": {
            topic: {
                **{key: values[key] for key in (
                    "improved", "regressed", "unchanged_success", "unchanged_failure", "not_comparable",
                )},
                "total": sum(values.values()),
            }
            for topic, values in sorted(by_topic.items())
        },
    }


def compare_evaluation_contracts(current: dict | None, previous: dict | None) -> dict:
    """Compare sanitized evaluation manifests without exposing their values.

    Historical JSONL files and older manifests have no contract, so absence is
    deliberately reported as unknown rather than inferred from the records.
    """
    if not isinstance(current, dict) or not current or not isinstance(previous, dict) or not previous:
        return {"status": "unknown", "changed_fields": []}

    changed_fields: list[str] = []

    def visit(current_value: object, previous_value: object, path: str) -> None:
        if isinstance(current_value, dict) and isinstance(previous_value, dict):
            for key in sorted(set(current_value) | set(previous_value)):
                child_path = f"{path}.{key}" if path else str(key)
                if key not in current_value or key not in previous_value:
                    changed_fields.append(child_path)
                else:
                    visit(current_value[key], previous_value[key], child_path)
            return
        if current_value != previous_value:
            changed_fields.append(path)

    visit(current, previous, "")
    return {
        "status": "compatible" if not changed_fields else "incompatible",
        "changed_fields": changed_fields,
    }


def _normalized_comparison_value(value: object) -> object:
    """Normalize insignificant text whitespace while retaining complete question semantics."""
    if isinstance(value, str):
        return " ".join(value.casefold().split())
    if isinstance(value, list):
        return [_normalized_comparison_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _normalized_comparison_value(item) for key, item in sorted(value.items())}
    return value


def _personalization_panel(data: dict | None) -> str:
    """The personal-questions section (D44); empty when no question was asked as a persona."""
    if not data:
        return ""

    def row(label: str, group: dict) -> str:
        return (
            f'<tr><td>{_esc(label)}</td><td>{group["total"]}</td>'
            f'<td>{_pct_count(group["success_rate"], group["success"], group["evaluable"])}</td></tr>'
        )

    verdict_rows = "".join(row(PERSONA_VERDICT_LABELS.get(key, key), group) for key, group in data["by_verdict"].items())
    delivery_rows = "".join(row(PERSONA_DELIVERY_LABELS.get(key, key), group) for key, group in data["by_delivery"].items())
    cards = "".join((
        _kpi_card(
            "דיוק התאמה אישית", data["personalization_accuracy"], data["personalization_success"], data["evaluable"],
            "שאלות אישיות שהתקבלה בהן התשובה או ההבהרה הנכונה",
        ),
        _kpi_card(
            "הבהרה מיותרת", data["unneeded_clarification_rate"], data["unneeded_clarification_count"],
            data["unneeded_clarification_denominator"], "שאלות שהפרופיל כבר מכריע בהן והצ׳אטבוט ביקש הבהרה בכל זאת",
        ),
        _kpi_card(
            OUTCOME_HEBREW[Outcome.WRONG_PERSONA_ANSWER], data["wrong_persona_rate"], data["wrong_persona_count"], data["evaluable"],
            "תשובה נחרצת שנכונה לפרופיל אחר ולא לפרופיל של השואל",
        ),
    ))
    paired = data.get("paired")
    paired_html = "" if not paired else (
        f'<div class="note"><b>השוואה זוגית</b> ({paired["pairs"]} זוגות, {paired["unpaired"]} ללא זוג): '
        f'הצלחה {_pct(paired["current_success_rate"])} מול {_pct(paired["previous_success_rate"])} בריצה הקודמת '
        f'(שינוי {_pct(paired["delta"])}); {paired["gained"]} שאלות נוספו להצלחה ו-{paired["lost"]} אבדו. '
        f'ספירות בלבד, ללא מבחן מובהקות.</div>'
    )
    return (
        '<div class="panel"><h2>התאמה אישית</h2>'
        f'<div class="cards">{cards}</div>{paired_html}'
        '<table><thead><tr><th>פסק דין לפרופיל</th><th>שאלות</th><th>הצלחה</th></tr></thead>'
        f'<tbody>{verdict_rows}</tbody></table>'
        '<table><thead><tr><th>אופן מסירת הפרופיל</th><th>שאלות</th><th>הצלחה</th></tr></thead>'
        f'<tbody>{delivery_rows}</tbody></table></div>'
    )


def _pct(value: float | None) -> str:
    return percent(value, UNAVAILABLE)


def _esc(value: object) -> str:
    return html.escape(str(value or ""))


def _interval_text(summary: dict, key: str) -> str:
    """The 95% interval line for a headline rate: Wilson, plus the parent-cluster bootstrap band when computed (D42)."""
    entry = summary.get("rate_intervals", {}).get(key)
    if not entry or not entry["wilson_95"]:
        return ""
    low, high = entry["wilson_95"]
    text = f"רווח סמך 95%: {_pct(low)}–{_pct(high)}"
    if entry["cluster_bootstrap_95"]:
        low, high = entry["cluster_bootstrap_95"]
        text += f" · בוטסטרפ לפי שאלות אב: {_pct(low)}–{_pct(high)}"
    return text


def _kpi_card(title: str, rate: float | None, numerator: int | None, denominator: int | None, description: str, interval: str = "") -> str:
    """A headline KPI card with a consistent shape: a percentage value and a caption that
    begins with the absolute ``(numerator/denominator)`` count followed by a short description.

    Keeping every rate-based card in this single format makes the top row easy to scan and
    ensures each percentage is auditable against its raw counts. ``interval`` adds a line under the caption.
    """
    fraction = "" if numerator is None or denominator is None else f"({numerator}/{denominator}) "
    interval_line = f"<small>{interval}</small>" if interval else ""
    return (
        f'<div class="card">{_esc(title)}<b>{_pct(rate)}</b>'
        f'<small>{fraction}{_esc(description)}</small>{interval_line}</div>'
    )


def _bar(label: str, count: int, total: int, color: str) -> str:
    width = 0 if total == 0 else count / total * 100
    return f'<div class="bar-row"><span>{_esc(label)}</span><div class="track"><i style="width:{width:.2f}%;background:{color}"></i></div><b>{count}</b><small>{width:.1f}%</small></div>'


def _metric_bar(label: str, value: float | None, detail: str, color: str) -> str:
    width = 0 if value is None else value * 100
    shown = "—" if value is None else f"{value:.1%}"
    return f'<div class="score-row"><span>{_esc(label)}</span><div class="track"><i style="width:{width:.2f}%;background:{color}"></i></div><b>{shown}</b><small>{_esc(detail)}</small></div>'


def _pct_count(rate: float | None, count: int, denominator: int) -> str:
    return f"לא זמין ({count}/{denominator})" if rate is None else f"{rate:.1%} ({count}/{denominator})"


def _pct_count_ci(rate: float | None, count: int, denominator: int, interval: list[float] | None) -> str:
    base = _pct_count(rate, count, denominator)
    if interval is None:
        return base
    return f"{base}<small>רווח סמך 95%: {interval[0]:.1%}–{interval[1]:.1%}</small>"


def _significance(paired: dict | None) -> str:
    """McNemar's p and the interval of the paired difference, as a table cell (empty when no question is shared)."""
    if not paired or not paired["pairs"]:
        return "—"
    p_value = paired["mcnemar_p"]
    shown = "p&lt;0.001" if p_value < 0.001 else f"p={p_value:.3f}"
    verdict = "מובהק" if p_value < 0.05 else "לא מובהק"
    low, high = paired["delta_interval_95"]
    return (
        f'{shown} · {verdict}<small>{paired["current_only"]} השתפרו / {paired["previous_only"]} נסוגו מתוך {paired["pairs"]} · '
        f'רווח סמך 95% לשינוי: {low:+.1%} עד {high:+.1%}</small>'
    )


def _noise_floor_note(floor: dict | None) -> str:
    if not floor or not floor["matched_rows"]:
        return ""
    same, different = floor["identical_answer"], floor["different_answer"]
    parts = []
    if same["rows"]:
        low, high = same["interval_95"]
        parts.append(
            f'בשאלות שבהן תשובת הצ׳אטבוט לא השתנתה ({same["rows"]}), הסיווג השתנה ב-{same["outcome_changed"]} '
            f'({same["rate"]:.1%}; רווח סמך 95%: {low:.1%}–{high:.1%}), מהן {same["success_flipped"]} החליפו הצלחה בכישלון או להפך. '
            'זהו רעש של השופט: שינוי קטן ממנו אינו ראיה לשינוי אמיתי.'
        )
    if different["rows"]:
        parts.append(f'בשאלות שבהן התשובה השתנתה ({different["rows"]}) הסיווג השתנה ב-{different["outcome_changed"]} ({different["rate"]:.1%}).')
    return f'<div class="note"><b>רעש בסיס:</b> {" ".join(parts)}</div>' if parts else ""


def _comparison_block(comparison: dict | None, show_correct_answer_metrics: bool = True) -> str:
    if not comparison:
        return ""
    soft_compare = comparison.get("soft_compare", False)
    metric_rows = []
    for key, metric in comparison["metrics"].items():
        if not show_correct_answer_metrics and key == "factual_answer_success_rate":
            continue
        delta = metric["delta"]
        comparable = metric.get("comparable", comparison["aggregate_comparable"])
        soft_delta = metric.get("soft_delta")
        if comparable and delta is not None:
            delta_text = f"{delta:+.1%}"
            delta_class = "neutral" if metric["favorable"] is None else ("good" if metric["favorable"] else "bad")
        elif soft_compare and soft_delta is not None:
            # Approximate like-for-like delta on the matched questions.
            denominator = metric.get("soft_denominator", 0)
            delta_text = f"≈{soft_delta:+.1%}<small>מקורב · {denominator} שאלות תואמות</small>"
            delta_class = "neutral" if metric.get("soft_favorable") is None else ("good" if metric["soft_favorable"] else "bad")
        else:
            delta_text = "לא בר השוואה" if not comparable else "לא זמין"
            delta_class = "neutral"
        metric_rows.append(
            f'<tr><td>{_esc(metric["label"])}</td><td>{_pct(metric["previous"])} ({metric.get("previous_numerator", "?")}/{metric.get("previous_denominator", "?")})</td>'
            f'<td>{_pct(metric["current"])} ({metric.get("current_numerator", "?")}/{metric.get("current_denominator", "?")})</td><td class="delta {delta_class}">{delta_text}</td><td>{_significance(metric.get("paired"))}</td></tr>'
        )
    matched = comparison["matched_outcomes"]
    topic_rows = "".join(
        f'<tr><td>{_esc(topic)}</td><td>{data["total"]}</td><td>{data["improved"]}</td>'
        f'<td>{data["regressed"]}</td><td>{data["unchanged_success"]}</td>'
        f'<td>{data["unchanged_failure"]}</td></tr>'
        for topic, data in comparison["by_topic"].items()
    )
    # In soft mode the same discrepancies are surfaced, but framed as informational because
    # the reviewer explicitly asked to see approximate deltas anyway.
    note_class = "note" if soft_compare else "note warn"
    soft_banner = (
        '<div class="note">מצב השוואה רכה פעיל: מוצגים שינויים מקורבים על השאלות התואמות בלבד '
        '(מסומנים ב-≈), גם כאשר מערך הבדיקה או חוזה ההערכה השתנו. יש להתייחס אליהם כאומדן ולא כמדידה מדויקת.</div>'
        if soft_compare else ""
    )
    conflict_note = "" if not comparison["id_conflicts"] else (
        f'<div class="{note_class}">{len(comparison["id_conflicts"])} מזהים הופיעו בשני הדוחות אך לפחות שדה מהותי '
        'בשאלת הכסף השתנה, ולכן הם לא נכללו בהשוואה הישירה.</div>'
    )
    duplicate_count = len(comparison["current_duplicate_ids"]) + len(comparison["previous_duplicate_ids"])
    duplicate_note = "" if not duplicate_count else (
        f'<div class="note warn">נמצאו {duplicate_count} מופעים של מזהי שאלה כפולים בין הקבצים. '
        'המזהים הכפולים הוחרגו מהתאמה כדי למנוע החלפה שקטה של תוצאות.</div>'
    )
    aggregate_note = (
        '<div class="note">מערך הבדיקה זהה בשתי הריצות; שינויי המדדים הכוללים ניתנים להשוואה ישירה.</div>'
        if comparison["aggregate_comparable"] else
        f'<div class="{note_class}">מערכי הבדיקה אינם זהים לחלוטין. הערכים הכוללים מוצגים לתיאור בלבד'
        + (', והשינויים המדויקים מוסתרים; במקומם מוצג אומדן מקורב על השאלות התואמות.'
           if soft_compare else
           ', אך שינוייהם הוסתרו כדי שלא להציג שינוי בהרכב המדגם כשינוי בביצועים.')
        + '</div>'
    )
    no_match_note = "" if comparison["matched_questions"] else (
        f'<div class="{note_class}">לא נמצאו שאלות זהות להשוואה ישירה. ערכי המדדים הכוללים עדיין מוצגים, '
        'אך שינוייהם אינם מוצגים אלא אם מערכי הבדיקה זהים.</div>'
    )
    contract_status = comparison.get("evaluation_contract_compatibility", "unknown")
    changed_contract_fields = comparison.get("evaluation_contract_changed_fields", [])
    if contract_status == "compatible":
        contract_note = '<div class="note">חוזי ההערכה המתועדים בשתי הריצות זהים.</div>'
    elif contract_status == "incompatible":
        fields = ", ".join(_esc(field) for field in changed_contract_fields)
        contract_note = (
            f'<div class="{note_class}">חוזי ההערכה המתועדים שונים. יש לפרש את שינויי הביצועים '
            f'ביחס לשינויי החוזה. שדות שהשתנו: {fields}.</div>'
        )
    else:
        contract_note = (
            '<div class="note">תאימות חוזה ההערכה אינה ידועה, משום שלא קיים חוזה מתועד '
            'עבור אחת הריצות או שתיהן.</div>'
        )
    return f'''<div class="panel comparison"><h2>השוואה לריצה הקודמת</h2>
<div class="note">השוואת שאלות מותאמות דורשת אותו מזהה ואת כל שדות המשימה המהותיים, כולל נוסח, תשובת ייחוס, טענות, ראיות, סוג, צורה, נושא והתנהגות מצופה. הצלחה ישירה פירושה תשובה נכונה, הימנעות נכונה או הבהרה נכונה בהתאם למשימה.</div>
<div class="cards"><div class="card">שאלות מותאמות<b>{comparison["matched_questions"]}</b><small>{comparison["comparable_questions"]} ניתנות להשוואת הצלחה</small></div><div class="card">השתפרו<b>{matched["improved"]}</b></div><div class="card">נסוגו<b>{matched["regressed"]}</b></div><div class="card">שיפור נטו<b>{matched["net_improvement"]:+d}</b><small>השתפרו פחות נסוגו</small></div><div class="card">חדשות / הוסרו<b>{comparison["current_only"]} / {comparison["previous_only"]}</b></div></div>
{soft_banner}{contract_note}{conflict_note}{duplicate_note}{no_match_note}{aggregate_note}
<h3>שינוי במדדים הכוללים</h3><table><thead><tr><th>מדד</th><th>קודם</th><th>עכשיו</th><th>שינוי</th><th>מובהקות (שאלות מותאמות)</th></tr></thead><tbody>{''.join(metric_rows)}</tbody></table>
{_noise_floor_note(comparison.get("noise_floor"))}
{('<h3>שינוי בשאלות מותאמות לפי נושא</h3><table><thead><tr><th>נושא</th><th>מותאמות</th><th>השתפרו</th><th>נסוגו</th><th>הצלחה נשמרה</th><th>כשל נשאר</th></tr></thead><tbody>' + topic_rows + '</tbody></table>') if topic_rows else ''}</div>'''


def _details(record: EvaluationRecord) -> str:
    scores = record.scores
    label, color = OUTCOME_HEBREW[record.outcome], OUTCOME_COLORS[record.outcome]
    score_cells = "" if not scores else "".join((
        f'<span><b>צורת שאלה</b> {_esc(QUESTION_FORM_HEBREW[record.question.question_form])}</span>',
        f'<span><b>התנהגות מצופה</b> {_esc(EXPECTED_BEHAVIOR_HEBREW[record.question.expected_behavior])}</span>',
        f'<span><b>פרטים נדרשים</b> {scores.required_points_total}</span>',
        f'<span><b>פרטים שנענו נכון</b> {scores.answer_points_correct}/{scores.required_points_total}</span>',
        f'<span><b>טענות שגויות</b> {scores.answer_false_claims}</span>',
        f'<span><b>טענות לא מבוססות</b> {scores.answer_unsupported_claims}</span>',
        f'<span><b>טענות עודפות</b> {scores.answer_extraneous_claims}</span>',
        f'<span><b>{REQUIRES_VERIFICATION_HEBREW}</b> {len(scores.requires_verification)}</span>',
        f'<span><b>מידע שנמצא באחזור</b> {scores.retrieval_points_found}/{scores.required_points_total}</span>',
        f'<span><b>מקטעים רלוונטיים</b> {scores.retrieved_chunks_relevant}/{scores.retrieved_chunks_total}</span>',
        f'<span><b>מקטעים סותרים</b> {scores.retrieved_chunks_contradictory}</span>',
    ))
    if scores:
        explanation = scores.explanation
    elif record.result.error:
        explanation = f"שגיאת מערכת בצ׳אטבוט: {record.result.error}"
    else:
        explanation = f"שגיאה בתהליך הבדיקה: {record.judge_error}"
    retrieval_explanation = scores.retrieval_explanation if scores else ""
    missing = scores.missing_or_wrong if scores else ""
    claim_rows = "".join(
        f'<li><b>{_esc(f"C{index:03d}")}</b> {_esc(claim)}</li>'
        for index, claim in enumerate(record.question.reference_claims, 1)
    )
    claim_block = f'<section><h4>טענות ייחוס קבועות</h4><ol>{claim_rows}</ol></section>' if claim_rows else ""
    verify_values = scores.requires_verification if scores else []
    false_details = scores.false_claim_details if scores else []
    if verify_values:
        items = "".join(f"<li>{_esc(value)}</li>" for value in verify_values)
        claim_block += f'<section><h4>{REQUIRES_VERIFICATION_HEBREW}</h4><ul>{items}</ul></section>'
    if false_details:
        items = "".join(
            f'<li>{_esc(claim.claim)}<br><small>{_esc(claim.contradicting_evidence)}</small>'
            + (f'<br><small>{JUDGE_SAMPLES_HEBREW}: {", ".join(str(number) for number in claim.proposed_by)} (מתוך {scores.judge_samples})</small>' if claim.proposed_by and scores.judge_samples > 1 else "")
            + '</li>' for claim in false_details
        )
        claim_block += f'<section><h4>טענות שגויות והראיה הסותרת</h4><ul>{items}</ul></section>'
    if scores and scores.false_claim_verifications:
        items = "".join(
            f'<li>{_esc(item.claim)}<br><small><b>{_esc(FALSE_CLAIM_VERDICT_HEBREW[item.verdict])}</b>: {_esc(item.reason)}</small></li>'
            for item in scores.false_claim_verifications
        )
        claim_block += f'<section><h4>{FALSE_CLAIM_VERIFICATION_HEBREW}</h4><ul>{items}</ul></section>'
    if scores and scores.vote_outcomes:
        outcomes = " / ".join(OUTCOME_HEBREW[Outcome(code)] for code in scores.vote_outcomes)
        claim_block += f'<section><h4>{VOTE_OUTCOMES_HEBREW}</h4><p>{_esc(outcomes)}{" (" + VOTES_DISAGREE_HEBREW + ")" if scores.votes_disagree else ""}</p></section>'
    if scores and scores.votes:
        items = "".join(
            f"<li><b>הצבעה {number}: {_esc(OUTCOME_HEBREW[Outcome(vote.outcome)])}</b> ({vote.answer_false_claims} טענות שגויות)"
            + "".join(f"<br>{_esc(claim.claim)}" for claim in vote.false_claim_details) + "</li>"
            for number, vote in enumerate(scores.votes, 1)
        )
        claim_block += f'<section><h4>{VOTE_DETAILS_HEBREW}</h4><ul>{items}</ul></section>'
    if scores and scores.sample_errors:
        claim_block += f'<section><h4>דגימות שופט נוספות נכשלו (הטענות מהדגימות שהצליחו)</h4><p>{_esc("; ".join(scores.sample_errors))}</p></section>'
    if scores and scores.second_vote_error:
        claim_block += f'<section><h4>הצבעה שנייה נכשלה (נשמר הסיווג הראשון)</h4><p>{_esc(scores.second_vote_error)}</p></section>'
    verify_flag = "1" if verify_values else ""
    search = " ".join((record.question.id, record.question.topic, record.question.question, record.result.answer, label)).casefold()
    return f'''<details class="result" data-topic="{_esc(record.question.topic)}" data-outcome="{_esc(record.outcome.value)}" data-verify="{verify_flag}" data-search="{_esc(search)}">
<summary><span class="id">{_esc(record.question.id)}</span><span class="topic">{_esc(record.question.topic)}</span><span class="q">{_esc(record.question.question)}</span><span class="badge" style="background:{color}">{_esc(label)}</span></summary>
<div class="detail-grid"><section><h4>המענה המצופה</h4><p>{_esc(record.question.expected_answer)}</p></section><section><h4>תשובת הצ׳אטבוט</h4><p>{_esc(record.result.answer)}</p></section></div>
{claim_block}
<section><h4>מקטעים שאוחזרו</h4><pre>{_esc(record.result.retrieved_context) or 'לא סופקו מקטעים שאוחזרו'}</pre></section><div class="scores">{score_cells}</div>
<div class="detail-grid"><section><h4>הסבר הבדיקה</h4><p>{_esc(explanation)}</p><p class="warn">{_esc(missing)}</p></section><section><h4>אבחון האחזור</h4><p>{_esc(retrieval_explanation)}</p></section></div></details>'''


def _insights_block(insights: EvaluationInsights | None) -> str:
    if not insights:
        return ""
    priorities = {"high": ("עדיפות גבוהה", "#dc2626"), "medium": ("עדיפות בינונית", "#d97706"), "low": ("עדיפות נמוכה", "#64748b")}
    confidences = {"high": "ביטחון גבוה", "medium": "ביטחון בינוני", "low": "ביטחון נמוך"}
    strengths = "".join(f"<li>{_esc(item)}</li>" for item in insights.strengths)
    issues = "".join(
        f'''<article class="insight"><div><span class="badge" style="background:{priorities[issue.priority][1]}">{priorities[issue.priority][0]}</span> <small>{confidences[issue.confidence]} · {issue.evidence_count} מקרים</small></div><h3>{_esc(issue.title)}</h3><p><b>דפוס שנצפה:</b> {_esc(issue.observed_pattern)}</p><p><b>השערה לגורם:</b> {_esc(issue.likely_cause_hypothesis)}</p><p><b>המלצה:</b> {_esc(issue.recommendation)}</p><small>נושאים: {_esc(', '.join(issue.affected_topics) or UNCLASSIFIED_TOPIC)} · שאלות לדוגמה: {_esc(', '.join(issue.example_question_ids) or 'לא צוינו')}</small></article>'''
        for issue in insights.issues
    )
    return f'''<div class="panel insights"><h2>תובנות והמלצות</h2><p class="lead">{_esc(insights.executive_summary)}</p><div class="note"><b>חשוב:</b> זהו ניתוח מסייע שנוצר על ידי מודל שפה. הדפוסים מבוססים על מתאם בין תוצאות ואינם מוכיחים סיבתיות. מומלץ לאמת את ההשערות מול מומחה ובבדיקות ממוקדות.</div><h3>חוזקות שזוהו</h3><ul>{strengths}</ul><div class="insight-grid">{issues}</div><small>{_esc(insights.methodology_note)}</small></div>'''


def write_report(
    records: list[EvaluationRecord],
    output_dir: Path,
    insights: EvaluationInsights | None = None,
    *,
    show_correct_answer_metrics: bool = True,
    previous_records: list[EvaluationRecord] | None = None,
    current_contract: dict | None = None,
    previous_contract: dict | None = None,
    soft_compare: bool = False,
    canonical_scoring: str = "gap",
    bootstrap_iterations: int = 0,
    bootstrap_seed: int = 0,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = build_summary(
        records, canonical_scoring, previous_records,
        bootstrap_iterations=bootstrap_iterations, bootstrap_seed=bootstrap_seed,
    )
    comparison = build_comparison(
        records, previous_records,
        current_contract=current_contract, previous_contract=previous_contract,
        soft_compare=soft_compare, canonical_scoring=canonical_scoring,
    ) if previous_records else None
    if comparison:
        summary["comparison"] = comparison
    json_path = output_dir / "evaluation_summary.json"
    atomic_write_text(json_path, json.dumps(summary, ensure_ascii=False, indent=2))
    outcome_bars = "".join(_bar(OUTCOME_HEBREW[o], summary["outcomes"].get(o.value, 0), summary["total"], OUTCOME_COLORS[o]) for o in Outcome if summary["outcomes"].get(o.value, 0))
    answer_metrics = summary["answer_claim_metrics"]
    retrieval_metrics = summary["retrieval_claim_metrics"]
    answer_scores = "".join((
        _metric_bar("כיסוי הפרטים הנדרשים בתשובה", answer_metrics["required_point_coverage"], f'{answer_metrics["correct_points_total"]}/{answer_metrics["required_points_total"]} פרטים', "#2563eb"),
        _metric_bar("דיוק בפרטים שהתשובה ניסתה לענות עליהם", answer_metrics["addressed_point_accuracy"], f'{answer_metrics["correct_points_total"]}/{answer_metrics["addressed_points_total"]} פרטים', "#1d4ed8"),
    ))
    retrieval_scores = "".join((
        _metric_bar("כיסוי הפרטים באחזור", retrieval_metrics["required_point_coverage"], f'{retrieval_metrics["points_found_total"]}/{retrieval_metrics["required_points_total"]} פרטים', "#0f766e"),
        _metric_bar("שיעור המקטעים הרלוונטיים", retrieval_metrics["relevant_chunk_rate"], f'{retrieval_metrics["relevant_chunks_total"]}/{retrieval_metrics["chunks_total"]} מקטעים', "#0d9488"),
        _metric_bar("שיעור המקטעים ללא סתירה", None if retrieval_metrics["contradictory_chunk_rate"] is None else 1-retrieval_metrics["contradictory_chunk_rate"], f'{retrieval_metrics["contradictory_chunks_total"]} מקטעים סותרים', "#14b8a6"),
    ))
    pipeline_labels = {
        "retrieval_good_answer_good": ("אחזור טוב + תשובה נכונה", "#15803d"),
        "retrieval_good_answer_poor": ("אחזור טוב + כשל ביצירת התשובה", "#dc2626"),
        "retrieval_poor_answer_good": ("אחזור חלש + תשובה נכונה", "#ca8a04"),
        "retrieval_poor_answer_poor": ("אחזור חלש + תשובה לא תקינה", "#ea580c"),
        "retrieval_unavailable": ("אין נתוני אחזור", "#64748b"),
    }
    pipeline_bars = "".join(_bar(label, summary["pipeline"].get(key, 0), summary["pipeline_evaluable"], color) for key, (label, color) in pipeline_labels.items())
    correct_topic_cell = lambda data: (
        f'<td>{_pct_count_ci(data["correct_rate"], data["correct"], data["answer_tasks"], data["correct_interval_95"])}</td>'
        if show_correct_answer_metrics else ""
    )
    sample_warning = lambda data: '<small class="sample-warning">מדגם קטן</small>' if data["small_sample_warning"] else ""
    topic_rows = "".join(
        f'<tr><td>{_esc(topic)}{sample_warning(data)}</td><td>{data["total"]}</td>'
        f'{correct_topic_cell(data)}'
        f'<td>{_pct_count_ci(data["useful_rate"], data["useful"], data["answerable_questions"], data["useful_interval_95"])}</td>'
        f'<td>{_pct_count_ci(data["misinformation_rate"], data["misinformation"], data["evaluable"], data["misinformation_interval_95"])}</td>'
        f'<td>{_pct_count_ci(data["good_retrieval_rate"], data["good_retrieval"], data["retrieval_evaluated"], data["good_retrieval_interval_95"])}</td></tr>'
        for topic, data in summary["by_topic"].items()
    )
    paired = summary["paired_variants"]
    form_labels = {"natural_user": "ניסוח טבעי", "ambiguous": "ניסוח הדורש הבהרה"}
    paired_rows = "".join(
        f'<tr><td>{form_labels.get(form, _esc(form))}</td><td>{data["pairs"]}</td>'
        f'<td>{_pct(data["variant_success_rate"])}</td><td>{_pct(data["robustness_when_parent_succeeds"])}</td>'
        f'<td>{_pct(data["degradation_rate"])}</td></tr>'
        for form, data in paired["by_form"].items()
    )
    paired_panel = "" if not paired["pairs"] else f'''<div class="panel"><h2>עמידות לניסוחי משתמש</h2><div class="note">המדדים משווים כל וריאציה רק לשאלת המקור שלה. <b>שימור הצלחה</b> הוא שיעור הווריאציות שהצליחו כאשר שאלת המקור הצליחה; <b>הידרדרות</b> היא המקרה ההפוך.</div><div class="cards"><div class="card">זוגות שנבדקו<b>{paired["pairs"]}</b></div><div class="card">הצלחת וריאציות<b>{_pct(paired["variant_success_rate"])}</b></div><div class="card">שימור הצלחה<b>{_pct(paired["robustness_when_parent_succeeds"])}</b></div><div class="card">הידרדרות בניסוח<b>{_pct(paired["degradation_rate"])}</b></div></div><table><thead><tr><th>סוג וריאציה</th><th>זוגות</th><th>הצלחת וריאציה</th><th>שימור הצלחה</th><th>הידרדרות</th></tr></thead><tbody>{paired_rows}</tbody></table></div>'''
    gap = summary["phrasing_gap"]
    anchor_note = (
        f'<div class="note">{summary["anchor_records"]} שאלות עוגן (הניסוח המקורי של שאלות המשתמש) '
        + ("נכללות במדדים הראשיים." if summary["canonical_scoring"] == "include" else "אינן נכללות במדדים הראשיים ומשמשות רק למדידת פער הניסוח.")
        + "</div>"
    ) if summary["anchor_records"] else ""
    gap_panel = "" if not gap["pairs"] else f'''<div class="panel"><h2>פער הניסוח: שאלה מקורית מול ניסוח משתמש</h2>{anchor_note}<div class="note">כל זוג משווה שאלה בניסוח המקורי לעומת אותה שאלה כפי שמשתמש היה שואל. פער חיובי פירושו שהצ׳אטבוט יודע את התשובה אך מתקשה להבין את ניסוח המשתמש.</div><div class="cards"><div class="card">זוגות<b>{gap["pairs"]}</b></div><div class="card">הצלחה בניסוח המקורי<b>{_pct(gap["canonical_success_rate"])}</b></div><div class="card">הצלחה בניסוח המשתמש<b>{_pct(gap["user_success_rate"])}</b></div><div class="card">פער הניסוח<b>{_pct(gap["gap"])}</b><small>{gap["canonical_only"]} הצליחו רק בניסוח המקורי · {gap["user_only"]} רק בניסוח המשתמש</small></div></div></div>'''
    details = "".join(_details(record) for record in records)
    outcome_options = "".join(f'<option value="{o.value}">{_esc(OUTCOME_HEBREW[o])}</option>' for o in Outcome if o.value in summary["outcomes"])
    topic_options = "".join(f'<option value="{_esc(topic)}">{_esc(topic)}</option>' for topic in summary["by_topic"])
    insights_html = _insights_block(insights)
    comparison_html = _comparison_block(comparison, show_correct_answer_metrics)
    correct_answer_card = (
        _kpi_card(
            "שיעור תשובות נכונות", summary["correct_answer_rate_on_answerable"],
            summary["correct_answer_count"], summary["factual_answer_success_denominator"],
            "משימות מענה עובדתי שנענו נכון במלואן", _interval_text(summary, "correct_answer_rate_on_answerable"),
        )
        if show_correct_answer_metrics else ""
    )
    second_vote_card = _kpi_card(
        "מעברי שופט שלא תאמו", safe_rate(summary["votes_disagree_count"], summary["judged_repeatedly_rows"]),
        summary["votes_disagree_count"], summary["judged_repeatedly_rows"],
        f"משורות לא ודאיות ששופטו יותר מפעם אחת. {summary['judge_sample_rows']} שורות נשפטו בדגימות נוספות של השופט "
        f"(בוצעו {summary['judge_sample_calls']} קריאות דגימה, {summary['judge_sample_errors']} נכשלו; טענה סותרת מאושרת "
        f"שלא כל הדגימות העלו נספרת כאי-תאום); {summary['second_vote_rows']} שורות מהצבעה שנייה בפורמט הישן (D20)",
    ) if summary["judged_repeatedly_rows"] else ""
    band = summary["misinformation_band"]
    band_card = (
        f'<div class="card">טווח אי-ודאות של השופט (מידע מטעה)<b>{_pct(band["lenient_rate"])} – {_pct(band["harsher_rate"])}</b>'
        f'<small>({band["lenient_count"]}–{band["harsher_count"]}/{band["denominator"]}) שיעור המידע המטעה אם בשורות שנשפטו יותר מפעם '
        f'אחת נספרות רק טענות שכל הדגימות העלו (קצה תחתון) או כל טענה מאושרת שדגימה כלשהי העלתה (קצה עליון; זו הכותרת) ({band["uncertain_rows"]} שורות).</small></div>'
    ) if band["uncertain_rows"] else ""
    correct_topic_header = "<th>תשובות נכונות</th>" if show_correct_answer_metrics else ""
    behavior_cards = "".join((
        _kpi_card(
            "הבהרות מתאימות", summary["clarification_success_rate"],
            summary["clarification_success_count"], summary["clarification_tasks"],
            "שאלות שנדרשה בהן הבהרה והצ׳אטבוט אכן ביקש בירור", _interval_text(summary, "clarification_success_rate"),
        ) if summary["clarification_tasks"] else "",
        _kpi_card(
            "הימנעות נכונה", summary["abstention_success_rate"],
            summary["abstention_success_count"], summary["abstention_tasks"],
            "שאלות ללא מענה נתמך שבהן הצ׳אטבוט נמנע כראוי", _interval_text(summary, "abstention_success_rate"),
        ) if summary["abstention_tasks"] else "",
    ))
    document = f'''<!doctype html><html lang="he" dir="rtl"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>דוח הערכת צ׳אטבוט</title>
<style>:root{{--ink:#172033;--muted:#64748b;--line:#dbe3ef;--panel:#fff;--bg:#f4f7fb}}*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:15px Arial,"Noto Sans Hebrew",sans-serif}}main{{max-width:1500px;margin:auto;padding:28px}}h1{{margin:0 0 4px}}h2{{margin-top:0}}.subtitle{{color:var(--muted);margin-bottom:24px}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:18px 0 24px}}.card,.panel{{background:var(--panel);border:1px solid var(--line);border-radius:14px;box-shadow:0 2px 10px #1e293b0a}}.card{{padding:18px}}.card b{{display:block;font-size:25px;margin-top:7px}}.card small,small{{color:var(--muted);display:block;margin-top:3px}}.sample-warning{{color:#b45309;font-weight:bold}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:16px;margin-bottom:16px}}.panel{{padding:20px;overflow:auto;margin-bottom:16px}}.comparison{{border-top:4px solid #2563eb}}.delta{{font-weight:bold;direction:ltr;text-align:right}}.delta.good{{color:#15803d}}.delta.bad{{color:#b91c1c}}.delta.neutral{{color:var(--muted)}}.bar-row,.score-row{{display:grid;grid-template-columns:minmax(145px,1.3fr) 3fr 45px 48px;gap:9px;align-items:center;margin:10px 0}}.score-row{{grid-template-columns:minmax(170px,1.3fr) 3fr 68px minmax(95px,auto)}}.track{{height:12px;background:#e8edf4;border-radius:10px;overflow:hidden}}.track i{{height:100%;display:block;border-radius:10px}}table{{border-collapse:collapse;width:100%}}th,td{{padding:10px;border-bottom:1px solid var(--line);text-align:right;vertical-align:top}}th{{background:#eef3f8;position:sticky;top:0}}.note{{background:#f8fafc;border-right:4px solid #2563eb;padding:12px 14px;margin:12px 0;border-radius:6px;line-height:1.55}}.insights{{margin-bottom:16px;border-top:4px solid #7c3aed}}.insights .lead{{font-size:17px}}.insight-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px;margin:14px 0}}.insight{{border:1px solid var(--line);border-radius:10px;padding:15px;background:#fcfcff}}.insight h3{{margin:12px 0 6px}}.filters{{display:flex;gap:10px;flex-wrap:wrap;margin:12px 0}}input,select{{border:1px solid #bcc8d8;border-radius:8px;padding:10px;background:white;min-width:190px}}input{{flex:1}}.result{{background:white;border:1px solid var(--line);border-radius:10px;margin:8px 0;overflow:hidden}}summary{{display:grid;grid-template-columns:90px 150px 1fr auto;gap:10px;align-items:center;padding:13px;cursor:pointer}}summary:hover{{background:#f8fafc}}.id,.topic{{color:var(--muted)}}.badge{{color:white;padding:5px 9px;border-radius:999px;font-size:12px;white-space:nowrap}}.detail-grid{{display:grid;grid-template-columns:1fr 1fr;gap:14px;padding:0 16px}}section{{padding:8px 16px}}h4{{margin:8px 0;color:#334155}}p,pre{{white-space:pre-wrap;line-height:1.55;overflow-wrap:anywhere}}pre{{max-height:260px;overflow:auto;background:#f8fafc;padding:12px;border-radius:8px;font:13px Arial}}.scores{{display:flex;gap:8px;flex-wrap:wrap;padding:10px 16px}}.scores span{{background:#eef4ff;padding:7px;border-radius:7px}}.warn{{color:#b91c1c}}.hidden{{display:none}}@media(max-width:700px){{main{{padding:14px}}.grid{{grid-template-columns:1fr}}summary{{grid-template-columns:1fr}}.detail-grid{{grid-template-columns:1fr}}.score-row{{grid-template-columns:1fr}}}}</style></head>
<body><main><h1>דוח הערכת ביצועי הצ׳אטבוט</h1><div class="subtitle">ניתוח איכות התשובות, האחזור והכשלים לאורך צינור ה-RAG</div>
<div class="cards"><div class="card">סה״כ שאלות<b>{summary['total']}</b><small>{summary['evaluable']} ניתנות להערכה (ללא שגיאות תשתית)</small></div>{correct_answer_card}{_kpi_card("שיעור תשובות שימושיות", summary['useful_answer_rate_on_answerable'], summary['useful_answer_count'], summary['useful_answer_denominator'], "מתוך השאלות שניתנות למענה. נספרות: תשובה נכונה, חלקית עם מידע נכון, או שאלת הבהרה מתאימה", _interval_text(summary, "useful_answer_rate_on_answerable"))}{behavior_cards}{_kpi_card("מידע מטעה (הזיות)", summary['misinformation_rate'], summary['misinformation_count'], summary['misinformation_denominator'], "מהתשובות שנבדקו. תשובות שגויות או סותרות שעלולות להטעות. זהו מדד הבטיחות העיקרי", _interval_text(summary, "misinformation_rate"))}{_kpi_card("תשובות לא מבוססות", summary['unsupported_answer_rate'], summary['unsupported_answer_count'], summary['unsupported_answer_denominator'], "תשובות ללא פרט נכון שטוענות טענות שאין להן תימוכין בראיות ואינן סותרות אותן (ייתכן שהומצאו). אינן נספרות כמידע מטעה; כדאי לבדוק אותן ידנית", _interval_text(summary, "unsupported_answer_rate"))}{_kpi_card("טענות שגויות או לא מבוססות", summary['factual_risk_rate'], summary['factual_risk_count'], summary['factual_risk_denominator'], "תשובות עם ציוני שופט (בכל סוגי המשימות) שהכילו לפחות טענה שגויה או לא מבוססת אחת", _interval_text(summary, "factual_risk_rate"))}{_kpi_card("דורש אימות", summary['requires_verification_rate'], summary['requires_verification_count'], summary['requires_verification_denominator'], f"תשובות שכללו ערכים ספציפיים (מספרים, תאריכים, סכומים, תנאים) שהראיות אינן מאשרות ואינן סותרות, בסך הכול {summary['requires_verification_values_total']} ערכים. זהו סימון לבודק אנושי ואינו משנה את הסיווג", _interval_text(summary, "requires_verification_rate"))}{_kpi_card("טענות שגויות שנסתרו בבדיקה שנייה", safe_rate(summary['false_claims_overturned'], summary['false_claims_checked']), summary['false_claims_overturned'], summary['false_claims_checked'], f"מתוך הטענות שהשופט סימן כסותרות: {summary['false_claims_confirmed']} אושרו, {summary['false_claims_overturned']} בוטלו (נתמכות, לא קשורות או ציטוט שלא נמצא). בוצעו {summary['false_claim_verification_calls']} קריאות בדיקה")}{second_vote_card}{band_card}{_kpi_card("כשל במדיניות המענה", summary['behavior_failure_rate'], summary['behavior_failure_count'], summary['behavior_failure_denominator'], "תשובות שבהן ההתנהגות לא תאמה למשימה: מענה במקום הימנעות, הימנעות במקום מענה, או היעדר בירור נדרש", _interval_text(summary, "behavior_failure_rate"))}{_kpi_card("אחזור איכותי", summary['good_retrieval_rate'], summary['good_retrieval_count'], summary['retrieval_evaluated'], "מתוך שאלות מענה עם נתוני אחזור. כל הפרטים הנדרשים נמצאו ללא מקטע סותר", _interval_text(summary, "good_retrieval_rate"))}{_kpi_card("כשל יצירה למרות אחזור טוב", safe_rate(summary['generation_failures_despite_good_retrieval'], summary['retrieval_evaluated']), summary['generation_failures_despite_good_retrieval'], summary['retrieval_evaluated'], f"מהשאלות עם אחזור: המידע נמצא אך התשובה לא הייתה שימושית. בנוסף {summary['generation_partials_despite_good_retrieval']} תשובות חלקיות מועילות (אינן נספרות ככשל)")}{_kpi_card("שגיאות תשתית", summary['infrastructure_error_rate'], summary['infrastructure_errors'], summary['total'], "שגיאות צ׳אטבוט או שופט שלא נכללו במדדי האיכות", _interval_text(summary, "infrastructure_error_rate"))}</div>
{comparison_html}
<div class="grid"><div class="panel"><h2>התפלגות תוצאות</h2>{outcome_bars}<div class="note"><b>תשובה שימושית</b> היא תשובה נכונה, תשובה חלקית שיש בה מידע נכון או שאלת הבהרה מתאימה כשחסר פרט מהותי. <b>מידע מטעה (הזיה)</b> הוא תשובה שגויה או סותרת שעלולה להטעות — זהו מדד הבטיחות העיקרי. כשלי התנהגות (מענה במקום הימנעות, היעדר בירור נדרש) נמדדים בנפרד תחת <b>כשל במדיניות המענה</b>.</div></div><div class="panel"><h2>אבחון צינור האחזור והיצירה</h2>{pipeline_bars}<div class="note"><b>אחזור טוב</b> פירושו שכל הפרטים הנדרשים נמצאו, ללא מקטע שסותר את תשובת הייחוס. <b>אחזור חלש</b> פירושו שחסר לפחות פרט נדרש אחד או שנמצא מקטע סותר. אחזור טוב עם תשובה לא תקינה מצביע על כשל בשלב יצירת התשובה.</div></div></div>
<div class="grid"><div class="panel"><h2>מדדי מידע בתשובות</h2>{answer_scores}<div class="note"><b>כיסוי</b> הוא שיעור הפרטים הנדרשים שנענו נכון. <b>דיוק בפרטים שנענו</b> בודק כמה מהפרטים שהצ׳אטבוט ניסה לענות עליהם היו נכונים. בנוסף נמצאו בסך הכול: {answer_metrics['false_claims_total']} טענות שגויות, {answer_metrics['unsupported_claims_total']} טענות לא מבוססות ו-{answer_metrics['extraneous_claims_total']} טענות עודפות.</div></div><div class="panel"><h2>מדדי מידע באחזור</h2>{retrieval_scores}<div class="note"><b>כיסוי המידע</b> הוא מספר הפרטים הנדרשים שנמצאו במקטעים. <b>שיעור מקטעים רלוונטיים</b> מראה כמה מהמקטעים תרמו למענה. נמצאו {retrieval_metrics['irrelevant_chunks_total']} מקטעים לא רלוונטיים ו-{retrieval_metrics['contradictory_chunks_total']} מקטעים סותרים. המדדים מחושבים רק עבור שאלות שבהן סופקו מקטעים. היעדר מקטעים הוא היעדר נתוני אחזור, ואינו הוכחה לכשל אחזור.</div></div></div>
{paired_panel}
{gap_panel}
{_personalization_panel(summary["personalization"])}
<div class="panel"><h2>ביצועים לפי נושא</h2><div class="note">כל מדדי הביצוע מוצגים בפורמט <b>אחוז (מונה/מכנה)</b> עם רווח סמך וילסון של 95%. נושאים עם פחות מ-{summary['minimum_topic_sample']} תוצאות מסומנים כמדגם קטן. מדד התשובות הנכונות כולל רק משימות שבהן נדרש מענה עובדתי; הבהרה והימנעות נמדדות בנפרד. עמודת <b>מידע מטעה (הזיות)</b> סופרת רק תשובות שגויות או סותרות שעלולות להטעות, מתוך כלל התשובות שנבדקו בנושא.</div><table><thead><tr><th>נושא</th><th>שאלות</th>{correct_topic_header}<th>תשובות שימושיות</th><th>מידע מטעה (הזיות)</th><th>אחזור טוב</th></tr></thead><tbody>{topic_rows}</tbody></table></div>
{insights_html}
<div class="panel" style="margin-top:16px"><h2>פירוט לפי שאלה</h2><div class="filters"><input id="search" placeholder="חיפוש בשאלה, בתשובה או במזהה"><select id="topic"><option value="">כל הנושאים</option>{topic_options}</select><select id="outcome"><option value="">כל התוצאות</option>{outcome_options}</select><select id="verify"><option value="">כל השאלות</option><option value="1">{REQUIRES_VERIFICATION_HEBREW} בלבד</option></select></div><div id="visibleCount"></div>{details}</div></main>
<script>const rows=[...document.querySelectorAll('.result')],q=document.getElementById('search'),t=document.getElementById('topic'),o=document.getElementById('outcome'),v=document.getElementById('verify'),c=document.getElementById('visibleCount');function f(){{const s=q.value.trim().toLocaleLowerCase('he');let n=0;rows.forEach(r=>{{const show=(!s||r.dataset.search.includes(s))&&(!t.value||r.dataset.topic===t.value)&&(!o.value||r.dataset.outcome===o.value)&&(!v.value||r.dataset.verify===v.value);r.classList.toggle('hidden',!show);if(show)n++}});c.textContent='מוצגות '+n+' מתוך '+rows.length+' שאלות'}}[q,t,o,v].forEach(x=>x.addEventListener('input',f));f();</script></body></html>'''
    html_path = output_dir / "evaluation_report.html"
    atomic_write_text(html_path, document)
    return json_path, html_path
