"""Evaluation metrics and run comparison: what a set of judged records says, and what changed since another run.

`build_summary(records)` computes the metrics, each over its own stated population, with
infrastructure errors excluded from quality denominators, Wilson intervals per topic, paired variant
robustness and the anchor phrasing gap. `build_comparison` compares two runs strictly (identical
questions and eligible populations) unless soft comparison is requested;
`compare_evaluation_contracts` reports changed contract field names only. No HTML here: `report.py` renders
these results. Changing a metric changes what past runs mean.
"""
from __future__ import annotations

from collections import Counter, defaultdict

from .labels import (
    FALSE_CLAIM_VERDICT_HEBREW, UNCLASSIFIED_TOPIC,
)
from .persona_report import summarize_personal
from .question_ids import is_legacy_row_id, match_by_question
from .stats import cluster_bootstrap_intervals, mcnemar_exact, paired_difference, safe_rate
from .stats import wilson_interval as _wilson_interval
from .models import EvaluationRecord, ExpectedBehavior, OUTCOME_SEVERITY, Outcome, QuestionForm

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
        # Of those, abstentions that said the detail is missing around supported context, not a whole refusal (D123).
        "abstention_with_context_count": sum(
            r.outcome == Outcome.CORRECT_ABSTENTION and r.scores is not None and not r.scores.response_is_abstention
            for r in abstention_tasks),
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
