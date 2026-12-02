"""Personalization metrics for questions asked as a persona (D44): accuracy by verdict class and delivery, plus a paired comparison.

`persona_verdict(question)` is what the persona's profile decides for a question (`PERSONA_VERDICTS`):
the stored `persona_verdict`, else derived from the task and the rationale of a set written before it
existed (`unknown` when that fails, so the row stays visible). The judge prompt and the report share it.
`summarize_personal(records, previous_records)` gives, over the records that have a persona: counts and
success by verdict class and by delivery, the personalization accuracy, the clarify-handling rate, the
unneeded-clarification rate, the wrong-persona rate and, against a previous run (typically the `none`
control), the questions that were gained or lost. A row succeeds when its expected behavior was met
(a correct answer, or a correct clarification for a clarify question); infrastructure errors are left out
of every rate. Counts and rates only: no significance test (E8 owns that).
"""
from __future__ import annotations

from collections import Counter, defaultdict

from .models import EvaluationRecord, ExpectedBehavior, Outcome, PERSONA_VERDICTS, QuestionType, SilverQuestion

UNKNOWN_VERDICT = "unknown"
_ERRORS = {Outcome.CHATBOT_ERROR, Outcome.JUDGE_ERROR}
# The classes where the profile alone decides, so asking the user for more is a failure to use the profile.
_DECIDED = {"applies", "does_not_apply", "profile_lookup"}


def persona_verdict(question: SilverQuestion) -> str:
    """The verdict class of a personal question; empty for a question with no persona."""
    if not question.persona_id:
        return ""
    if question.persona_verdict:
        return question.persona_verdict
    if question.question_type == QuestionType.PERSONAL_BASIC:
        return "profile_lookup"
    if question.expected_behavior == ExpectedBehavior.CLARIFY:
        return "clarify"
    if "does not meet" in question.rationale:
        return "does_not_apply"
    if "meets every condition" in question.rationale:
        return "applies"
    return UNKNOWN_VERDICT


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _succeeded(record: EvaluationRecord) -> bool:
    wanted = (
        Outcome.CORRECT_CLARIFICATION if record.question.expected_behavior == ExpectedBehavior.CLARIFY
        else Outcome.CORRECT_ANSWER
    )
    return record.outcome == wanted


def _group(records: list[EvaluationRecord]) -> dict:
    evaluable = [record for record in records if record.outcome not in _ERRORS]
    success = sum(_succeeded(record) for record in evaluable)
    return {"total": len(records), "evaluable": len(evaluable), "success": success, "success_rate": _rate(success, len(evaluable))}


def _paired(current: list[EvaluationRecord], previous: list[EvaluationRecord]) -> dict | None:
    """Same question and persona on both sides, both judged; None when the previous run has no personal rows."""
    before = {record.question.id: record for record in previous if record.question.persona_id}
    if not before:
        return None
    pairs = []
    for record in current:
        other = before.get(record.question.id)
        if (
            other and other.question.question == record.question.question
            and other.question.persona_id == record.question.persona_id
            and record.outcome not in _ERRORS and other.outcome not in _ERRORS
        ):
            pairs.append((record, other))
    by_verdict: dict[str, Counter] = defaultdict(Counter)
    gained = lost = 0
    for record, other in pairs:
        now, then = _succeeded(record), _succeeded(other)
        bucket = by_verdict[persona_verdict(record.question)]
        bucket["pairs"] += 1
        bucket["gained"] += now and not then
        bucket["lost"] += then and not now
        gained += now and not then
        lost += then and not now
    now_success = sum(_succeeded(record) for record, _ in pairs)
    then_success = sum(_succeeded(other) for _, other in pairs)
    return {
        "pairs": len(pairs), "unpaired": len(current) - len(pairs),
        "current_deliveries": sorted({record.result.persona_delivery for record, _ in pairs}),
        "previous_deliveries": sorted({other.result.persona_delivery for _, other in pairs}),
        "current_success": now_success, "previous_success": then_success,
        "current_success_rate": _rate(now_success, len(pairs)), "previous_success_rate": _rate(then_success, len(pairs)),
        "delta": _rate(now_success, len(pairs)) - _rate(then_success, len(pairs)) if pairs else None,
        "gained": gained, "lost": lost,
        "by_verdict": {
            verdict: {key: counts[key] for key in ("pairs", "gained", "lost")} for verdict, counts in sorted(by_verdict.items())
        },
    }


def summarize_personal(
    records: list[EvaluationRecord], previous_records: list[EvaluationRecord] | None = None,
) -> dict | None:
    """The personalization section of the summary; None when no record has a persona."""
    personal = [record for record in records if record.question.persona_id]
    if not personal:
        return None
    by_verdict: dict[str, list[EvaluationRecord]] = defaultdict(list)
    by_delivery: dict[str, list[EvaluationRecord]] = defaultdict(list)
    for record in personal:
        by_verdict[persona_verdict(record.question)].append(record)
        by_delivery[record.result.persona_delivery or "unrecorded"].append(record)
    overall = _group(personal)
    evaluable = [record for record in personal if record.outcome not in _ERRORS]
    clarify = _group(by_verdict.get("clarify", []))
    decided = [record for record in evaluable if persona_verdict(record.question) in _DECIDED]
    unneeded = [record for record in decided if record.scores and record.scores.response_is_clarification]
    wrong = sum(record.outcome == Outcome.WRONG_PERSONA_ANSWER for record in evaluable)
    order = [*PERSONA_VERDICTS, UNKNOWN_VERDICT]
    return {
        "total": overall["total"], "evaluable": overall["evaluable"],
        "personalization_accuracy": overall["success_rate"], "personalization_success": overall["success"],
        "by_verdict": {verdict: _group(by_verdict[verdict]) for verdict in order if verdict in by_verdict},
        "clarify_handling_rate": clarify["success_rate"],
        "unneeded_clarification_count": len(unneeded), "unneeded_clarification_rate": _rate(len(unneeded), len(decided)),
        "unneeded_clarification_denominator": len(decided),
        "wrong_persona_count": wrong, "wrong_persona_rate": _rate(wrong, len(evaluable)),
        "by_delivery": {delivery: _group(items) for delivery, items in sorted(by_delivery.items())},
        "paired": _paired(personal, [r for r in previous_records if r.question.persona_id]) if previous_records else None,
    }
