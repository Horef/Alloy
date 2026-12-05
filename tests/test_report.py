"""Tests for report: metric populations, variant robustness, anchors, and strict/soft run comparison."""
from chatbot_eval.models import (
    ChatbotResult, EvaluationRecord, ExpectedBehavior, JudgeScores, Outcome, QuestionForm, SampledFalseClaim, SilverQuestion,
)
from chatbot_eval.metrics import build_comparison, build_summary, compare_evaluation_contracts
from chatbot_eval.report import write_report


def test_unsupported_answers_have_their_own_rate_outside_the_misinformation_rate(tmp_path):
    def row(question_id: str, outcome: Outcome):
        return EvaluationRecord(
            question=SilverQuestion(id=question_id, topic="x", question=f"q{question_id}", expected_answer="a"),
            result=ChatbotResult(question_id=question_id, answer="b"), outcome=outcome,
            scores=_judged(answer_points_correct=0, answer_unsupported_claims=1),
        )

    records = [
        row("1", Outcome.UNSUPPORTED_ANSWER), row("2", Outcome.UNRELATED_ANSWER),
        row("3", Outcome.MISLEADING_HALLUCINATION), row("4", Outcome.CORRECT_ANSWER),
    ]
    summary = build_summary(records)
    assert (summary["unsupported_answer_count"], summary["unsupported_answer_denominator"]) == (1, 4)
    assert summary["unsupported_answer_rate"] == 0.25
    assert summary["misinformation_count"] == 1 and summary["risky_misinformation_rate"] == 0.25
    assert summary["by_topic"]["x"]["unsupported_answer_rate"] == 0.25
    _, report_path = write_report(records, tmp_path)
    report = report_path.read_text(encoding="utf-8")
    assert "תשובה לא מבוססת" in report and "תשובה לא קשורה" in report
    assert "תשובה שגויה ולא קשורה" not in report


def test_hebrew_report_and_pipeline_statistics(tmp_path):
    scores = JudgeScores(
        claim_assessments=[],
        required_points_total=2, answer_points_addressed=1, answer_points_correct=0,
        answer_false_claims=1, answer_unsupported_claims=0, answer_extraneous_claims=0,
        retrieval_points_found=2, retrieved_chunks_total=1,
        retrieved_chunks_relevant=1, retrieved_chunks_contradictory=0,
        answer_scope="exact", incorrect_type="hallucination",
        response_is_abstention=False, explanation="התשובה נשמעת סבירה אך שגויה.",
        missing_or_wrong="המספר שגוי.", retrieval_explanation="המידע הנכון נמצא במקטעים.",
    )
    record = EvaluationRecord(
        question=SilverQuestion(id="Q1", topic="זכויות", question="מה הסכום?", expected_answer="100"),
        result=ChatbotResult(question_id="Q1", answer="200", retrieved_context="הסכום הוא 100"),
        outcome=Outcome.MISLEADING_HALLUCINATION, scores=scores,
    )
    summary = build_summary([record])
    assert summary["generation_failures_despite_good_retrieval"] == 1
    assert summary["risky_misinformation_rate"] == 1
    _, report_path = write_report([record], tmp_path)
    report = report_path.read_text(encoding="utf-8")
    assert 'lang="he" dir="rtl"' in report
    assert "הזיה מטעה" in report
    assert "המידע הנכון נמצא במקטעים" in report


def _judged(**kwargs):
    base = dict(
        claim_assessments=[], required_points_total=2, answer_points_addressed=2,
        answer_points_correct=2, answer_false_claims=0, answer_unsupported_claims=0,
        answer_extraneous_claims=0, retrieval_points_found=2, retrieved_chunks_total=1,
        retrieved_chunks_relevant=1, retrieved_chunks_contradictory=0, answer_scope="exact",
        incorrect_type="not_applicable", response_is_abstention=False,
        explanation="x", missing_or_wrong="x", retrieval_explanation="x",
    )
    base.update(kwargs)
    return JudgeScores(**base)


def test_misinformation_rate_excludes_behavior_failures():
    """The clean misinformation_rate counts only hallucinations; the legacy composite adds
    behavior failures. A missing clarification must not inflate the misinformation metric."""
    hallucination = EvaluationRecord(
        question=SilverQuestion(id="Q1", topic="x", question="q", expected_answer="a"),
        result=ChatbotResult(question_id="Q1", answer="wrong"),
        outcome=Outcome.MISLEADING_HALLUCINATION,
        scores=_judged(answer_points_correct=0, answer_false_claims=1, incorrect_type="hallucination"),
    )
    missing_clarification = EvaluationRecord(
        question=SilverQuestion(
            id="Q2", topic="x", question="q", expected_answer="?",
            question_form=QuestionForm.AMBIGUOUS, expected_behavior=ExpectedBehavior.CLARIFY,
        ),
        result=ChatbotResult(question_id="Q2", answer="direct answer"),
        outcome=Outcome.MISSING_CLARIFICATION,
    )
    summary = build_summary([hallucination, missing_clarification])
    # Clean metric: 1 of 2 evaluable is misinformation.
    assert summary["misinformation_rate"] == 0.5
    assert summary["misinformation_count"] == 1
    # Legacy composite folds in the missing clarification too.
    assert summary["risky_misinformation_rate"] == 1.0


def test_generation_failure_excludes_useful_partials():
    """With good retrieval, a not-useful answer is a generation failure, but a useful partial
    is reported separately and not counted as an outright failure."""
    def rec(identifier, outcome):
        return EvaluationRecord(
            question=SilverQuestion(id=identifier, topic="x", question="q", expected_answer="a"),
            result=ChatbotResult(question_id=identifier, answer="ans", retrieved_context="ctx"),
            outcome=outcome,
            scores=_judged(),  # retrieval_points_found == required_points_total -> good retrieval
        )
    failure = rec("Q1", Outcome.MISLEADING_HALLUCINATION)
    partial = rec("Q2", Outcome.PARTIAL_TOO_MUCH)
    correct = rec("Q3", Outcome.CORRECT_ANSWER)
    summary = build_summary([failure, partial, correct])
    assert summary["generation_failures_despite_good_retrieval"] == 1
    assert summary["generation_failure_question_ids"] == ["Q1"]
    assert summary["generation_partials_despite_good_retrieval"] == 1
    assert summary["generation_partial_question_ids"] == ["Q2"]


def test_retrieval_population_uses_context_presence_not_judge_chunk_count():
    """Retrieval eligibility is gated on genuine retrieval telemetry, not the judge's chunk count.

    An empty-container context ("[]") is treated as no retrieval (retrieval_unavailable),
    while a record with real context text but a judge-reported zero chunk count stays in the
    retrieval population as poor retrieval instead of being silently dropped.
    """
    empty_container = EvaluationRecord(
        question=SilverQuestion(id="Q1", topic="x", question="q", expected_answer="a"),
        result=ChatbotResult(question_id="Q1", answer="a", retrieved_context="[]"),
        outcome=Outcome.CORRECT_ANSWER,
        scores=_judged(retrieved_chunks_total=0, retrieved_chunks_relevant=0, retrieval_points_found=0),
    )
    real_context_zero_chunks = EvaluationRecord(
        question=SilverQuestion(id="Q2", topic="x", question="q", expected_answer="a"),
        result=ChatbotResult(question_id="Q2", answer="a", retrieved_context="מסמך כלשהו עם טקסט אמיתי"),
        outcome=Outcome.CORRECT_ANSWER,
        scores=_judged(retrieved_chunks_total=0, retrieved_chunks_relevant=0, retrieval_points_found=0),
    )
    summary = build_summary([empty_container, real_context_zero_chunks])
    # Only the record with genuine context text is evaluated for retrieval; the "[]" record is not.
    assert summary["retrieval_evaluated"] == 1
    assert summary["pipeline"]["retrieval_unavailable"] == 1
    # The evaluated one has 0 found points -> poor retrieval, not good.
    assert summary["good_retrieval_rate"] == 0.0


def test_report_can_hide_correct_answer_metrics(tmp_path):
    record = EvaluationRecord(
        question=SilverQuestion(id="Q1", topic="זכויות", question="מה הסכום?", expected_answer="100"),
        result=ChatbotResult(question_id="Q1", answer="100"),
        outcome=Outcome.CORRECT_ANSWER,
    )

    _, report_path = write_report(
        [record], tmp_path, show_correct_answer_metrics=False,
    )
    report = report_path.read_text(encoding="utf-8")

    assert "שיעור תשובות נכונות" not in report
    assert "<th>תשובות נכונות</th>" not in report
    assert "שיעור תשובות שימושיות" in report
    assert "<th>תשובות שימושיות</th>" in report


def test_report_shows_infrastructure_error_count_and_percentage(tmp_path):
    records = [
        EvaluationRecord(
            question=SilverQuestion(id="Q1", topic="נושא", question="שאלה", expected_answer="תשובה"),
            result=ChatbotResult(question_id="Q1", answer="תשובה"),
            outcome=Outcome.CORRECT_ANSWER,
        ),
        EvaluationRecord(
            question=SilverQuestion(id="Q2", topic="נושא", question="שאלה", expected_answer="תשובה"),
            result=ChatbotResult(question_id="Q2", answer="", error="answer_generation_failed: placeholder"),
            outcome=Outcome.CHATBOT_ERROR,
        ),
    ]

    summary = build_summary(records)
    _, report_path = write_report(records, tmp_path)

    assert summary["infrastructure_errors"] == 1
    assert summary["infrastructure_error_rate"] == 0.5
    # Infra-errors card is now percentage-first with an absolute (num/denom) caption.
    rendered = report_path.read_text(encoding="utf-8")
    assert "50.0%" in rendered
    assert "(1/2)" in rendered


def test_clarification_is_not_in_factual_answer_denominator():
    answer = EvaluationRecord(
        question=SilverQuestion(id="Q1", topic="נושא", question="שאלה", expected_answer="תשובה"),
        result=ChatbotResult(question_id="Q1", answer="תשובה"), outcome=Outcome.CORRECT_ANSWER,
    )
    clarification = EvaluationRecord(
        question=SilverQuestion(
            id="Q2", topic="נושא", question="איזה?", expected_answer="לאיזו אוכלוסייה?",
            question_form=QuestionForm.AMBIGUOUS, expected_behavior=ExpectedBehavior.CLARIFY,
        ),
        result=ChatbotResult(question_id="Q2", answer="לאיזו אוכלוסייה?"),
        outcome=Outcome.CORRECT_CLARIFICATION,
    )

    summary = build_summary([answer, clarification])

    assert summary["correct_answer_rate_on_answerable"] == 1
    assert summary["clarification_success_rate"] == 1
    assert summary["answer_tasks"] == 1
    assert summary["clarification_tasks"] == 1


def test_report_includes_paired_variant_robustness_and_sample_uncertainty(tmp_path):
    parent = EvaluationRecord(
        question=SilverQuestion(id="Q1", topic="נושא", question="שאלה", expected_answer="תשובה"),
        result=ChatbotResult(question_id="Q1", answer="תשובה"), outcome=Outcome.CORRECT_ANSWER,
    )
    failed_variant = EvaluationRecord(
        question=SilverQuestion(
            id="V1", topic="נושא", question="איך זה עובד?", expected_answer="תשובה",
            question_form=QuestionForm.NATURAL_USER, parent_question_id="Q1",
        ),
        result=ChatbotResult(question_id="V1", answer="לא יודע"), outcome=Outcome.UNRELATED_ANSWER,
    )
    successful_variant = EvaluationRecord(
        question=SilverQuestion(
            id="V2", topic="נושא", question="ומה התשובה?", expected_answer="תשובה",
            question_form=QuestionForm.NATURAL_USER, parent_question_id="Q1",
        ),
        result=ChatbotResult(question_id="V2", answer="תשובה"), outcome=Outcome.CORRECT_ANSWER,
    )

    summary = build_summary([parent, failed_variant, successful_variant])
    paired = summary["paired_variants"]
    assert paired["pairs"] == 2
    assert paired["both_success"] == 1
    assert paired["parent_only"] == 1
    assert paired["robustness_when_parent_succeeds"] == 0.5
    assert paired["variant_success_interval_95"] is not None
    assert summary["by_topic"]["נושא"]["small_sample_warning"] is True

    _, report_path = write_report([parent, failed_variant, successful_variant], tmp_path)
    rendered = report_path.read_text(encoding="utf-8")
    assert "עמידות לניסוחי משתמש" in rendered
    assert "מדגם קטן" in rendered
    assert "רווח סמך 95%" in rendered


def test_report_compares_aggregate_and_matched_question_results(tmp_path):
    def record(identifier, question, outcome):
        return EvaluationRecord(
            question=SilverQuestion(id=identifier, topic="נושא", question=question, expected_answer="תשובה"),
            result=ChatbotResult(question_id=identifier, answer="תשובה"), outcome=outcome,
        )

    previous = [
        record("Q1", "שאלה אחת", Outcome.UNRELATED_ANSWER),
        record("Q2", "שאלה שתיים", Outcome.CORRECT_ANSWER),
        record("Q3", "נוסח קודם", Outcome.CORRECT_ANSWER),
    ]
    current = [
        record("Q1", "שאלה אחת", Outcome.CORRECT_ANSWER),
        record("Q2", "שאלה שתיים", Outcome.UNRELATED_ANSWER),
        record("Q3", "נוסח חדש", Outcome.CORRECT_ANSWER),
        record("Q4", "שאלה חדשה", Outcome.CORRECT_ANSWER),
    ]

    comparison = build_comparison(current, previous)
    assert comparison["matched_questions"] == 2
    assert comparison["matched_outcomes"]["improved"] == 1
    assert comparison["matched_outcomes"]["regressed"] == 1
    assert comparison["id_conflicts"] == ["Q3"]
    assert comparison["current_only"] == 1
    assert comparison["aggregate_comparable"] is False
    assert comparison["metrics"]["factual_answer_success_rate"]["delta"] is None

    summary_path, report_path = write_report(current, tmp_path, previous_records=previous)
    summary = __import__("json").loads(summary_path.read_text(encoding="utf-8"))
    rendered = report_path.read_text(encoding="utf-8")
    assert summary["comparison"]["matched_questions"] == 2
    assert "השוואה לריצה הקודמת" in rendered
    assert "שאלות מותאמות" in rendered
    assert "מזהים הופיעו בשני הדוחות" in rendered
    assert "לא בר השוואה" in rendered


def test_report_comparison_requires_full_question_identity_and_unique_ids():
    def record(identifier, answer, outcome=Outcome.CORRECT_ANSWER):
        return EvaluationRecord(
            question=SilverQuestion(
                id=identifier, topic="נושא", question="אותה שאלה", expected_answer=answer,
                reference_claims=[answer],
            ),
            result=ChatbotResult(question_id=identifier, answer=answer), outcome=outcome,
        )

    previous = [record("Q1", "תשובה ישנה"), record("Q2", "תשובה")]
    current = [record("Q1", "תשובה חדשה"), record("Q2", "תשובה"), record("Q2", "תשובה")]

    comparison = build_comparison(current, previous)

    assert comparison["matched_questions"] == 0
    assert comparison["id_conflicts"] == ["Q1"]
    assert comparison["current_duplicate_ids"] == ["Q2"]
    assert comparison["previous_duplicate_ids"] == []
    assert comparison["aggregate_comparable"] is False


def test_report_aggregate_delta_requires_identical_benchmark():
    previous = [EvaluationRecord(
        question=SilverQuestion(id="Q1", topic="נושא", question="שאלה", expected_answer="תשובה"),
        result=ChatbotResult(question_id="Q1", answer="לא נכון"), outcome=Outcome.UNRELATED_ANSWER,
    )]
    current = [previous[0].model_copy(update={"outcome": Outcome.CORRECT_ANSWER})]

    comparison = build_comparison(current, previous)

    assert comparison["aggregate_comparable"] is True
    assert comparison["metrics"]["factual_answer_success_rate"]["delta"] == 1.0


def test_metric_population_changes_suppress_quality_delta():
    def record(identifier, outcome):
        return EvaluationRecord(question=SilverQuestion(id=identifier, topic="x", question="q", expected_answer="a"), result=ChatbotResult(question_id=identifier, answer="a"), outcome=outcome)
    old = [record("1", Outcome.CORRECT_ANSWER), record("2", Outcome.UNRELATED_ANSWER)]
    new = [old[0], record("2", Outcome.JUDGE_ERROR)]
    comparison = build_comparison(new, old)
    metric = comparison["metrics"]["factual_answer_success_rate"]
    assert comparison["aggregate_comparable"]
    assert metric["current"] == 1 and metric["previous"] == .5
    assert metric["delta"] is None and metric["favorable"] is None
    assert metric["reason"] == "eligible_population_changed"
    assert metric["current_denominator"] == 1
    assert comparison["matched_outcomes"]["improved"] == 0
    assert comparison["metrics"]["infrastructure_error_rate"]["delta"] == .5
    swapped = [record("1", Outcome.JUDGE_ERROR), old[1]]
    assert build_comparison(swapped, new)["metrics"]["factual_answer_success_rate"]["delta"] is None


def test_requires_verification_flag_is_counted_filtered_and_exported(tmp_path):
    from chatbot_eval.io import write_evaluations

    judged = _judged()
    judged.requires_verification = ["סכום 773 ש״ח"]
    flagged = EvaluationRecord(
        question=SilverQuestion(id="1", topic="x", question="q", expected_answer="a"),
        result=ChatbotResult(question_id="1", answer="a"), scores=judged, outcome=Outcome.CORRECT_ANSWER,
    )
    plain = flagged.model_copy(deep=True)
    plain.question.id = plain.result.question_id = "2"
    plain.scores = _judged()
    summary = build_summary([flagged, plain])
    assert (summary["requires_verification_count"], summary["requires_verification_rate"]) == (1, 0.5)
    assert summary["requires_verification_question_ids"] == ["1"]
    assert summary["outcomes"]["correct_answer"] == 2  # the flag never changes an outcome

    _, report_path = write_report([flagged, plain], tmp_path)
    report = report_path.read_text(encoding="utf-8")
    assert 'data-verify="1"' in report and "סכום 773" in report and 'id="verify"' in report
    csv_path, jsonl_path = write_evaluations([flagged, plain], tmp_path)
    assert "דורש אימות" in csv_path.read_text(encoding="utf-8-sig").splitlines()[0]
    assert "סכום 773" in jsonl_path.read_text(encoding="utf-8")


def test_second_pass_counts_are_summarized_exported_and_shown(tmp_path):
    from chatbot_eval.io import write_evaluations
    from chatbot_eval.models import ClaimVerification

    judged = _judged()
    judged.verification_calls = 1
    judged.false_claim_verifications = [
        ClaimVerification(claim="טענה א", verdict="contradicts", reason="סותר"),
        ClaimVerification(claim="טענה ב", verdict="supports", reason="נתמך במקור"),
        ClaimVerification(claim="טענה ג", verdict="quote_not_found"),
    ]
    record = EvaluationRecord(
        question=SilverQuestion(id="1", topic="x", question="q", expected_answer="a"),
        result=ChatbotResult(question_id="1", answer="a"), scores=judged, outcome=Outcome.CORRECT_ANSWER,
    )
    summary = build_summary([record])
    assert (summary["false_claim_verification_calls"], summary["false_claims_checked"]) == (1, 3)
    assert (summary["false_claims_confirmed"], summary["false_claims_overturned"]) == (1, 2)
    assert summary["false_claims_overturned_by_verdict"] == {"supports": 1, "unrelated": 0, "quote_not_found": 1}
    assert summary["false_claims_overturned_question_ids"] == ["1"]
    _, report_path = write_report([record], tmp_path)
    assert "נתמך במקור" in report_path.read_text(encoding="utf-8")
    csv_path, _ = write_evaluations([record], tmp_path)
    assert "בדיקה שנייה של טענות שגויות" in csv_path.read_text(encoding="utf-8-sig").splitlines()[0]


def test_old_second_vote_counts_are_still_summarized_exported_and_shown(tmp_path):
    from chatbot_eval.io import write_evaluations

    def voted(identifier, outcomes, disagree):
        judged = _judged()
        judged.vote_outcomes, judged.votes_disagree, judged.second_vote_calls = outcomes, disagree, 1
        return EvaluationRecord(
            question=SilverQuestion(id=identifier, topic="x", question="q", expected_answer="a"),
            result=ChatbotResult(question_id=identifier, answer="a"), scores=judged, outcome=Outcome.MISLEADING_HALLUCINATION,
        )

    records = [voted("1", ["misleading_hallucination", "correct_answer"], True), voted("2", ["unrelated_answer"] * 2, False)]
    records.append(EvaluationRecord(
        question=SilverQuestion(id="3", topic="x", question="q", expected_answer="a"),
        result=ChatbotResult(question_id="3", answer="a"), scores=_judged(), outcome=Outcome.CORRECT_ANSWER,
    ))
    summary = build_summary(records)
    assert (summary["second_vote_rows"], summary["second_vote_calls"], summary["votes_disagree_count"]) == (2, 2, 1)
    assert summary["votes_disagree_question_ids"] == ["1"] and summary["second_vote_errors"] == 0
    assert build_summary(records[2:])["second_vote_rows"] == 0
    _, report_path = write_report(records, tmp_path)
    report = report_path.read_text(encoding="utf-8")
    assert "מעברי שופט שלא תאמו" in report and "הצבעות השופט לא תאמו" in report
    csv_path, jsonl_path = write_evaluations(records, tmp_path)
    assert "הצבעות השופט לא תאמו" in csv_path.read_text(encoding="utf-8-sig").splitlines()[0]
    assert '"votes_disagree":true' in jsonl_path.read_text(encoding="utf-8")


def test_misinformation_band_still_reads_records_with_two_votes(tmp_path):
    from chatbot_eval.io import write_evaluations

    def row(identifier, kept, votes=()):
        judged = _judged()
        judged.vote_outcomes = list(votes)
        return EvaluationRecord(
            question=SilverQuestion(id=identifier, topic="x", question="q", expected_answer="a"),
            result=ChatbotResult(question_id=identifier, answer="a"), scores=judged, outcome=Outcome(kept),
        )

    records = [
        row("1", "misleading_hallucination", ["correct_answer", "misleading_hallucination"]),  # harsher kept the second
        row("2", "correct_answer", ["correct_answer", "misleading_hallucination"]),  # a lenient run kept the first
        row("3", "misleading_hallucination", ["misleading_hallucination", "misleading_hallucination"]),
        row("4", "misleading_hallucination"),  # no second vote
        row("5", "correct_answer"),
    ]
    band = build_summary(records)["misinformation_band"]
    assert band["uncertain_rows"] == 3
    assert (band["harsher_count"], band["lenient_count"], band["denominator"]) == (4, 2, 5)
    assert (band["harsher_rate"], band["lenient_rate"]) == (0.8, 0.4)
    assert build_summary(records[3:])["misinformation_band"]["harsher_count"] == 1
    _, report_path = write_report(records, tmp_path)
    assert "טווח אי-ודאות של השופט" in report_path.read_text(encoding="utf-8")
    csv_path, _ = write_evaluations(records, tmp_path)
    assert "הצבעות השופט לא תאמו" in csv_path.read_text(encoding="utf-8-sig").splitlines()[0]

def _sampled(identifier, outcome, claims, samples=2, errors=()):
    """A record judged by ``samples`` judge samples; ``claims`` lists, per confirmed claim, who proposed it."""
    judged = _judged(judge_samples=samples, sample_calls=samples - 1 + len(errors), sample_errors=list(errors), sample_triggers=["false_claim"])
    judged.false_claim_details = [SampledFalseClaim(claim=f"c{index}", contradicting_evidence="q", proposed_by=who) for index, who in enumerate(claims)]
    judged.answer_false_claims = len(claims)
    judged.votes_disagree = any(len(set(who)) < samples for who in claims)
    return EvaluationRecord(
        question=SilverQuestion(id=identifier, topic="x", question="q", expected_answer="a"),
        result=ChatbotResult(question_id=identifier, answer="a"), scores=judged, outcome=outcome,
    )


def test_misinformation_band_reads_the_per_sample_claim_sets():
    records = [
        _sampled("1", Outcome.MISLEADING_HALLUCINATION, [[1, 2]]),  # both samples proposed it: in both ends
        _sampled("2", Outcome.MISLEADING_HALLUCINATION, [[2]]),  # only the extra sample: upper end only
        _sampled("3", Outcome.MISLEADING_HALLUCINATION, [[1], [2]]),  # two claims, none proposed by both
        _sampled("4", Outcome.MISLEADING_HALLUCINATION, [[1], [1, 2]]),  # one claim proposed by both
        _sampled("5", Outcome.CORRECT_ANSWER, []),
        _sampled("6", Outcome.MISLEADING_HALLUCINATION, [[1]], samples=1),  # judged once: same at both ends
    ]
    band = build_summary(records)["misinformation_band"]
    assert band["uncertain_rows"] == 5 and band["denominator"] == 6
    assert (band["harsher_count"], band["lenient_count"]) == (5, 3)
    # A sample that failed is not one of "every sample": two of three proposed it, the third failed.
    assert build_summary([_sampled("7", Outcome.MISLEADING_HALLUCINATION, [[1, 2]], samples=2, errors=["504"])])["misinformation_band"]["lenient_count"] == 1


def test_judge_mode_and_sample_counts_are_summarized_exported_and_shown(tmp_path):
    from chatbot_eval.io import write_evaluations

    records = [
        _sampled("1", Outcome.MISLEADING_HALLUCINATION, [[2]], errors=["504"]),
        _sampled("2", Outcome.MISLEADING_HALLUCINATION, [[1, 2]]),
        _sampled("3", Outcome.CORRECT_ANSWER, []),
        EvaluationRecord(  # written by the D20 vote
            question=SilverQuestion(id="4", topic="x", question="q", expected_answer="a"),
            result=ChatbotResult(question_id="4", answer="a"), outcome=Outcome.CORRECT_ANSWER,
            scores=_judged(vote_outcomes=["correct_answer", "correct_answer"], second_vote_calls=1),
        ),
        EvaluationRecord(
            question=SilverQuestion(id="5", topic="x", question="q", expected_answer="a"),
            result=ChatbotResult(question_id="5", answer="a"), outcome=Outcome.CORRECT_ANSWER, scores=_judged(),
        ),
    ]
    summary = build_summary(records)
    assert summary["judge_mode"] == {"claim_union": 3, "second_vote": 2}
    assert (summary["judge_sample_rows"], summary["judge_sample_calls"], summary["judge_sample_errors"]) == (3, 4, 1)
    assert summary["judge_sample_triggers"] == {"false_claim": 3}
    assert summary["judge_sample_added_hallucination_count"] == 1
    assert summary["judge_sample_added_hallucination_question_ids"] == ["1"]
    assert (summary["second_vote_rows"], summary["judged_repeatedly_rows"]) == (1, 4)
    assert (summary["votes_disagree_count"], summary["votes_disagree_question_ids"]) == (1, ["1"])
    _, report_path = write_report(records, tmp_path)
    report = report_path.read_text(encoding="utf-8")
    assert "מעברי שופט שלא תאמו" in report and "טווח אי-ודאות של השופט" in report and "דגימות שופט" in report
    csv_path, jsonl_path = write_evaluations(records, tmp_path)
    assert "דגימות שופט" in csv_path.read_text(encoding="utf-8-sig").splitlines()[0]
    assert '"proposed_by":[2]' in jsonl_path.read_text(encoding="utf-8")



def test_all_task_false_claims_remain_visible():
    judged = JudgeScores(claim_assessments=[], required_points_total=0, answer_points_addressed=0, answer_points_correct=0,
        answer_false_claims=1, answer_unsupported_claims=2, answer_extraneous_claims=0,
        retrieval_points_found=0, retrieved_chunks_total=0, retrieved_chunks_relevant=0,
        retrieved_chunks_contradictory=0, answer_scope="exact", incorrect_type="hallucination",
        response_is_abstention=False, explanation="x", missing_or_wrong="x", retrieval_explanation="x")
    record = EvaluationRecord(question=SilverQuestion(id="1", topic="x", question="q", expected_answer="a",
        answerable=False, expected_behavior=ExpectedBehavior.ABSTAIN),
        result=ChatbotResult(question_id="1", answer="false"), scores=judged, outcome=Outcome.MISLEADING_HALLUCINATION)
    summary = build_summary([record])
    assert summary["answer_claim_metrics"]["false_claims_total"] == 0
    assert summary["all_response_claim_violations"]["false_claims_total"] == 1
    assert summary["factual_risk_rate"] == 1


def test_retrieval_population_tracks_missing_context():
    from test_evaluator import scores
    old = EvaluationRecord(question=SilverQuestion(id="1", topic="x", question="q", expected_answer="a"),
        result=ChatbotResult(question_id="1", answer="a", retrieved_context="source"),
        scores=scores(), outcome=Outcome.CORRECT_ANSWER)
    new = old.model_copy(deep=True)
    new.result.retrieved_context = ""
    comparison = build_comparison([new], [old])
    assert comparison["metrics"]["good_retrieval_rate"]["reason"] == "eligible_population_changed"
    assert comparison["metrics"]["factual_answer_success_rate"]["delta"] == 0


def test_evaluation_contract_comparison_discloses_only_changed_field_names(tmp_path):
    previous = {"judge_model": "SECRET_PREVIOUS_VALUE", "limits": {"answer": 100, "context": 200}}
    current = {"judge_model": "SECRET_CURRENT_VALUE", "limits": {"answer": 100, "context": 300}}

    contract = compare_evaluation_contracts(current, previous)

    assert contract == {
        "status": "incompatible",
        "changed_fields": ["judge_model", "limits.context"],
    }
    assert "SECRET_PREVIOUS_VALUE" not in str(contract)
    assert "SECRET_CURRENT_VALUE" not in str(contract)
    assert compare_evaluation_contracts(current, current)["status"] == "compatible"
    assert compare_evaluation_contracts(current, None) == {"status": "unknown", "changed_fields": []}

    record = EvaluationRecord(
        question=SilverQuestion(id="Q1", topic="x", question="q", expected_answer="a"),
        result=ChatbotResult(question_id="Q1", answer="a"), outcome=Outcome.CORRECT_ANSWER,
    )
    summary_path, report_path = write_report(
        [record], tmp_path, previous_records=[record],
        current_contract=current, previous_contract=previous,
    )
    summary = __import__("json").loads(summary_path.read_text(encoding="utf-8"))
    assert summary["comparison"]["evaluation_contract_compatibility"] == "incompatible"
    assert summary["comparison"]["evaluation_contract_changed_fields"] == ["judge_model", "limits.context"]
    rendered = report_path.read_text(encoding="utf-8")
    assert "judge_model" in rendered and "limits.context" in rendered
    assert "SECRET_PREVIOUS_VALUE" not in rendered
    assert "SECRET_CURRENT_VALUE" not in rendered


def _answer_record(identifier, question, answer, outcome):
    return EvaluationRecord(
        question=SilverQuestion(id=identifier, topic="נושא", question=question, expected_answer="תשובה"),
        result=ChatbotResult(question_id=identifier, answer=answer), outcome=outcome,
    )


def test_soft_compare_shows_approximate_delta_when_benchmark_changed(tmp_path):
    previous = [
        _answer_record("Q1", "שאלה אחת", "תשובה", Outcome.UNRELATED_ANSWER),
        _answer_record("Q2", "שאלה שתיים", "תשובה", Outcome.CORRECT_ANSWER),
    ]
    current = [
        _answer_record("Q1", "שאלה אחת", "תשובה", Outcome.CORRECT_ANSWER),
        _answer_record("Q2", "שאלה שתיים", "תשובה", Outcome.CORRECT_ANSWER),
        _answer_record("Q3", "שאלה חדשה", "תשובה", Outcome.CORRECT_ANSWER),
    ]

    # Adding Q3 makes the benchmark non-comparable, so the strict delta is suppressed.
    strict = build_comparison(current, previous)
    assert strict["aggregate_comparable"] is False
    assert strict["metrics"]["factual_answer_success_rate"]["delta"] is None

    soft = build_comparison(current, previous, soft_compare=True)
    metric = soft["metrics"]["factual_answer_success_rate"]
    assert soft["soft_compare"] is True
    # On the two matched questions, success went from 1/2 to 2/2 = +50%.
    assert metric["soft_delta"] == 0.5
    assert metric["soft_denominator"] == 2
    assert metric["soft_favorable"] is True


def test_soft_compare_downgrades_warnings_and_renders_approximate_delta(tmp_path):
    previous = [_answer_record("Q1", "שאלה", "תשובה", Outcome.UNRELATED_ANSWER)]
    current = [
        _answer_record("Q1", "שאלה", "תשובה", Outcome.CORRECT_ANSWER),
        _answer_record("Q2", "שאלה חדשה", "תשובה", Outcome.CORRECT_ANSWER),
    ]

    _, report_path = write_report(current, tmp_path, previous_records=previous, soft_compare=True)
    rendered = report_path.read_text(encoding="utf-8")

    assert "מצב השוואה רכה פעיל" in rendered
    # Approximate marker is present and the hard "not comparable" text is not used for this metric.
    assert "≈" in rendered
    # The soft banner and softened notes should not use the warn styling for the aggregate note.
    assert "מקורב" in rendered


def test_strict_compare_still_hides_delta_without_soft_flag(tmp_path):
    previous = [_answer_record("Q1", "שאלה", "תשובה", Outcome.UNRELATED_ANSWER)]
    current = [
        _answer_record("Q1", "שאלה", "תשובה", Outcome.CORRECT_ANSWER),
        _answer_record("Q2", "שאלה חדשה", "תשובה", Outcome.CORRECT_ANSWER),
    ]

    _, report_path = write_report(current, tmp_path, previous_records=previous)
    rendered = report_path.read_text(encoding="utf-8")

    assert "מצב השוואה רכה פעיל" not in rendered
    assert "לא בר השוואה" in rendered


def test_soft_compare_bridges_eligible_population_change_from_errors():
    # Same benchmark in both runs (aggregate comparable), but Q2 errored only in the
    # current run. That makes factual_answer_success_rate's eligible population differ, so
    # the strict delta is suppressed. Soft mode should still report a delta over the
    # questions eligible in both runs (Q1, Q3).
    previous = [
        _answer_record("Q1", "שאלה", "תשובה", Outcome.CORRECT_ANSWER),
        _answer_record("Q2", "שאלה2", "תשובה", Outcome.UNRELATED_ANSWER),
        _answer_record("Q3", "שאלה3", "תשובה", Outcome.UNRELATED_ANSWER),
    ]
    current = [
        _answer_record("Q1", "שאלה", "תשובה", Outcome.CORRECT_ANSWER),
        _answer_record("Q2", "שאלה2", "", Outcome.CHATBOT_ERROR),
        _answer_record("Q3", "שאלה3", "תשובה", Outcome.CORRECT_ANSWER),
    ]

    comparison = build_comparison(current, previous, soft_compare=True)
    assert comparison["aggregate_comparable"] is True
    metric = comparison["metrics"]["factual_answer_success_rate"]
    # Strict delta is still suppressed because the eligible population changed.
    assert metric["reason"] == "eligible_population_changed"
    assert metric["delta"] is None
    # Soft delta is computed over the two questions eligible in both runs (Q1, Q3):
    # previous 1/2 = 50%, current 2/2 = 100%, so +50%.
    assert metric["soft_denominator"] == 2
    assert metric["soft_delta"] == 0.5
    assert metric["soft_favorable"] is True


def _anchor_pair(parent_outcome, child_outcome):
    parent = SilverQuestion(id="Q1", topic="t", question="מהו הנוהל המלא להגשת בקשה?", expected_answer="a", anchor=True)
    child = SilverQuestion(
        id="V1", topic="t", question="איך מגישים?", expected_answer="a",
        question_form=QuestionForm.NATURAL_USER, parent_question_id="Q1",
    )
    return [
        EvaluationRecord(question=parent, result=ChatbotResult(question_id="Q1", answer="a"),
                         outcome=parent_outcome, scores=_judged()),
        EvaluationRecord(question=child, result=ChatbotResult(question_id="V1", answer="b"),
                         outcome=child_outcome, scores=_judged()),
    ]


def test_anchors_are_reported_as_phrasing_gap_not_headline_by_default(tmp_path):
    records = _anchor_pair(Outcome.CORRECT_ANSWER, Outcome.INCORRECT_ABSTENTION)
    summary = build_summary(records)
    assert summary["total"] == 1 and summary["anchor_records"] == 1
    assert summary["correct_answer_count"] == 0
    gap = summary["phrasing_gap"]
    assert (gap["pairs"], gap["canonical_only"], gap["gap"]) == (1, 1, 1.0)
    included = build_summary(records, "include")
    assert included["total"] == 2 and included["correct_answer_count"] == 1
    _, report_path = write_report(records, tmp_path)
    assert "פער הניסוח" in report_path.read_text(encoding="utf-8")


def test_comparison_metric_populations_follow_anchor_scoring():
    current = _anchor_pair(Outcome.CORRECT_ANSWER, Outcome.CORRECT_ANSWER)
    previous = _anchor_pair(Outcome.CORRECT_ANSWER, Outcome.INCORRECT_ABSTENTION)
    metric = build_comparison(current, previous, soft_compare=True)["metrics"]["factual_answer_success_rate"]
    # Anchors are outside the headline rate by default, so counts must describe the same population.
    assert (metric["current"], metric["current_numerator"], metric["current_denominator"]) == (1.0, 1, 1)
    assert (metric["previous"], metric["previous_numerator"], metric["previous_denominator"]) == (0.0, 0, 1)
    assert (metric["delta"], metric["soft_denominator"], metric["soft_delta"]) == (1.0, 1, 1.0)
    included = build_comparison(current, previous, canonical_scoring="include")["metrics"]["factual_answer_success_rate"]
    assert (included["current_numerator"], included["current_denominator"]) == (2, 2)


def test_comparison_pairs_row_position_ids_with_text_ids_by_question():
    def record(identifier, question, outcome, parent=""):
        return EvaluationRecord(
            question=SilverQuestion(id=identifier, topic="נושא", question=question, expected_answer="תשובה", parent_question_id=parent),
            result=ChatbotResult(question_id=identifier, answer="תשובה"), outcome=outcome,
        )

    previous = [
        record("ROW00002", "שאלה אחת", Outcome.UNRELATED_ANSWER),
        record("ROW00003", "שאלה שתיים", Outcome.CORRECT_ANSWER, parent="ROW00002"),
        record("ROW00004", "שאלה חדשה לא קיימת", Outcome.CORRECT_ANSWER),
    ]
    current = [
        record("Q-b", "שאלה שתיים", Outcome.CORRECT_ANSWER, parent="Q-a"),
        record("Q-a", "שאלה אחת", Outcome.CORRECT_ANSWER),
        record("Q-c", "שאלה אחרת", Outcome.CORRECT_ANSWER),
    ]

    comparison = build_comparison(current, previous)

    assert comparison["matched_questions"] == 2 and comparison["matched_by_question_text"] == 2
    assert comparison["matched_outcomes"]["improved"] == 1
    assert comparison["id_conflicts"] == [] and comparison["previous_only_ids"] == ["ROW00004"]
    # Ids that are not row positions are never paired by text.
    renamed = [record("Z1", "שאלה אחת", Outcome.CORRECT_ANSWER)]
    assert build_comparison(current[1:2], renamed)["matched_questions"] == 0


def _matched(identifier, outcome, answer="תשובה"):
    return EvaluationRecord(
        question=SilverQuestion(id=identifier, topic="x", question=f"שאלה {identifier}", expected_answer="a"),
        result=ChatbotResult(question_id=identifier, answer=answer), outcome=outcome,
    )


def test_comparison_tests_whether_matched_rates_really_moved():
    right, wrong = Outcome.CORRECT_ANSWER, Outcome.UNRELATED_ANSWER
    # 20 correct in both runs, 12 fixed, 1 broken, 7 wrong in both
    pairs = [(right, right)] * 20 + [(wrong, right)] * 12 + [(right, wrong)] + [(wrong, wrong)] * 7
    previous = [_matched(f"Q{i:02d}", old) for i, (old, _) in enumerate(pairs)]
    current = [_matched(f"Q{i:02d}", new) for i, (_, new) in enumerate(pairs)]

    comparison = build_comparison(current, previous)
    paired = comparison["metrics"]["factual_answer_success_rate"]["paired"]
    assert (paired["both"], paired["current_only"], paired["previous_only"], paired["neither"]) == (20, 12, 1, 7)
    assert paired["delta"] == 11 / 40
    assert paired["mcnemar_p"] == 2 * (1 + 13) / 2**13
    assert 0 < paired["delta_interval_95"][0] < 11 / 40 < paired["delta_interval_95"][1]
    matched = comparison["matched_success"]
    assert (matched["current_only"], matched["previous_only"]) == (12, 1)
    assert matched["mcnemar_p"] == paired["mcnemar_p"]

    # no change at all: p is 1 and the interval covers zero
    still = build_comparison(previous, previous)["metrics"]["factual_answer_success_rate"]["paired"]
    assert still["mcnemar_p"] == 1.0 and still["delta"] == 0
    assert still["delta_interval_95"][0] <= 0 <= still["delta_interval_95"][1]


def test_comparison_without_shared_questions_has_no_paired_statistics():
    comparison = build_comparison([_matched("A", Outcome.CORRECT_ANSWER)], [_matched("B", Outcome.CORRECT_ANSWER)])
    paired = comparison["metrics"]["factual_answer_success_rate"]["paired"]
    assert paired["pairs"] == 0 and paired["mcnemar_p"] is None and paired["delta_interval_95"] is None
    assert comparison["noise_floor"]["identical_answer"]["rows"] == 0
    assert comparison["noise_floor"]["identical_answer"]["interval_95"] is None


def test_noise_floor_counts_outcome_changes_on_unchanged_answers():
    right, partial = Outcome.CORRECT_ANSWER, Outcome.PARTIAL_TOO_LITTLE
    previous, current = [], []
    for i in range(15):  # identical answer text (whitespace aside); the judge changed its mind on 3
        previous.append(_matched(f"S{i:02d}", right, "אותה  תשובה"))
        current.append(_matched(f"S{i:02d}", partial if i < 3 else right, "אותה תשובה "))
    for i in range(5):  # a different answer; the outcome changed on 4
        previous.append(_matched(f"D{i}", right, "ישן"))
        current.append(_matched(f"D{i}", partial if i < 4 else right, "חדש"))
    previous.append(_matched("E1", right, "x"))
    current.append(_matched("E1", Outcome.CHATBOT_ERROR, "x"))

    floor = build_comparison(current, previous)["noise_floor"]
    assert floor["matched_rows"] == 20
    same, different = floor["identical_answer"], floor["different_answer"]
    assert (same["rows"], same["outcome_changed"], same["success_flipped"]) == (15, 3, 3)
    assert same["rate"] == 0.2 and same["interval_95"][0] < 0.2 < same["interval_95"][1]
    assert (different["rows"], different["outcome_changed"]) == (5, 4)


def test_comparison_report_shows_the_p_value_interval_and_noise_floor(tmp_path):
    right, wrong = Outcome.CORRECT_ANSWER, Outcome.UNRELATED_ANSWER
    previous = [_matched(f"Q{i}", wrong) for i in range(10)]
    current = [_matched(f"Q{i}", right) for i in range(10)]
    _, report_path = write_report(current, tmp_path, previous_records=previous)
    rendered = report_path.read_text(encoding="utf-8")
    assert "p=" in rendered and "מובהקות" in rendered
    assert "רעש" in rendered


def _family(parent, outcome, variants=4):
    """A canonical question and its phrasings, which a chatbot tends to get right or wrong together."""
    rows = [_matched(parent, outcome)]
    for index in range(variants):
        record = _matched(f"{parent}-v{index}", outcome)
        record.question.parent_question_id = parent
        rows.append(record)
    return rows


def test_headline_rates_carry_wilson_and_cluster_bootstrap_intervals():
    right, wrong = Outcome.CORRECT_ANSWER, Outcome.MISLEADING_HALLUCINATION
    records = [row for i in range(20) for row in _family(f"P{i:02d}", right if i % 2 else wrong)]

    summary = build_summary(records, bootstrap_iterations=300, bootstrap_seed=5)
    intervals = summary["rate_intervals"]
    success = intervals["factual_answer_success_rate"]
    assert (success["numerator"], success["denominator"], success["rate"]) == (50, 100, 0.5)
    assert success["wilson_95"] == summary["factual_answer_success_interval_95"]
    assert (success["cluster_bootstrap_95"][1] - success["cluster_bootstrap_95"][0]) > (success["wilson_95"][1] - success["wilson_95"][0])
    assert intervals["misinformation_rate"]["numerator"] == 50
    # every headline rate in the summary is covered, from the data rather than a list of today's rates
    assert {key for key in summary if key.endswith("_rate") and isinstance(summary[key], float)} <= set(intervals)
    assert summary["interval_method"] == {
        "clusters": 20, "rows": 100, "largest_cluster": 5, "bootstrap_iterations": 300, "bootstrap_seed": 5,
    }
    assert build_summary(records, bootstrap_iterations=300, bootstrap_seed=5)["rate_intervals"] == intervals


def test_intervals_without_clusters_or_with_the_bootstrap_off_have_no_bootstrap_band():
    flat = [_matched(f"Q{i}", Outcome.CORRECT_ANSWER if i % 3 else Outcome.UNRELATED_ANSWER) for i in range(30)]
    summary = build_summary(flat, bootstrap_iterations=300, bootstrap_seed=0)
    assert summary["rate_intervals"]["factual_answer_success_rate"]["cluster_bootstrap_95"] is None
    assert summary["interval_method"]["largest_cluster"] == 1
    off = build_summary(_family("P", Outcome.CORRECT_ANSWER) * 3)
    assert off["rate_intervals"]["factual_answer_success_rate"]["cluster_bootstrap_95"] is None
    assert off["rate_intervals"]["factual_answer_success_rate"]["wilson_95"] is not None
    assert build_summary([])["rate_intervals"]["factual_answer_success_rate"]["wilson_95"] is None


def test_report_cards_show_the_interval_and_the_bootstrap_band(tmp_path):
    records = [row for i in range(12) for row in _family(f"P{i:02d}", Outcome.CORRECT_ANSWER if i % 3 else Outcome.MISLEADING_HALLUCINATION)]
    _, report_path = write_report(records, tmp_path, bootstrap_iterations=200, bootstrap_seed=1)
    rendered = report_path.read_text(encoding="utf-8")
    assert "רווח סמך 95%" in rendered.split("<h2", 1)[0]
    assert "בוטסטרפ לפי שאלות אב" in rendered
