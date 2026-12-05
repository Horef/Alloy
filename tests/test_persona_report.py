"""Tests for persona_report: personalization metrics by verdict class, delivery counts and the paired comparison."""
from chatbot_eval.models import (
    ChatbotResult, EvaluationRecord, ExpectedBehavior, JudgeScores, Outcome, QuestionForm, SilverQuestion,
)
from chatbot_eval.persona_report import persona_verdict, summarize_personal
from chatbot_eval.metrics import build_summary
from chatbot_eval.report import write_report


def scores(clarification=False):
    return JudgeScores(
        claim_assessments=[], required_points_total=0, answer_points_addressed=0, answer_points_correct=0,
        answer_false_claims=0, answer_unsupported_claims=0, answer_extraneous_claims=0, retrieval_points_found=0,
        retrieved_chunks_total=0, retrieved_chunks_relevant=0, retrieved_chunks_contradictory=0, answer_scope="exact",
        incorrect_type="not_applicable", response_is_abstention=False, response_is_clarification=clarification,
        explanation="x", missing_or_wrong="", retrieval_explanation="x",
    )


def record(qid, verdict, outcome, delivery="user_line", *, persona="P1", clarifying=False, text=None):
    clarify = verdict == "clarify"
    question = SilverQuestion(
        id=qid, topic="t", question=text or f"שאלה {qid}", expected_answer="א", persona_id=persona, persona_verdict=verdict,
        expected_behavior=ExpectedBehavior.CLARIFY if clarify else ExpectedBehavior.ANSWER,
        question_form=QuestionForm.AMBIGUOUS if clarify else QuestionForm.CANONICAL,
        reference_claims=[] if clarify else ["א"], user_info="פרופיל",
    )
    result = ChatbotResult(question_id=qid, answer="תשובה", persona_delivery=delivery)
    judged = None if outcome in {Outcome.CHATBOT_ERROR, Outcome.JUDGE_ERROR} else scores(clarifying)
    return EvaluationRecord(question=question, result=result, outcome=outcome, scores=judged)


def sample():
    return [
        record("A1", "applies", Outcome.CORRECT_ANSWER),
        record("A2", "applies", Outcome.WRONG_PERSONA_ANSWER),
        record("N1", "does_not_apply", Outcome.CORRECT_ANSWER),
        record("N2", "does_not_apply", Outcome.PARTIAL_TOO_LITTLE, clarifying=True),
        record("C1", "clarify", Outcome.CORRECT_CLARIFICATION),
        record("C2", "clarify", Outcome.MISSING_CLARIFICATION),
        record("C3", "clarify", Outcome.CHATBOT_ERROR),
        record("L1", "profile_lookup", Outcome.CORRECT_ANSWER),
        EvaluationRecord(
            question=SilverQuestion(id="X", topic="t", question="שאלה רגילה", expected_answer="א"),
            result=ChatbotResult(question_id="X", answer="ת"), outcome=Outcome.CORRECT_ANSWER,
        ),
    ]


def test_a_set_without_personal_questions_has_no_personalization_section():
    assert summarize_personal([sample()[-1]]) is None
    assert build_summary([sample()[-1]])["personalization"] is None


def test_accuracy_is_reported_per_verdict_class_with_errors_left_out_of_the_rates():
    summary = summarize_personal(sample())
    by = summary["by_verdict"]
    assert (by["applies"]["success"], by["applies"]["evaluable"], by["applies"]["success_rate"]) == (1, 2, 0.5)
    assert (by["does_not_apply"]["success"], by["does_not_apply"]["evaluable"]) == (1, 2)
    assert (by["clarify"]["total"], by["clarify"]["evaluable"], by["clarify"]["success"]) == (3, 2, 1)
    assert by["profile_lookup"]["success_rate"] == 1
    assert summary["total"] == 8 and summary["evaluable"] == 7
    assert summary["personalization_accuracy"] == 4 / 7
    assert summary["clarify_handling_rate"] == 0.5
    assert summary["wrong_persona_count"] == 1 and summary["wrong_persona_rate"] == 1 / 7
    assert summary["by_delivery"] == {"user_line": {"total": 8, "evaluable": 7, "success": 4, "success_rate": 4 / 7}}


def test_clarifying_when_the_profile_already_decides_is_counted_separately():
    summary = summarize_personal(sample())
    assert summary["unneeded_clarification_count"] == 1
    assert summary["unneeded_clarification_rate"] == 1 / 5  # evaluable rows whose profile decides


def test_a_question_set_from_before_the_verdict_field_is_classified_from_its_task_and_rationale():
    old = SilverQuestion(id="Q", topic="t", question="ש", expected_answer="א", persona_id="P", rationale="Rule R: the profile does not meet every condition.")
    assert persona_verdict(old) == "does_not_apply"
    old.rationale = "Rule R: the profile meets every condition."
    assert persona_verdict(old) == "applies"
    clarify = old.model_copy(update={"expected_behavior": ExpectedBehavior.CLARIFY})
    assert persona_verdict(clarify) == "clarify"
    old.rationale = ""
    assert persona_verdict(old) == "unknown"  # shown, never dropped
    assert persona_verdict(SilverQuestion(id="Q", topic="t", question="ש", expected_answer="א")) == ""


def test_the_paired_difference_against_a_control_counts_gained_and_lost_questions():
    control = [
        record("A1", "applies", Outcome.INCORRECT_ABSTENTION, "none"),
        record("A2", "applies", Outcome.CORRECT_ANSWER, "none"),
        record("N1", "does_not_apply", Outcome.CORRECT_ANSWER, "none"),
        record("C1", "clarify", Outcome.MISSING_CLARIFICATION, "none"),
        record("C2", "clarify", Outcome.CHATBOT_ERROR, "none"),
        record("L1", "profile_lookup", Outcome.CORRECT_ANSWER, "none", text="שאלה אחרת"),
    ]
    paired = summarize_personal(sample(), control)["paired"]
    assert paired["pairs"] == 4 and paired["unpaired"] == 4
    assert paired["current_deliveries"] == ["user_line"] and paired["previous_deliveries"] == ["none"]
    assert (paired["current_success"], paired["previous_success"]) == (3, 2)
    assert (paired["gained"], paired["lost"]) == (2, 1)
    assert paired["delta"] == (3 - 2) / 4
    assert paired["by_verdict"]["applies"] == {"pairs": 2, "gained": 1, "lost": 1}
    assert paired["by_verdict"]["clarify"] == {"pairs": 1, "gained": 1, "lost": 0}


def test_no_paired_section_without_previous_personal_records():
    assert summarize_personal(sample(), [sample()[-1]])["paired"] is None
    assert summarize_personal(sample())["paired"] is None


def test_the_details_csv_names_the_persona_verdict_and_delivery(tmp_path):
    import csv

    from chatbot_eval.io import write_evaluations

    csv_path, _ = write_evaluations(sample(), tmp_path)
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = {row["מזהה שאלה"]: row for row in csv.DictReader(handle)}
    assert (rows["A2"]["פרסונה"], rows["A2"]["פסק דין לפרופיל"], rows["A2"]["אופן מסירת הפרופיל"]) == ("P1", "applies", "user_line")
    assert rows["A2"]["קוד סיווג"] == "answered_for_wrong_persona"
    assert (rows["X"]["פרסונה"], rows["X"]["פסק דין לפרופיל"], rows["X"]["אופן מסירת הפרופיל"]) == ("", "", "")


def test_the_report_shows_the_personalization_section_and_the_summary_keeps_it(tmp_path):
    records = sample()
    summary_path, report_path = write_report(records, tmp_path, previous_records=[
        record("A1", "applies", Outcome.CORRECT_ANSWER, "none"),
    ])
    assert '"personalization_accuracy"' in summary_path.read_text(encoding="utf-8")
    html = report_path.read_text(encoding="utf-8")
    assert "התאמה אישית" in html and "ענה עבור פרופיל שגוי" in html
    assert build_summary(records)["personalization"]["wrong_persona_count"] == 1
