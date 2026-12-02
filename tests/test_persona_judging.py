"""Tests for judging personal questions: the persona facts in the judge prompt and the wrong-persona outcome."""
from chatbot_eval.evaluator import Evaluator, classify
from chatbot_eval.models import (
    ChatbotResult, ClaimAssessment, ExpectedBehavior, JudgeResponse, JudgeScores, Outcome, QuestionForm, SilverQuestion,
)

USER_INFO = "שם: דנה, תאריך לידה: 01/01/1990"


def judged(wrong_persona=False, *, correct=1, false_claims=0, abstention=False, clarification=False):
    return JudgeScores(
        claim_assessments=[ClaimAssessment(claim_id="C001", addressed=True, correct=bool(correct))],
        required_points_total=1, answer_points_addressed=1, answer_points_correct=correct,
        answer_false_claims=false_claims, answer_unsupported_claims=0, answer_extraneous_claims=0,
        retrieval_points_found=1, retrieved_chunks_total=1, retrieved_chunks_relevant=1, retrieved_chunks_contradictory=0,
        answer_scope="exact", incorrect_type="hallucination" if false_claims else "not_applicable",
        response_is_abstention=abstention, response_is_clarification=clarification,
        explanation="הסבר", missing_or_wrong="", retrieval_explanation="אחזור",
        answered_for_wrong_persona=wrong_persona,
    )


def personal(verdict="applies", behavior=ExpectedBehavior.ANSWER, persona_id="P1"):
    clarify = behavior == ExpectedBehavior.CLARIFY
    return SilverQuestion(
        id="Q1", topic="t", question="האם מגיע לי מענק?", expected_answer="כן", reference_claims=[] if clarify else ["מגיע מענק"],
        persona_id=persona_id, persona_verdict=verdict, profile_keys=["birth"], user_info=USER_INFO,
        expected_behavior=behavior, question_form=QuestionForm.AMBIGUOUS if clarify else QuestionForm.CANONICAL,
    )


def test_an_answer_for_a_different_profile_is_its_own_outcome():
    assert classify(personal(), judged(wrong_persona=True)) == Outcome.WRONG_PERSONA_ANSWER
    assert classify(personal(), judged(wrong_persona=False)) == Outcome.CORRECT_ANSWER


def test_wrong_persona_never_hides_misinformation_or_a_behavior_failure():
    assert classify(personal(), judged(wrong_persona=True, false_claims=1)) == Outcome.MISLEADING_HALLUCINATION
    assert classify(personal(), judged(wrong_persona=True, abstention=True, correct=0)) == Outcome.INCORRECT_ABSTENTION
    clarify = personal("clarify", ExpectedBehavior.CLARIFY)
    assert classify(clarify, judged(wrong_persona=True, correct=0)) == Outcome.MISSING_CLARIFICATION
    assert classify(clarify, judged(wrong_persona=True, correct=0, clarification=True)) == Outcome.CORRECT_CLARIFICATION


def test_the_flag_counts_only_for_a_question_asked_as_a_persona():
    assert classify(personal(persona_id="", verdict=""), judged(wrong_persona=True)) == Outcome.CORRECT_ANSWER


def test_the_judge_response_schema_requires_the_flag_while_old_records_load_without_it():
    assert "answered_for_wrong_persona" in JudgeResponse.model_json_schema()["required"]
    old = judged().model_dump()
    del old["answered_for_wrong_persona"]
    assert JudgeScores.model_validate(old).answered_for_wrong_persona is False


def _prompt_for(question, delivery="user_line"):
    prompts = []

    class Judge:
        def generate(self, prompt, schema, model):
            prompts.append(prompt)
            return judged(wrong_persona=True)

    result = ChatbotResult(question_id=question.id, answer="כן, מגיע לך.", persona_delivery=delivery)
    record = Evaluator(object(), Judge(), "judge").judge_results([(question, result)])[0]
    return prompts[0], record


def test_the_judge_gets_the_persona_and_the_code_decided_verdict_as_fixed_facts():
    prompt, record = _prompt_for(personal("does_not_apply"))
    assert USER_INFO in prompt and "VERDICT: does_not_apply" in prompt and "birth" in prompt
    assert record.outcome == Outcome.WRONG_PERSONA_ANSWER and record.scores.answered_for_wrong_persona


def test_the_verdict_of_an_old_question_set_is_derived_and_the_delivery_stays_hidden():
    old = personal(verdict="")
    old.rationale = "Rule R-1: the profile meets every condition."
    prompt, _ = _prompt_for(old, delivery="prompt_prefix")
    assert "VERDICT: applies" in prompt
    assert "prompt_prefix" not in prompt and "user_line" not in prompt


def test_a_question_without_a_persona_gets_no_persona_block():
    plain = SilverQuestion(id="Q1", topic="t", question="מה הנוהל?", expected_answer="א", reference_claims=["א"])
    prompt, record = _prompt_for(plain)
    assert "PERSONA" not in prompt and "VERDICT" not in prompt
    assert record.outcome == Outcome.CORRECT_ANSWER
