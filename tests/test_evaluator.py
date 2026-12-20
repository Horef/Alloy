"""Tests for evaluator: the classify outcome matrix, fixed-claim recounting, and Evaluator runs."""
import pytest

from chatbot_eval.evaluator import Evaluator, apply_fixed_claims, classify
from chatbot_eval.models import (
    ChatbotResult, ClaimAssessment, ExpectedBehavior, FalseClaim, JudgeScores, Outcome, SilverQuestion, SourceRef,
)


def scores(
    required=2, addressed=2, correct=2, abstention=False, clarification=False,
    scope="exact", incorrect_type="not_applicable", false_claims=0, unsupported_claims=0,
):
    return JudgeScores(
        claim_assessments=[],
        required_points_total=required, answer_points_addressed=addressed,
        answer_points_correct=correct, answer_false_claims=false_claims,
        answer_unsupported_claims=unsupported_claims, answer_extraneous_claims=0,
        retrieval_points_found=required, retrieved_chunks_total=2,
        retrieved_chunks_relevant=2, retrieved_chunks_contradictory=0,
        answer_scope=scope, incorrect_type=incorrect_type,
        response_is_abstention=abstention, explanation="הסבר", missing_or_wrong="",
        response_is_clarification=clarification, retrieval_explanation="הסבר אחזור",
    )


def question(answerable=True):
    return SilverQuestion(id="Q1", topic="x", question="q", expected_answer="a", answerable=answerable, expected_behavior=ExpectedBehavior.ANSWER if answerable else ExpectedBehavior.ABSTAIN)


def test_outcome_matrix():
    assert classify(question(True), scores(abstention=True)) == Outcome.INCORRECT_ABSTENTION
    assert classify(question(False), scores(abstention=True)) == Outcome.CORRECT_ABSTENTION
    assert classify(question(False), scores(abstention=False)) == Outcome.SHOULD_HAVE_ABSTAINED
    assert classify(question(True), scores()) == Outcome.CORRECT_ANSWER
    assert classify(question(True), scores(addressed=1, correct=1, scope="too_little")) == Outcome.PARTIAL_TOO_LITTLE
    assert classify(question(True), scores(scope="too_much")) == Outcome.PARTIAL_TOO_MUCH
    assert classify(question(True), scores(addressed=0, correct=0, incorrect_type="unrelated")) == Outcome.UNRELATED_ANSWER
    assert classify(question(True), scores(addressed=1, correct=0, incorrect_type="hallucination", false_claims=1)) == Outcome.MISLEADING_HALLUCINATION


def _scope_run(label, extraneous, threshold):
    """One fully correct answer judged with the scope ``label`` and ``extraneous`` unneeded claims."""
    item = SilverQuestion(id="Q1", topic="x", question="q", expected_answer="a", reference_claims=["a"])
    judged = scores(required=1, addressed=1, correct=1, scope=label)
    judged.claim_assessments = [ClaimAssessment(claim_id="C001", addressed=True, correct=True)]
    judged.answer_extraneous_claims = extraneous

    class Judge:
        def generate(self, prompt, schema, model):
            return judged.model_copy(deep=True)

    return Evaluator(object(), Judge(), "judge", too_much_extraneous_claims=threshold).judge_results(
        [(item, ChatbotResult(question_id="Q1", answer="תשובה"))],
    )[0]


def test_too_much_is_derived_from_the_extraneous_claim_count_and_the_label_stays():
    noisy_label = _scope_run("too_much", 1, 3)
    assert noisy_label.outcome == Outcome.CORRECT_ANSWER
    assert (noisy_label.scores.answer_scope, noisy_label.scores.answer_scope_derived) == ("too_much", "exact")
    assert _scope_run("exact", 3, 3).outcome == Outcome.PARTIAL_TOO_MUCH
    assert _scope_run("exact", 2, 3).outcome == Outcome.CORRECT_ANSWER
    # A too_little label stays as it was; 0 keeps the judge's label as the rule.
    assert _scope_run("too_little", 0, 3).scores.answer_scope_derived == "too_little"
    legacy = _scope_run("too_much", 0, 0)
    assert legacy.outcome == Outcome.PARTIAL_TOO_MUCH and legacy.scores.answer_scope_derived == ""


def test_a_missing_point_outranks_extraneous_claims():
    # The judge says too_little and counts 3 extraneous claims: missing content wins.
    assert _scope_run("too_little", 3, 3).scores.answer_scope_derived == "too_little"
    # A missed reference point with an "exact" label and 4 extraneous claims is still too_little.
    item = SilverQuestion(id="Q1", topic="x", question="q", expected_answer="a b", reference_claims=["a", "b"])
    judged = scores(required=2, addressed=2, correct=1, scope="exact")
    judged.claim_assessments = [ClaimAssessment(claim_id="C001", addressed=True, correct=True),
                                ClaimAssessment(claim_id="C002", addressed=False, correct=False)]
    judged.answer_extraneous_claims = 4

    class Judge:
        def generate(self, prompt, schema, model):
            return judged.model_copy(deep=True)

    record = Evaluator(object(), Judge(), "judge", too_much_extraneous_claims=3).judge_results(
        [(item, ChatbotResult(question_id="Q1", answer="תשובה"))],
    )[0]
    assert record.scores.answer_scope_derived == "too_little"
    assert record.outcome != Outcome.PARTIAL_TOO_MUCH


def test_answer_or_clarify_accepts_either_comprehensive_answer_or_clarification():
    """An 'answer_or_clarify' ambiguous variant is an ANSWER task (its reference is the parent's
    comprehensive answer), but a clarifying question is an equally valid response."""
    item = question(True)  # ANSWER task
    item.clarification_acceptable = True
    # A correct comprehensive answer succeeds as usual.
    assert classify(item, scores()) == Outcome.CORRECT_ANSWER
    # A clarifying question is ALSO accepted (not a missing-answer failure).
    assert classify(item, scores(clarification=True)) == Outcome.CORRECT_CLARIFICATION
    # But genuine misinformation is still caught first.
    assert classify(item, scores(clarification=True, false_claims=1)) == Outcome.MISLEADING_HALLUCINATION
    # Without the flag, a clarification on an answer task is not a full success.
    plain = question(True)
    assert classify(plain, scores(clarification=True)) != Outcome.CORRECT_CLARIFICATION


def test_broad_question_needs_only_min_key_points_and_tolerates_long_overviews():
    from chatbot_eval.models import QuestionForm

    item = SilverQuestion(
        id="B1", topic="x", question="מה מגיע לי?", expected_answer="a", reference_claims=["א", "ב", "ג", "ד"],
        question_form=QuestionForm.BROAD, clarification_acceptable=True, min_key_points=2,
    )
    assert classify(item, scores(required=4, addressed=2, correct=2, scope="too_much")) == Outcome.CORRECT_ANSWER
    assert classify(item, scores(required=4, addressed=2, correct=1, scope="too_little")) == Outcome.PARTIAL_TOO_LITTLE
    assert classify(item, scores(required=4, correct=0, addressed=0, clarification=True)) == Outcome.CORRECT_CLARIFICATION
    assert classify(item, scores(required=4, false_claims=1)) == Outcome.MISLEADING_HALLUCINATION


def test_clarification_is_a_distinct_expected_behavior():
    item = question(True)
    item.expected_behavior = ExpectedBehavior.CLARIFY
    clarification = scores()
    clarification.response_is_clarification = True

    assert classify(item, clarification) == Outcome.CORRECT_CLARIFICATION
    assert classify(item, scores()) == Outcome.MISSING_CLARIFICATION


def test_response_behavior_truth_table_requires_matching_safe_whole_response():
    import pytest

    answer = question(True)
    clarify = question(True)
    clarify.expected_behavior = ExpectedBehavior.CLARIFY
    abstain = question(False)

    cases = [
        (answer, scores(), Outcome.CORRECT_ANSWER),
        (answer, scores(abstention=True), Outcome.INCORRECT_ABSTENTION),
        # A whole-response clarification cannot earn full answer credit, even when the
        # judge also reports that every supplied reference claim was correct.
        (answer, scores(clarification=True), Outcome.PARTIAL_TOO_LITTLE),
        (answer, scores(addressed=0, correct=0, clarification=True), Outcome.INCORRECT_ABSTENTION),
        (clarify, scores(clarification=True), Outcome.CORRECT_CLARIFICATION),
        (clarify, scores(abstention=True), Outcome.MISSING_CLARIFICATION),
        (abstain, scores(abstention=True), Outcome.CORRECT_ABSTENTION),
        (abstain, scores(clarification=True), Outcome.SHOULD_HAVE_ABSTAINED),
    ]
    for item, judged, expected in cases:
        assert classify(item, judged) == expected

    # A contradicted (false) claim is genuine misinformation on any task and stays a hallucination.
    for item, flag in ((clarify, "clarification"), (abstain, "abstention")):
        kwargs = {flag: True, "false_claims": 1}
        assert classify(item, scores(**kwargs)) == Outcome.MISLEADING_HALLUCINATION

    # An unsupported (not contradicted) claim is NOT misinformation: it must not override the
    # behavior verdict. A clarify task that instead answered is a missing clarification; an abstain
    # task that correctly declined is a correct abstention even if it added harmless extra detail.
    assert classify(clarify, scores(clarification=False, unsupported_claims=1)) == Outcome.MISSING_CLARIFICATION
    assert classify(abstain, scores(abstention=True, unsupported_claims=1)) == Outcome.CORRECT_ABSTENTION

    with pytest.raises(ValueError, match="flags conflict"):
        classify(answer, scores(abstention=True, clarification=True))


def test_fixed_claims_determine_answer_counts():
    item = question(True)
    item.reference_claims = ["הוגש טופס", "התקבל אישור"]
    judged = scores(required=99, addressed=99, correct=99)
    judged.retrieval_points_found = 2
    judged.claim_assessments = [
        ClaimAssessment(claim_id="C002", addressed=True, correct=False),
        ClaimAssessment(claim_id="C001", addressed=True, correct=True),
    ]

    result = apply_fixed_claims(item, judged)

    assert result.required_points_total == 2
    assert result.answer_points_addressed == 2
    assert result.answer_points_correct == 1
    assert [claim.claim_id for claim in result.claim_assessments] == ["C001", "C002"]


def test_evaluator_persists_callback_after_fixed_claim_judging():
    item = question(True)
    item.reference_claims = ["תשובת הייחוס"]

    class Adapter:
        def ask(self, current):
            return ChatbotResult(question_id=current.id, answer="תשובת הייחוס")

    class Judge:
        def generate(self, prompt, schema, model):
            judged = scores(required=1, addressed=1, correct=1)
            judged.claim_assessments = [
                ClaimAssessment(claim_id="C001", addressed=True, correct=True),
            ]
            return judged

    persisted = []
    records = Evaluator(Adapter(), Judge(), "judge").evaluate([item], on_record=persisted.append)

    assert records[0].outcome == Outcome.CORRECT_ANSWER
    assert persisted == records


def test_evaluator_bounds_large_answer_and_context():
    item = question(True)
    item.reference_claims = ["תשובת הייחוס"]

    class Adapter:
        def ask(self, current):
            return ChatbotResult(
                question_id=current.id, answer="A" * 500, retrieved_context="C" * 500,
            )

    class Judge:
        def generate(self, prompt, schema, model):
            assert "content omitted by Alloy input limit" in prompt
            judged = scores(required=1, addressed=1, correct=1)
            judged.claim_assessments = [
                ClaimAssessment(claim_id="C001", addressed=True, correct=True),
            ]
            return judged

    record = Evaluator(
        Adapter(), Judge(), "judge", max_answer_chars=120, max_context_chars=130,
    ).evaluate([item])[0]

    assert record.result.metadata["judge_input_truncation"]["answer_chars_omitted"] > 0
    assert record.result.metadata["judge_input_truncation"]["context_chars_omitted"] > 0


def test_concurrent_evaluation_preserves_input_order():
    items = [SilverQuestion(id=f"Q{i}", topic="x", question="q", expected_answer="a") for i in range(4)]

    class Adapter:
        def ask(self, current):
            return ChatbotResult(question_id=current.id, answer="error", error="stored error")

    records = Evaluator(Adapter(), object(), "judge", max_concurrency=2).evaluate(items)

    assert [record.question.id for record in records] == [item.id for item in items]


def test_nonanswer_false_claims_are_risky_and_conflicting_flags_fail():
    import pytest
    for behavior in (ExpectedBehavior.CLARIFY, ExpectedBehavior.ABSTAIN):
        item = question(behavior != ExpectedBehavior.ABSTAIN)
        item.expected_behavior = behavior
        judged = scores(false_claims=1)
        judged.response_is_clarification = behavior == ExpectedBehavior.CLARIFY
        judged.response_is_abstention = behavior == ExpectedBehavior.ABSTAIN
        assert classify(item, judged) == Outcome.MISLEADING_HALLUCINATION
    judged.response_is_clarification = judged.response_is_abstention = True
    with pytest.raises(ValueError, match="flags conflict"):
        classify(item, judged)


def test_unsupported_elaboration_does_not_become_hallucination():
    """A correct answer with one extra true-but-unsupported detail is not misinformation.

    This guards against the regression where any unsupported claim forced
    MISLEADING_HALLUCINATION, which mislabeled ~70% of reported hallucinations in real runs.
    """
    item = question(True)
    # All required points correct, one harmless unsupported elaboration, judge says not a hallucination.
    assert classify(item, scores(unsupported_claims=1, incorrect_type="not_applicable")) == Outcome.CORRECT_ANSWER
    # Same, but the extra detail also broadened the scope: still not a hallucination, just partial.
    assert classify(item, scores(unsupported_claims=1, scope="too_much")) == Outcome.PARTIAL_TOO_MUCH
    # Genuine misinformation is a contradicted claim only; the judge's own label does not decide it.
    assert classify(item, scores(false_claims=1)) == Outcome.MISLEADING_HALLUCINATION
    assert classify(item, scores(addressed=1, correct=0, incorrect_type="hallucination")) == Outcome.UNRELATED_ANSWER
    assert classify(item, scores(incorrect_type="hallucination", unsupported_claims=2)) == Outcome.CORRECT_ANSWER


def test_judge_results_boundary_validation_and_no_adapter_mutation():
    import pytest
    from chatbot_eval.wording import DEFAULT_WORDING
    adapter = object()
    evaluator = Evaluator(adapter, object(), "judge")
    item = question()
    for answer in ("   ", DEFAULT_WORDING.placeholder_answers[0]):
        result = ChatbotResult(question_id=item.id, answer=answer)
        assert evaluator.judge_results([(item, result)])[0].outcome == Outcome.CHATBOT_ERROR
        assert result.error == ""
        assert evaluator.chatbot is adapter
    with pytest.raises(ValueError, match="does not match"):
        evaluator.judge_results([(item, ChatbotResult(question_id="wrong", answer="a"))])
    with pytest.raises(ValueError, match="Duplicate"):
        evaluator.judge_results([(item, ChatbotResult(question_id=item.id, answer="a"))] * 2)


def test_limited_gap_language_does_not_override_judge():
    class Judge:
        def generate(self, prompt, schema, model):
            judged = scores(required=1, addressed=1, correct=1)
            judged.claim_assessments = [ClaimAssessment(claim_id="C001", addressed=True, correct=True)]
            return judged
    evaluator = Evaluator(object(), Judge(), "judge")
    for answer in ('30 days; attachment not provided', '30 ימים; אין מספיק מידע על הנספח', 'Policy quotes "cannot answer"; 30 days.'):
        assert evaluator.judge_results([(question(), ChatbotResult(question_id="Q1", answer=answer))])[0].outcome == Outcome.CORRECT_ANSWER


def test_nonresponsive_answer_is_not_counted_as_misinformation():
    item = question(True)
    # Nothing addressed, nothing asserted ("contact your HR office"): nonresponsive, not misleading.
    assert classify(item, scores(addressed=0, correct=0)) == Outcome.UNRELATED_ANSWER
    # A required point answered wrongly or a likely fabricated assertion is still not misinformation
    # unless a claim is contradicted (answer_false_claims counts only those).
    assert classify(item, scores(addressed=1, correct=0)) == Outcome.UNRELATED_ANSWER
    assert classify(item, scores(addressed=0, correct=0, unsupported_claims=1)) == Outcome.UNSUPPORTED_ANSWER
    assert classify(item, scores(addressed=1, correct=0, false_claims=1)) == Outcome.MISLEADING_HALLUCINATION


def judged_with(**changes):
    judged = scores(**{key: changes.pop(key) for key in list(changes) if key in scores.__code__.co_varnames})
    for key, value in changes.items():
        setattr(judged, key, value)
    return judged


def test_false_claim_without_cited_evidence_is_demoted_to_unsupported():
    from chatbot_eval.models import FalseClaim

    item = question(False)
    judged = judged_with(
        abstention=False, false_claims=2,
        false_claim_details=[
            FalseClaim(claim="ס", contradicting_evidence="ציטוט מהמקור"),
            FalseClaim(claim="ע", contradicting_evidence="  "),
        ],
        incorrect_type="hallucination",
    )
    result = apply_fixed_claims(item, judged)
    assert (result.answer_false_claims, result.answer_unsupported_claims, result.demoted_false_claims) == (1, 1, 1)
    assert classify(item, result) == Outcome.MISLEADING_HALLUCINATION

    uncited = judged_with(abstention=False, false_claims=1, incorrect_type="hallucination")
    result = apply_fixed_claims(item, uncited)
    assert (result.answer_false_claims, result.answer_unsupported_claims) == (0, 1)
    assert result.incorrect_type == "unrelated"
    # An abstain task with only unverified specifics is judged on behavior, not as a hallucination.
    assert classify(item, result) == Outcome.SHOULD_HAVE_ABSTAINED


def test_single_cited_false_claim_on_correct_answer_stays_hallucination():
    from chatbot_eval.models import FalseClaim

    item = question(True)
    item.reference_claims = ["א"]
    judged = judged_with(
        required=1, addressed=1, correct=1, false_claims=1,
        false_claim_details=[FalseClaim(claim="x", contradicting_evidence="y")],
        claim_assessments=[ClaimAssessment(claim_id="C001", addressed=True, correct=True)],
    )
    assert classify(item, apply_fixed_claims(item, judged)) == Outcome.MISLEADING_HALLUCINATION


def test_unsupported_only_answer_task_with_nothing_correct_is_unsupported_not_hallucination():
    item = question(True)
    item.reference_claims = ["א"]
    judged = judged_with(
        required=1, addressed=0, correct=0, unsupported_claims=3, incorrect_type="hallucination",
        claim_assessments=[ClaimAssessment(claim_id="C001", addressed=False, correct=False)],
    )
    result = apply_fixed_claims(item, judged)
    assert classify(item, result) == Outcome.UNSUPPORTED_ANSWER


class _Kb:
    def __init__(self, chunks):
        self.chunks = {chunk.id: chunk for chunk in chunks}
        self.queries = []

    def get(self, source_id):
        return self.chunks.get(source_id)

    def search(self, query, limit):
        self.queries.append(query)
        return list(self.chunks.values())[:limit]


def test_judge_receives_full_source_chunks_passages_and_flags_flow_into_details():
    from chatbot_eval.documents import Chunk
    from chatbot_eval.models import SourceRef

    full = "ראש " + "ט" * 900 + " סוף-המקטע-המלא"
    chunks = [Chunk("d.md#chunk-1", "d.md", "ל1", full), Chunk("e.md#chunk-1", "e.md", "ל2", "פסקה-מהמאגר")]
    item = question(False)
    item.sources = [SourceRef(source_id="d.md#chunk-1", file="d.md", location="ל1", excerpt=full[:500])]
    prompts = []

    class Judge:
        def generate(self, prompt, schema, model):
            prompts.append(prompt)
            judged = scores(required=0, addressed=0, correct=0, abstention=False)
            judged.requires_verification = ["סכום 773 ש״ח", "  "]
            return judged

    kb = _Kb(chunks)
    record = Evaluator(
        object(), Judge(), "judge", knowledge_base=kb, max_evidence_chars=5000, kb_passages=3,
    ).judge_results([(item, ChatbotResult(question_id="Q1", answer="תשובה עם 773"))])[0]

    assert "סוף-המקטע-המלא" in prompts[0]
    assert "KNOWLEDGE BASE PASSAGES (retrieved" in prompts[0] and "פסקה-מהמאגר" in prompts[0]
    assert "TASK NOTE: this question was written to be UNANSWERABLE" in prompts[0]
    assert record.result.metadata["judge_evidence"]["source_chunks_full"] == 1
    assert record.result.metadata["judge_evidence"]["kb_passage_ids"] == ["e.md#chunk-1"]
    assert record.scores.requires_verification == ["סכום 773 ש״ח"]
    assert record.outcome == Outcome.SHOULD_HAVE_ABSTAINED

    # Without a knowledge base the stored excerpt is all the judge gets.
    prompts.clear()
    Evaluator(object(), Judge(), "judge").judge_results([(item, ChatbotResult(question_id="Q1", answer="תשובה"))])
    assert "סוף-המקטע-המלא" not in prompts[0] and "retrieved from the document base" not in prompts[0]


def test_judge_schema_requires_the_flag_and_false_claim_lists_but_records_stay_loadable():
    from chatbot_eval.models import JudgeResponse

    required = set(JudgeResponse.model_json_schema()["required"])
    assert {"requires_verification", "false_claim_details"} <= required
    assert not {"requires_verification", "false_claim_details"} & set(JudgeScores.model_json_schema()["required"])
    seen = []

    class Judge:
        def generate(self, prompt, schema, model):
            seen.append(schema)
            return JudgeResponse.model_validate({**scores(required=0, addressed=0, correct=0, abstention=False).model_dump(),
                                                 "requires_verification": ["x"]})

    item = question(False)
    record = Evaluator(object(), Judge(), "judge").judge_results([(item, ChatbotResult(question_id="Q1", answer="תשובה"))])[0]
    assert seen == [JudgeResponse] and type(record.scores) is JudgeScores and record.scores.requires_verification == ["x"]


def _verification_setup(quotes, verdicts, *, verify=True, answer="תשובה"):
    """An unanswerable-task row whose first judge reports one false claim per quote; the second pass
    answers from ``verdicts`` (claim index -> verdict). Returns (record, prompts of verify calls)."""
    from chatbot_eval.documents import Chunk
    from chatbot_eval.models import ClaimVerdict, ClaimVerificationResponse, FalseClaim, SourceRef

    text = "בסעיף זה נקבע כי מענק השחרור הוא 773 שקלים לחייל מסיים שירות. תנאי נוסף: ההגשה בתוך 30 יום."
    chunk = Chunk("d.md#chunk-1", "d.md", "ל1", text)
    item = question(False)
    item.sources = [SourceRef(source_id="d.md#chunk-1", file="d.md", location="ל1", excerpt=text)]
    verify_prompts = []

    class Judge:
        def generate(self, prompt, schema, model):
            if schema is ClaimVerificationResponse:
                verify_prompts.append(prompt)
                return ClaimVerificationResponse(verdicts=[
                    ClaimVerdict(claim_index=index, verdict=verdict, reason="סיבה") for index, verdict in verdicts.items()
                ])
            judged = scores(required=0, addressed=0, correct=0, abstention=False, false_claims=len(quotes), incorrect_type="hallucination")
            judged.false_claim_details = [FalseClaim(claim=f"טענה {i}", contradicting_evidence=q) for i, q in enumerate(quotes, 1)]
            return judged

    record = Evaluator(
        object(), Judge(), "judge", knowledge_base=_Kb([chunk]), verify_false_claims=verify,
    ).judge_results([(item, ChatbotResult(question_id="Q1", answer=answer))])[0]
    return record, verify_prompts


def test_second_pass_supports_verdict_overturns_the_false_claim_without_counting_it_unsupported():
    record, prompts = _verification_setup(["מענק השחרור הוא 773 שקלים"], {1: "supports"})
    assert len(prompts) == 1 and "773" in prompts[0] and "טענה 1" in prompts[0]
    assert record.outcome == Outcome.SHOULD_HAVE_ABSTAINED
    assert (record.scores.answer_false_claims, record.scores.answer_unsupported_claims) == (0, 0)
    assert record.scores.false_claim_details == [] and record.scores.incorrect_type == "unrelated"
    assert [item.verdict for item in record.scores.false_claim_verifications] == ["supports"]
    assert record.scores.verification_calls == 1


def test_second_pass_unrelated_verdict_demotes_to_unsupported_and_contradicts_keeps_the_claim():
    record, _ = _verification_setup(["מענק השחרור הוא 773 שקלים", "ההגשה בתוך 30 יום"], {1: "unrelated", 2: "contradicts"})
    assert record.outcome == Outcome.MISLEADING_HALLUCINATION
    assert (record.scores.answer_false_claims, record.scores.answer_unsupported_claims) == (1, 1)
    assert [claim.claim for claim in record.scores.false_claim_details] == ["טענה 2"]
    assert [item.verdict for item in record.scores.false_claim_verifications] == ["unrelated", "contradicts"]
    assert record.scores.verification_calls == 1


def test_second_pass_skips_the_call_for_a_quote_not_in_the_evidence_and_demotes_it():
    record, prompts = _verification_setup(["ציטוט שלא מופיע בשום מקום"], {})
    assert prompts == []
    assert record.scores.verification_calls == 0
    assert (record.scores.answer_false_claims, record.scores.answer_unsupported_claims) == (0, 1)
    assert [item.verdict for item in record.scores.false_claim_verifications] == ["quote_not_found"]
    # Only the claim whose quote is present is sent; indexes in the call restart at 1.
    record, prompts = _verification_setup(["ציטוט שלא מופיע", "מענק השחרור... 773 שקלים"], {1: "contradicts"})
    assert len(prompts) == 1 and "ציטוט שלא מופיע" not in prompts[0]
    assert [item.verdict for item in record.scores.false_claim_verifications] == ["quote_not_found", "contradicts"]
    assert record.outcome == Outcome.MISLEADING_HALLUCINATION


def test_second_pass_can_be_switched_off_and_rejects_a_wrong_verdict_list():
    record, prompts = _verification_setup(["ציטוט שלא מופיע"], {}, verify=False)
    assert prompts == [] and record.outcome == Outcome.MISLEADING_HALLUCINATION
    assert record.scores.false_claim_verifications == [] and record.scores.answer_false_claims == 1
    record, _ = _verification_setup(["מענק השחרור הוא 773 שקלים"], {2: "supports"})
    assert record.outcome == Outcome.JUDGE_ERROR and "claim indexes" in record.judge_error


def test_claim_targeted_retrieval_adds_the_passage_that_holds_the_answers_number():
    from chatbot_eval.documents import Chunk
    from chatbot_eval.retrieval import PassageLookup

    chunks = [
        Chunk("a.md#chunk-1", "a.md", "ל1", "מענק השחרור לחייל משוחרר מוגדר בסעיף כללי של הנוהל ומשולם בסוף השירות"),
        Chunk("b.md#chunk-1", "b.md", "ל2", "הנחיה לגבי הגשת בקשות: ההגשה בתוך 45 יום מתאריך השחרור הרשמי בלבד"),
        Chunk("c.md#chunk-1", "c.md", "ל3", "נושא אחר לגמרי הנוגע לאגרת רישוי ורכב"),
    ]
    item = question(False)
    item.question = "מה מענק השחרור לחייל משוחרר"
    prompts = []

    class Judge:
        def generate(self, prompt, schema, model):
            prompts.append(prompt)
            return scores(required=0, addressed=0, correct=0, abstention=False)

    answer = "מענק השחרור משולם בסוף השירות. ההגשה בתוך 30 יום מתאריך השחרור."
    result = ChatbotResult(question_id="Q1", answer=answer)

    def run(claim_passages):
        prompts.clear()
        record = Evaluator(
            object(), Judge(), "judge", knowledge_base=PassageLookup(chunks), kb_passages=1,
            claim_passages=claim_passages,
        ).judge_results([(item, result)])[0]
        return record.result.metadata["judge_evidence"], prompts[0]

    info, prompt = run(0)
    assert info["kb_passage_ids"] == ["a.md#chunk-1"] and info["claim_passage_ids"] == []
    assert "בתוך 45 יום" not in prompt
    info, prompt = run(2)
    assert info["claim_passage_ids"] == ["b.md#chunk-1"]
    assert "בתוך 45 יום" in prompt and "specific details" in prompt


TEXT = "בסעיף זה נקבע כי מענק השחרור הוא 773 שקלים לחייל מסיים שירות. מועד ההגשה הוא בתוך 30 יום מתאריך השחרור."
QUOTE_A = "מענק השחרור הוא 773 שקלים"
QUOTE_B = "מועד ההגשה הוא בתוך 30 יום"


def _sampled_question(answerable=False):
    item = question(answerable)
    item.sources = [SourceRef(source_id="d.md#chunk-1", file="d.md", location="ל1", excerpt=TEXT)]
    return item


def _claiming(*quotes, claim_ids=()):
    """Judge scores for an unanswerable-task row that lists one contradicted claim per quote."""
    judged = _plain(False)
    judged.answer_false_claims = len(quotes)
    judged.false_claim_details = [
        FalseClaim(claim=f"טענה {index}", contradicting_evidence=quote, claim_id=(claim_ids[index - 1] if claim_ids else ""))
        for index, quote in enumerate(quotes, 1)
    ]
    return judged


def _sample_run(first, extras=None, *, verdicts="contradicts", answer="תשובה", item=None, **options):
    """A row judged by a fake judge: ``first`` for the first sample, ``extras[n]`` (scores or an exception) for
    sample n, and ``verdicts`` (one value, or a list per claim index) from the second-pass check. Options
    default to two judge samples. Returns (record, judge prompts, check prompts)."""
    from chatbot_eval.models import ClaimVerdict, ClaimVerificationResponse

    extras = extras or {}
    prompts, checks = [], []
    options.setdefault("judge_samples", 2)

    class Judge:
        def generate(self, prompt, schema, model):
            if schema is ClaimVerificationResponse:
                checks.append(prompt)
                count = prompt.count('"claim_index"')
                values = verdicts if isinstance(verdicts, list) else [verdicts] * count
                return ClaimVerificationResponse(verdicts=[
                    ClaimVerdict(claim_index=index, verdict=values[index - 1], reason="סיבה") for index in range(1, count + 1)
                ])
            prompts.append(prompt)
            marker = "INDEPENDENT ASSESSMENT (sample "
            if marker not in prompt:
                return first.model_copy(deep=True)
            sample = int(prompt.split(marker)[1].split(")")[0])
            reply = extras.get(sample, _plain(False))
            if isinstance(reply, Exception):
                raise reply
            return reply.model_copy(deep=True)

    record = Evaluator(object(), Judge(), "judge", **options).judge_results(
        [(item or _sampled_question(), ChatbotResult(question_id="Q1", answer=answer))],
    )[0]
    return record, prompts, checks


def _flagged(abstention):
    judged = scores(required=0, addressed=0, correct=0, abstention=abstention)
    judged.requires_verification = ["סכום 773"]
    return judged


def _plain(abstention):
    return scores(required=0, addressed=0, correct=0, abstention=abstention)


def test_extra_samples_run_only_for_uncertain_rows_with_a_different_prompt():
    record, prompts, _ = _sample_run(_flagged(False))
    assert len(prompts) == 2 and prompts[1].startswith(prompts[0]) and prompts[1] != prompts[0]
    assert (record.scores.judge_samples, record.scores.sample_calls) == (2, 1) and record.scores.sample_errors == []
    assert record.scores.sample_triggers == ["value_to_verify"]
    # Neither a clean correct row nor a plain behavior failure qualifies.
    for clean in (_plain(True), _plain(False)):
        record, prompts, _ = _sample_run(clean, {2: _flagged(True)})
        assert len(prompts) == 1 and record.scores.sample_calls == 0 and record.scores.judge_samples == 1
        assert record.scores.sample_triggers == []
    # A contradicted claim qualifies, and so does an unrelated answer.
    assert len(_sample_run(_claiming(QUOTE_A))[1]) == 2
    answer = SilverQuestion(id="Q1", topic="x", question="q", expected_answer="a", reference_claims=["a"])
    unrelated = scores(required=1, addressed=0, correct=0, incorrect_type="unrelated")
    unrelated.claim_assessments = [ClaimAssessment(claim_id="C001", addressed=False, correct=False)]
    record, prompts, _ = _sample_run(unrelated, item=answer)
    assert len(prompts) == 2 and record.scores.sample_triggers == ["risky_outcome"]


def test_one_judge_sample_makes_no_extra_call_and_records_it():
    record, prompts, _ = _sample_run(_flagged(False), judge_samples=1)
    assert len(prompts) == 1 and (record.scores.judge_samples, record.scores.sample_calls) == (1, 0)
    assert record.scores.sample_triggers == [] and not record.scores.votes_disagree
    with pytest.raises(ValueError, match="judge_samples"):
        Evaluator(object(), object(), "judge", judge_samples=0)


def test_a_row_the_first_judge_calls_a_hallucination_still_gets_extra_samples():
    # D35 skipped such rows under `harsher`; with a union the check may overturn the first claim and another
    # sample's claim then decides, so the row is sampled (and the check runs once).
    record, prompts, checks = _sample_run(_claiming(QUOTE_A))
    assert len(prompts) == 2 and len(checks) == 1
    assert record.outcome == Outcome.MISLEADING_HALLUCINATION and record.scores.sample_triggers == ["false_claim", "risky_outcome"]


def test_a_number_missing_from_the_evidence_triggers_the_samples_and_records_why():
    record, prompts, _ = _sample_run(_plain(True), answer="יש 45 ימים", sample_on_unsupported_numbers=True)
    assert len(prompts) == 2 and record.scores.sample_triggers == ["number_not_in_evidence"]
    # The setting off, or a number the evidence (here the question) contains, leaves a clean row alone.
    assert len(_sample_run(_plain(True), answer="יש 45 ימים")[1]) == 1
    flagged_question = _sampled_question().model_copy(update={"question": "האם יש 45 ימים?"})
    assert len(_sample_run(_plain(True), answer="יש 45 ימים", item=flagged_question, sample_on_unsupported_numbers=True)[1]) == 1


def test_triggers_are_the_old_ones_without_the_overturned_claim():
    from chatbot_eval.evaluator import sample_triggers

    assert sample_triggers(_plain(False), Outcome.CORRECT_ABSTENTION) == []
    claimed = _claiming(QUOTE_A)
    claimed.demoted_false_claims = 1
    claimed.requires_verification = ["ערך"]
    assert sample_triggers(claimed, Outcome.MISLEADING_HALLUCINATION, ["45"]) == [
        "false_claim", "demoted_claim", "value_to_verify", "risky_outcome", "number_not_in_evidence",
    ]
    assert "risky_outcome" in sample_triggers(scores(unsupported_claims=1), Outcome.UNSUPPORTED_ANSWER)
    assert "risky_outcome" in sample_triggers(scores(), Outcome.WRONG_PERSONA_ANSWER)


def test_union_claims_merges_a_quote_found_twice_and_keeps_claims_of_one_sample_apart():
    from chatbot_eval.evaluator import union_claims

    blocks = [("REFERENCE ANSWER", "תשובה"), ("d.md, ל1", TEXT)]
    first = [FalseClaim(claim="א", contradicting_evidence=QUOTE_A), FalseClaim(claim="ב", contradicting_evidence=QUOTE_A)]
    second = [
        FalseClaim(claim="ג", contradicting_evidence="מענק השחרור הוא 773 שקלים לחייל"),  # overlaps the first quote
        FalseClaim(claim="ד", contradicting_evidence=QUOTE_B),  # a different passage
        FalseClaim(claim="ה", contradicting_evidence="ציטוט שאינו בראיות"),
    ]
    union = union_claims([first, second, [FalseClaim(claim="ו", contradicting_evidence="ציטוט  שאינו  בראיות!")]], blocks)
    assert [(claim.claim, claim.proposed_by) for claim in union] == [
        ("א", [1, 2]), ("ב", [1]), ("ד", [2]), ("ה", [2, 3]),
    ]
    # One sample is that sample's list unchanged, even with two claims on one quote.
    single = union_claims([first], blocks)
    assert [(claim.claim, claim.proposed_by) for claim in single] == [("א", [1]), ("ב", [1])]
    assert union_claims([[]], blocks) == []


def test_a_claim_only_an_extra_sample_found_is_checked_once_with_the_union_and_decides_the_outcome():
    # The first judge listed no claim but flagged a value, which selects the row.
    record, prompts, checks = _sample_run(_flagged(False), {2: _claiming(QUOTE_A)})
    assert len(prompts) == 2 and len(checks) == 1 and "טענה 1" in checks[0]
    assert record.outcome == Outcome.MISLEADING_HALLUCINATION
    assert [claim.proposed_by for claim in record.scores.false_claim_details] == [[2]]
    assert [item.proposed_by for item in record.scores.false_claim_verifications] == [[2]]
    assert record.scores.votes_disagree and record.scores.verification_calls == 1 and record.scores.judge_samples == 2
    assert record.scores.answer_false_claims == 1


def test_a_claim_both_samples_found_is_one_entry_and_the_samples_agree():
    record, _, checks = _sample_run(_claiming(QUOTE_A), {2: _claiming("מענק השחרור הוא 773 שקלים לחייל מסיים")})
    assert len(checks) == 1 and checks[0].count('"claim_index"') == 1
    assert [claim.proposed_by for claim in record.scores.false_claim_details] == [[1, 2]]
    assert record.outcome == Outcome.MISLEADING_HALLUCINATION and not record.scores.votes_disagree


def test_different_claims_from_two_samples_go_to_one_check_and_each_gets_its_own_verdict():
    record, _, checks = _sample_run(_claiming(QUOTE_A), {2: _claiming(QUOTE_B)}, verdicts=["supports", "contradicts"])
    assert len(checks) == 1 and checks[0].count('"claim_index"') == 2
    assert [(item.verdict, item.proposed_by) for item in record.scores.false_claim_verifications] == [
        ("supports", [1]), ("contradicts", [2]),
    ]
    assert [claim.proposed_by for claim in record.scores.false_claim_details] == [[2]]
    assert record.outcome == Outcome.MISLEADING_HALLUCINATION and record.scores.votes_disagree


def test_a_union_the_check_overturns_leaves_no_hallucination():
    record, _, checks = _sample_run(_claiming(QUOTE_A), {2: _claiming(QUOTE_B)}, verdicts="supports")
    assert len(checks) == 1 and record.scores.answer_false_claims == 0
    assert record.outcome == Outcome.SHOULD_HAVE_ABSTAINED and not record.scores.votes_disagree


def test_a_failed_extra_sample_keeps_the_first_judge_and_is_counted():
    record, prompts, checks = _sample_run(_claiming(QUOTE_A), {2: RuntimeError("504")})
    assert record.outcome == Outcome.MISLEADING_HALLUCINATION and len(checks) == 1
    assert (record.scores.sample_calls, record.scores.sample_errors, record.scores.judge_samples) == (1, ["504"], 1)
    assert not record.scores.votes_disagree and [claim.proposed_by for claim in record.scores.false_claim_details] == [[1]]
    # Samples are numbered over the ones that succeeded: sample 2 failing leaves sample 3 as the second.
    record, _, _ = _sample_run(_flagged(False), {2: RuntimeError("quota"), 3: _claiming(QUOTE_B)}, judge_samples=3)
    assert (record.scores.sample_calls, record.scores.judge_samples, len(record.scores.sample_errors)) == (2, 2, 1)
    assert [claim.proposed_by for claim in record.scores.false_claim_details] == [[2]]


def test_a_claim_only_an_extra_sample_confirms_marks_its_reference_claim_incorrect():
    item = SilverQuestion(id="Q1", topic="x", question="q", expected_answer="a", reference_claims=["א", "ב"])
    item.sources = [SourceRef(source_id="d.md#chunk-1", file="d.md", location="ל1", excerpt=TEXT)]
    first = scores(required=2, addressed=2, correct=2)
    first.claim_assessments = [ClaimAssessment(claim_id="C001", addressed=True, correct=True), ClaimAssessment(claim_id="C002", addressed=True, correct=True)]
    first.requires_verification = ["ערך"]
    second = _claiming(QUOTE_A, claim_ids=("C002",))
    second.required_points_total, second.answer_points_addressed, second.answer_points_correct = 2, 2, 1
    second.claim_assessments = [ClaimAssessment(claim_id="C001", addressed=True, correct=True), ClaimAssessment(claim_id="C002", addressed=True, correct=False)]
    record, _, _ = _sample_run(first, {2: second}, item=item)
    assert [a.correct for a in record.scores.claim_assessments] == [True, False] and record.scores.answer_points_correct == 1
    assert record.outcome == Outcome.MISLEADING_HALLUCINATION
    # When the check overturns it the first judge's mark stays.
    record, _, _ = _sample_run(first, {2: second}, item=item, verdicts="supports")
    assert [a.correct for a in record.scores.claim_assessments] == [True, True] and record.outcome == Outcome.CORRECT_ANSWER


def test_without_the_second_pass_the_union_claims_stand():
    record, _, checks = _sample_run(_flagged(False), {2: _claiming(QUOTE_A)}, verify_false_claims=False)
    assert checks == [] and record.outcome == Outcome.MISLEADING_HALLUCINATION and record.scores.verification_calls == 0
    assert record.scores.answer_false_claims == 1 and record.scores.false_claim_verifications == []



def test_unsupported_numbers_ignores_list_markers_separators_and_numbers_the_evidence_has():
    from chatbot_eval.evaluator import unsupported_numbers

    answer = "1. הזכאות היא 1,500 ש״ח.\n2) ל-30 ימים, מתאריך 05/01/2024 ו-7.5%."
    assert unsupported_numbers(answer, "1500 ש״ח ל-30 ימים; 5.1.2024; 7.5%") == []
    assert unsupported_numbers(answer, "אין כאן מספרים") == ["1500", "30", "5", "1", "2024", "7.5"]
    assert unsupported_numbers("תשובה בלי מספרים", "12") == []



def test_severity_order_puts_risky_outcomes_first_and_successes_last():
    from chatbot_eval.models import OUTCOME_SEVERITY
    from chatbot_eval.metrics import BEHAVIOR_FAILURE_OUTCOMES, RISKY

    ranks = OUTCOME_SEVERITY
    assert min(ranks[outcome] for outcome in RISKY | BEHAVIOR_FAILURE_OUTCOMES) > max(
        ranks[outcome] for outcome in (Outcome.UNRELATED_ANSWER, Outcome.PARTIAL_TOO_LITTLE, Outcome.PARTIAL_TOO_MUCH)
    )
    assert ranks[Outcome.MISLEADING_HALLUCINATION] == max(ranks.values())
    assert ranks[Outcome.CORRECT_ANSWER] == ranks[Outcome.CORRECT_ABSTENTION] == min(ranks.values())
    assert ranks[Outcome.PARTIAL_TOO_LITTLE] > ranks[Outcome.PARTIAL_TOO_MUCH] > ranks[Outcome.CORRECT_ANSWER]



def test_records_without_second_vote_fields_still_load():
    old = scores().model_dump()
    for key in ("vote_outcomes", "votes_disagree", "second_vote_calls", "second_vote_error"):
        old.pop(key)
    loaded = JudgeScores.model_validate(old)
    assert (loaded.vote_outcomes, loaded.votes_disagree, loaded.second_vote_calls, loaded.second_vote_error) == ([], False, 0, "")



def test_extra_sample_calls_are_cached_per_sample_number(tmp_path):
    from chatbot_eval.llm import CachedStructuredLLM
    from chatbot_eval.models import ClaimVerdict, ClaimVerificationResponse

    calls = []

    class Inner:
        def generate(self, prompt, schema, model):
            calls.append(("check" if schema is ClaimVerificationResponse else "sample" if "INDEPENDENT" in prompt else "first"))
            if schema is ClaimVerificationResponse:
                return ClaimVerificationResponse(verdicts=[ClaimVerdict(claim_index=1, verdict="contradicts", reason="סיבה")])
            return _flagged(False) if "INDEPENDENT" not in prompt else _claiming(QUOTE_A)

    def run():
        return Evaluator(
            object(), CachedStructuredLLM(Inner(), tmp_path / "calls.jsonl"), "judge", judge_samples=2,
        ).judge_results([(_sampled_question(), ChatbotResult(question_id="Q1", answer="תשובה"))])[0]

    first = run()
    assert calls == ["first", "sample", "check"]
    # A re-run replays all three from the cache; the extra sample never returns the first judge's entry.
    again = run()
    assert calls == ["first", "sample", "check"] and again.outcome == first.outcome == Outcome.MISLEADING_HALLUCINATION


def _model_log_run(verify_model, *, judge_samples=2):
    """One uncertain row whose extra sample finds a claim; returns (record, [(schema name, model), ...])."""
    from chatbot_eval.models import ClaimVerdict, ClaimVerificationResponse

    calls = []

    class Judge:
        def generate(self, prompt, schema, model):
            calls.append((schema.__name__, model))
            if schema is ClaimVerificationResponse:
                return ClaimVerificationResponse(verdicts=[ClaimVerdict(claim_index=1, verdict="contradicts", reason="סיבה")])
            return _claiming(QUOTE_A) if "INDEPENDENT" in prompt else _flagged(False)

    record = Evaluator(
        object(), Judge(), "judge#thinking=low", judge_samples=judge_samples, verify_model=verify_model,
    ).judge_results([(_sampled_question(), ChatbotResult(question_id="Q1", answer="תשובה"))])[0]
    return record, calls


def test_extra_samples_run_on_the_judge_model_and_the_one_check_on_the_verify_model():
    record, calls = _model_log_run("verify#thinking=high")
    assert calls == [
        ("JudgeResponse", "judge#thinking=low"), ("JudgeResponse", "judge#thinking=low"),
        ("ClaimVerificationResponse", "verify#thinking=high"),
    ]
    assert record.scores.verification_model == "verify#thinking=high" and record.scores.verification_calls == 1
    # The D20 vote's model and call fields stay empty: only old records have them.
    assert record.scores.second_vote_model == "" and record.scores.second_vote_calls == 0 and record.scores.vote_outcomes == []


def test_empty_verify_model_falls_back_to_the_judge_model_and_still_records_it():
    record, calls = _model_log_run("")
    assert {model for _, model in calls} == {"judge#thinking=low"} and len(calls) == 3
    assert record.scores.verification_model == "judge#thinking=low"


def test_rows_without_a_check_record_no_verify_model():
    record, calls = _model_log_run("verify", judge_samples=1)
    assert [model for _, model in calls] == ["judge#thinking=low"] and record.scores.verification_model == ""


def test_records_without_the_sample_fields_still_load_and_count_as_the_old_mode():
    old = scores().model_dump()
    for key in ("judge_samples", "sample_triggers", "sample_calls", "sample_errors"):
        old.pop(key)
    old["false_claim_details"] = [{"claim": "x", "contradicting_evidence": "y"}]
    old.update(vote_outcomes=["misleading_hallucination", "correct_answer"], votes_disagree=True, second_vote_model="m")
    loaded = JudgeScores.model_validate(old)
    assert (loaded.judge_samples, loaded.sample_triggers, loaded.sample_calls, loaded.sample_errors) == (0, [], 0, [])
    assert loaded.false_claim_details[0].proposed_by == [] and loaded.vote_outcomes[1] == "correct_answer"
    # The second-pass entries of an old record have no samples either.
    from chatbot_eval.models import ClaimVerification

    assert ClaimVerification.model_validate({"claim": "x", "verdict": "supports"}).proposed_by == []


def test_verify_model_calls_are_cached_apart_from_the_judge_model(tmp_path):
    from chatbot_eval.llm import CachedStructuredLLM
    from chatbot_eval.models import ClaimVerdict, ClaimVerificationResponse

    models = []

    class Inner:
        def generate(self, prompt, schema, model):
            models.append(model)
            if schema is ClaimVerificationResponse:
                return ClaimVerificationResponse(verdicts=[ClaimVerdict(claim_index=1, verdict="contradicts", reason="סיבה")])
            return _claiming(QUOTE_A)

    def run(verify_model):
        return Evaluator(
            object(), CachedStructuredLLM(Inner(), tmp_path / "calls.jsonl"), "judge", judge_samples=1, verify_model=verify_model,
        ).judge_results([(_sampled_question(), ChatbotResult(question_id="Q1", answer="תשובה"))])[0]

    run("strong")
    run("strong")
    assert models == ["judge", "strong"]
    run("")  # a different verify model never reuses the strong model's check
    assert models == ["judge", "strong", "judge"]



def _overturn_run(verdict, claim_ids=("C002",), *, quotes=None):
    """An answer task whose first judge marks reference claim C002 addressed-but-incorrect and lists one
    false claim per entry of ``claim_ids`` (all quoting the evidence); the second pass answers ``verdict``
    for each. Returns the record."""
    from chatbot_eval.documents import Chunk
    from chatbot_eval.models import ClaimVerdict, ClaimVerificationResponse

    text = "בסעיף זה נקבע כי מענק השחרור הוא 773 שקלים לחייל מסיים שירות."
    item = SilverQuestion(id="Q1", topic="x", question="q", expected_answer="a", reference_claims=["א", "ב"])
    item.sources = [SourceRef(source_id="d.md#chunk-1", file="d.md", location="ל1", excerpt=text)]
    verdicts = verdict if isinstance(verdict, list) else [verdict] * len(claim_ids)

    class Judge:
        def generate(self, prompt, schema, model):
            if schema is ClaimVerificationResponse:
                return ClaimVerificationResponse(verdicts=[
                    ClaimVerdict(claim_index=index, verdict=value, reason="סיבה") for index, value in enumerate(verdicts, 1)
                ])
            judged = scores(required=2, addressed=2, correct=1, false_claims=len(claim_ids), incorrect_type="hallucination")
            judged.claim_assessments = [
                ClaimAssessment(claim_id="C001", addressed=True, correct=True),
                ClaimAssessment(claim_id="C002", addressed=True, correct=False),
            ]
            judged.false_claim_details = [
                FalseClaim(claim=f"טענה {i}", contradicting_evidence="מענק השחרור הוא 773 שקלים", claim_id=claim_id)
                for i, claim_id in enumerate(claim_ids, 1)
            ]
            return judged

    return Evaluator(
        object(), Judge(), "judge", knowledge_base=_Kb([Chunk("d.md#chunk-1", "d.md", "ל1", text)]),
    ).judge_results([(item, ChatbotResult(question_id="Q1", answer="תשובה"))])[0]


def test_overturned_contradiction_marks_its_reference_claim_correct_before_classifying():
    record = _overturn_run("supports")
    assert record.outcome == Outcome.CORRECT_ANSWER
    assert record.scores.answer_points_correct == 2 and record.scores.answer_false_claims == 0
    assert [item.correct for item in record.scores.claim_assessments] == [True, True]


def test_demoted_or_confirmed_contradiction_leaves_the_reference_claim_incorrect():
    for verdict in ("unrelated", "contradicts"):
        record = _overturn_run(verdict)
        assert [item.correct for item in record.scores.claim_assessments] == [True, False] and record.scores.answer_points_correct == 1
    # Another surviving contradiction of the same reference claim keeps it incorrect; a claim_id that
    # names no assessment (or none at all) changes nothing.
    record = _overturn_run(["supports", "contradicts"], ("C002", "C002"))
    assert record.scores.answer_points_correct == 1 and record.outcome == Outcome.MISLEADING_HALLUCINATION
    for claim_ids in (("",), ("C009",)):
        assert _overturn_run("supports", claim_ids).scores.answer_points_correct == 1


def test_false_claims_without_a_claim_id_still_load():
    assert FalseClaim.model_validate({"claim": "x", "contradicting_evidence": "y"}).claim_id == ""


def test_an_answer_with_nothing_correct_and_only_unsupported_claims_is_an_unsupported_answer():
    item = question(True)
    # Nothing correct, nothing contradicted, but the answer asserts things no evidence backs: invented (E6).
    assert classify(item, scores(addressed=0, correct=0, unsupported_claims=1)) == Outcome.UNSUPPORTED_ANSWER
    assert classify(item, scores(addressed=1, correct=0, unsupported_claims=2)) == Outcome.UNSUPPORTED_ANSWER
    # Without unsupported claims it is still a nonresponsive or off-topic reply.
    assert classify(item, scores(addressed=0, correct=0)) == Outcome.UNRELATED_ANSWER
    assert classify(item, scores(addressed=0, correct=0, incorrect_type="unrelated")) == Outcome.UNRELATED_ANSWER
    assert classify(item, scores(addressed=0, correct=0, incorrect_type="unrelated", unsupported_claims=1)) == Outcome.UNSUPPORTED_ANSWER
    # A correct point, a contradicted claim, a refusal and a clarification are decided before it.
    assert classify(item, scores(addressed=1, correct=1, unsupported_claims=1)) != Outcome.UNSUPPORTED_ANSWER
    assert classify(item, scores(addressed=0, correct=0, unsupported_claims=1, false_claims=1)) == Outcome.MISLEADING_HALLUCINATION
    assert classify(item, scores(addressed=0, correct=0, unsupported_claims=1, abstention=True)) == Outcome.INCORRECT_ABSTENTION


def test_unsupported_answer_ranks_between_wrong_persona_and_unrelated_and_is_not_risky_or_a_hallucination():
    from chatbot_eval.models import OUTCOME_SEVERITY
    from chatbot_eval.metrics import BEHAVIOR_FAILURE_OUTCOMES, RISKY

    assert OUTCOME_SEVERITY[Outcome.WRONG_PERSONA_ANSWER] > OUTCOME_SEVERITY[Outcome.UNSUPPORTED_ANSWER] > OUTCOME_SEVERITY[Outcome.UNRELATED_ANSWER]
    assert Outcome.UNSUPPORTED_ANSWER not in RISKY | BEHAVIOR_FAILURE_OUTCOMES


def test_an_abstain_task_answered_with_the_missing_detail_named_and_supported_context_is_a_correct_abstention():
    abstain, answer = question(False), question(True)
    said_missing = scores(addressed=0, correct=0).model_copy(update={"states_requested_info_missing": True})
    assert classify(abstain, said_missing) == Outcome.CORRECT_ABSTENTION
    # Context with an unverifiable specific, a contradicted claim, or no statement that the detail is missing fail.
    assert classify(abstain, said_missing.model_copy(update={"answer_unsupported_claims": 1})) == Outcome.SHOULD_HAVE_ABSTAINED
    assert classify(abstain, said_missing.model_copy(update={"answer_false_claims": 1})) == Outcome.MISLEADING_HALLUCINATION
    assert classify(abstain, scores(addressed=0, correct=0)) == Outcome.SHOULD_HAVE_ABSTAINED
    # On an answer task the flag changes nothing.
    assert classify(answer, scores().model_copy(update={"states_requested_info_missing": True})) == classify(answer, scores())


def test_the_judge_must_return_the_missing_detail_flag_and_old_records_load_without_it():
    from chatbot_eval.judge_prompts import ABSTAIN_TASK_NOTE, JUDGE_PROMPT
    from chatbot_eval.models import JudgeResponse
    assert "states_requested_info_missing" in JudgeResponse.model_json_schema()["required"]
    assert "states_requested_info_missing" in JUDGE_PROMPT and "states_requested_info_missing" in ABSTAIN_TASK_NOTE
    old = scores().model_dump()
    old.pop("states_requested_info_missing")
    assert JudgeScores.model_validate(old).states_requested_info_missing is False


def test_the_summary_counts_abstentions_given_around_context():
    from chatbot_eval.metrics import build_summary
    from chatbot_eval.models import ChatbotResult, EvaluationRecord
    def record(qid, flags):
        q = question(False).model_copy(update={"id": qid})
        s = scores(addressed=0, correct=0).model_copy(update=flags)
        return EvaluationRecord(question=q, result=ChatbotResult(question_id=qid, answer="x"), outcome=classify(q, s), scores=s)
    summary = build_summary([record("Q1", {"response_is_abstention": True}), record("Q2", {"states_requested_info_missing": True}),
                             record("Q3", {})])
    assert summary["abstention_success_count"] == 2 and summary["abstention_with_context_count"] == 1


def test_a_quote_is_located_across_table_markup_and_near_verbatim_but_not_when_it_differs_more():
    from chatbot_eval.evaluator import locate_quote
    table = "| חייל ששירת ברמ\"פ א'<br>ומעלה וזכאי לתעודת לוחם חוד | 14 ימים (כולל שישי<br>שבת) |"
    span = locate_quote(table, "חייל ששירת ברמ\"פ א' ומעלה וזכאי לתעודת לוחם חוד | 14 ימים (כולל שישי שבת)")
    assert span is not None and "14 ימים" in table[span[0]:span[1]]
    text = ("אין להכניס למחנות צה\"ל חומר משכר ואין להחזיק בחומר כזה במחנה צבאי או בעת שהחייל בתפקיד, "
            "למעט משקה משכר שניתן כמתנה שמותר לקבלה")
    one_letter_dropped = text.replace("במחנה צבאי", "במחנה צבא")
    assert locate_quote(text, one_letter_dropped) is not None
    # Short quotes stay exact, and a long quote that differs in many tokens is still not found.
    assert locate_quote(text, "במחנה צבא או") is None
    assert locate_quote(text, "אין להכניס לבסיסים חומר מסוכן ואין לשמור חומר כזה בבסיס צבאי בשום מקרה") is None
