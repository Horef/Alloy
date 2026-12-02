"""Tests for evaluator: the classify outcome matrix, fixed-claim recounting, and Evaluator runs."""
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
    from chatbot_eval.response_errors import SUMMARY_GENERATION_FAILURE
    adapter = object()
    evaluator = Evaluator(adapter, object(), "judge")
    item = question()
    for answer in ("   ", SUMMARY_GENERATION_FAILURE):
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


def _vote_run(mode, first, second=None, *, verify=False, answer="תשובה", **options):
    """An unanswerable-task row judged by a fake judge that returns ``first`` for the first vote and
    ``second`` for the independent vote. Returns (record, prompts of judge calls)."""
    prompts = []

    class Judge:
        def generate(self, prompt, schema, model):
            prompts.append(prompt)
            if "INDEPENDENT ASSESSMENT" in prompt:
                if isinstance(second, Exception):
                    raise second
                return second.model_copy(deep=True)
            return first.model_copy(deep=True)

    record = Evaluator(
        object(), Judge(), "judge", second_vote=mode, verify_false_claims=verify, **options,
    ).judge_results([(question(False), ChatbotResult(question_id="Q1", answer=answer))])[0]
    return record, prompts


def _flagged(abstention):
    judged = scores(required=0, addressed=0, correct=0, abstention=abstention)
    judged.requires_verification = ["סכום 773"]
    return judged


def _plain(abstention):
    return scores(required=0, addressed=0, correct=0, abstention=abstention)


def test_second_vote_runs_only_for_uncertain_rows_with_a_different_prompt():
    record, prompts = _vote_run("harsher", _flagged(False), _plain(True))
    assert len(prompts) == 2 and prompts[1].startswith(prompts[0]) and prompts[1] != prompts[0]
    assert record.scores.second_vote_calls == 1
    # Neither a clean correct row nor a plain behavior failure qualifies.
    for clean in (_plain(True), _plain(False)):
        record, prompts = _vote_run("harsher", clean, _flagged(True))
        assert len(prompts) == 1 and record.scores.second_vote_calls == 0 and record.scores.vote_outcomes == []
    # A hallucination qualifies, and so does an unrelated answer.
    hallucination = _plain(False)
    hallucination.answer_false_claims = 1
    hallucination.false_claim_details = [FalseClaim(claim="טענה", contradicting_evidence="ציטוט")]
    assert len(_vote_run("lenient", hallucination, _plain(True))[1]) == 2
    answer = SilverQuestion(id="Q1", topic="x", question="q", expected_answer="a", reference_claims=["a"])
    unrelated = scores(required=1, addressed=0, correct=0, incorrect_type="unrelated")
    unrelated.claim_assessments = [ClaimAssessment(claim_id="C001", addressed=False, correct=False)]
    prompts = []

    class Judge:
        def generate(self, prompt, schema, model):
            prompts.append(prompt)
            return unrelated.model_copy(deep=True)

    Evaluator(object(), Judge(), "judge", second_vote="lenient").judge_results(
        [(answer, ChatbotResult(question_id="Q1", answer="תשובה"))],
    )
    assert len(prompts) == 2


def test_harsher_skips_the_vote_for_rows_already_judged_hallucination():
    hallucination = _plain(False)
    hallucination.answer_false_claims = 1
    hallucination.false_claim_details = [FalseClaim(claim="טענה", contradicting_evidence="ציטוט")]
    record, prompts = _vote_run("harsher", hallucination, _plain(True))
    assert len(prompts) == 1 and record.outcome == Outcome.MISLEADING_HALLUCINATION and record.scores.vote_outcomes == []
    # A lenient vote can still lower it, so it runs there.
    assert len(_vote_run("lenient", hallucination, _plain(True))[1]) == 2


def test_unsupported_numbers_ignores_list_markers_separators_and_numbers_the_evidence_has():
    from chatbot_eval.evaluator import unsupported_numbers

    answer = "1. הזכאות היא 1,500 ש״ח.\n2) ל-30 ימים, מתאריך 05/01/2024 ו-7.5%."
    assert unsupported_numbers(answer, "1500 ש״ח ל-30 ימים; 5.1.2024; 7.5%") == []
    assert unsupported_numbers(answer, "אין כאן מספרים") == ["1500", "30", "5", "1", "2024", "7.5"]
    assert unsupported_numbers("תשובה בלי מספרים", "12") == []


def test_a_number_missing_from_the_evidence_triggers_the_vote_and_records_why():
    record, prompts = _vote_run("harsher", _plain(True), _plain(False), answer="יש 45 ימים", vote_on_unsupported_numbers=True)
    assert len(prompts) == 2 and record.scores.second_vote_triggers == ["number_not_in_evidence"]
    assert record.outcome == Outcome.SHOULD_HAVE_ABSTAINED
    # The setting off, or a number the evidence (here the question) contains, leaves a clean row alone.
    assert len(_vote_run("harsher", _plain(True), _plain(False), answer="יש 45 ימים")[1]) == 1
    flagged_question = question(False).model_copy(update={"question": "האם יש 45 ימים?"})
    judge_calls = []

    class Judge:
        def generate(self, prompt, schema, model):
            judge_calls.append(prompt)
            return _plain(True)

    Evaluator(object(), Judge(), "judge", second_vote="harsher", vote_on_unsupported_numbers=True).judge_results(
        [(flagged_question, ChatbotResult(question_id="Q1", answer="יש 45 ימים"))],
    )
    assert len(judge_calls) == 1


def test_triggers_are_recorded_for_judge_flags_too():
    record, _ = _vote_run("harsher", _flagged(False), _plain(True))
    assert record.scores.second_vote_triggers == ["value_to_verify"]


def test_second_vote_modes_keep_the_more_or_less_severe_outcome_and_flag_disagreement():
    harsher, _ = _vote_run("harsher", _flagged(False), _plain(True))
    assert harsher.outcome == Outcome.SHOULD_HAVE_ABSTAINED
    assert harsher.scores.votes_disagree and harsher.scores.vote_outcomes == ["should_have_abstained", "correct_abstention"]
    lenient, _ = _vote_run("lenient", _flagged(False), _plain(True))
    assert lenient.outcome == Outcome.CORRECT_ABSTENTION
    assert lenient.scores.votes_disagree and lenient.scores.vote_outcomes == ["should_have_abstained", "correct_abstention"]
    # The second vote can be the harsher one.
    harsher, _ = _vote_run("harsher", _flagged(True), _plain(False))
    assert harsher.outcome == Outcome.SHOULD_HAVE_ABSTAINED and harsher.scores.vote_outcomes == ["correct_abstention", "should_have_abstained"]
    lenient, _ = _vote_run("lenient", _flagged(True), _plain(False))
    assert lenient.outcome == Outcome.CORRECT_ABSTENTION
    # Agreement is recorded without a disagreement flag; off makes no second call.
    agreed, _ = _vote_run("harsher", _flagged(True), _plain(True))
    assert agreed.scores.vote_outcomes == ["correct_abstention"] * 2 and not agreed.scores.votes_disagree
    off, prompts = _vote_run("off", _flagged(False), _plain(True))
    assert len(prompts) == 1 and off.outcome == Outcome.SHOULD_HAVE_ABSTAINED and off.scores.vote_outcomes == []


def test_second_vote_keeps_both_votes_false_claim_details_whichever_is_chosen():
    claim = FalseClaim(claim="הטענה", contradicting_evidence="ציטוט", explanation="סותר")
    flagged = _plain(False)
    flagged.false_claim_details, flagged.answer_false_claims = [claim], 1
    for mode, chosen_outcome in (("harsher", Outcome.MISLEADING_HALLUCINATION), ("lenient", Outcome.SHOULD_HAVE_ABSTAINED)):
        record, _ = _vote_run(mode, _flagged(False), flagged)
        assert record.outcome == chosen_outcome
        first, second = record.scores.votes
        assert (first.outcome, second.outcome) == ("should_have_abstained", "misleading_hallucination")
        assert first.false_claim_details == [] and first.answer_false_claims == 0
        assert [item.claim for item in second.false_claim_details] == ["הטענה"] and second.answer_false_claims == 1
    plain, _ = _vote_run("harsher", _plain(False))
    assert plain.scores.votes == []


def test_second_vote_failure_keeps_the_first_vote_and_is_recorded():
    record, _ = _vote_run("harsher", _flagged(False), RuntimeError("quota"))
    assert record.outcome == Outcome.SHOULD_HAVE_ABSTAINED
    assert record.scores.second_vote_error == "quota" and record.scores.second_vote_calls == 1
    assert record.scores.vote_outcomes == [] and not record.scores.votes_disagree


def test_second_vote_verification_calls_are_summed_over_both_votes():
    from chatbot_eval.documents import Chunk
    from chatbot_eval.models import ClaimVerdict, ClaimVerificationResponse
    from chatbot_eval.retrieval import PassageLookup

    chunk = Chunk("d.md#chunk-1", "d.md", "ל1", "בסעיף זה נקבע כי מענק השחרור הוא 773 שקלים לחייל מסיים שירות.")
    item = question(False)
    item.sources = [SourceRef(source_id="d.md#chunk-1", file="d.md", location="ל1", excerpt=chunk.text)]

    class Judge:
        def generate(self, prompt, schema, model):
            if schema is ClaimVerificationResponse:
                return ClaimVerificationResponse(verdicts=[ClaimVerdict(claim_index=1, verdict="contradicts", reason="סיבה")])
            judged = scores(required=0, addressed=0, correct=0, abstention="INDEPENDENT" in prompt, false_claims=1, incorrect_type="hallucination")
            judged.false_claim_details = [FalseClaim(claim="טענה", contradicting_evidence="מענק השחרור הוא 773 שקלים")]
            return judged

    record = Evaluator(object(), Judge(), "judge", knowledge_base=PassageLookup([chunk]), second_vote="lenient").judge_results(
        [(item, ChatbotResult(question_id="Q1", answer="תשובה"))],
    )[0]
    assert record.outcome == Outcome.MISLEADING_HALLUCINATION and record.scores.verification_calls == 2
    assert record.scores.second_vote_calls == 1 and not record.scores.votes_disagree


def test_severity_order_puts_risky_outcomes_first_and_successes_last():
    from chatbot_eval.models import OUTCOME_SEVERITY
    from chatbot_eval.report import BEHAVIOR_FAILURE_OUTCOMES, RISKY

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


def test_second_vote_calls_are_cached_per_vote_index(tmp_path):
    from chatbot_eval.llm import CachedStructuredLLM

    calls = []

    class Inner:
        def generate(self, prompt, schema, model):
            calls.append("INDEPENDENT ASSESSMENT" in prompt)
            return _flagged(False) if len(calls) == 1 else _plain(True)

    def run():
        return Evaluator(
            object(), CachedStructuredLLM(Inner(), tmp_path / "calls.jsonl"), "judge", second_vote="harsher", verify_false_claims=False,
        ).judge_results([(question(False), ChatbotResult(question_id="Q1", answer="תשובה"))])[0]

    first = run()
    assert calls == [False, True]
    # A re-run replays both votes from the cache; the second vote never returns the first vote's entry.
    again = run()
    assert calls == [False, True] and again.scores.vote_outcomes == first.scores.vote_outcomes == ["should_have_abstained", "correct_abstention"]


def _model_log_run(verify_model, *, with_verification=False):
    """One uncertain row judged with a second vote; returns (record, [(schema name, model), ...])."""
    from chatbot_eval.documents import Chunk
    from chatbot_eval.models import ClaimVerdict, ClaimVerificationResponse
    from chatbot_eval.retrieval import PassageLookup

    text = "בסעיף זה נקבע כי מענק השחרור הוא 773 שקלים לחייל מסיים שירות."
    chunk = Chunk("d.md#chunk-1", "d.md", "ל1", text)
    item = question(False)
    item.sources = [SourceRef(source_id="d.md#chunk-1", file="d.md", location="ל1", excerpt=text)]
    calls = []

    class Judge:
        def generate(self, prompt, schema, model):
            calls.append((schema.__name__, model))
            if schema is ClaimVerificationResponse:
                return ClaimVerificationResponse(verdicts=[ClaimVerdict(claim_index=1, verdict="contradicts", reason="סיבה")])
            if with_verification:
                judged = scores(required=0, addressed=0, correct=0, false_claims=1, incorrect_type="hallucination")
                judged.false_claim_details = [FalseClaim(claim="טענה", contradicting_evidence="מענק השחרור הוא 773 שקלים")]
                return judged
            return _flagged(False)

    record = Evaluator(
        object(), Judge(), "judge#thinking=low", knowledge_base=PassageLookup([chunk]), second_vote="lenient",
        verify_false_claims=with_verification, verify_model=verify_model,
    ).judge_results([(item, ChatbotResult(question_id="Q1", answer="תשובה"))])[0]
    return record, calls


def test_verify_model_makes_the_second_pass_and_the_second_vote_and_is_recorded():
    record, calls = _model_log_run("verify#thinking=high", with_verification=True)
    # First vote on the judge model, then its contradiction check, the second vote and its check on the verify model.
    assert calls == [
        ("JudgeResponse", "judge#thinking=low"), ("ClaimVerificationResponse", "verify#thinking=high"),
        ("JudgeResponse", "verify#thinking=high"), ("ClaimVerificationResponse", "verify#thinking=high"),
    ]
    assert record.scores.verification_model == record.scores.second_vote_model == "verify#thinking=high"
    assert record.scores.verification_calls == 2 and record.scores.second_vote_calls == 1


def test_empty_verify_model_falls_back_to_the_judge_model_and_still_records_it():
    record, calls = _model_log_run("", with_verification=True)
    assert {model for _, model in calls} == {"judge#thinking=low"} and len(calls) == 4
    assert record.scores.verification_model == record.scores.second_vote_model == "judge#thinking=low"


def test_rows_without_a_check_record_no_verify_model():
    record, calls = _model_log_run("verify", with_verification=False)
    assert [model for _, model in calls] == ["judge#thinking=low", "verify"]
    assert record.scores.verification_model == "" and record.scores.second_vote_model == "verify"


def test_failed_second_vote_still_records_the_model_that_was_asked():
    class Judge:
        def generate(self, prompt, schema, model):
            if "INDEPENDENT ASSESSMENT" in prompt:
                raise RuntimeError("quota")
            return _flagged(False)

    record = Evaluator(object(), Judge(), "judge", second_vote="harsher", verify_model="verify").judge_results(
        [(question(False), ChatbotResult(question_id="Q1", answer="תשובה"))],
    )[0]
    assert record.scores.second_vote_error == "quota" and record.scores.second_vote_model == "verify"


def test_records_without_verify_model_fields_still_load():
    old = scores().model_dump()
    old.pop("verification_model"), old.pop("second_vote_model")
    loaded = JudgeScores.model_validate(old)
    assert (loaded.verification_model, loaded.second_vote_model) == ("", "")


def test_verify_model_calls_are_cached_apart_from_the_judge_model(tmp_path):
    from chatbot_eval.llm import CachedStructuredLLM

    models = []

    class Inner:
        def generate(self, prompt, schema, model):
            models.append(model)
            return _flagged(False)

    def run(verify_model):
        return Evaluator(
            object(), CachedStructuredLLM(Inner(), tmp_path / "calls.jsonl"), "judge", second_vote="harsher",
            verify_false_claims=False, verify_model=verify_model,
        ).judge_results([(question(False), ChatbotResult(question_id="Q1", answer="תשובה"))])[0]

    run("strong")
    run("strong")
    assert models == ["judge", "strong"]
    run("")  # a different verify model never reuses the strong model's second vote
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
    from chatbot_eval.report import BEHAVIOR_FAILURE_OUTCOMES, RISKY

    assert OUTCOME_SEVERITY[Outcome.WRONG_PERSONA_ANSWER] > OUTCOME_SEVERITY[Outcome.UNSUPPORTED_ANSWER] > OUTCOME_SEVERITY[Outcome.UNRELATED_ANSWER]
    assert Outcome.UNSUPPORTED_ANSWER not in RISKY | BEHAVIOR_FAILURE_OUTCOMES


def test_an_unsupported_answer_is_a_second_vote_trigger():
    from chatbot_eval.evaluator import second_vote_triggers

    assert "risky_outcome" in second_vote_triggers(scores(unsupported_claims=1), Outcome.UNSUPPORTED_ANSWER)
