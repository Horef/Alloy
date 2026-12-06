"""Tests of personal question building: verdict sides decided in code, clarify, rejections, round trips."""
import csv
import datetime as dt

from chatbot_eval.rules import AnyOf, ProfileRule, RulePredicate
from chatbot_eval.rule_conflicts import evaluate_rule
from chatbot_eval.documents import Chunk
from chatbot_eval.io import read_questions, write_questions
from chatbot_eval.models import ExpectedBehavior, QuestionForm, QuestionType
from chatbot_eval.personal_questions import BasicDraft, PersonalDraft, build_personal_questions, build_prompt, draft_error, own_reason
from chatbot_eval.personas import synthesize_personas
from chatbot_eval.profiles import ProfileSchema
from chatbot_eval.review import write_review_file
from chatbot_eval.wording import DEFAULT_WORDING
from chatbot_eval.validation import validate_question_set

AS_OF = dt.date(2026, 10, 27)
CHUNK = Chunk("a.md#chunk-1", "a.md", "document", "חייל בגיל 21 ומעלה זכאי למענק.")
SCHEMA = ProfileSchema.model_validate({
    "fields": [
        {"key": "name", "label": "שם פרטי", "type": "text", "sensitivity": "identifier", "use": "identifier_only"},
        {"key": "kind", "label": "סוג שירות", "type": "enum", "values": ["חובה", "קבע"]},
        {"key": "birth", "label": "תאריך לידה", "type": "date", "date_format": "%d/%m/%Y"},
    ],
    "derived": [{"key": "age", "label": "גיל", "source": "birth", "derivation": "years_since"}],
})
RULE = ProfileRule(
    id="R-1", source_id=CHUNK.id, file="a.md", location="document", consequence="זכאי למענק",
    quote="חייל בגיל 21 ומעלה זכאי למענק", when=[RulePredicate(key="age", op="gte", values=["21"])], exclusive=True,
)
DRAFT = PersonalDraft(
    question="האם מגיע לי מענק?", answer_if_applies="כן, מגיע לך מענק.", claims_if_applies=["מגיע מענק"],
    answer_if_not="לא, המענק אינו חל עליך.", claims_if_not=["המענק אינו חל"],
    general_rule_claim="מענק מגיע לחייל בגיל 21 ומעלה", clarify_decision="אם מגיע לך מענק",
)


class FakeLLM:
    def __init__(self, draft=DRAFT, basic="מתי נולדתי?"):
        self.draft, self.basic, self.calls = draft, basic, []

    def generate(self, prompt, schema, model):
        self.calls.append(schema.__name__)
        return self.draft if schema is PersonalDraft else BasicDraft(question=self.basic)


def _build(llm, rule=RULE, schema=SCHEMA, **kwargs):
    base, _ = synthesize_personas(schema, AS_OF, seed=1)
    return build_personal_questions([rule], [CHUNK], schema, llm, "m", AS_OF, base, seed=1, **kwargs)


def test_each_persona_gets_the_side_its_profile_decides_and_a_missing_field_gets_clarify():
    llm = FakeLLM()
    result = _build(llm, personas_per_rule=8)
    assert llm.calls == ["PersonalDraft"]  # one call per rule, however many personas
    personas = {persona.id: persona for persona in result.personas}
    for question in result.questions:
        assert question.question_type == QuestionType.PERSONAL_INTEGRATION
        persona = personas[question.persona_id]
        verdict = evaluate_rule(SCHEMA, RULE, persona.profile, AS_OF)
        assert question.profile_keys == ["birth"] and question.user_info == persona.user_info
        assert question.supporting_quotes[0].quote == RULE.quote and question.sources[0].source_id == CHUNK.id
        if verdict is None:
            assert question.expected_behavior == ExpectedBehavior.CLARIFY
            assert question.question_form == QuestionForm.AMBIGUOUS and question.reference_claims == []
            assert question.expected_answer == "כדי לקבוע אם מגיע לך מענק אני צריך לדעת: תאריך לידה." and "תאריך לידה" not in question.user_info
        else:
            assert question.expected_behavior == ExpectedBehavior.ANSWER
            if verdict:
                assert question.expected_answer == DRAFT.answer_if_applies
            else:  # the reply names this persona's own value first (D61), then the draft's wording
                assert question.expected_answer == f"{own_reason(SCHEMA, RULE, persona, AS_OF)} {DRAFT.answer_if_not}"
                assert question.expected_answer.startswith("הכלל אינו חל עליך: גיל שלך: ")
            assert question.reference_claims[-1] == DRAFT.general_rule_claim
    assert {"applies", "does_not_apply", "missing_field"} <= set(result.diagnostics["questions_by_side"])
    assert len({q.id for q in result.questions}) == len(result.questions)
    validate_question_set(result.questions)


def test_a_rule_that_is_not_exclusive_never_gets_a_does_not_apply_answer():
    # The pilot's gender rule: "all men and women in role X" read as gender = male; a woman may still be covered.
    schema = ProfileSchema.model_validate({"fields": [
        {"key": "sex", "label": "מין", "type": "enum", "values": ["זכר", "נקבה"]},
        {"key": "kind", "label": "סוג שירות", "type": "enum", "values": ["חובה", "קבע"]},
    ]})
    rule = RULE.model_copy(update={
        "exclusive": False, "when": [RulePredicate(key="sex", op="eq", values=["זכר"]), RulePredicate(key="kind", op="eq", values=["חובה"])],
    })
    draft = DRAFT.model_copy(update={"answer_if_not": "", "claims_if_not": []})
    llm = FakeLLM(draft)
    result = _build(llm, rule=rule, schema=schema, personas_per_rule=8)
    assert "does_not_apply" not in result.diagnostics["questions_by_side"] and result.questions
    assert {q.expected_behavior for q in result.questions} <= {ExpectedBehavior.ANSWER, ExpectedBehavior.CLARIFY}
    assert all("נקבה" not in q.user_info for q in result.questions)
    assert "answer_if_not" in build_prompt(schema, rule, CHUNK) and "leave empty" in build_prompt(schema, rule, CHUNK)
    assert "does NOT meet" in build_prompt(schema, rule.model_copy(update={"exclusive": True}), CHUNK)
    # a non-exclusive draft may leave the "not" side blank; an exclusive one may not
    assert draft_error(draft, schema, rule) is None
    assert draft_error(draft, schema, rule.model_copy(update={"exclusive": True})) == "blank_answer"


def test_the_clarification_asks_for_exactly_the_missing_fields():
    schema = ProfileSchema.model_validate({"fields": [
        {"key": "sex", "label": "מין", "type": "enum", "values": ["זכר", "נקבה"]},
        {"key": "kind", "label": "סוג שירות", "type": "enum", "values": ["חובה", "קבע"]},
        {"key": "lone", "label": "חייל בודד", "type": "bool"},
    ]})
    rule = RULE.model_copy(update={"when": [
        RulePredicate(key="sex", op="eq", values=["זכר"]), RulePredicate(key="kind", op="eq", values=["חובה"]),
        RulePredicate(key="lone", op="eq", values=["true"]),
    ]})
    result = _build(FakeLLM(), rule=rule, schema=schema, personas_per_rule=8)
    asked = {q.expected_answer for q in result.questions if q.expected_behavior == ExpectedBehavior.CLARIFY}
    assert asked == {
        "כדי לקבוע אם מגיע לך מענק אני צריך לדעת: מין.", "כדי לקבוע אם מגיע לך מענק אני צריך לדעת: סוג שירות.",
        "כדי לקבוע אם מגיע לך מענק אני צריך לדעת: חייל בודד.",
    }
    for question in result.questions:
        if question.expected_behavior == ExpectedBehavior.CLARIFY:
            label = question.expected_answer.split(": ")[1].rstrip(".")
            assert label not in question.user_info  # it asks for a field the profile really lacks


def test_a_non_exclusive_rule_gets_one_clarification_and_none_when_its_consequence_is_general():
    rule = RULE.model_copy(update={"exclusive": False, "when": [
        RulePredicate(key="age", op="gte", values=["21"]), RulePredicate(key="kind", op="eq", values=["קבע"]),
    ]})
    clarifies = lambda result: [q for q in result.questions if q.expected_behavior == ExpectedBehavior.CLARIFY]
    needs = _build(FakeLLM(DRAFT.model_copy(update={"answer_if_not": "", "claims_if_not": []})), rule=rule, personas_per_rule=8)
    assert len(clarifies(needs)) == 1  # not one per condition
    general = _build(
        FakeLLM(DRAFT.model_copy(update={"answer_if_not": "", "claims_if_not": [], "depends_on_profile": False})),
        rule=rule, personas_per_rule=8,
    )
    assert clarifies(general) == [] and general.questions
    assert general.diagnostics["rejected"]["clarify_skipped_generic_consequence"] == 1
    exclusive = _build(FakeLLM(DRAFT.model_copy(update={"depends_on_profile": False})), rule=rule.model_copy(update={"exclusive": True}), personas_per_rule=8)
    assert len(clarifies(exclusive)) == 2  # for an exclusive rule the answer always depends on the profile


def test_a_question_that_restates_a_condition_or_lacks_claims_is_rejected():
    restating = _build(FakeLLM(DRAFT.model_copy(update={"question": "אני בן 21, האם מגיע לי מענק?"})))
    assert restating.questions == [] and restating.diagnostics["rejected"] == {"question_restates_condition": 1}
    no_claims = _build(FakeLLM(DRAFT.model_copy(update={"claims_if_not": []})))
    assert no_claims.diagnostics["rejected"] == {"missing_claims": 1}


RESTATING = DRAFT.model_copy(update={"question": "אני בן 21, האם מגיע לי מענק?"})


class RestateRedrafting(FakeLLM):
    """The first draft restates the age; the redraft (its prompt carries the restate note) does not."""

    def __init__(self, second=DRAFT, first=RESTATING):
        super().__init__(first)
        self.second, self.prompts = second, []

    def generate(self, prompt, schema, model):
        self.prompts.append(prompt)
        if schema is PersonalDraft and "its question stated" in prompt:
            return self.second
        return super().generate(prompt, schema, model)


def test_a_question_that_restates_a_condition_is_redrafted_once_with_a_note_naming_the_value():
    """D109. Round 9 corpus A: a rule lost its 2 questions because the draft named a value the persona's profile must carry."""
    llm = RestateRedrafting()
    result = _build(llm, personas_per_rule=4)
    assert result.questions and all("21" not in q.question for q in result.questions)
    assert sum("its question stated" in prompt for prompt in llm.prompts) == 1 and '"21"' in llm.prompts[-1]
    assert result.diagnostics["llm_calls"]["personal_redraft"] == 1
    assert result.diagnostics["question_restates_condition"] == {"redrafted": 1, "rejected_after_redraft": 0}
    assert "question_restates_condition" not in result.diagnostics["rejected"]
    assert result.diagnostics["question_context"]["redrafted"] == 0  # a separate count from the absent-context redraft (D106)


def test_a_second_draft_that_still_restates_a_condition_is_rejected_after_the_one_redraft():
    llm = RestateRedrafting(second=RESTATING)
    result = _build(llm, personas_per_rule=4)
    assert result.questions == [] and result.diagnostics["rejected"] == {"question_restates_condition": 1}
    assert result.diagnostics["question_restates_condition"] == {"redrafted": 1, "rejected_after_redraft": 1}
    assert sum("its question stated" in prompt for prompt in llm.prompts) == 1  # once, not until it works


def test_only_a_restating_draft_is_redrafted_and_a_failed_redraft_call_keeps_the_rejection():
    clean = RestateRedrafting(first=DRAFT)
    assert _build(clean).diagnostics["llm_calls"]["personal_redraft"] == 0
    broken = RestateRedrafting(first=RESTATING.model_copy(update={"claims_if_not": []}))
    result = _build(broken)
    assert result.diagnostics["llm_calls"]["personal_redraft"] == 0 and result.diagnostics["rejected"] == {"missing_claims": 1}

    class RedraftFails(RestateRedrafting):
        def generate(self, prompt, schema, model):
            if "its question stated" in prompt:
                raise RuntimeError("boom")
            return super().generate(prompt, schema, model)

    failed = _build(RedraftFails())
    assert failed.questions == [] and failed.diagnostics["rejected"] == {"question_restates_condition": 1}


def test_a_draft_with_absent_context_and_a_restated_value_gets_both_notes_in_one_call():
    both = NAMING.model_copy(update={"question": "אני בן 21, האם מגיע לי מענק לקניות ברשת אלפא?"})

    class Both(Redrafting):
        def generate(self, prompt, schema, model):
            self.prompts.append(prompt)
            if schema is PersonalDraft and "NOTE ON A PREVIOUS ATTEMPT" in prompt:
                assert "its question used" in prompt and "its question stated" in prompt  # both notes, the context one first
                return self.second
            return FakeLLM.generate(self, prompt, schema, model)

    llm = Both(first=both)
    result = _context(llm)
    assert result.questions and result.diagnostics["llm_calls"]["personal_redraft"] == 1
    assert result.diagnostics["question_context"]["redrafted"] == 1
    assert result.diagnostics["question_restates_condition"]["redrafted"] == 1


LONG_RULE = RULE.model_copy(update={"consequence": "מקבלים טיפול שיניים מלא במרפאה הכללית ולא במרפאת היחידה במהלך השירות"})
OUTCOME_DECISION = "אם אתה מקבל טיפול שיניים מלא במרפאה הכללית ולא במרפאת היחידה"


def _clarifies(result):
    return [q for q in result.questions if q.expected_behavior == ExpectedBehavior.CLARIFY]


def test_a_clarification_decision_that_copies_the_rules_outcome_is_dropped_and_counted():
    """D110. Round 9 corpus A: a clarification whose decision phrase was the rule's own consequence handed the answer over."""
    draft = DRAFT.model_copy(update={"clarify_decision": OUTCOME_DECISION})
    kept = _build(FakeLLM(draft), rule=LONG_RULE, personas_per_rule=8)
    assert all(OUTCOME_DECISION in q.expected_answer for q in _clarifies(kept)) and _clarifies(kept)  # off by default in the function
    dropped = _build(FakeLLM(draft), rule=LONG_RULE, personas_per_rule=8, decision_max_copy=9)
    assert _clarifies(dropped) and all(
        q.expected_answer.startswith("כדי לענות לך אני צריך לדעת:") and "שיניים" not in q.expected_answer for q in _clarifies(dropped)
    )
    assert dropped.diagnostics["clarify_decision_dropped"] == 1  # one rule
    assert dropped.diagnostics["clarify_without_decision"] == len(_clarifies(dropped))


def test_a_decision_that_only_names_the_right_stays_even_when_it_shares_a_few_words_with_the_consequence():
    named = DRAFT.model_copy(update={"clarify_decision": "אם מגיע לך טיפול שיניים"})
    result = _build(FakeLLM(named), rule=LONG_RULE, personas_per_rule=8, decision_max_copy=9)
    assert result.diagnostics["clarify_decision_dropped"] == 0
    assert all(q.expected_answer.startswith("כדי לקבוע אם מגיע לך טיפול שיניים") for q in _clarifies(result))


def test_copied_run_counts_consecutive_words_and_the_prompt_asks_for_the_decision_only():
    from chatbot_eval.question_context import copied_run
    assert copied_run("אם מקבלים טיפול שיניים במרפאה הכללית", ["ככלל מקבלים טיפול שיניים במרפאה הכללית ולא אחרת"]) == 5
    assert copied_run("טיפול אחרת שיניים", ["טיפול שיניים"]) == 1  # not consecutive in the text
    assert copied_run("", ["טיפול שיניים"]) == 0 and copied_run("טיפול", []) == 0
    assert "names the decision only and never says what the rule holds" in build_prompt(SCHEMA, RULE, CHUNK)


def test_the_reply_for_a_user_outside_an_exclusive_rule_is_asked_to_state_the_requirement_the_otherwise_text_gives():
    """D113. Round 9 corpus B: a user just over a band's edge was told only that the senior approval is not required; the
    rule's otherwise text says the lower band needs another approval."""
    otherwise = "מועמדים בגילאי 30 עד 40 נדרשים לאישור מיוחד של ועדה מוסמכת"
    exclusive = RULE.model_copy(update={"otherwise": otherwise})
    prompt = " ".join(build_prompt(SCHEMA, exclusive, CHUNK).split())  # line breaks of the template do not matter
    assert otherwise in prompt and "WHEN THEY DO NOT HOLD" in prompt  # the model sees the text the reply must carry
    assert "states a requirement or a step for users outside the conditions" in prompt and "the requirement included" in prompt
    assert "state each requirement briefly with the group it belongs to" in prompt  # the user's group is unknown to the draft
    non_exclusive = " ".join(build_prompt(SCHEMA, exclusive.model_copy(update={"exclusive": False}), CHUNK).split())
    assert "requirement or a step" not in non_exclusive and "leave empty" in non_exclusive  # no reply for those outside, so no exception


def test_a_failing_model_call_is_counted_not_raised():
    class Failing:
        def generate(self, *args):
            raise RuntimeError("boom")

    result = _build(Failing())
    assert result.questions == [] and result.diagnostics["rejected"] == {"llm_error": 1}


def test_personal_basic_answers_come_from_the_persona_with_one_call_per_field():
    llm = FakeLLM()
    result = _build(llm, personal_basic=2)  # one persona per distinct question: two persona values that the rule reads alike are one (D115)
    basic = [q for q in result.questions if q.question_type == QuestionType.PERSONAL_BASIC]
    assert len(basic) == 2 and llm.calls.count("BasicDraft") == 1
    personas = {persona.id: persona for persona in result.personas}
    for question in basic:
        assert question.profile_keys == ["birth"] and question.sources == []
        day = dt.datetime.strptime(personas[question.persona_id].profile["birth"], "%d/%m/%Y")
        assert day.strftime("%d.%m.%Y") in question.expected_answer and "/" not in question.expected_answer  # D111
    validate_question_set(result.questions)


def test_persona_fields_survive_csv_and_jsonl_round_trips_and_show_in_review_export(tmp_path):
    result = _build(FakeLLM(), personas_per_rule=3)
    csv_path, jsonl_path = write_questions(result.questions, tmp_path)
    for path in (csv_path, jsonl_path):
        loaded = {q.id: q for q in read_questions(path)}
        assert {(q.persona_id, tuple(q.profile_keys), q.user_info) for q in loaded.values()} == {
            (q.persona_id, tuple(q.profile_keys), q.user_info) for q in result.questions
        }
    review_csv, markdown = write_review_file(result.questions, tmp_path / "review")
    with review_csv.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert {row["persona_readable"] for row in rows} == {
        f"{q.user_info}\nשדות מכריעים: birth" for q in result.questions
    }
    assert "**פרופיל המשתמש:**" in markdown.read_text(encoding="utf-8")


def test_generate_personal_command_writes_rules_personas_questions_and_manifest(tmp_path, monkeypatch):
    import json

    from chatbot_eval import cli
    from chatbot_eval.stages import common as stages_common
    from chatbot_eval.rules import RuleBatch, RuleCandidate

    (tmp_path / "schema.json").write_text(json.dumps(SCHEMA.model_dump(mode="json")), encoding="utf-8")
    config = tmp_path / "config.toml"
    config.write_text('[personalization]\nprofile_schema = "schema.json"\nas_of = "2026-10-27"\n', encoding="utf-8")
    documents = tmp_path / "documents"
    documents.mkdir()
    (documents / "a.md").write_text(CHUNK.text, encoding="utf-8")
    output = tmp_path / "out"
    calls = []

    class Router:
        def generate(self, prompt, schema, model, **kwargs):
            calls.append(schema.__name__)
            if schema is RuleBatch:
                return RuleBatch(rules=[RuleCandidate(when=RULE.when, consequence=RULE.consequence, otherwise="", otherwise_reason="r", unexpressed_conditions=[], quote=RULE.quote)])
            return DRAFT

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(stages_common, "build_llm", lambda *args, **kwargs: Router())
    assert cli.main(["--config", str(config), "generate-personal", "--documents", str(documents), "--output", str(output)]) == 0
    assert calls == ["RuleBatch", "PersonalDraft"]  # one call per chunk, one per rule

    questions = read_questions(output / "silver_questions.jsonl")
    assert questions and {q.question_type for q in questions} == {QuestionType.PERSONAL_INTEGRATION}
    validate_question_set(questions)
    assert len((output / "profile_rules.jsonl").read_text(encoding="utf-8").splitlines()) == 1
    used = {json.loads(line)["id"] for line in (output / "personas.jsonl").read_text(encoding="utf-8").splitlines()}
    assert used == {q.persona_id for q in questions}
    manifest = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["parameters"]["as_of"] == "2026-10-27"
    assert manifest["results"]["personal_diagnostics"]["rules"]["llm_calls"] == 1
    assert manifest["results"]["personal_diagnostics"]["questions"]["llm_calls"]["personal_integration"] == 1

    calls.clear()  # a second run is served from the rule and call caches
    assert cli.main(["--config", str(config), "generate-personal", "--documents", str(documents), "--output", str(output)]) == 0
    assert calls == []


def test_every_personal_question_records_the_verdict_its_profile_decided(tmp_path):
    result = _build(FakeLLM(), personas_per_rule=8, personal_basic=2)
    personas = {persona.id: persona for persona in result.personas}
    seen = set()
    for question in result.questions:
        if question.question_type == QuestionType.PERSONAL_BASIC:
            assert question.persona_verdict == "profile_lookup"
        else:
            verdict = evaluate_rule(SCHEMA, RULE, personas[question.persona_id].profile, AS_OF)
            assert question.persona_verdict == {True: "applies", False: "does_not_apply", None: "clarify"}[verdict]
        seen.add(question.persona_verdict)
    assert {"applies", "does_not_apply", "clarify", "profile_lookup"} <= seen
    _, jsonl_path = write_questions(result.questions, tmp_path)
    csv_path = tmp_path / "silver_questions.csv"
    for path in (csv_path, jsonl_path):
        assert {q.id: q.persona_verdict for q in read_questions(path)} == {q.id: q.persona_verdict for q in result.questions}


def test_a_rule_with_a_condition_no_profile_field_expresses_is_skipped_and_counted():
    # Round 3 live: "couples only" was dropped, so the question read as true for everyone.
    blocked = RULE.model_copy(update={"id": "R-2", "unexpressed_conditions": ["לזוגות בלבד"]})
    llm = FakeLLM()
    base, _ = synthesize_personas(SCHEMA, AS_OF, seed=1)
    result = build_personal_questions([blocked, RULE], [CHUNK], SCHEMA, llm, "m", AS_OF, base, seed=1)
    assert llm.calls == ["PersonalDraft"]  # no model call for the skipped rule
    assert result.diagnostics["rejected"]["rule_has_unexpressed_conditions"] == 1
    assert result.diagnostics["rules_with_unexpressed_conditions"] == 1
    assert result.diagnostics["rules_with_questions"] == 1 and result.questions
    assert all("R-2" not in question.rationale for question in result.questions)


def test_the_clarification_names_the_decision_and_a_draft_without_one_is_counted():
    # Round 3 live: clarify questions were a third of the integration questions and read as generic.
    prompt = build_prompt(SCHEMA, RULE, CHUNK)
    assert "clarify_decision" in prompt and "כדי לקבוע" in prompt
    named = _build(FakeLLM(), personas_per_rule=8)
    clarify = [q for q in named.questions if q.expected_behavior == ExpectedBehavior.CLARIFY]
    assert clarify and all("אם מגיע לך מענק" in q.expected_answer and "תאריך לידה" in q.expected_answer for q in clarify)
    assert len(clarify) == 1 and "clarify_without_decision" not in named.diagnostics["rejected"]  # still one per rule
    bare = _build(FakeLLM(DRAFT.model_copy(update={"clarify_decision": "  "})), personas_per_rule=8)
    fallback = [q for q in bare.questions if q.expected_behavior == ExpectedBehavior.CLARIFY]
    assert [q.expected_answer for q in fallback] == ["כדי לענות לך אני צריך לדעת: תאריך לידה."]
    assert bare.diagnostics["clarify_without_decision"] == 1 and named.diagnostics["clarify_without_decision"] == 0


def test_an_as_of_condition_is_shown_to_the_draft_as_the_question_date_and_is_not_a_restated_value():
    rule = RULE.model_copy(update={"when": [RulePredicate(key="birth", op="lte", values=["as_of"])]})
    prompt = build_prompt(SCHEMA, rule, CHUNK)
    assert "התאריך שבו נשאלת השאלה" in prompt and "lte as_of" not in prompt


def test_a_rule_with_alternatives_shows_them_as_one_line_and_names_every_failed_alternative_of_the_user():
    schema = ProfileSchema.model_validate({"fields": [
        {"key": "kind", "label": "סוג שירות", "type": "enum", "values": ["חובה", "קבע"]},
        {"key": "lone", "label": "חייל בודד", "type": "bool"},
    ]})
    rule = ProfileRule(
        id="R-or", source_id=CHUNK.id, file="a.md", location="document", consequence="זכאי לתוספת", quote="חייל בודד או חייל בשירות קבע זכאי לתוספת", exclusive=True,
        any_of=[AnyOf(predicates=[RulePredicate(key="lone", op="eq", values=["true"]), RulePredicate(key="kind", op="eq", values=["קבע"])])],
    )
    assert "- any one of: חייל בודד (lone) = true | סוג שירות (kind) = קבע" in build_prompt(schema, rule, CHUNK)
    result = _build(FakeLLM(), rule=rule, schema=schema, personas_per_rule=8)
    personas = {persona.id: persona for persona in result.personas}
    sides = {}
    for question in result.questions:
        persona = personas[question.persona_id]
        verdict = evaluate_rule(schema, rule, persona.profile, AS_OF)
        sides[verdict] = question
        assert question.profile_keys == ["lone", "kind"]
        if verdict is False:
            assert "אף אחד מהתנאים החלופיים אינו מתקיים: חייל בודד שלך: " in question.expected_answer
            assert "סוג שירות שלך: חובה" in question.expected_answer
    assert set(sides) == {True, False, None}
    assert sides[None].expected_answer == "כדי לקבוע אם מגיע לך מענק אני צריך לדעת: חייל בודד, סוג שירות."


def test_a_user_label_is_used_in_prompt_clarify_answer_and_basic_question_but_not_in_user_info():
    schema = ProfileSchema.model_validate({"fields": [
        {"key": "why", "label": "מפרט את הסיבה לסוג השירות", "user_label": "סיבת סוג השירות", "type": "enum", "values": ["א", "ב"]},
        {"key": "kind", "label": "סוג שירות", "type": "enum", "values": ["חובה", "קבע"]},
    ]})
    rule = RULE.model_copy(update={"when": [RulePredicate(key="why", op="eq", values=["א"])], "quote": "מי שסיבת השירות שלו א זכאי למענק"})
    assert "סיבת סוג השירות (why) = א" in build_prompt(schema, rule, CHUNK)
    llm = FakeLLM()
    result = _build(llm, rule=rule, schema=schema, personas_per_rule=8, personal_basic=2)
    by_behavior = {q.expected_behavior: q for q in result.questions if q.question_type == QuestionType.PERSONAL_INTEGRATION}
    assert by_behavior[ExpectedBehavior.CLARIFY].expected_answer == "כדי לקבוע אם מגיע לך מענק אני צריך לדעת: סיבת סוג השירות."
    assert by_behavior[ExpectedBehavior.CLARIFY].topic == "פרופיל: סיבת סוג השירות"
    refused = [q for q in result.questions if q.persona_verdict == "does_not_apply"]
    assert refused and all("סיבת סוג השירות שלך: " in q.expected_answer and "מפרט" not in q.expected_answer for q in refused)
    basic = [q for q in result.questions if q.question_type == QuestionType.PERSONAL_BASIC]
    assert basic and all(q.expected_answer.startswith("לפי הפרופיל שלך, ") for q in basic)
    assert any("מפרט את הסיבה" in q.user_info for q in result.questions if q.persona_verdict == "applies")


def test_a_no_record_counterexample_is_answered_with_its_own_absence():
    schema = ProfileSchema.model_validate({"fields": [
        {"key": "kind", "label": "סוג שירות", "type": "enum", "values": ["חובה", "קבע"]},
        {"key": "cert", "label": "תאריך תפוגת תעודה", "type": "date", "absent_means": "none"},
    ]})
    rule = RULE.model_copy(update={"when": [RulePredicate(key="cert", op="gte", values=["as_of"])]})
    result = _build(FakeLLM(), rule=rule, schema=schema, personas_per_rule=8)
    personas = {persona.id: persona for persona in result.personas}
    refused = [q for q in result.questions if q.persona_verdict == "does_not_apply" and "cert" not in personas[q.persona_id].profile]
    assert len(refused) == 1 and "תאריך תפוגת תעודה שלך: אין רשומה כזו" in refused[0].expected_answer
    assert not [q for q in result.questions if q.persona_verdict == "clarify"]  # nothing to ask: no record is a known answer


def test_a_clarification_never_asks_for_a_field_whose_absence_means_no_record():
    """D75: an `any_of` of a city and a certificate date asked for both; the date is empty exactly when there is no certificate."""
    schema = ProfileSchema.model_validate({"fields": [
        {"key": "kind", "label": "סוג שירות", "type": "enum", "values": ["חובה", "קבע"]},
        {"key": "cert", "label": "תאריך תפוגת תעודה", "type": "date", "absent_means": "none"},
    ]})
    rule = RULE.model_copy(update={"when": [], "any_of": [AnyOf(predicates=[
        RulePredicate(key="kind", op="eq", values=["קבע"]), RulePredicate(key="cert", op="gte", values=["as_of"]),
    ])]})
    result = _build(FakeLLM(), rule=rule, schema=schema, personas_per_rule=8)
    clarify = [q for q in result.questions if q.persona_verdict == "clarify"]
    assert clarify and all(q.expected_answer == "כדי לקבוע אם מגיע לך מענק אני צריך לדעת: סוג שירות." for q in clarify)
    assert not any("תעודה" in q.expected_answer for q in clarify)


RELIGION = ProfileSchema.model_validate({"fields": [
    {"key": "religion", "label": "דת", "type": "enum", "values": ["Jewish", "Islamic", "Other"],
     "value_labels": {"Jewish": "יהודי", "Islamic": "מוסלמי", "Other": "אחר"}},
]})


def test_a_does_not_apply_answer_shows_an_enum_in_hebrew_while_the_profile_line_keeps_the_platform_s_word():
    """D78. Round 6b corpus B: "דת שלך: Jewish (הכלל חל על דת = Islamic)" put raw English values in a Hebrew sentence."""
    rule = RULE.model_copy(update={"when": [RulePredicate(key="religion", op="eq", values=["Islamic"])]})
    result = _build(FakeLLM(), rule=rule, schema=RELIGION, personas_per_rule=8)
    refused = [q for q in result.questions if q.persona_verdict == "does_not_apply"]
    assert refused
    for question in refused:
        assert "הכלל חל על דת: מוסלמי" in question.expected_answer
        assert not any(word in question.expected_answer for word in ("Jewish", "Islamic", "Other"))
        assert any(f"דת שלך: {hebrew}" in question.expected_answer for hebrew in ("יהודי", "אחר"))
        assert any(word in question.user_info for word in ("Jewish", "Other"))  # the platform line is the platform's own text
    assert "דת (religion) = Islamic (מוסלמי)" in build_prompt(RELIGION, rule, CHUNK)


def test_a_basic_question_answers_with_the_enum_s_hebrew_words_and_may_not_contain_them():
    rule = RULE.model_copy(update={"when": [RulePredicate(key="religion", op="eq", values=["Islamic"])]})
    result = _build(FakeLLM(basic="מהי דתי?"), rule=rule, schema=RELIGION, personas_per_rule=8, personal_basic=4)
    basic = [q for q in result.questions if q.question_type == QuestionType.PERSONAL_BASIC]
    assert basic and all(q.expected_answer in {f"לפי הפרופיל שלך, דת: {word}" for word in ("יהודי", "מוסלמי", "אחר")} for q in basic)
    restating = PersonalDraft(**{**DRAFT.model_dump(), "question": "האם כמוסלמי מגיע לי מענק?"})
    assert draft_error(restating, RELIGION, rule) == "question_restates_condition"  # the Hebrew word is as telling as the value
    assert draft_error(PersonalDraft(**{**DRAFT.model_dump(), "question": "האם מגיע לי מענק?"}), RELIGION, rule) is None


FLAG = ProfileSchema.model_validate({"fields": [
    {"key": "religion", "label": "דת", "type": "enum", "values": ["Jewish", "Islamic"], "value_labels": {"Jewish": "יהודי", "Islamic": "מוסלמי"}},
    {"key": "lone", "label": "אינדיקציית חייל בודד", "user_label": "מעמד חייל בודד", "type": "bool"},
]})


def test_a_flag_shows_as_yes_or_no_in_the_answer_while_the_profile_line_and_the_drafting_prompt_keep_true_and_false():
    """D86. Round 8: "הכלל חל על מעמד אסיר = true" put the platform's word in a Hebrew sentence. The platform's own
    line (`user_info`) shows an enum's description and a flag as JavaScript prints it, so it keeps both as they are."""
    rule = RULE.model_copy(update={"when": [RulePredicate(key="lone", op="eq", values=["true"])]})
    result = _build(FakeLLM(), rule=rule, schema=FLAG, personas_per_rule=8)
    refused = [q for q in result.questions if q.persona_verdict == "does_not_apply"]
    assert refused
    for question in refused:
        assert "מעמד חייל בודד שלך: לא, והכלל חל על מעמד חייל בודד: כן" in question.expected_answer
        assert "true" not in question.expected_answer and "false" not in question.expected_answer
        assert "אינדיקציית חייל בודד: false" in question.user_info  # what the platform would put in the prompt
    assert any("דת: Jewish" in q.user_info or "דת: Islamic" in q.user_info for q in result.questions)
    assert "מעמד חייל בודד (lone) = true" in build_prompt(FLAG, rule, CHUNK)  # unchanged: a changed prompt re-drafts every flag rule


def _twin_rule(rule_id, op, value, file="a.md", key="age"):
    return RULE.model_copy(update={"id": rule_id, "file": file, "when": [RulePredicate(key=key, op=op, values=[value])]})


class _PerRule(FakeLLM):
    """Hands out the given drafts in the order the rules are planned (one call per rule, run in order)."""

    def __init__(self, drafts):
        super().__init__()
        self.drafts, self.count = drafts, 0

    def generate(self, prompt, schema, model):
        if schema is not PersonalDraft:
            return super().generate(prompt, schema, model)
        self.count += 1
        return self.drafts[self.count - 1]


TWIN_SCHEMA = ProfileSchema.model_validate({
    "fields": [
        {"key": "name", "label": "שם פרטי", "type": "text", "sensitivity": "identifier", "use": "identifier_only"},
        {"key": "birth", "label": "תאריך לידה", "type": "date", "date_format": "%d/%m/%Y"},
    ],
    "derived": [{"key": "age", "label": "גיל", "source": "birth", "derivation": "years_since"}],
})


def test_twin_rules_of_one_file_ask_a_persona_for_the_same_fields_once():
    """D103. Round 8 corpus B: the before/after-2004 pension rules put the same clarification to a persona twice."""
    under, over = _twin_rule("R-under", "lt", "21"), _twin_rule("R-over", "gte", "21")
    other_file = _twin_rule("R-elsewhere", "gte", "30", file="b.md")
    base, _ = synthesize_personas(TWIN_SCHEMA, AS_OF, seed=1)
    rules = [under, over, other_file]
    result = build_personal_questions(rules, [CHUNK], TWIN_SCHEMA, FakeLLM(), "m", AS_OF, base, seed=1, personas_per_rule=8)
    clarify = [(q.persona_id, q.rationale.split()[1].rstrip(":")) for q in result.questions if q.persona_verdict == "clarify"]
    by_rule = {rule.id: {persona for persona, r in clarify if r == rule.id} for rule in rules}
    assert by_rule["R-under"] and not by_rule["R-over"], "the second twin must not ask the same question for the same fields again"
    assert by_rule["R-elsewhere"], "a rule of another file still asks"
    different = DRAFT.model_copy(update={"question": "מה סכום המענק שלי?"})
    mixed = build_personal_questions([under, over], [CHUNK], TWIN_SCHEMA, _PerRule([DRAFT, different]), "m", AS_OF, base, seed=1, personas_per_rule=8)
    assert "clarify_twin_rule_already_asked" not in mixed.diagnostics["rejected"], "two rules that ask different questions are not twins"
    assert result.diagnostics["rejected"]["clarify_twin_rule_already_asked"] == 1
    assert any(q.persona_verdict == "applies" and "R-over" in q.rationale for q in result.questions)  # answered questions are untouched
    # the same two rules read other field sets: nothing is a twin
    wide = over.model_copy(update={"when": [*over.when, RulePredicate(key="name", op="eq", values=["x"])]})
    again = build_personal_questions([under, wide], [CHUNK], TWIN_SCHEMA, FakeLLM(), "m", AS_OF, base, seed=1, personas_per_rule=8)
    assert "clarify_twin_rule_already_asked" not in again.diagnostics["rejected"]


WORDS = ProfileSchema.model_validate({"fields": [
    {"key": "level", "label": "רמת ההשכלה", "type": "enum", "values": ["a", "b", "c", "d"], "value_labels": {"a": "תואר ראשון", "b": "תואר שני", "c": "תואר שלישי", "d": "ללא"}},
    {"key": "kind", "label": "סוג שירות", "type": "enum", "values": ["חובה", "קבע"]},
    {"key": "months", "label": "ותק בקבע (חודשים)", "type": "number", "sample_values": [1, 5, 30, 60], "unit": "חודשים"},
    {"key": "sick", "label": "אחוז הנכות", "type": "number", "unit": "%", "sample_values": [0, 100]},
    {"key": "joined", "label": "תאריך כניסה לקבע", "type": "date", "date_format": "%Y-%m-%d", "sample_values": ["2000-01-01", "2010-01-01"]},
    {"key": "lone", "label": "מעמד חייל בודד", "type": "bool"},
]})


def _persona(**profile):
    from chatbot_eval.personas import Persona
    return Persona(id="P-1", as_of=AS_OF.isoformat(), profile=profile, user_info="")


def test_the_does_not_apply_reason_is_in_hebrew_words_never_symbols_or_nested_brackets():
    """D104. Round 8: "(הכלל חל על ותק בקבע (חודשים) < 12)" and "רמת ההשכלה אחד מ- תואר שני, תואר שלישי"."""
    def reason(when, **profile):
        rule = RULE.model_copy(update={"when": when})
        return own_reason(WORDS, rule, _persona(**profile), AS_OF)
    lt = reason([RulePredicate(key="months", op="lt", values=["12"])], months=30)
    assert lt == "הכלל אינו חל עליך: ותק בקבע (חודשים) שלך: 30 חודשים, והכלל חל על ותק בקבע (חודשים) פחות מ-12 חודשים."
    ge = reason([RulePredicate(key="months", op="gte", values=["48"])], months=30)
    assert "לפחות 48 חודשים" in ge and "≥" not in ge
    among = reason([RulePredicate(key="level", op="in", values=["b", "c"])], level="d")
    assert "רמת ההשכלה: תואר שני או תואר שלישי" in among and "אחד מ-" not in among and ": אחד מאלה:" not in among
    three = reason([RulePredicate(key="level", op="in", values=["a", "b", "c"])], level="d")
    assert "רמת ההשכלה: תואר ראשון, תואר שני או תואר שלישי" in three
    none_of = reason([RulePredicate(key="level", op="not_in", values=["d", "a"])], level="d")
    assert "רמת ההשכלה: כל ערך מלבד ללא או תואר ראשון" in none_of
    date = reason([RulePredicate(key="joined", op="lt", values=["2004-01-01"])], joined="2010-01-01")
    assert "לפני 01.01.2004" in date and "2010" in date and "2010-01-01" not in date  # dates read DD.MM.YYYY (D111)
    for text in (lt, ge, among, three, none_of, date):
        assert not any(symbol in text for symbol in "<>≤≥=≠") and "((" not in text and "(הכלל" not in text
    valid = reason([RulePredicate(key="joined", op="gte", values=["as_of"])], joined="2010-01-01")
    assert "מהתאריך שבו נשאלת השאלה ואילך" in valid and "מ-התאריך" not in valid  # D114: the prefix joins the Hebrew word


def test_personal_basic_questions_ask_different_fields_before_a_field_twice():
    """D112. Round 9 corpus A: 15 basic questions asked 10 different fields (bereavement 3 times, the birth date 3 times)."""
    from chatbot_eval.personal_questions import _spread_over_fields
    ordered = [("P1", "a"), ("P2", "a"), ("P3", "a"), ("P1", "b"), ("P2", "b"), ("P1", "c")]
    assert _spread_over_fields(ordered, 3) == [("P1", "a"), ("P1", "b"), ("P1", "c")]  # one per field, in first-appearance order
    assert _spread_over_fields(ordered, 5) == [("P1", "a"), ("P1", "b"), ("P1", "c"), ("P2", "a"), ("P2", "b")]  # a second round only when all fields are used
    assert _spread_over_fields(ordered, 99) == [("P1", "a"), ("P1", "b"), ("P1", "c"), ("P2", "a"), ("P2", "b"), ("P3", "a")]
    assert _spread_over_fields([], 3) == [] and _spread_over_fields(ordered, 0) == []
    schema = ProfileSchema.model_validate({
        "fields": [
            {"key": "kind", "label": "סוג שירות", "type": "enum", "values": ["חובה", "קבע"]},
            {"key": "birth", "label": "תאריך לידה", "type": "date", "date_format": "%d/%m/%Y"},
            {"key": "lone", "label": "מעמד חייל בודד", "type": "bool"},
        ],
        "derived": [{"key": "age", "label": "גיל", "source": "birth", "derivation": "years_since"}],
    })
    rule = RULE.model_copy(update={"when": [
        RulePredicate(key="age", op="gte", values=["21"]), RulePredicate(key="kind", op="eq", values=["קבע"]), RulePredicate(key="lone", op="eq", values=["true"]),
    ], "quote": "חייל בגיל 21 ומעלה בקבע וחייל בודד זכאי למענק"})
    result = _build(FakeLLM(basic="מה הערך שלי?"), rule=rule, schema=schema, personas_per_rule=8, personal_basic=3)
    basic = [q for q in result.questions if q.question_type == QuestionType.PERSONAL_BASIC]
    assert len(basic) == 3 and sorted(q.profile_keys[0] for q in basic) == ["birth", "kind", "lone"]  # three fields, not one thrice


def test_a_date_is_written_in_the_wordings_format_whether_the_profile_or_the_rule_gave_it():
    """D111. Round 9: "תאריך כניסה לקבע שלך: 2004-01-01" read as a machine value."""
    from chatbot_eval.profiles import shown_value
    from chatbot_eval.wording import Wording
    birth = SCHEMA.field("birth")
    assert shown_value(birth, "28/04/2006", "%d.%m.%Y") == "28.04.2006"  # the profile's own format
    assert shown_value(birth, "2004-01-01", "%d.%m.%Y") == "01.01.2004"  # a rule's ISO value
    assert shown_value(birth, "28/04/2006") == "28/04/2006"  # no format given: as before
    assert shown_value(birth, "not a date", "%d.%m.%Y") == "not a date" and shown_value(SCHEMA.field("kind"), "2004-01-01", "%d.%m.%Y") == "2004-01-01"
    rule = RULE.model_copy(update={"when": [RulePredicate(key="birth", op="lt", values=["2004-01-01"])]})
    persona = _persona(birth="05/03/2010")
    assert "לפני 01.01.2004" in own_reason(SCHEMA, rule, persona, AS_OF) and "שלך: 05.03.2010" in own_reason(SCHEMA, rule, persona, AS_OF)
    assert "לפני 2004/01/01" in own_reason(SCHEMA, rule, persona, AS_OF, Wording(date_format="%Y/%m/%d"))


def test_the_condition_words_come_from_the_wording_table_and_an_unknown_operator_still_shows():
    from chatbot_eval.wording import Wording
    custom = Wording(cond_lt="{label} below {value}", own_value_reason="{label}: {shown} / {requirement}", reason_prefix="No: ")
    rule = RULE.model_copy(update={"when": [RulePredicate(key="months", op="lt", values=["12"])]})
    assert own_reason(WORDS, rule, _persona(months=30), AS_OF, custom) == "No: ותק בקבע (חודשים): 30 חודשים / ותק בקבע (חודשים) below 12 חודשים."
    assert DEFAULT_WORDING.condition("between", "x", ["1", "2"]) == "x between 1 או 2"  # no template: the operator keeps its name


def test_a_basic_answer_gives_a_number_its_unit_and_a_flag_in_yes_no_words():
    """D105. Round 8: "אחוז הנכות של הילד: 100" lacked the percent sign and "מעמד אסיר: לא" read badly."""
    from chatbot_eval.personal_questions import _basic_question
    percent = _basic_question(WORDS, "sick", "מה אחוז הנכות שלי?", _persona(sick=100))
    assert percent.expected_answer == "לפי הפרופיל שלך, אחוז הנכות: 100%" and percent.reference_claims == ["אחוז הנכות: 100%"]
    months = _basic_question(WORDS, "months", "מה הוותק שלי?", _persona(months=30))
    assert months.expected_answer == "לפי הפרופיל שלך, ותק בקבע (חודשים): 30 חודשים"
    no, yes = (_basic_question(WORDS, "lone", "האם אני חייל בודד?", _persona(lone=value)) for value in (False, True))
    assert no.expected_answer == "לא, לפי הפרופיל שלך אין לך מעמד חייל בודד" and yes.expected_answer == "כן, לפי הפרופיל שלך יש לך מעמד חייל בודד"
    assert yes.reference_claims == ["מעמד חייל בודד: כן"]  # the checkable claim keeps the field and the answer


def test_a_flag_is_asked_as_a_yes_no_question_and_other_fields_keep_the_value_prompt():
    seen = []

    class Spy(FakeLLM):
        def generate(self, prompt, schema, model):
            seen.append(prompt)
            return super().generate(prompt, schema, model)

    rule = RULE.model_copy(update={"when": [RulePredicate(key="lone", op="eq", values=["true"]), RulePredicate(key="months", op="gte", values=["6"])]})
    _build(Spy(basic="האם אני חייל בודד?"), rule=rule, schema=WORDS, personas_per_rule=8, personal_basic=20)
    assert any("yes/no question" in prompt for prompt in seen) and any("asks the\nchatbot for the value" in prompt for prompt in seen)


def test_a_unit_does_not_change_the_schema_fingerprint_and_only_number_fields_take_one():
    from chatbot_eval.profiles import schema_errors, schema_fingerprint
    without = ProfileSchema.model_validate({"fields": [{"key": "m", "label": "ותק", "type": "number"}]})
    with_unit = ProfileSchema.model_validate({"fields": [{"key": "m", "label": "ותק", "type": "number", "unit": "חודשים"}]})
    assert schema_fingerprint(without) == schema_fingerprint(with_unit)
    bad = ProfileSchema.model_validate({"fields": [{"key": "k", "label": "סוג", "type": "enum", "values": ["a", "b"], "unit": "x"}]})
    assert any("unit applies only to number fields" in error for error in schema_errors(bad))


def test_a_unit_written_singular_bar_plural_reads_one_year_and_two_years():
    """D111. Round 10 schemas: "גיל הילד שלך: 1 שנים" read wrongly; a unit may be "שנה|שנים"."""
    from chatbot_eval.profiles import schema_errors, shown_value
    schema = ProfileSchema.model_validate({
        "fields": [
            {"key": "m", "label": "ותק", "type": "number", "unit": "חודש|חודשים"}, {"key": "p", "label": "אחוז", "type": "number", "unit": "%"},
            {"key": "birth", "label": "תאריך לידה", "type": "date"},
        ],
        "derived": [{"key": "age", "label": "גיל", "source": "birth", "derivation": "years_since", "unit": "שנה|שנים"}],
    })
    month, age = schema.field("m"), schema.derived[0]
    assert [shown_value(month, v) for v in (0, 1, "1", 2, 1.5)] == ["0 חודשים", "1 חודש", "1 חודש", "2 חודשים", "1.5 חודשים"]
    assert shown_value(age, 1) == "1 שנה" and shown_value(schema.field("p"), 1) == "1%"  # a single form is used for every number
    assert not schema_errors(schema)
    broken = ProfileSchema.model_validate({"fields": [{"key": "m", "label": "ותק", "type": "number", "unit": "חודש|"}]})
    assert any("a unit with | must be two forms" in error for error in schema_errors(broken))


NETWORK_CHUNK = Chunk("a.md#chunk-1", "a.md", "document", "חייל בגיל 21 ומעלה זכאי למענק בקניות ברשת אלפא.")
NAMING = DRAFT.model_copy(update={"question": "האם מגיע לי מענק לקניות ברשת אלפא?"})


class Redrafting(FakeLLM):
    """The first draft names a network the rule does not mention; the redraft (the prompt carries the note) does not."""

    def __init__(self, second=DRAFT, first=NAMING):
        super().__init__(first)
        self.second, self.prompts = second, []

    def generate(self, prompt, schema, model):
        self.prompts.append(prompt)
        if schema is PersonalDraft and "NOTE ON A PREVIOUS ATTEMPT" in prompt:
            return self.second
        return super().generate(prompt, schema, model)


def _context(llm, share=0.05, chunk=NETWORK_CHUNK):
    base, _ = synthesize_personas(SCHEMA, AS_OF, seed=1)
    return build_personal_questions([RULE], [chunk], SCHEMA, llm, "m", AS_OF, base, seed=1, personas_per_rule=4, context_max_share=share)


def test_a_question_that_names_context_absent_from_the_rule_is_redrafted_once():
    """D106. Round 8 corpus A: a clarify question named a network that neither the quote nor the consequence mentions."""
    llm = Redrafting()
    result = _context(llm)
    assert result.questions and all("אלפא" not in q.question for q in result.questions)
    assert sum("NOTE ON A PREVIOUS ATTEMPT" in prompt for prompt in llm.prompts) == 1 and '"אלפא"' in llm.prompts[-1]
    assert result.diagnostics["llm_calls"]["personal_redraft"] == 1
    assert result.diagnostics["question_context"] == {"max_share": 0.05, "redrafted": 1, "rejected_after_redraft": 0}
    assert "question_names_absent_context" not in result.diagnostics["rejected"]


def test_a_second_draft_that_still_names_absent_context_is_rejected_and_counted():
    result = _context(Redrafting(second=NAMING))
    assert result.questions == [] and result.diagnostics["rejected"]["question_names_absent_context"] == 1
    assert result.diagnostics["question_context"]["rejected_after_redraft"] == 1


def test_the_context_check_can_be_turned_off_and_leaves_a_clean_question_alone():
    off = _context(Redrafting(), share=0)
    assert off.questions and off.diagnostics["llm_calls"]["personal_redraft"] == 0
    assert any("אלפא" in q.question for q in off.questions)
    clean = _context(Redrafting(first=DRAFT))
    assert clean.diagnostics["llm_calls"]["personal_redraft"] == 0 and clean.questions


def test_a_word_the_rule_states_a_common_word_or_the_models_habitual_wording_is_not_absent_context():
    from chatbot_eval.hebrew_text import rough_stem
    from chatbot_eval.question_context import absent_context_words, document_frequency, habitual_words, rule_vocabulary
    passage = "חייל בגיל 21 ומעלה זכאי למענק בקניות ברשת אלפא. כל חייל מקבל הודעה."
    vocabulary = rule_vocabulary(SCHEMA, RULE)
    frequency = document_frequency([passage] + ["חייל מקבל הודעה"] * 20)
    ask = lambda question, habitual=frozenset(): absent_context_words(question, vocabulary, passage, frequency, 2, set(habitual))
    assert ask("האם מגיע לי מענק לקניות ברשת אלפא?") == ["לקניות", "ברשת", "אלפא"]  # in the passage, not in the rule, rare
    assert ask("האם חייל זכאי למענק?") == []  # the quote says it
    assert ask("מה ההודעה שאני מקבל?") == []  # in the passage but common in the corpus (20 chunks of 21)
    assert ask("האם מגיע לי מענק לקניות ברשת אלפא?", habitual_words(["לקניות א", "לקניות ב", "לקניות ג", "ד"])) == ["ברשת", "אלפא"]
    others = [f"ד{i}" for i in range(12)]
    assert habitual_words(["אני א", "אני ב", "אני ג", *others]) == set()  # 3 of 15 is under a quarter
    assert habitual_words(["אני א", "אני ב", "אני ג", "אני ד", *others]) == {rough_stem("אני")}  # 4 of 16 is a quarter
    assert ask("האם מגיע לי מענק במקום אחר?") == []  # a word that is not in the passage is the model's own, not borrowed


def test_two_personas_that_read_the_same_values_do_not_ask_the_same_question_twice(monkeypatch):
    """D115. Round 10: a persona that meets the rule and one on its boundary with equal values gave 60 of 197 (B) identical pairs."""
    from chatbot_eval import personal_questions
    from chatbot_eval.personas import RulePersona
    rule = RULE.model_copy(update={"exclusive": False})
    base, _ = synthesize_personas(SCHEMA, AS_OF, seed=1)
    first = base[0].model_copy(update={"profile": {**base[0].profile, "birth": "01/01/1990", "kind": "חובה"}})
    twin = first.model_copy(update={"id": "P-twin", "profile": {**first.profile, "kind": "קבע"}, "user_info": "a field the rule does not read differs"})
    older = first.model_copy(update={"id": "P-older", "profile": {**first.profile, "birth": "01/01/1970"}})
    chosen = [RulePersona(first, "satisfies"), RulePersona(twin, "boundary_satisfies"), RulePersona(older, "satisfies")]
    monkeypatch.setattr(personal_questions, "rule_personas", lambda *args, **kwargs: (chosen, None))
    result = build_personal_questions([rule], [CHUNK], SCHEMA, FakeLLM(), "m", AS_OF, base, seed=1, personas_per_rule=8)
    assert [q.persona_id for q in result.questions] == [first.id, "P-older"], "the twin reads the same birth date, so its question and answer are the first's"
    assert result.diagnostics["rejected"] == {"identical_question_and_answer": 1}
    # the dedup compares the values the rule reads, so a derived key (age) is compared by its own value
    assert personal_questions.read_values(SCHEMA, rule, first, AS_OF) == personal_questions.read_values(SCHEMA, rule, twin, AS_OF) != personal_questions.read_values(SCHEMA, rule, older, AS_OF)
