"""Tests for generator: quotas, evidence windows, candidate validation, optional checks and variants.

Also covers boundary, broad and user-facing questions, reground, merging, stable IDs and
concurrency. Fake LLMs return scripted batches; corpora are short synthetic chunks.
"""
import re
from collections import Counter

import pytest

from chatbot_eval.documents import Chunk
from chatbot_eval.evidence import render_chunks
from chatbot_eval.generator import GenerationOptions, SilverSetGenerator, _TopicResult
from chatbot_eval.grounding import validate_candidate
from chatbot_eval.quotas import allocate_quotas, allocate_type_targets
from chatbot_eval.question_sets import DuplicateIndex, assign_stable_ids, is_duplicate, mark_anchors
from chatbot_eval.graph import GraphBundle, GraphNode, GraphTopic, KnowledgeGraph, build_edges
from chatbot_eval.graph_build import GraphBuilder
from chatbot_eval.models import EvidenceQuote, ExpectedBehavior, GeneratedQuestion, GeneratedVariation, NodeSignals, QuestionBatch, RegroundGrounding, QuestionForm, QuestionType, SilverQuestion, SourceRef, TopicCandidate, VariationBatch


def _bundle(chunks, topics):
    """Build a GraphBundle directly from chunks and (name, importance, node_ids) topic tuples.

    Signal extraction/labeling are exercised separately; generation tests only need a graph whose
    topics point at the right seed nodes, so this constructs one deterministically without an LLM.
    """
    from chatbot_eval.graph import GraphNode

    nodes = [GraphNode(c.id, c.file, c.location, c.text) for c in chunks]
    graph = KnowledgeGraph(nodes=nodes, edges=build_edges(nodes))
    graph_topics = [
        GraphTopic(name=name, description="", importance=importance, node_ids=list(node_ids))
        for name, importance, node_ids in topics
    ]
    return GraphBundle(graph, graph_topics)


def test_quota_allocation_respects_total_and_cap():
    topics = [
        TopicCandidate(name="A", description="", importance=5, source_ids=[]),
        TopicCandidate(name="B", description="", importance=3, source_ids=[]),
        TopicCandidate(name="C", description="", importance=1, source_ids=[]),
    ]
    quotas = allocate_quotas(topics, total=10, minimum=1, max_share=0.4)
    assert sum(quotas.values()) == 10
    assert max(quotas.values()) <= 4
    assert quotas["A"] >= quotas["B"] >= quotas["C"]


def test_quota_does_not_overallocate_when_fewer_questions_than_topics():
    topics = [TopicCandidate(name=str(i), description="", importance=1, source_ids=[]) for i in range(5)]
    assert sum(allocate_quotas(topics, total=2, minimum=1, max_share=0.5).values()) == 2


def test_quota_never_overallocates_when_minimum_exceeds_budget():
    topics = [TopicCandidate(name=str(i), description="", importance=1, source_ids=[]) for i in range(5)]
    quotas = allocate_quotas(topics, total=2, minimum=3, max_share=0.5)
    assert sum(quotas.values()) == 2


def test_quota_preserves_share_cap_when_minimum_is_infeasible():
    topics = [
        TopicCandidate(name="A", description="", importance=5, source_ids=[]),
        TopicCandidate(name="B", description="", importance=4, source_ids=[]),
    ]

    quotas = allocate_quotas(topics, total=10, minimum=6, max_share=0.4)

    assert quotas == {"A": 4, "B": 4}
    assert sum(quotas.values()) == 8


def test_render_chunks_truncates_oversized_first_chunk_with_provenance():
    rendered = render_chunks(
        [Chunk("large#1", "large.md", "document", "x" * 500)],
        max_chars=100,
    )

    assert len(rendered) <= 100
    assert "[SOURCE_ID: large#1]" in rendered
    assert "[PROMPT_EXCERPT_TRUNCATED]" in rendered
    assert "x" in rendered


def test_generation_diagnostics_expose_capacity_blocked_by_topic_cap():
    class EmptyLLM:
        def generate(self, prompt, schema, model):
            assert schema is QuestionBatch
            return QuestionBatch(questions=[])

    chunks = [
        Chunk("a#1", "a.md", "document", "evidence A"),
        Chunk("b#1", "b.md", "document", "evidence B"),
    ]
    bundle = _bundle(chunks, [("A", 5, ["a#1"]), ("B", 4, ["b#1"])])
    generator = SilverSetGenerator(EmptyLLM(), "test")

    generator.generate(
        chunks,
        GenerationOptions(
            max_questions=10,
            min_topic_questions=6,
            max_topic_share=0.4,
            unanswerable_ratio=0,
            max_candidate_rounds=1,
        ),
        bundle=bundle,
    )

    assert generator.last_generation_diagnostics["topic_quotas"] == {"A": 4, "B": 4}
    assert generator.last_generation_diagnostics["unallocated_reason"] == "topic_cap_capacity"
    assert generator.last_generation_diagnostics["rejected"]["topic_cap_capacity"] == 2


def test_type_targets_redistribute_types_the_corpus_cannot_support():
    targets = (
        (QuestionType.BASIC_KNOWLEDGE.value, 0.5),
        (QuestionType.DOCUMENT_WIDE.value, 0.25),
        (QuestionType.CROSS_DOCUMENT.value, 0.25),
    )
    counts = allocate_type_targets(8, targets, [Chunk("a#1", "a.md", "document", "text")])

    assert counts == {QuestionType.BASIC_KNOWLEDGE.value: 8}

    unsupported_only = ((QuestionType.CROSS_DOCUMENT.value, 1.0),)
    assert allocate_type_targets(3, unsupported_only, [Chunk("a#1", "a.md", "document", "text")]) == {
        QuestionType.BASIC_KNOWLEDGE.value: 3,
    }


def test_stable_ids_are_deterministic_and_update_variant_parent():
    def questions():
        return [
            SilverQuestion(id="Q0001", topic="נושא", question="מה המדיניות?", expected_answer="מחר"),
            SilverQuestion(
                id="Q0002", topic="נושא", question="אז מתי זה קורה?", expected_answer="מחר",
                question_form=QuestionForm.NATURAL_USER, parent_question_id="Q0001",
            ),
        ]

    first, second = questions(), questions()
    assign_stable_ids(first)
    assign_stable_ids(second)

    assert [item.id for item in first] == [item.id for item in second]
    assert first[0].id.startswith("Q-")

    same_temp = [
        SilverQuestion(id="T", topic="t", question="מה מגיע לי?", expected_answer="א"),
        SilverQuestion(id="T", topic="t", question="מה יש לגבי דיור?", expected_answer="ב"),
    ]
    assign_stable_ids(same_temp)
    assert len({item.id for item in same_temp}) == 2
    assert first[1].id.startswith("V-")
    assert first[1].parent_question_id == first[0].id


def _candidate(question_type=QuestionType.BASIC_KNOWLEDGE, source_ids=None, quotes=None):
    return GeneratedQuestion(
        question="מה המדיניות?", expected_answer="המדיניות חלה מחר", answerable=True,
        difficulty="medium", rationale="בדיקת מדיניות", question_type=question_type,
        source_ids=source_ids or ["a#1"],
        reference_claims=["המדיניות חלה מחר"],
        supporting_quotes=quotes or [EvidenceQuote(source_id="a#1", quote="המדיניות חלה מחר על")],
    )


def test_candidate_validation_requires_exact_and_complete_provenance():
    chunks = {"a#1": Chunk("a#1", "a.md", "document", "המדיניות חלה מחר על כולם")}
    valid, reason = validate_candidate(_candidate(), chunks)
    assert reason is None
    assert valid == [chunks["a#1"]]

    _, reason = validate_candidate(_candidate(source_ids=["missing"]), chunks)
    assert reason == "unknown_source_id"


def test_unanswerable_question_requires_nearby_evidence():
    chunks = {"a#1": Chunk("a#1", "a.md", "document", "המדיניות חלה מחר על כולם")}
    candidate = GeneratedQuestion(
        question="מתי אפשר להגיש ערעור על החלטה\u200f?",
        expected_answer="אין מספיק מידע כדי לענות; חסר פרטים על סוג ההחלטה והזמן המבוקש.",
        answerable=False,
        difficulty="easy",
        rationale="הפנייה מבקשת פרטים חסרים.",
        source_ids=[],
        question_type=QuestionType.UNANSWERABLE,
        reference_claims=[],
        supporting_quotes=[],
    )

    _, reason = validate_candidate(candidate, chunks)
    assert reason == "missing_source_ids"


def test_cross_document_question_requires_two_documents():
    chunks = {
        "a#1": Chunk("a#1", "a.md", "document", "המדיניות חלה מחר על כולם"),
        "a#2": Chunk("a#2", "a.md", "document", "יש להגיש בקשה מראש לפני כן"),
    }
    candidate = _candidate(
        question_type=QuestionType.CROSS_DOCUMENT,
        source_ids=["a#1", "a#2"],
        quotes=[
            EvidenceQuote(source_id="a#1", quote="המדיניות חלה מחר על"),
            EvidenceQuote(source_id="a#2", quote="יש להגיש בקשה מראש"),
        ],
    )
    _, reason = validate_candidate(candidate, chunks)
    assert reason == "invalid_cross_document_evidence"


def test_duplicate_detection_includes_prior_review_sets():
    accepted = [SilverQuestion(id="Q1", topic="", question="כמה ימי חופש מגיעים לעובד?", expected_answer="")]
    assert is_duplicate("כמה ימי חופש מגיעים לעובד", accepted)
    assert is_duplicate("מהם תנאי הפטור מתורנות?", [], ("מהם תנאי הפטור מתורנות",))


def test_ambiguous_variation_expects_a_follow_up_and_preserves_provenance():
    parent = SilverQuestion(
        id="Q0001", topic="תנאי שירות", question="מהם התנאים לקבלת התש 3?",
        expected_answer="תשובת ייחוס", sources=[],
    )
    variation = GeneratedVariation(
        source_question_id="Q0001", question="איך אני מקבל התש 3?",
        question_form="ambiguous", required_clarification="האם מדובר בעובד זמני או קבוע?",
        rationale="חסר סוג השירות",
    )

    result = SilverSetGenerator._to_variation(variation, parent, 2)

    assert result.question_form == QuestionForm.AMBIGUOUS
    assert result.expected_behavior == ExpectedBehavior.CLARIFY
    assert result.expected_answer == "האם מדובר בעובד זמני או קבוע?"
    assert result.parent_question_id == "Q0001"
    assert result.clarification_acceptable is False


def test_answer_or_clarify_variant_is_answer_task_with_acceptable_clarification():
    parent = SilverQuestion(
        id="Q0001", topic="חופשות", question="מהם סוגי החופשה המיוחדת ותנאיהם?",
        expected_answer="חופשה אישית, כלכלית, ולימודים — כל אחת בתנאים שלה.",
        reference_claims=["חופשה אישית", "חופשה כלכלית", "חופשה ללימודים"],
    )
    variation = GeneratedVariation(
        source_question_id="Q0001", question="מה התנאים לחופשה מיוחדת?",
        question_form="ambiguous", required_clarification="לאיזה סוג חופשה מיוחדת כוונתך?",
        ambiguity_kind="answer_or_clarify", rationale="ניתן לענות מקיף או להבהיר",
    )

    result = SilverSetGenerator._to_variation(variation, parent, 2)

    # It is an ANSWER task carrying the parent's comprehensive reference, but a clarification is OK.
    assert result.expected_behavior == ExpectedBehavior.ANSWER
    assert result.reference_claims == parent.reference_claims
    assert result.expected_answer == parent.expected_answer
    assert result.clarification_acceptable is True
    assert result.acceptable_clarification == "לאיזה סוג חופשה מיוחדת כוונתך?"


def test_requested_topic_seeds_from_relevant_nodes():
    from chatbot_eval.evidence import nodes_matching_topic

    nodes = [
        GraphNode("pay#1", "salary.md", "d", "טבלת שכר", entities=["תוספת שכר"], keyphrases=["רמות שכר"],
                  summary="הסבר על שכר ותוספות"),
        GraphNode("leave#1", "leave.md", "d", "ימי חופשה", entities=["חופשה שנתית"], keyphrases=["מכסת חופשה"],
                  summary="הסבר על חופשות"),
        GraphNode("pay#2", "family.md", "d", "תשלומי משפחה", entities=["תשמ\"ש"], keyphrases=["תשלום למשפחה"],
                  summary="תשלומי משפחה ושכר דירה"),
    ]
    graph = KnowledgeGraph(nodes, build_edges(nodes))
    seeds = nodes_matching_topic(graph, "שכר", limit=12)
    # Salary-relevant nodes rank ahead of the leave node; the leave node should not lead.
    assert "pay#1" in seeds
    assert seeds[0] != "leave#1"


def test_merge_question_sets_appends_and_dedups():
    from chatbot_eval.question_sets import merge_question_sets

    existing = [
        SilverQuestion(id="Q-a", topic="t", question="כמה ימי חופשה מגיעים לעובד?", expected_answer="20",
                       reference_claims=["20"]),
        SilverQuestion(id="Q-b", topic="t", question="מי מאשר יציאה לחופשה?", expected_answer="המפקד",
                       reference_claims=["המפקד"]),
    ]
    new = [
        # A genuinely new question about salary.
        SilverQuestion(id="Q-c", topic="שכר", question="כיצד מחושב התמריץ הכספי?", expected_answer="לפי קבוצה",
                       reference_claims=["לפי קבוצה"]),
        # A near-duplicate of an existing question -> dropped.
        SilverQuestion(id="Q-d", topic="t", question="כמה ימי חופשה מגיעים לעובד", expected_answer="20",
                       reference_claims=["20"]),
    ]
    merged, diag = merge_question_sets(existing, new)

    assert diag["existing_kept"] == 2
    assert diag["new_generated"] == 2
    assert diag["new_added"] == 1
    assert diag["new_dropped_duplicate"] == 1
    assert diag["merged_total"] == 3
    # The new salary question survived; the near-duplicate did not add a row.
    assert any("התמריץ" in q.question for q in merged)
    # Stable IDs were recomputed across the combined set and are unique.
    assert len({q.id for q in merged}) == 3


def test_regenerate_variations_replaces_variants_keeps_canonical_and_boundary():
    canonical = SilverQuestion(id="Q1", topic="t", question="שאלה קנונית", expected_answer="תשובה",
                               reference_claims=["תשובה"])
    boundary = SilverQuestion(id="U1", topic="t", question="שאלה גבולית", expected_answer="חסר מידע",
                              answerable=False, expected_behavior=ExpectedBehavior.ABSTAIN,
                              question_type=QuestionType.UNANSWERABLE)
    old_variant = SilverQuestion(id="V1", topic="t", question="ניסוח ישן", expected_answer="תשובה",
                                 question_form=QuestionForm.NATURAL_USER, parent_question_id="Q1")

    class VarLLM:
        def generate(self, prompt, schema, model):
            return VariationBatch(variations=[
                GeneratedVariation(source_question_id="Q1", question="ניסוח חדש וטבעי",
                                   question_form="natural_user", rationale="r", kept_claim_ids=[1]),
                GeneratedVariation(source_question_id="Q1", question="שאלה מעורפלת",
                                   question_form="ambiguous", required_clarification="לאיזה מקרה?",
                                   ambiguity_kind="answer_or_clarify", rationale="r", kept_claim_ids=[1]),
            ])

    merged, diag = SilverSetGenerator(VarLLM(), "m").regenerate_variations(
        [canonical, boundary, old_variant], variation_budget=2, ambiguous_variation_share=0.5,
        max_candidate_rounds=1,
    )
    forms = [q.question_form for q in merged]
    # Canonical and boundary kept; old variant dropped; two fresh variants added.
    assert any(q.question == "שאלה קנונית" for q in merged)
    assert any(q.question == "שאלה גבולית" for q in merged)
    assert not any(q.question == "ניסוח ישן" for q in merged)
    assert diag["canonical_kept"] == 2  # canonical + boundary are both non-variant "kept"
    assert diag["previous_variants_dropped"] == 1
    assert diag["new_variants"] == 2
    assert QuestionForm.NATURAL_USER in forms and QuestionForm.AMBIGUOUS in forms


def test_generation_budget_includes_natural_and_ambiguous_variants():
    class FakeLLM:
        def generate(self, prompt, schema, model):
            if schema is QuestionBatch:
                return QuestionBatch(questions=[_candidate()])
            if schema is VariationBatch:
                return VariationBatch(variations=[
                    GeneratedVariation(
                        source_question_id="Q0001", question="איך מקבלים את זה?",
                        question_form="ambiguous", required_clarification="לאיזו אוכלוסייה הכוונה?",
                        rationale="האוכלוסייה חסרה",
                    ),
                    GeneratedVariation(
                        source_question_id="Q0001", question="איך מקבלים את המדיניות?",
                        question_form="natural_user", rationale="ניסוח טבעי", kept_claim_ids=[1],
                    ),
                ])
            raise AssertionError(schema)

    chunks = [Chunk("a#1", "a.md", "document", "המדיניות חלה מחר על כולם")]
    questions, _ = SilverSetGenerator(FakeLLM(), "test").generate(
        chunks,
        GenerationOptions(
            max_questions=3, min_topic_questions=1, max_topic_share=1,
            unanswerable_ratio=0, user_variation_ratio=2 / 3, ambiguous_variation_share=0.5,
        ),
        bundle=_bundle(chunks, [("תנאי שירות", 5, ["a#1"])]),
    )

    assert [question.question_form for question in questions] == [
        QuestionForm.CANONICAL, QuestionForm.AMBIGUOUS, QuestionForm.NATURAL_USER,
    ]


def test_generation_refills_rejected_candidates_within_bound():
    class FakeLLM:
        question_calls = 0

        def generate(self, prompt, schema, model):
            if schema is QuestionBatch:
                self.question_calls += 1
                if self.question_calls == 1:
                    return QuestionBatch(questions=[_candidate(quotes=[EvidenceQuote(source_id="a#1", quote="לא קיים")])])
                return QuestionBatch(questions=[_candidate()])
            raise AssertionError(schema)

    fake = FakeLLM()
    chunks = [Chunk("a#1", "a.md", "document", "המדיניות חלה מחר על כולם")]
    questions, _ = SilverSetGenerator(fake, "test").generate(
        chunks,
        GenerationOptions(
            max_questions=1, min_topic_questions=1, max_topic_share=1,
            unanswerable_ratio=0, max_candidate_rounds=2,
        ),
        bundle=_bundle(chunks, [("נושא", 5, ["a#1"])]),
    )

    assert len(questions) == 1
    assert fake.question_calls == 2


def test_generation_retry_prompt_explains_prior_rejection():
    prompts = []

    class FakeLLM:
        def generate(self, prompt, schema, model):
            prompts.append(prompt)
            if len(prompts) == 1:
                return QuestionBatch(questions=[_candidate(
                    quotes=[EvidenceQuote(source_id="a#1", quote="לא קיים")],
                )])
            assert "quote_not_verbatim" in prompt
            return QuestionBatch(questions=[_candidate()])

    chunks = [Chunk("a#1", "a.md", "document", "המדיניות חלה מחר על כולם")]
    SilverSetGenerator(FakeLLM(), "test").generate(
        chunks,
        GenerationOptions(
            max_questions=1, min_topic_questions=1, max_topic_share=1,
            unanswerable_ratio=0, max_candidate_rounds=2,
        ),
        bundle=_bundle(chunks, [("נושא", 5, ["a#1"])]),
    )

    assert len(prompts) == 2


def test_requested_topic_also_scopes_boundary_questions():
    class FakeLLM:
        def generate(self, prompt, schema, model):
            if schema is QuestionBatch and "boundary questions" in prompt:
                assert "TOPIC: נושא א" in prompt
                return QuestionBatch(questions=[GeneratedQuestion(
                    question="מה לגבי מקרה שאין במסמך?", expected_answer="המידע חסר", answerable=False,
                    difficulty="medium", rationale="גבול", source_ids=["a#1"],
                    reference_claims=[],
                    question_type=QuestionType.UNANSWERABLE,
                )])
            if schema is QuestionBatch:
                return QuestionBatch(questions=[_candidate()])
            raise AssertionError(schema)

    chunks = [
        Chunk("a#1", "a.md", "document", "המדיניות חלה מחר על כולם"),
        Chunk("b#1", "b.md", "document", "תוכן אחר שקיים במסמך השני ונועד רק לבדיקה"),
    ]
    bundle = _bundle(chunks, [("נושא א", 5, ["a#1"]), ("נושא ב", 4, ["b#1"])])
    questions, _ = SilverSetGenerator(FakeLLM(), "test").generate(
        chunks,
        GenerationOptions(
            max_questions=2, min_topic_questions=1, max_topic_share=1,
            unanswerable_ratio=0.5, requested_topic="נושא א", max_candidate_rounds=1,
        ),
        bundle=bundle,
    )

    assert {question.topic for question in questions} == {"נושא א"}


def test_audience_restricts_canonical_and_boundary_prompts_only_when_set():
    def run(audience):
        prompts = []

        class FakeLLM:
            def generate(self, prompt, schema, model):
                prompts.append(prompt)
                if "boundary questions" in prompt:
                    return QuestionBatch(questions=[GeneratedQuestion(
                        question="מה לגבי מקרה שאין במסמך?", expected_answer="המידע אינו זמין", answerable=False,
                        difficulty="medium", rationale="גבול", source_ids=["a#1"], reference_claims=[],
                        question_type=QuestionType.UNANSWERABLE,
                    )])
                return QuestionBatch(questions=[_candidate()])

        chunks = [Chunk("a#1", "a.md", "document", "המדיניות חלה מחר על כולם")]
        SilverSetGenerator(FakeLLM(), "test").generate(
            chunks,
            GenerationOptions(
                max_questions=2, min_topic_questions=1, max_topic_share=1,
                unanswerable_ratio=0.5, max_candidate_rounds=1, audience=audience,
            ),
            bundle=_bundle(chunks, [("נושא", 5, ["a#1"])]),
        )
        return prompts

    restricted = run("עובדים קבועים")
    assert len(restricted) == 2
    assert all("AUDIENCE: the chatbot serves עובדים קבועים." in prompt for prompt in restricted)
    assert not any("AUDIENCE:" in prompt for prompt in run(""))


def _answerable_question():
    return SilverQuestion(
        id="Q0001", topic="נושא", question="מהו הסכום?", expected_answer="הסכום הוא 100 שקלים",
        question_type=QuestionType.BASIC_KNOWLEDGE,
        reference_claims=["ישן"],
        supporting_quotes=[EvidenceQuote(source_id="stale#1", quote="ישן")],
        sources=[SourceRef(source_id="stale#1", file="stale.md", location="document", excerpt="ישן")],
        review_status="needs_reground",
    )


def test_reground_one_regenerates_grounding_and_resets_status():
    chunks = [Chunk("a.md#chunk-1", "a.md", "document", "הסכום הוא 100 שקלים לכל עובד.")]

    class RegroundLLM:
        def generate(self, prompt, schema, model, *, required_fields=None):
            assert schema is RegroundGrounding
            assert "מהו הסכום?" in prompt  # fixed question is injected
            return RegroundGrounding(
                source_ids=["a.md#chunk-1"],
                reference_claims=["הסכום הוא 100 שקלים"],
                supporting_quotes=[EvidenceQuote(source_id="a.md#chunk-1", quote="הסכום הוא 100 שקלים")],
            )

    generator = SilverSetGenerator(RegroundLLM(), "model")
    updated, reason = generator.reground_one(_answerable_question(), chunks)
    assert reason is None
    assert updated.sources[0].source_id == "a.md#chunk-1"
    assert updated.reference_claims == ["הסכום הוא 100 שקלים"]
    assert updated.supporting_quotes[0].source_id == "a.md#chunk-1"
    # Regrounded rows require a fresh human approval.
    assert updated.review_status == "pending"
    # Fixed identity is preserved.
    assert updated.id == "Q0001"
    assert updated.question == "מהו הסכום?"


def test_reground_keeps_a_long_team_answer_verbatim_because_the_model_never_retypes_it():
    long_answer = "הסכום הוא 100 שקלים. " + "פרט נוסף על התהליך, כולל כל השלבים והחריגים.  " * 30
    question = _answerable_question().model_copy(update={"expected_answer": long_answer})
    chunks = [Chunk("a.md#chunk-1", "a.md", "document", "הסכום הוא 100 שקלים לכל עובד.")]

    class RegroundLLM:
        def generate(self, prompt, schema, model, *, required_fields=None):
            return RegroundGrounding(
                source_ids=["a.md#chunk-1"], reference_claims=["הסכום הוא 100 שקלים"],
                supporting_quotes=[EvidenceQuote(source_id="a.md#chunk-1", quote="הסכום הוא 100 שקלים")],
            )

    updated, reason = SilverSetGenerator(RegroundLLM(), "model").reground_one(question, chunks)
    assert reason is None
    assert updated.expected_answer == long_answer
    assert updated.question == question.question


def _hint_corpus():
    return [
        Chunk("a.md#chunk-1", "a.md", "d", "---\nid: aaa-111\ntitle: \"חופשות לעובדים\"\n---\nחופשה שנתית של 18 יום."),
        Chunk("a.md#chunk-2", "a.md", "d", "חופשת אבל של שבעה ימים לכל קרוב מדרגה ראשונה."),
        Chunk("מענק-פרישה.md#chunk-1", "מענק-פרישה.md", "d", "---\ntitle: \"מענק פרישה\"\n---\nהמענק משולם בתום ההעסקה."),
        Chunk("c.md#chunk-1", "c.md", "d", "---\ntitle: \"כוורת\"\n---\nהנחות ברשת כוורת לכל העובדים."),
    ]


def test_source_hint_finds_documents_by_link_title_or_id_and_passages():
    from urllib.parse import quote

    from chatbot_eval.evidence import hinted_chunks
    from chatbot_eval.retrieval import ChunkRetriever

    chunks = _hint_corpus()
    retriever = ChunkRetriever(chunks)
    by_link = hinted_chunks(f"https://docs.example.com/{quote('מענק-פרישה')}", chunks, retriever, "מתי משולם?")
    assert [c.id for c in by_link] == ["מענק-פרישה.md#chunk-1"]
    by_title = hinted_chunks("בעמוד חופשות לעובדים", chunks, retriever, "כמה ימי אבל?")
    assert {c.file for c in by_title} == {"a.md"}
    by_passage = hinted_chunks("כתוב שם: \"חופשת אבל של שבעה ימים לכל קרוב\"", chunks, retriever, "q")
    assert by_passage[0].id == "a.md#chunk-2"
    assert hinted_chunks("משהו לא קשור בכלל", chunks, retriever, "q") == []


def test_reground_puts_hinted_evidence_first_and_shows_the_hint():
    chunks = _hint_corpus()
    prompts: list[str] = []

    class RegroundLLM:
        def generate(self, prompt, schema, model, *, required_fields=None):
            prompts.append(prompt)
            return RegroundGrounding(
                source_ids=["a.md#chunk-2"], reference_claims=["שבעה ימים"],
                supporting_quotes=[EvidenceQuote(source_id="a.md#chunk-2", quote="חופשת אבל של שבעה ימים")],
            )

    question = SilverQuestion(
        id="Q-manual-1", topic="t", question="כמה ימי אבל מגיעים?", expected_answer="שבעה ימים",
        review_status="needs_reground", source_hint="דף חופשות לעובדים, הסעיף על אבל",
    )
    updated, reason = SilverSetGenerator(RegroundLLM(), "m").reground_one(question, chunks, evidence_limit=2)
    assert reason is None and updated.sources[0].source_id == "a.md#chunk-2"
    assert "דף חופשות לעובדים, הסעיף על אבל" in prompts[0]
    assert "[SOURCE_ID: c.md#chunk-1]" not in prompts[0]


def test_reground_one_rejects_non_verbatim_quote():
    chunks = [Chunk("a.md#chunk-1", "a.md", "document", "הסכום הוא 100 שקלים.")]

    class BadQuoteLLM:
        def generate(self, prompt, schema, model, *, required_fields=None):
            return RegroundGrounding(
                source_ids=["a.md#chunk-1"], reference_claims=["הסכום הוא 100 שקלים"],
                supporting_quotes=[EvidenceQuote(source_id="a.md#chunk-1", quote="ציטוט שלא קיים במקור")],
            )

    generator = SilverSetGenerator(BadQuoteLLM(), "model")
    updated, reason = generator.reground_one(_answerable_question(), chunks, rewrite=False)
    assert updated is None
    assert reason == "quote_not_verbatim"


def test_reground_one_returns_no_grounding_when_the_model_finds_none():
    chunks = [Chunk("a.md#chunk-1", "a.md", "document", "הסכום הוא 100 שקלים.")]

    class EmptyLLM:
        def generate(self, prompt, schema, model, *, required_fields=None):
            return RegroundGrounding(source_ids=[], reference_claims=[], supporting_quotes=[])

    updated, reason = SilverSetGenerator(EmptyLLM(), "model").reground_one(_answerable_question(), chunks, rewrite=False)
    assert updated is None and reason == "model_returned_no_grounding"


class _RewriteLLM:
    """Grounding of the team answer fails (non-verbatim quote); the completeness pass returns ``review``."""

    def __init__(self, review):
        self.review = review
        self.schemas = []

    def generate(self, prompt, schema, model, *, required_fields=None):
        from chatbot_eval.models import AnswerCompletenessReview

        self.schemas.append(schema)
        if schema is RegroundGrounding:
            return RegroundGrounding(
                source_ids=["a.md#chunk-1"], reference_claims=["x"],
                supporting_quotes=[EvidenceQuote(source_id="a.md#chunk-1", quote="ציטוט שלא קיים במקור")],
            )
        assert schema is AnswerCompletenessReview
        assert "automatically failed" in prompt  # the model is told why the answer is being re-checked
        return self.review


def _team_question():
    return _answerable_question().model_copy(update={
        "expected_answer": "הסכום הוא 100 שקלים וגם 50 שקלים נוספים", "reviewer_notes": "הערת צוות",
    })


def test_reground_rewrites_a_partly_unsupported_team_answer_from_the_evidence():
    from chatbot_eval.models import AnswerCompletenessReview

    chunks = [Chunk("a.md#chunk-1", "a.md", "document", "הסכום הוא 100 שקלים לכל עובד.")]
    llm = _RewriteLLM(AnswerCompletenessReview(
        verdict="incomplete", corrected_answer="הסכום הוא 100 שקלים לכל עובד",
        corrected_reference_claims=["הסכום הוא 100 שקלים"], corrected_source_ids=["a.md#chunk-1"],
        corrected_supporting_quotes=[EvidenceQuote(source_id="a.md#chunk-1", quote="הסכום הוא 100 שקלים")],
    ))
    updated, reason = SilverSetGenerator(llm, "model").reground_one(_team_question(), chunks)
    assert reason == "reference_rewritten"
    assert updated.expected_answer == "הסכום הוא 100 שקלים לכל עובד"
    assert updated.question == "מהו הסכום?" and updated.id == "Q0001"
    assert updated.review_status == "pending"
    assert updated.sources[0].source_id == "a.md#chunk-1"
    assert "הסכום הוא 100 שקלים וגם 50 שקלים נוספים" in updated.reviewer_notes  # the team answer is kept
    assert "הערת צוות" in updated.reviewer_notes


def test_reground_refuses_when_nothing_is_supported():
    from chatbot_eval.models import AnswerCompletenessReview

    chunks = [Chunk("a.md#chunk-1", "a.md", "document", "הסכום הוא 100 שקלים לכל עובד.")]
    for review in (
        AnswerCompletenessReview(verdict="contradicted"),  # no correction
        AnswerCompletenessReview(verdict="complete"),  # nothing to rewrite
        AnswerCompletenessReview(  # the correction itself does not validate
            verdict="incomplete", corrected_answer="תשובה", corrected_reference_claims=["תשובה"],
            corrected_source_ids=["a.md#chunk-1"],
            corrected_supporting_quotes=[EvidenceQuote(source_id="a.md#chunk-1", quote="לא קיים במקור")],
        ),
    ):
        updated, reason = SilverSetGenerator(_RewriteLLM(review), "model").reground_one(_team_question(), chunks)
        assert updated is None and reason == "quote_not_verbatim"


def test_reground_one_skips_clarification_task():
    chunks = [Chunk("a.md#chunk-1", "a.md", "document", "טקסט")]

    class NeverCalledLLM:
        def generate(self, prompt, schema, model, *, required_fields=None):
            raise AssertionError("clarification tasks must not reach the model")

    clarify = SilverQuestion(
        id="Q0002", topic="נושא", question="איזה?", expected_answer="לאיזו אוכלוסייה?",
        question_form=QuestionForm.AMBIGUOUS, expected_behavior=ExpectedBehavior.CLARIFY,
        review_status="needs_reground",
    )
    generator = SilverSetGenerator(NeverCalledLLM(), "model")
    updated, reason = generator.reground_one(clarify, chunks)
    assert updated is None
    assert reason == "not_an_answerable_answer_task"


def test_completeness_verification_accepts_complete_answer():
    from chatbot_eval.models import AnswerCompletenessReview

    class ReviewLLM:
        def generate(self, prompt, schema, model):
            assert schema is AnswerCompletenessReview
            return AnswerCompletenessReview(verdict="complete")

    chunks = [Chunk("a#1", "a.md", "document", "המדיניות חלה מחר על כולם")]
    candidate = _candidate()
    updated, valid, verdict = SilverSetGenerator(ReviewLLM(), "model").verify_candidate_completeness(
        candidate, chunks, chunks,
    )
    assert verdict == "complete"
    assert updated is candidate
    assert valid == chunks


def test_completeness_verification_replaces_incomplete_answer_with_validated_correction():
    from chatbot_eval.models import AnswerCompletenessReview, EvidenceQuote as EQ

    class ReviewLLM:
        def generate(self, prompt, schema, model):
            return AnswerCompletenessReview(
                verdict="incomplete",
                reasoning="הראיה כוללת גם את מועד הסיום",
                corrected_answer="המדיניות חלה מחר ומסתיימת בעוד שבוע",
                corrected_reference_claims=["המדיניות חלה מחר", "המדיניות מסתיימת בעוד שבוע"],
                corrected_source_ids=["a#1"],
                corrected_supporting_quotes=[EQ(source_id="a#1", quote="חלה מחר ומסתיימת בעוד שבוע")],
            )

    chunks = [Chunk("a#1", "a.md", "document", "המדיניות חלה מחר ומסתיימת בעוד שבוע על כולם")]
    candidate = _candidate()
    updated, valid, verdict = SilverSetGenerator(ReviewLLM(), "model").verify_candidate_completeness(
        candidate, [chunks[0]], chunks,
    )
    assert verdict == "corrected"
    assert updated.expected_answer == "המדיניות חלה מחר ומסתיימת בעוד שבוע"
    assert updated.reference_claims == ["המדיניות חלה מחר", "המדיניות מסתיימת בעוד שבוע"]
    assert valid == [chunks[0]]


def test_completeness_verification_rejects_when_correction_is_missing_or_invalid():
    from chatbot_eval.models import AnswerCompletenessReview, EvidenceQuote as EQ

    class NoCorrectionLLM:
        def generate(self, prompt, schema, model):
            return AnswerCompletenessReview(verdict="contradicted", reasoning="סותר")

    class BadQuoteLLM:
        def generate(self, prompt, schema, model):
            return AnswerCompletenessReview(
                verdict="incomplete", corrected_answer="תשובה מתוקנת",
                corrected_reference_claims=["טענה"], corrected_source_ids=["a#1"],
                corrected_supporting_quotes=[EQ(source_id="a#1", quote="ציטוט שלא קיים במקור")],
            )

    chunks = [Chunk("a#1", "a.md", "document", "המדיניות חלה מחר על כולם")]
    candidate = _candidate()

    updated, valid, verdict = SilverSetGenerator(NoCorrectionLLM(), "model").verify_candidate_completeness(
        candidate, chunks, chunks,
    )
    assert verdict == "rejected:completeness_contradicted_no_correction"
    assert updated is candidate

    updated, valid, verdict = SilverSetGenerator(BadQuoteLLM(), "model").verify_candidate_completeness(
        candidate, chunks, chunks,
    )
    assert verdict == "rejected:completeness_incomplete_invalid_correction"


def test_generate_runs_completeness_pass_and_records_diagnostics():
    from chatbot_eval.models import AnswerCompletenessReview

    class FakeLLM:
        def generate(self, prompt, schema, model):
            if schema is QuestionBatch:
                return QuestionBatch(questions=[_candidate()])
            if schema is AnswerCompletenessReview:
                return AnswerCompletenessReview(
                    verdict="incomplete",
                    corrected_answer="המדיניות חלה מחר על כל העובדים",
                    corrected_reference_claims=["המדיניות חלה מחר על כל העובדים"],
                    corrected_source_ids=["a#1"],
                    corrected_supporting_quotes=[EvidenceQuote(source_id="a#1", quote="חלה מחר על כל העובדים")],
                )
            raise AssertionError(schema)

    generator = SilverSetGenerator(FakeLLM(), "model")
    chunks = [Chunk("a#1", "a.md", "document", "המדיניות חלה מחר על כל העובדים בשירות")]
    questions, _ = generator.generate(
        chunks,
        GenerationOptions(
            max_questions=1, min_topic_questions=1, max_topic_share=1,
            unanswerable_ratio=0, verify_answer_completeness=True,
        ),
        bundle=_bundle(chunks, [("נושא", 5, ["a#1"])]),
    )

    assert len(questions) == 1
    assert questions[0].expected_answer == "המדיניות חלה מחר על כל העובדים"
    diagnostics = generator.last_generation_diagnostics["answer_completeness_verification"]
    assert diagnostics["enabled"] is True
    assert diagnostics["outcomes"].get("corrected") == 1


def test_generate_completeness_pass_off_by_default_makes_no_review_call():
    class FakeLLM:
        def generate(self, prompt, schema, model):
            if schema is QuestionBatch:
                return QuestionBatch(questions=[_candidate()])
            raise AssertionError(f"unexpected schema {schema}")

    generator = SilverSetGenerator(FakeLLM(), "model")
    chunks = [Chunk("a#1", "a.md", "document", "המדיניות חלה מחר על כולם")]
    questions, _ = generator.generate(
        chunks,
        GenerationOptions(
            max_questions=1, min_topic_questions=1, max_topic_share=1,
            unanswerable_ratio=0,
        ),
        bundle=_bundle(chunks, [("נושא", 5, ["a#1"])]),
    )
    assert len(questions) == 1
    assert generator.last_generation_diagnostics["answer_completeness_verification"] == {"enabled": False}


def test_quote_validation_tolerates_markdown_and_hebrew_punctuation_but_not_rewording():
    chunks = {"a#1": Chunk("a#1", "a.md", "document", '- **עובדים נשואים:** זכאים למענק בסך 500 ש״ח\u200e בחודש.')}
    tolerant = _candidate(quotes=[EvidenceQuote(source_id="a#1", quote='עובדים נשואים: זכאים למענק בסך 500 ש"ח בחודש')])
    assert validate_candidate(tolerant, chunks)[1] is None

    reworded = _candidate(quotes=[EvidenceQuote(source_id="a#1", quote="עובדים נשואים זכאים למענק של 500 ש״ח")])
    assert validate_candidate(reworded, chunks)[1] == "quote_not_verbatim"

    formatting_only = _candidate(quotes=[EvidenceQuote(source_id="a#1", quote="**:**")])
    assert validate_candidate(formatting_only, chunks)[1] == "quote_not_verbatim"


def test_a_window_is_offered_only_the_types_its_chunks_can_support():
    from chatbot_eval.generator import _TopicResult

    prompts: list[str] = []

    class FakeLLM:
        def generate(self, prompt, schema, model):
            prompts.append(prompt)
            return QuestionBatch(questions=[])

    chunks = [
        Chunk("a#1", "a.md", "document", "המדיניות חלה מחר על כולם"),
        Chunk("b#1", "b.md", "document", "מענק חודשי לעובד בודד בסך 500 שקלים"),
    ]
    options = GenerationOptions(
        max_questions=1, min_topic_questions=1, max_topic_share=1,
        unanswerable_ratio=0, max_candidate_rounds=1,
    )
    remaining = Counter({"basic_knowledge": 2, "cross_document": 2, "document_wide": 1})
    generator = SilverSetGenerator(FakeLLM(), "model")
    generator._generate_answerable_window(
        GraphTopic("נושא", "", 5, ["a#1", "b#1"]), chunks[:1], ["a#1"], 1, chunks, options,
        _TopicResult(type_remaining=remaining),
    )
    assert 'supports them: {"basic_knowledge": 2}.' in prompts[0]
    assert remaining["cross_document"] == 2  # still owed to a window that can supply it

    prompts.clear()
    generator._generate_answerable_window(
        GraphTopic("נושא", "", 5, ["a#1", "b#1"]), chunks, ["a#1", "b#1"], 1, chunks, options,
        _TopicResult(type_remaining=remaining),
    )
    assert '"basic_knowledge": 2, "cross_document": 2' in prompts[0]


def _tolerant_options():
    return GenerationOptions(
        max_questions=4, min_topic_questions=1, max_topic_share=1,
        unanswerable_ratio=0, max_candidate_rounds=6, continue_on_call_failure=True,
    )


def test_repeated_identical_call_failures_abort_the_run_instead_of_burning_every_round():
    from chatbot_eval.generator import RepeatedCallFailure

    class QuotaLLM:
        calls = 0

        def generate(self, prompt, schema, model):
            self.calls += 1
            raise RuntimeError("quota exhausted for request 4821")

    llm = QuotaLLM()
    chunks = [Chunk("a#1", "a.md", "document", "המדיניות חלה מחר על כולם")]
    generator = SilverSetGenerator(llm, "model", max_consecutive_call_failures=3)
    with pytest.raises(RepeatedCallFailure, match="3 consecutive"):
        generator.generate(chunks, _tolerant_options(), bundle=_bundle(chunks, [("נושא", 5, ["a#1"])]))
    assert llm.calls == 3


def test_failures_that_differ_or_are_interrupted_by_a_success_do_not_trip_the_breaker():
    class FlakyLLM:
        calls = 0

        def generate(self, prompt, schema, model):
            self.calls += 1
            if self.calls % 3 == 0:
                return QuestionBatch(questions=[])
            raise RuntimeError(f"transient failure {'x' * self.calls}")

    llm = FlakyLLM()
    chunks = [Chunk("a#1", "a.md", "document", "המדיניות חלה מחר על כולם")]
    generator = SilverSetGenerator(llm, "model", max_consecutive_call_failures=3)
    questions, _ = generator.generate(chunks, _tolerant_options(), bundle=_bundle(chunks, [("נושא", 5, ["a#1"])]))
    assert questions == [] and llm.calls > 3
    assert generator.last_generation_diagnostics["rejected"]["llm_call_failed"] >= 2


def test_answers_that_cite_the_document_are_detected_but_plain_mentions_are_not():
    from chatbot_eval.grounding import refers_to_document

    for text in ("לפי המסמך המענק משולם מדי חודש", "במסמך מצוין שהמענק חודשי", "על־פי המסמכים יש להגיש בקשה",
                 "המענק, כפי שמופיע במסמך, משולם בחודש"):
        assert refers_to_document(text), text
    for text in ("יש להגיש מסמך חתום למשרד", "המענק משולם מדי חודש", ""):
        assert not refers_to_document(text), text


def test_generation_rejects_answers_that_refer_to_the_document_and_counts_them():
    class FakeLLM:
        calls = 0

        def generate(self, prompt, schema, model):
            self.calls += 1
            if self.calls == 1:
                return QuestionBatch(questions=[
                    _candidate().model_copy(update={"expected_answer": "לפי המסמך המדיניות חלה מחר"}),
                ])
            return QuestionBatch(questions=[_candidate()])

    chunks = [Chunk("a#1", "a.md", "document", "המדיניות חלה מחר על כולם")]
    generator = SilverSetGenerator(FakeLLM(), "model")
    questions, _ = generator.generate(
        chunks,
        GenerationOptions(
            max_questions=1, min_topic_questions=1, max_topic_share=1,
            unanswerable_ratio=0, max_candidate_rounds=2,
        ),
        bundle=_bundle(chunks, [("נושא", 5, ["a#1"])]),
    )
    assert [q.expected_answer for q in questions] == ["המדיניות חלה מחר"]
    assert generator.last_generation_diagnostics["rejected"]["answer_refers_to_document"] == 1


def test_quote_shorter_than_the_word_minimum_is_rejected_unless_the_check_is_off():
    chunks = {"a#1": Chunk("a#1", "a.md", "document", "המדיניות חלה מחר על כולם")}
    fragment = _candidate(quotes=[EvidenceQuote(source_id="a#1", quote="חלה מחר")])
    assert validate_candidate(fragment, chunks)[1] == "quote_too_short"
    assert validate_candidate(fragment, chunks, min_quote_words=3)[1] == "quote_too_short"
    assert validate_candidate(fragment, chunks, min_quote_words=2)[1] is None
    assert validate_candidate(fragment, chunks, min_quote_words=0)[1] is None
    # A fragment that is not in the source is still reported as not verbatim, first.
    invented = _candidate(quotes=[EvidenceQuote(source_id="a#1", quote="לא קיים")])
    assert validate_candidate(invented, chunks)[1] == "quote_not_verbatim"


def test_generator_applies_its_configured_quote_minimum_and_counts_the_rejection():
    class FakeLLM:
        def generate(self, prompt, schema, model):
            return QuestionBatch(questions=[_candidate(quotes=[EvidenceQuote(source_id="a#1", quote="חלה מחר")])])

    chunks = [Chunk("a#1", "a.md", "document", "המדיניות חלה מחר על כולם")]
    options = GenerationOptions(
        max_questions=1, min_topic_questions=1, max_topic_share=1,
        unanswerable_ratio=0, max_candidate_rounds=1,
    )
    strict = SilverSetGenerator(FakeLLM(), "model")
    assert strict.generate(chunks, options, bundle=_bundle(chunks, [("נושא", 5, ["a#1"])]))[0] == []
    assert strict.last_generation_diagnostics["rejected"].get("quote_too_short", 0) >= 1

    lenient = SilverSetGenerator(FakeLLM(), "model", min_quote_words=2)
    assert len(lenient.generate(chunks, options, bundle=_bundle(chunks, [("נושא", 5, ["a#1"])]))[0]) == 1


def test_graph_quotas_follow_cluster_size_not_coarse_importance():
    from chatbot_eval.quotas import allocate_graph_quotas

    topics = [
        GraphTopic(name="big", description="", importance=3, node_ids=[f"b{i}" for i in range(14)]),
        GraphTopic(name="small", description="", importance=2, node_ids=["s1", "s2", "s3"]),
    ]
    quotas = allocate_graph_quotas(topics, total=17, minimum=1, max_share=1)
    assert quotas == {"big": 14, "small": 3}


def test_large_topic_evidence_is_spread_over_windows_so_every_node_is_shown():
    rendered_ids: list[set[str]] = []

    class FakeLLM:
        def generate(self, prompt, schema, model):
            ids = set(re.findall(r"\[SOURCE_ID: (.*?)\]", prompt))
            rendered_ids.append(ids)
            source = sorted(ids)[0]
            return QuestionBatch(questions=[GeneratedQuestion(
                question=f"שאלה על {source} בנושא ייחודי", expected_answer="תשובה", answerable=True,
                difficulty="easy", rationale="r", source_ids=[source], reference_claims=["תשובה"],
                supporting_quotes=[EvidenceQuote(source_id=source, quote="עובדה ראשונה בדיקה זו")],
            )])

    chunks = [Chunk(f"d{i}#1", f"d{i}.md", "document", f"עובדה ראשונה בדיקה זו {i}") for i in range(6)]
    generator = SilverSetGenerator(FakeLLM(), "test")
    questions, _ = generator.generate(
        chunks,
        GenerationOptions(
            max_questions=3, min_topic_questions=1, max_topic_share=1,
            unanswerable_ratio=0, max_candidate_rounds=1, max_cluster_nodes=2,
        ),
        bundle=_bundle(chunks, [("נושא", 5, [c.id for c in chunks])]),
    )

    assert len(questions) == 3
    assert set().union(*rendered_ids) == {c.id for c in chunks}
    assert set(generator.last_generation_diagnostics["rendered_source_ids"]["נושא"]) == {c.id for c in chunks}


def test_retry_prompt_lists_already_accepted_questions_and_extra_candidates_are_used():
    prompts = []

    class FakeLLM:
        def generate(self, prompt, schema, model):
            prompts.append(prompt)
            if len(prompts) == 1:
                # Asked for two; the first is invalid and the extra third candidate replaces it.
                return QuestionBatch(questions=[
                    _candidate(quotes=[EvidenceQuote(source_id="a#1", quote="לא קיים")]),
                    _candidate(),
                    GeneratedQuestion(
                        question="על מי חלה המדיניות?", expected_answer="על כולם", answerable=True,
                        difficulty="easy", rationale="r", source_ids=["a#1"], reference_claims=["על כולם"],
                        supporting_quotes=[EvidenceQuote(source_id="a#1", quote="חלה מחר על כולם")],
                    ),
                ])
            raise AssertionError("quota already met; no retry expected")

    chunks = [Chunk("a#1", "a.md", "document", "המדיניות חלה מחר על כולם")]
    questions, _ = SilverSetGenerator(FakeLLM(), "test").generate(
        chunks,
        GenerationOptions(
            max_questions=2, min_topic_questions=1, max_topic_share=1,
            unanswerable_ratio=0, max_candidate_rounds=2,
        ),
        bundle=_bundle(chunks, [("נושא", 5, ["a#1"])]),
    )
    assert len(questions) == 2 and len(prompts) == 1

    from chatbot_eval.generation_prompts import render_retry_feedback
    feedback = render_retry_feedback(["quote_not_verbatim: x"], ["מה המדיניות?"])
    assert "ALREADY ACCEPTED" in feedback and "מה המדיניות?" in feedback and "quote_not_verbatim" in feedback


def test_merge_keeps_existing_ids_and_drops_orphaned_variants():
    from chatbot_eval.question_sets import merge_question_sets

    existing = [
        SilverQuestion(id="Q0001", topic="t", question="כמה ימי חופשה מגיעים לעובד?", expected_answer="20"),
        SilverQuestion(id="Q0002", topic="t", question="מי מאשר יציאה לחופשה?", expected_answer="המפקד"),
    ]
    new = [
        SilverQuestion(id="Q0001", topic="t", question="כמה ימי חופשה מגיעים לעובד", expected_answer="20"),
        SilverQuestion(id="Q0002", topic="שכר", question="כיצד מחושב התמריץ הכספי?", expected_answer="לפי קבוצה"),
        SilverQuestion(id="Q0003", topic="t", question="כמה חופש יש לי?", expected_answer="20",
                       question_form=QuestionForm.NATURAL_USER, parent_question_id="Q0001"),
        SilverQuestion(id="Q0004", topic="שכר", question="איך מחשבים לי את התמריץ?", expected_answer="לפי קבוצה",
                       question_form=QuestionForm.NATURAL_USER, parent_question_id="Q0002"),
    ]
    merged, diag = merge_question_sets(existing, new)

    assert [q.id for q in merged[:2]] == ["Q0001", "Q0002"]
    assert merged[2].id.startswith("Q-") and merged[3].id.startswith("V-")
    assert merged[2].question == "כיצד מחושב התמריץ הכספי?"
    assert merged[3].parent_question_id == merged[2].id
    assert diag["new_dropped_duplicate"] == 1 and diag["new_dropped_orphan_variant"] == 1


def test_revary_preserves_kept_ids_and_avoids_sequential_collisions():
    edited = SilverQuestion(id="Q-reviewed", topic="t", question="שאלה שנערכה בביקורת", expected_answer="תשובה",
                            reference_claims=["תשובה"])
    sequential = [
        SilverQuestion(id="Q0001", topic="t", question="שאלה קנונית", expected_answer="תשובה", reference_claims=["תשובה"]),
        SilverQuestion(id="Q0003", topic="t", question="שאלה גבולית", expected_answer="חסר מידע", answerable=False,
                       expected_behavior=ExpectedBehavior.ABSTAIN, question_type=QuestionType.UNANSWERABLE),
        SilverQuestion(id="Q0002", topic="t", question="ניסוח ישן", expected_answer="תשובה",
                       question_form=QuestionForm.NATURAL_USER, parent_question_id="Q0001"),
    ]

    class VarLLM:
        def __init__(self, parent):
            self.parent = parent

        def generate(self, prompt, schema, model):
            return VariationBatch(variations=[GeneratedVariation(
                source_question_id=self.parent, question="ניסוח חדש וטבעי לגמרי",
                question_form="natural_user", rationale="r", kept_claim_ids=[1],
            )])

    merged, _ = SilverSetGenerator(VarLLM("Q-reviewed"), "m").regenerate_variations(
        [edited], variation_budget=1, ambiguous_variation_share=0, max_candidate_rounds=1,
    )
    assert merged[0].id == "Q-reviewed"
    assert merged[1].parent_question_id == "Q-reviewed" and merged[1].id.startswith("V-")

    merged, _ = SilverSetGenerator(VarLLM("Q0001"), "m").regenerate_variations(
        sequential, variation_budget=1, ambiguous_variation_share=0, max_candidate_rounds=1,
    )
    assert len({q.id for q in merged}) == len(merged)
    assert merged[0].id == "Q0001" and merged[-1].id.startswith("V-")


def _boundary(question, kind="missing_detail"):
    return GeneratedQuestion(
        question=question, expected_answer="המידע חסר במסמכים", answerable=False, difficulty="medium",
        rationale="גבול", source_ids=["a#1"], reference_claims=[], question_type=QuestionType.UNANSWERABLE,
        boundary_kind=kind,
    )


def test_boundary_questions_record_kind_and_are_checked_against_the_whole_corpus():
    from chatbot_eval.models import AnswerabilityCheck

    checks = []

    class FakeLLM:
        def generate(self, prompt, schema, model):
            if schema is AnswerabilityCheck:
                checks.append(prompt)
                return AnswerabilityCheck(answerable_from_evidence="כמה מענק" in prompt)
            if "boundary questions" in prompt:
                return QuestionBatch(questions=[
                    _boundary("כמה מענק חודשי מקבל עובד בודד?"),
                    _boundary("האם מגיעה לי תוספת על כל יום שבת?", kind="false_premise"),
                ])
            return QuestionBatch(questions=[_candidate()])

    chunks = [
        Chunk("a#1", "a.md", "document", "המדיניות חלה מחר על כולם"),
        Chunk("b#1", "b.md", "document", "מענק חודשי לעובד בודד בסך 500 שקלים"),
    ]
    generator = SilverSetGenerator(FakeLLM(), "test")
    questions, _ = generator.generate(
        chunks,
        GenerationOptions(
            max_questions=2, min_topic_questions=1, max_topic_share=1,
            unanswerable_ratio=0.5, max_candidate_rounds=1, verify_unanswerable=True,
        ),
        bundle=_bundle(chunks, [("נושא", 5, ["a#1"])]),
    )

    boundary = [q for q in questions if q.expected_behavior == ExpectedBehavior.ABSTAIN]
    assert [q.boundary_kind for q in boundary] == ["false_premise"]
    diagnostics = generator.last_generation_diagnostics
    assert diagnostics["rejected"]["boundary_answerable_in_corpus"] == 1
    assert diagnostics["accepted_by_boundary_kind"] == {"false_premise": 1}
    assert diagnostics["boundary_evidence_scope"] == "cluster_excerpts+corpus_retrieval_check"
    assert "b#1" in checks[0]


def test_closed_book_check_tags_or_drops_questions_answerable_without_evidence():
    from chatbot_eval.models import ClosedBookAnswer, ClosedBookGrade

    class FakeLLM:
        def generate(self, prompt, schema, model):
            if schema is ClosedBookAnswer:
                return ClosedBookAnswer(answer="מחר" if "המדיניות" in prompt else "לא יודע")
            if schema is ClosedBookGrade:
                return ClosedBookGrade(claims_correctly_stated=1 if "CANDIDATE ANSWER:\nמחר" in prompt else 0)
            return QuestionBatch(questions=[
                _candidate(),
                GeneratedQuestion(
                    question="על מי חלה ההוראה?", expected_answer="על כולם", answerable=True, difficulty="easy",
                    rationale="r", source_ids=["a#1"], reference_claims=["על כולם"],
                    supporting_quotes=[EvidenceQuote(source_id="a#1", quote="חלה מחר על כולם")],
                ),
            ])

    chunks = [Chunk("a#1", "a.md", "document", "המדיניות חלה מחר על כולם")]
    generator = SilverSetGenerator(FakeLLM(), "test")
    questions, _ = generator.generate(
        chunks,
        GenerationOptions(
            max_questions=1, min_topic_questions=1, max_topic_share=1,
            unanswerable_ratio=0, max_candidate_rounds=1, closed_book_check="reject",
        ),
        bundle=_bundle(chunks, [("נושא", 5, ["a#1"])]),
    )
    assert [q.question for q in questions] == ["על מי חלה ההוראה?"]
    assert generator.last_generation_diagnostics["rejected"]["answerable_without_evidence"] == 1

    tagged, _ = SilverSetGenerator(FakeLLM(), "test").generate(
        chunks,
        GenerationOptions(
            max_questions=1, min_topic_questions=1, max_topic_share=1,
            unanswerable_ratio=0, max_candidate_rounds=1, closed_book_check="tag",
        ),
        bundle=_bundle(chunks, [("נושא", 5, ["a#1"])]),
    )
    assert [(q.question, q.closed_book_answerable) for q in tagged] == [("מה המדיניות?", True)]


def test_failed_calls_abort_by_default_and_are_reported_when_tolerated():
    import pytest

    class FailingLLM:
        def generate(self, prompt, schema, model):
            raise RuntimeError("gateway unavailable")

    chunks = [Chunk("a#1", "a.md", "document", "המדיניות חלה מחר על כולם")]
    base = dict(max_questions=1, min_topic_questions=1, max_topic_share=1,
                unanswerable_ratio=0, max_candidate_rounds=2)
    with pytest.raises(RuntimeError):
        SilverSetGenerator(FailingLLM(), "test").generate(
            chunks, GenerationOptions(**base), bundle=_bundle(chunks, [("נושא", 5, ["a#1"])]),
        )
    generator = SilverSetGenerator(FailingLLM(), "test")
    questions, _ = generator.generate(
        chunks, GenerationOptions(**base, continue_on_call_failure=True),
        bundle=_bundle(chunks, [("נושא", 5, ["a#1"])]),
    )
    assert questions == []
    assert generator.last_generation_diagnostics["rejected"]["llm_call_failed"] == 2


def test_type_targets_relax_on_the_final_refill_round():
    class FakeLLM:
        def generate(self, prompt, schema, model):
            return QuestionBatch(questions=[_candidate()])

    chunks = [Chunk("a#1", "a.md", "document", "המדיניות חלה מחר על כולם")]
    generator = SilverSetGenerator(FakeLLM(), "test")
    questions, _ = generator.generate(
        chunks,
        GenerationOptions(
            max_questions=1, min_topic_questions=1, max_topic_share=1, unanswerable_ratio=0,
            max_candidate_rounds=2, question_type_targets=((QuestionType.TOPIC_INTEGRATION.value, 1.0),),
        ),
        bundle=_bundle(chunks, [("נושא", 5, ["a#1"])]),
    )
    assert len(questions) == 1
    diagnostics = generator.last_generation_diagnostics
    assert diagnostics["rejected"]["question_type_over_target"] == 1
    assert diagnostics["events"]["question_type_target_relaxed"] == 1


def test_variations_are_generated_in_parent_batches():
    prompts = []

    class FakeLLM:
        def generate(self, prompt, schema, model):
            prompts.append(prompt)
            parent = re.findall(r'"id": "(Q\d)"', prompt)[0]
            return VariationBatch(variations=[GeneratedVariation(
                source_question_id=parent, question=f"ניסוח טבעי ושונה לגמרי עבור {parent}",
                question_form="natural_user", rationale="r",
            )])

    parents = [
        SilverQuestion(id=f"Q{i}", topic="t", question=f"שאלה קנונית מספר {i}", expected_answer="תשובה")
        for i in (1, 2, 3)
    ]
    variations = SilverSetGenerator(FakeLLM(), "m").generate_variations(
        parents, variation_budget=2, ambiguous_variation_share=0, max_candidate_rounds=1, batch_size=2,
    )
    assert len(prompts) == 2
    assert '"Q3"' not in prompts[0] and '"Q3"' in prompts[1]
    assert [v.parent_question_id for v in variations] == ["Q1", "Q3"]


def test_a_variant_that_repeats_a_canonical_or_excluded_question_is_a_lexical_duplicate():
    class FakeLLM:
        def generate(self, prompt, schema, model):
            return VariationBatch(variations=[
                GeneratedVariation(
                    source_question_id="Q1", question="כמה ימי חופש מגיעים לעובד חדש בשנה הראשונה?",
                    question_form="natural_user", rationale="r", kept_claim_ids=[1],
                ),
                GeneratedVariation(
                    source_question_id="Q1", question="מהם תנאי הפטור מתורנות בסוף השבוע?",
                    question_form="natural_user", rationale="r", kept_claim_ids=[1],
                ),
            ])

    parents = [SilverQuestion(
        id="Q1", topic="t", question="כמה ימי חופש מגיעים לעובד חדש בשנה?", expected_answer="תשובה",
    )]
    rejected: Counter = Counter()
    variations = SilverSetGenerator(FakeLLM(), "m").generate_variations(
        parents, variation_budget=2, ambiguous_variation_share=0, max_candidate_rounds=1,
        excluded_questions=("מהם תנאי הפטור מתורנות בסוף השבוע",), rejected=rejected,
    )
    assert variations == [] and rejected["duplicate_variation"] == 2


def test_duplicate_index_tokenizes_once_and_sees_later_additions():
    index = DuplicateIndex(["כמה ימי חופש מגיעים לעובד?"])
    assert index.lexical("כמה ימי חופש מגיעים לעובד")
    assert not index.lexical("מהם תנאי הפטור מתורנות")
    index.add("מהם תנאי הפטור מתורנות?")
    assert index.lexical("מהם תנאי הפטור מתורנות")
    assert index.texts == ["כמה ימי חופש מגיעים לעובד?", "מהם תנאי הפטור מתורנות?"]
    assert not DuplicateIndex(["שאלה אחת על שכר"], threshold=1.01).lexical("שאלה אחת על שכר")


def test_the_semantic_pool_of_a_variant_is_variants_only_but_a_window_includes_excluded_questions():
    seen: list[list[str]] = []

    class Recorder:
        def embed(self, texts):
            seen.append(list(texts))
            return [[1.0, 0.0] if i == 0 else [0.0, 1.0] for i, _ in enumerate(texts)]

    class FakeLLM:
        def generate(self, prompt, schema, model):
            return VariationBatch(variations=[GeneratedVariation(
                source_question_id="Q1", question="ניסוח טבעי ושונה לגמרי של השאלה",
                question_form="natural_user", rationale="r",
            )])

    generator = SilverSetGenerator(FakeLLM(), "m", embedder=Recorder())
    parents = [SilverQuestion(id="Q1", topic="t", question="שאלה קנונית על חופשה", expected_answer="תשובה")]
    existing_variant = SilverQuestion(
        id="V1", topic="t", question="וריאנט קיים של שאלה אחרת", expected_answer="", parent_question_id="Q9",
        question_form=QuestionForm.NATURAL_USER,
    )
    generator.generate_variations(
        parents, variation_budget=2, ambiguous_variation_share=0, max_candidate_rounds=1,
        excluded_questions=("שאלה שנבדקה בעבר",), existing_variants=[existing_variant],
    )
    assert seen == [["ניסוח טבעי ושונה לגמרי של השאלה", "וריאנט קיים של שאלה אחרת"]]

    seen.clear()
    window_index = _TopicResult().duplicates(("שאלה שנבדקה בעבר",))
    assert generator._duplicate_reason("שאלה חדשה לחלוטין", window_index, 0.9) is None
    assert seen == [["שאלה חדשה לחלוטין", "שאלה שנבדקה בעבר"]]


def test_semantic_duplicates_are_rejected_when_an_embedder_is_configured():
    class FakeLLM:
        def generate(self, prompt, schema, model):
            return QuestionBatch(questions=[
                _candidate(),
                GeneratedQuestion(
                    question="מתי נכנס לתוקף הנוהל?", expected_answer="מחר", answerable=True, difficulty="easy",
                    rationale="r", source_ids=["a#1"], reference_claims=["מחר"],
                    supporting_quotes=[EvidenceQuote(source_id="a#1", quote="המדיניות חלה מחר על")],
                ),
            ])

    class SameVector:
        def embed(self, texts):
            return [[1.0, 0.0] for _ in texts]

    chunks = [Chunk("a#1", "a.md", "document", "המדיניות חלה מחר על כולם")]
    generator = SilverSetGenerator(FakeLLM(), "test", embedder=SameVector())
    questions, _ = generator.generate(
        chunks,
        GenerationOptions(
            max_questions=2, min_topic_questions=1, max_topic_share=1,
            unanswerable_ratio=0, max_candidate_rounds=1,
        ),
        bundle=_bundle(chunks, [("נושא", 5, ["a#1"])]),
    )
    assert len(questions) == 1
    assert generator.last_generation_diagnostics["rejected"]["semantic_duplicate"] == 1


def _topic_question(source_id: str, text: str) -> GeneratedQuestion:
    return GeneratedQuestion(
        question=text, expected_answer="תשובה", answerable=True, difficulty="easy", rationale="r",
        source_ids=[source_id], reference_claims=["תשובה"],
        supporting_quotes=[EvidenceQuote(source_id=source_id, quote="עובדה ראשונה בדיקה זו")],
    )


def test_concurrent_generation_matches_sequential_and_deduplicates_across_topics():
    class FakeLLM:
        def generate(self, prompt, schema, model):
            source = re.findall(r"\[SOURCE_ID: (.*?)\]", prompt)[0]
            return QuestionBatch(questions=[
                _topic_question(source, f"שאלה ייחודית על המקור {source}"),
                _topic_question(source, "שאלה משותפת לכל הנושאים במסמכים"),
            ])

    chunks = [Chunk(f"d{i}#1", f"d{i}.md", "document", f"עובדה ראשונה בדיקה זו {i}") for i in range(4)]
    bundle = _bundle(chunks, [(f"נושא {i}", 3, [f"d{i}#1"]) for i in range(4)])

    def run(concurrency):
        generator = SilverSetGenerator(FakeLLM(), "test")
        questions, _ = generator.generate(chunks, GenerationOptions(
            max_questions=8, min_topic_questions=2, max_topic_share=1,
            unanswerable_ratio=0, max_candidate_rounds=1, concurrency=concurrency,
        ), bundle=bundle)
        return questions

    sequential, concurrent = run(1), run(4)
    shared = [q for q in concurrent if "משותפת" in q.question]
    assert len(shared) == 1 and shared[0].topic == "נושא 0"
    assert len(concurrent) == 5
    # Topic workers are independent and merged in topic order, so concurrency cannot change the output.
    assert [(q.id, q.topic, q.question) for q in concurrent] == [(q.id, q.topic, q.question) for q in sequential]


def test_evidence_windows_cover_every_node_within_size_and_call_limits():
    from chatbot_eval.evidence import evidence_windows, window_goals

    for nodes in (1, 5, 12, 13, 25, 38, 60):
        node_ids = [f"n{i}" for i in range(nodes)]
        for wanted in (0, 1, 2, 7, 30, 90):
            windows = evidence_windows(node_ids, 12, wanted, per_call=8)
            assert [n for window in windows for n in window] == node_ids
            assert all(0 < len(window) <= 12 for window in windows)
            goals = window_goals(windows, wanted)
            assert sum(goals) == wanted

    weighted = window_goals([["a"], ["b"]], 10, {"a": 9.0, "b": 1.0})
    assert weighted == [9, 1]


def test_large_quota_on_small_topic_is_split_into_bounded_calls():
    counts = []

    class FakeLLM:
        def generate(self, prompt, schema, model):
            count = int(re.search(r"Create at most (\d+)", prompt).group(1))
            counts.append(count)
            sources = re.findall(r"\[SOURCE_ID: (.*?)\]", prompt)
            return QuestionBatch(questions=[
                _topic_question(sources[0], " ".join(f"מילה{len(counts)}x{i}x{j}" for j in range(5)))
                for i in range(count)
            ])

    chunks = [Chunk(f"d{i}#1", f"d{i}.md", "document", f"עובדה ראשונה בדיקה זו {i}") for i in range(3)]
    questions, _ = SilverSetGenerator(FakeLLM(), "test").generate(chunks, GenerationOptions(
        max_questions=40, min_topic_questions=1, max_topic_share=1,
        unanswerable_ratio=0, max_candidate_rounds=1, questions_per_call=8,
    ), bundle=_bundle(chunks, [("נושא", 3, [c.id for c in chunks])]))
    assert max(counts) <= 8 and sum(counts) == 40
    assert len(questions) == 40


def test_natural_variant_must_be_simpler_than_its_parent():
    parent = SilverQuestion(
        id="Q1", topic="t", expected_answer="תשובה",
        question="מהם המסמכים שעובד נדרש להכין ולהגיש לצורך עדכון השכלה במערכות של הארגון?",
    )

    class FakeLLM:
        def generate(self, prompt, schema, model):
            return VariationBatch(variations=[
                GeneratedVariation(source_question_id="Q1", question_form="natural_user", rationale="r",
                                   question="אילו מסמכים עובד צריך להכין ולהגיש כדי לעדכן השכלה במערכות של הארגון?"),
                GeneratedVariation(source_question_id="Q1", question_form="natural_user", rationale="r",
                                   question="מה להגיש כדי שיזינו לי תואר?"),
            ])

    rejected = Counter()
    variations = SilverSetGenerator(FakeLLM(), "m").generate_variations(
        [parent], variation_budget=1, ambiguous_variation_share=0, max_candidate_rounds=1, rejected=rejected,
    )
    assert [v.question for v in variations] == ["מה להגיש כדי שיזינו לי תואר?"]
    assert rejected["natural_not_simpler"] == 1


def _user_facing_set():
    answerable = SilverQuestion(
        id="Q1", topic="t", expected_answer="מגישים טופס א׳ ומקבלים החזר תוך חודש",
        question="מהו הנוהל להגשת בקשה להחזר הוצאות נסיעה ותוך כמה זמן מתקבל ההחזר בפועל?",
        reference_claims=["מגישים טופס א׳", "ההחזר מתקבל תוך חודש"],
    )
    boundary = SilverQuestion(
        id="U1", topic="t", question="מהו מספר הטלפון הישיר של מדור ההחזרים בבסיס הקליטה והמיון?",
        expected_answer="מספר הטלפון אינו מופיע במסמכים", answerable=False,
        expected_behavior=ExpectedBehavior.ABSTAIN, question_type=QuestionType.UNANSWERABLE,
        boundary_kind="missing_detail",
    )
    return answerable, boundary


def test_user_facing_mode_phrases_every_parent_keeps_claim_subsets_and_marks_anchors():
    answerable, boundary = _user_facing_set()
    prompts: list[str] = []

    class FakeLLM:
        def generate(self, prompt, schema, model):
            prompts.append(prompt)
            return VariationBatch(variations=[
                GeneratedVariation(source_question_id="Q1", question_form="natural_user", rationale="r",
                                   question="איך מגישים החזר נסיעות?", kept_claim_ids=[1]),
                GeneratedVariation(source_question_id="U1", question_form="natural_user", rationale="r",
                                   question="מה הטלפון של מדור ההחזרים?"),
                GeneratedVariation(source_question_id="U1", question_form="ambiguous", rationale="r",
                                   question="למי מתקשרים?", required_clarification="באיזה נושא?"),
            ])

    merged, diagnostics = SilverSetGenerator(FakeLLM(), "m").regenerate_variations(
        [answerable, boundary], variation_budget=0, max_candidate_rounds=1,
        mode="user_facing",
    )
    natural = {q.parent_question_id: q for q in merged if q.question_form == QuestionForm.NATURAL_USER}
    assert set(natural) == {"Q1", "U1"}
    assert natural["Q1"].reference_claims == ["מגישים טופס א׳"]
    assert natural["U1"].expected_behavior == ExpectedBehavior.ABSTAIN and not natural["U1"].answerable
    assert natural["U1"].boundary_kind == "missing_detail" and natural["U1"].reference_claims == []
    assert all(q.anchor for q in merged if q.question_form == QuestionForm.CANONICAL)
    assert diagnostics["anchors"] == 2 and diagnostics["parents_without_natural"] == []
    assert diagnostics["rejected"]["ambiguous_from_boundary"] == 1
    assert '"needs_natural": true' in prompts[0] and '"kind": "boundary"' in prompts[0]


def test_user_facing_rejects_boundary_variant_that_became_answerable_and_invalid_claims():
    answerable, boundary = _user_facing_set()

    class FakeLLM:
        def generate(self, prompt, schema, model):
            return VariationBatch(variations=[
                GeneratedVariation(source_question_id="Q1", question_form="natural_user", rationale="r",
                                   question="איך מגישים החזר נסיעות?", kept_claim_ids=[7]),
                GeneratedVariation(source_question_id="U1", question_form="natural_user", rationale="r",
                                   question="איך מקבלים החזר נסיעות?"),
            ])

    rejected = Counter()
    variations = SilverSetGenerator(FakeLLM(), "m").generate_variations(
        [answerable, boundary], variation_budget=0, ambiguous_variation_share=0, max_candidate_rounds=1,
        rejected=rejected, mode="user_facing", boundary_check=lambda text, parent: "החזר" in text,
    )
    assert variations == []
    assert rejected["invalid_kept_claims"] == 1 and rejected["boundary_variant_answerable"] == 1


def test_keep_existing_only_fills_missing_natural_variants():
    answerable, boundary = _user_facing_set()
    existing = SilverQuestion(
        id="V-old", topic="t", question="איך מגישים החזר נסיעות?", expected_answer=answerable.expected_answer,
        reference_claims=answerable.reference_claims, question_form=QuestionForm.NATURAL_USER,
        parent_question_id="Q1", review_status="approved",
    )
    calls: list[str] = []

    class FakeLLM:
        def generate(self, prompt, schema, model):
            calls.append(prompt)
            return VariationBatch(variations=[
                GeneratedVariation(source_question_id="Q1", question_form="natural_user", rationale="r",
                                   question="כמה זמן לוקח ההחזר?", kept_claim_ids=[2]),
                GeneratedVariation(source_question_id="U1", question_form="natural_user", rationale="r",
                                   question="מה הטלפון של מדור ההחזרים?"),
            ])

    merged, diagnostics = SilverSetGenerator(FakeLLM(), "m").regenerate_variations(
        [answerable, boundary, existing], max_candidate_rounds=1, mode="user_facing", keep_existing=True,
    )
    by_parent = Counter(q.parent_question_id for q in merged if q.question_form == QuestionForm.NATURAL_USER)
    assert by_parent == {"Q1": 1, "U1": 1}
    assert any(q.id == "V-old" and q.review_status == "approved" for q in merged)
    assert diagnostics["previous_variants_kept"] == 1 and diagnostics["rejected"]["natural_parent_already_covered"] == 1
    assert '"needs_natural": false' in calls[0]


def test_keep_existing_on_a_complete_user_facing_set_makes_no_calls():
    answerable, boundary = _user_facing_set()
    variants = [
        SilverQuestion(id="V1", topic="t", question="איך מגישים?", expected_answer="x", reference_claims=["x"],
                       question_form=QuestionForm.NATURAL_USER, parent_question_id="Q1"),
        SilverQuestion(id="V2", topic="t", question="מה הטלפון?", expected_answer="y", answerable=False,
                       expected_behavior=ExpectedBehavior.ABSTAIN, question_form=QuestionForm.NATURAL_USER,
                       parent_question_id="U1"),
        SilverQuestion(id="V3", topic="t", question="איך עושים את זה?", expected_answer="באיזה תחום?",
                       question_form=QuestionForm.AMBIGUOUS, expected_behavior=ExpectedBehavior.CLARIFY,
                       parent_question_id="Q1"),
    ]

    class NeverCalled:
        def generate(self, prompt, schema, model):
            raise AssertionError("no variants are missing")

    merged, diagnostics = SilverSetGenerator(NeverCalled(), "m").regenerate_variations(
        [answerable, boundary, *variants], mode="user_facing", keep_existing=True,
    )
    assert len(merged) == 5 and diagnostics["new_variants"] == 0 and diagnostics["anchors"] == 2


def test_standard_mode_never_marks_anchors():
    answerable, _ = _user_facing_set()
    variant = SilverQuestion(
        id="V1", topic="t", question="איך מגישים?", expected_answer="x", reference_claims=["x"],
        question_form=QuestionForm.NATURAL_USER, parent_question_id="Q1",
    )
    answerable.anchor = True
    assert mark_anchors([answerable, variant], "standard") == 0 and not answerable.anchor
    assert mark_anchors([answerable, variant], "user_facing") == 1 and answerable.anchor


def _broad_corpus():
    chunks = [
        Chunk("a.md#chunk-1", "a.md", "d", '---\ntitle: "מענק לעובד בודד"\nsubtitle: "סיוע חודשי"\n---\nעובד בודד מקבל מענק חודשי.'),
        Chunk("b.md#chunk-1", "b.md", "d", '---\ntitle: "דיור לעובדים בודדים"\n---\nעובד בודד זכאי לבית עובד.'),
        Chunk("c.md#chunk-1", "c.md", "d", '---\ntitle: "חופשות"\n---\nעובד בודד זכאי לחופשה מיוחדת פעם בשנה.'),
    ]
    return chunks, _bundle(chunks, [("סיוע לבודדים", 5, ["a.md#chunk-1", "b.md#chunk-1", "c.md#chunk-1"])])


def test_broad_questions_keep_only_document_supported_key_points():
    from chatbot_eval.models import (
        BroadKeyPoint, BroadPointVerdict, BroadQuestionBatch, BroadSupportCheck, GeneratedBroadQuestion,
    )

    chunks, bundle = _broad_corpus()
    prompts: list[str] = []

    def broad(level, scope, question):
        return GeneratedBroadQuestion(
            question=question, level=level, scope=scope, min_key_points=2,
            key_points=[
                BroadKeyPoint(point="מענק חודשי", document_ids=["D01"]),
                BroadKeyPoint(point="בית עובד", document_ids=["D02"]),
                BroadKeyPoint(point="חופשה מיוחדת", document_ids=["D03"]),
                BroadKeyPoint(point="הנחה בתחבורה", document_ids=["D09"]),
            ],
            expected_answer="מענק, דיור וחופשה.", acceptable_clarification="באיזה תחום?",
        )

    class FakeLLM:
        def generate(self, prompt, schema, model):
            prompts.append(prompt)
            if schema is BroadQuestionBatch:
                if "level=topic" in prompt and "TOPIC:" in prompt:
                    return BroadQuestionBatch(questions=[broad("topic", "סיוע לבודדים", "מה יש לבודדים?")])
                return BroadQuestionBatch(questions=[
                    broad("corpus", "", "מה הזכויות שלי?"),
                    broad("population", "עובדים בודדים", "אני עובד בודד, מה מגיע לי?"),
                    broad("topic", "x", "שאלה ברמה הלא נכונה"),
                ])
            assert schema is BroadSupportCheck
            return BroadSupportCheck(uncovered_areas=[], verdicts=[
                BroadPointVerdict(point_id=1, supported=True, answers_question=True, source_ids=["a.md#chunk-1"]),
                BroadPointVerdict(point_id=2, supported=True, answers_question=True, source_ids=["b.md#chunk-1"]),
                BroadPointVerdict(point_id=3, supported=False, answers_question=True),
            ])

    rejected = Counter()
    questions = SilverSetGenerator(FakeLLM(), "m").generate_broad(
        chunks, bundle, corpus_questions=1, population_limit=2, min_points=2, rejected=rejected,
    )
    assert [q.broad_level for q in questions] == ["corpus", "population", "topic"]
    first = questions[0]
    assert first.question_form == QuestionForm.BROAD and first.clarification_acceptable
    assert first.reference_claims == ["מענק חודשי", "בית עובד"] and first.min_key_points == 2
    assert {s.source_id for s in first.sources} == {"a.md#chunk-1", "b.md#chunk-1"}
    assert rejected["broad_point_without_document"] == 3 and rejected["broad_level_over_budget"] == 1
    assert "[D01] מענק לעובד בודד -- סיוע חודשי" in prompts[0]


def test_broad_question_without_enough_supported_points_is_rejected():
    from chatbot_eval.models import (
        BroadKeyPoint, BroadPointVerdict, BroadQuestionBatch, BroadSupportCheck, GeneratedBroadQuestion,
    )

    chunks, bundle = _broad_corpus()

    class FakeLLM:
        def generate(self, prompt, schema, model):
            if schema is BroadQuestionBatch:
                return BroadQuestionBatch(questions=[GeneratedBroadQuestion(
                    question="מה מגיע לי?", level="topic" if "TOPIC:" in prompt else "corpus", min_key_points=2,
                    key_points=[BroadKeyPoint(point=p, document_ids=["D01"]) for p in ("א", "ב", "ג")],
                    expected_answer="x",
                )])
            return BroadSupportCheck(uncovered_areas=[], verdicts=[BroadPointVerdict(point_id=1, supported=True, answers_question=True, source_ids=["a.md#chunk-1"])])

    rejected = Counter()
    assert SilverSetGenerator(FakeLLM(), "m").generate_broad(
        chunks, bundle, corpus_questions=1, population_limit=0, min_points=2, rejected=rejected,
    ) == []
    assert rejected["broad_too_few_supported_points"] == 2


def _broad_llm(check):
    from chatbot_eval.models import BroadKeyPoint, BroadQuestionBatch, GeneratedBroadQuestion

    class FakeLLM:
        def generate(self, prompt, schema, model):
            if schema is BroadQuestionBatch:
                return BroadQuestionBatch(questions=[GeneratedBroadQuestion(
                    question="מה מגיע לי?", level="topic" if "TOPIC:" in prompt else "corpus", min_key_points=2,
                    key_points=[
                        BroadKeyPoint(point="מענק חודשי לעובד בודד", document_ids=["D01"]),
                        BroadKeyPoint(point="בית עובד", document_ids=["D02"]),
                        BroadKeyPoint(point="חופשה מיוחדת", document_ids=["D03"]),
                    ],
                    expected_answer="מענק, דיור וחופשה.",
                )])
            return check(prompt)

    return FakeLLM()


def test_broad_answer_is_rebuilt_from_supported_points_when_a_point_is_dropped():
    from chatbot_eval.models import BroadPointVerdict, BroadSupportCheck

    chunks, bundle = _broad_corpus()

    def check(prompt):
        return BroadSupportCheck(uncovered_areas=[], verdicts=[
            BroadPointVerdict(point_id=1, supported=True, answers_question=True, source_ids=["a.md#chunk-1"]),
            BroadPointVerdict(point_id=2, supported=True, answers_question=True, source_ids=["b.md#chunk-1"]),
            BroadPointVerdict(point_id=3, supported=False, answers_question=True),
        ])

    [question] = SilverSetGenerator(_broad_llm(check), "m").generate_broad(
        chunks, bundle, corpus_questions=1, population_limit=0, min_points=2, rejected=Counter(),
    )[:1]
    assert question.reference_claims == ["מענק חודשי לעובד בודד", "בית עובד"]
    assert "חופשה" not in question.expected_answer
    assert question.expected_answer == "מענק חודשי לעובד בודד; בית עובד"


def test_broad_evidence_is_ranked_inside_the_cited_files_not_the_corpus_top_60():
    from chatbot_eval.models import BroadPointVerdict, BroadSupportCheck

    distractors = [
        Chunk(f"x.md#chunk-{n}", "x.md", "d", "מענק חודשי לעובד בודד. " * 20 + f"מקרה {n}")
        for n in range(1, 71)
    ]
    chunks = [
        Chunk("a.md#chunk-1", "a.md", "d", '---\ntitle: "מסמך"\n---\nסעיף כללי על נהלי העבודה.'),
        Chunk("a.md#chunk-2", "a.md", "d", "פרט קטן: מענק חודשי לעובד בודד משולם עד העשירי בחודש."),
        Chunk("b.md#chunk-1", "b.md", "d", "עובד בודד זכאי לבית עובד."),
        Chunk("c.md#chunk-1", "c.md", "d", "עובד בודד זכאי לחופשה מיוחדת."),
        *distractors,
    ]
    bundle = _bundle(chunks, [("סיוע", 5, [c.id for c in chunks[:4]])])

    def check(prompt):
        # Supported only if the evidence the model is shown contains the real passage.
        shown = "[SOURCE_ID: a.md#chunk-2]" in prompt
        return BroadSupportCheck(uncovered_areas=[], verdicts=[
            BroadPointVerdict(point_id=1, supported=shown, answers_question=True, source_ids=["a.md#chunk-2"] if shown else []),
            BroadPointVerdict(point_id=2, supported=True, answers_question=True, source_ids=["b.md#chunk-1"]),
            BroadPointVerdict(point_id=3, supported=True, answers_question=True, source_ids=["c.md#chunk-1"]),
        ])

    rejected = Counter()
    questions = SilverSetGenerator(_broad_llm(check), "m").generate_broad(
        chunks, bundle, corpus_questions=1, population_limit=0, min_points=3, rejected=rejected,
    )
    assert questions and "מענק חודשי לעובד בודד" in questions[0].reference_claims
    assert rejected["broad_point_unsupported"] == 0


def _topic_options(**overrides):
    return GenerationOptions(
        max_questions=1, min_topic_questions=1, max_topic_share=1, unanswerable_ratio=0,
        max_candidate_rounds=1, requested_topic="חופשת מחלה", max_cluster_nodes=2, context_nodes=0, **overrides,
    )


def test_requested_topic_unmatched_by_any_chunk_fails_instead_of_using_the_whole_corpus():
    import pytest

    chunks = [Chunk(f"a#{n:02d}", "a.md", "d", f"סעיף {n} על הסכמי עבודה") for n in range(1, 6)]

    class NeverCalledLLM:
        def generate(self, prompt, schema, model):
            raise AssertionError("no call may run for a topic nothing matches")

    with pytest.raises(ValueError, match="matches no document"):
        SilverSetGenerator(NeverCalledLLM(), "m").generate(
            chunks, _topic_options(), bundle=_bundle(chunks, [("נושא", 5, [c.id for c in chunks])]),
        )


def test_requested_topic_seeds_rank_rare_terms_above_common_ones():
    prompts: list[str] = []

    class FakeLLM:
        def generate(self, prompt, schema, model):
            prompts.append(prompt)
            return QuestionBatch(questions=[])

    common = [Chunk(f"a#{n:02d}", "a.md", "d", f"חופשת קיץ מספר {n} לכל העובדים") for n in range(1, 21)]
    rare = Chunk("z#1", "z.md", "d", "תנאי מחלה מיוחדים לעובדים")
    chunks = common + [rare]
    generator = SilverSetGenerator(FakeLLM(), "m")
    generator.generate(chunks, _topic_options(), bundle=_bundle(chunks, [("נושא", 5, [c.id for c in common])]))
    assert any("תנאי מחלה מיוחדים" in prompt for prompt in prompts)
    assert generator.last_generation_diagnostics["requested_topic"]["match"] == "retrieval"


def test_embedding_failure_is_retried_and_only_a_persistent_one_disables_dedup_and_is_reported(monkeypatch):
    monkeypatch.setattr("chatbot_eval.retrieval._EMBED_RETRY_DELAY", 0.0)

    class FlakyOnce:
        calls = 0

        def embed(self, texts):
            FlakyOnce.calls += 1
            if FlakyOnce.calls == 1:
                raise RuntimeError("429")
            return [[1.0, 0.0] for _ in texts]

    class Broken:
        def embed(self, texts):
            raise RuntimeError("down")

    class NoLLM:
        pass

    flaky = SilverSetGenerator(NoLLM(), "m", embedder=FlakyOnce())
    assert flaky._semantic_duplicate("שאלה", ["שאלה אחרת"], 0.9) is True
    assert flaky._degraded_summary() == {}

    broken = SilverSetGenerator(NoLLM(), "m", embedder=Broken())
    assert broken._semantic_duplicate("שאלה", ["שאלה אחרת"], 0.9) is False
    assert broken._degraded_summary() == {"semantic_dedup_disabled": "RuntimeError"}

    chunks = [Chunk("a#1", "a.md", "d", "מילה נדירה כאן")]
    dense = SilverSetGenerator(NoLLM(), "m", embedder=Broken())
    dense._retriever(chunks).rank("מילה", 1)
    assert dense._degraded_summary() == {"dense_retrieval_disabled": "RuntimeError"}


def test_generation_options_are_built_from_settings_by_field_name(tmp_path):
    from dataclasses import fields

    from chatbot_eval.config import load_settings

    path = tmp_path / "config.toml"
    path.write_text(
        '[generation]\nmax_questions = 7\nquestions_per_call = 3\nmode = "user_facing"\n'
        "[generation.question_type_targets]\nbasic_knowledge = 1.0\n[evaluation]\nmax_concurrency = 5\n",
        encoding="utf-8",
    )
    settings = load_settings(path, require_api_key=False)
    options = GenerationOptions.from_settings(settings, requested_topic="נושא", max_questions=9)
    assert (options.max_questions, options.requested_topic) == (9, "נושא")  # overrides win
    assert options.questions_per_call == settings.questions_per_call
    assert options.mode == settings.generation_mode and options.concurrency == settings.max_concurrency
    assert options.question_type_targets == tuple(settings.question_type_targets.items())
    # Every option with a setting of the same name takes its value; only per-run fields keep defaults.
    per_run = {"requested_topic", "requested_topic_count", "excluded_questions", "planned_budgets",
               "topic_quotas", "boundary_quotas", "max_questions", "focus_chunk_ids"}
    for item in fields(GenerationOptions):
        if item.name not in per_run and item.name not in ("mode", "concurrency", "question_type_targets"):
            assert getattr(options, item.name) == getattr(settings, item.name), item.name


def test_apportion_rounds_down_then_gives_the_rest_to_the_largest_fractions():
    from chatbot_eval.apportion import apportion

    assert apportion({"a": 1.6, "b": 1.3, "c": 1.1}, 4) == {"a": 2, "b": 1, "c": 1}
    # Equal fractions: tie_break first (smaller wins), otherwise the order of the shares.
    assert apportion({"a": 0.5, "b": 0.5}, 1) == {"a": 1, "b": 0}
    assert apportion({"a": 0.5, "b": 0.5}, 1, tie_break={"a": 2, "b": 1}.get) == {"a": 0, "b": 1}


def test_an_embedder_that_dies_mid_batch_keeps_earlier_semantic_rejections_and_degrades_to_lexical(monkeypatch):
    monkeypatch.setattr("chatbot_eval.retrieval._EMBED_RETRY_DELAY", 0.0)

    class DiesOnSecondCandidate:
        calls = 0

        def embed(self, texts):
            DiesOnSecondCandidate.calls += 1
            if DiesOnSecondCandidate.calls > 1:
                raise RuntimeError("quota exhausted")
            return [[1.0, 0.0] for _ in texts]  # everything is the same vector: a semantic duplicate

    class FakeLLM:
        def generate(self, prompt, schema, model):
            return VariationBatch(variations=[
                GeneratedVariation(
                    source_question_id="Q1", question="ניסוח טבעי ראשון של השאלה", question_form="natural_user",
                    rationale="r",
                ),
                GeneratedVariation(
                    source_question_id="Q2", question="ניסוח טבעי שני של שאלה אחרת", question_form="natural_user",
                    rationale="r",
                ),
            ])

    parents = [
        SilverQuestion(id="Q1", topic="t", question="שאלה קנונית על חופשה", expected_answer="תשובה"),
        SilverQuestion(id="Q2", topic="t", question="שאלה קנונית על שכר", expected_answer="תשובה"),
    ]
    existing_variant = SilverQuestion(
        id="V1", topic="t", question="וריאנט קיים של שאלה שלישית", expected_answer="", parent_question_id="Q9",
        question_form=QuestionForm.NATURAL_USER,
    )
    generator = SilverSetGenerator(FakeLLM(), "m", embedder=DiesOnSecondCandidate())
    rejected: Counter = Counter()
    variations = generator.generate_variations(
        parents, variation_budget=3, ambiguous_variation_share=0, max_candidate_rounds=1,
        existing_variants=[existing_variant], rejected=rejected,
    )
    assert rejected["semantic_duplicate_variation"] == 1
    assert [v.parent_question_id for v in variations] == ["Q2"]
    assert generator._degraded_summary() == {"semantic_dedup_disabled": "RuntimeError"}


def _abstention(question="עד איזה סכום מפקד מאשר מתנה?", qid="U1", parent=""):
    from chatbot_eval.models import QuestionForm
    return SilverQuestion(
        id=qid, topic="נושא", question=question, expected_answer="הסכום המדויק אינו מצוין במסמכים.",
        answerable=False, question_type=QuestionType.UNANSWERABLE, expected_behavior=ExpectedBehavior.ABSTAIN,
        boundary_kind="missing_detail", parent_question_id=parent, reviewer_notes="הערה",
        question_form=QuestionForm.NATURAL_USER if parent else QuestionForm.CANONICAL,
    )


class _BoundaryLLM:
    """A fake model for `reground_boundary`: the absence check returns ``check``; the completeness check says complete."""

    def __init__(self, check):
        self.check, self.prompts = check, []

    def generate(self, prompt, schema, model, **kwargs):
        from chatbot_eval.models import AnswerabilityCheck, AnswerCompletenessReview
        self.prompts.append(prompt)
        if schema is AnswerabilityCheck:
            return self.check
        assert schema is AnswerCompletenessReview
        return AnswerCompletenessReview(verdict="complete")


_GIFT_CHUNKS = [Chunk("gifts.md#chunk-1", "gifts.md", "document", "ערך השי לחייל משתחרר הוא עד 30 אחוזים משכר טוראי.")]


def test_an_abstention_question_the_documents_answer_becomes_a_grounded_answer_task():
    from chatbot_eval.models import AnswerabilityCheck
    llm = _BoundaryLLM(AnswerabilityCheck(
        answerable_from_evidence=True, answer="עד 30 אחוזים משכר טוראי.", reference_claims=["עד 30 אחוזים משכר טוראי"],
        supporting_source_ids=["gifts.md#chunk-1"],
        supporting_quotes=[EvidenceQuote(source_id="gifts.md#chunk-1", quote="עד 30 אחוזים משכר טוראי")],
    ))
    updated, reason = SilverSetGenerator(llm, "m").reground_boundary(_abstention(), _GIFT_CHUNKS, evidence_limit=16)
    assert reason == "boundary_reclassified"
    assert updated.expected_behavior == ExpectedBehavior.ANSWER and updated.answerable
    assert updated.question_type == QuestionType.BASIC_KNOWLEDGE and updated.boundary_kind == ""
    assert updated.expected_answer == "עד 30 אחוזים משכר טוראי." and updated.sources[0].source_id == "gifts.md#chunk-1"
    assert updated.review_status == "pending" and updated.id == "U1" and updated.question == _abstention().question
    assert "הסכום המדויק אינו מצוין" in updated.reviewer_notes and "הערה" in updated.reviewer_notes  # the old reference is kept
    # The check is told what the author believed is missing, and sees the whole-corpus evidence.
    assert "missing_detail: הסכום המדויק אינו מצוין במסמכים." in llm.prompts[0] and "gifts.md#chunk-1" in llm.prompts[0]


def test_a_boundary_recheck_keeps_the_question_unless_a_draft_validates():
    from chatbot_eval.models import AnswerabilityCheck
    cases = [
        (AnswerabilityCheck(answerable_from_evidence=False), "still_unanswerable"),
        (AnswerabilityCheck(answerable_from_evidence=True), "answerable_but_no_draft"),
        (AnswerabilityCheck(  # the quote is not in the evidence
            answerable_from_evidence=True, answer="עד 50 אחוזים", reference_claims=["עד 50 אחוזים"],
            supporting_source_ids=["gifts.md#chunk-1"],
            supporting_quotes=[EvidenceQuote(source_id="gifts.md#chunk-1", quote="עד 50 אחוזים משכר טוראי")],
        ), "answerable_but_quote_not_verbatim"),
    ]
    for check, expected in cases:
        updated, reason = SilverSetGenerator(_BoundaryLLM(check), "m").reground_boundary(
            _abstention(), _GIFT_CHUNKS, evidence_limit=16)
        assert updated is None and reason == expected
    answer_task = _answerable_question()
    assert SilverSetGenerator(_BoundaryLLM(None), "m").reground_boundary(
        answer_task, _GIFT_CHUNKS, evidence_limit=16) == (None, "not_a_boundary_question")


def test_reground_boundary_command_reclassifies_reports_and_flags_a_split_family(tmp_path, monkeypatch):
    import json
    from chatbot_eval import cli
    from chatbot_eval.io import write_questions
    from chatbot_eval.models import AnswerabilityCheck
    from chatbot_eval.stages import common as stages_common

    documents = tmp_path / "docs"
    documents.mkdir()
    (documents / "gifts.md").write_text("ערך השי לחייל משתחרר הוא עד 30 אחוזים משכר טוראי.", encoding="utf-8")
    parent = _abstention("עד איזה סכום מותר לקנות שי לחייל משתחרר?", qid="Q1")
    variant = _abstention("מה ערך השי לחייל?", qid="U1", parent="Q1")
    _, jsonl = write_questions([parent, variant, _answerable_question()], tmp_path / "in")

    class LLM:
        def generate(self, prompt, schema, model, **kwargs):
            from chatbot_eval.models import AnswerCompletenessReview
            if schema is AnswerCompletenessReview:
                return AnswerCompletenessReview(verdict="complete")
            if "חייל משתחרר" not in prompt.split("BOUNDARY NOTE")[0]:
                return AnswerabilityCheck(answerable_from_evidence=False)
            source = re.search(r"gifts\.md#[\w-]+", prompt).group(0)
            return AnswerabilityCheck(
                answerable_from_evidence=True, answer="עד 30 אחוזים משכר טוראי.", reference_claims=["עד 30 אחוזים משכר טוראי"],
                supporting_source_ids=[source], supporting_quotes=[EvidenceQuote(source_id=source, quote="עד 30 אחוזים משכר טוראי")],
            )

    monkeypatch.setenv("GEMINI_API_KEY", "key")
    monkeypatch.setattr(stages_common, "build_llm", lambda *args, **kwargs: LLM())
    config = tmp_path / "config.toml"
    config.write_text("[cache]\nenabled = false\n", encoding="utf-8")
    output = tmp_path / "out"
    assert cli.main(["--config", str(config), "reground", "--boundary", "--questions", str(jsonl),
                     "--documents", str(documents), "--output", str(output), "--max-concurrency", "2"]) == 0
    rows = {json.loads(line)["id"]: json.loads(line) for line in (output / "silver_questions.jsonl").read_text(encoding="utf-8").splitlines()}
    assert rows["Q1"]["expected_behavior"] == "answer" and rows["U1"]["expected_behavior"] == "abstain"
    assert rows["Q0001"]["review_status"] == "needs_reground"  # not an abstention question: untouched
    boundary = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))["results"]["boundary"]
    assert boundary["reclassified"] == 1 and boundary["outcomes"] == {"boundary_reclassified": 1, "still_unanswerable": 1}
    assert boundary["family_disagreements"] == [{"question_id": "U1", "parent_question_id": "Q1", "reclassified": "Q1"}]
    with pytest.raises(SystemExit, match="use one of them"):
        cli.main(["--config", str(config), "reground", "--boundary", "--all", "--questions", str(jsonl),
                  "--documents", str(documents), "--output", str(tmp_path / "x")])


def test_a_broad_point_that_does_not_answer_the_question_is_dropped_and_an_uncovered_named_area_rejects_it():
    from chatbot_eval.models import (
        BroadKeyPoint, BroadPointVerdict, BroadQuestionBatch, BroadSupportCheck, GeneratedBroadQuestion,
    )
    chunks, bundle = _broad_corpus()

    def broad(level, scope, question):
        return GeneratedBroadQuestion(
            question=question, level=level, scope=scope, min_key_points=1, expected_answer="מענק ודיור.",
            key_points=[BroadKeyPoint(point="מענק חודשי", document_ids=["D01"]),
                        BroadKeyPoint(point="בית עובד", document_ids=["D02"])])

    def run(verdicts, uncovered):
        class FakeLLM:
            def generate(self, prompt, schema, model):
                if schema is BroadQuestionBatch:
                    assert "answer the question AS WRITTEN" in prompt
                    return BroadQuestionBatch(questions=[broad("corpus", "", "מה עם מענק ודיור?")]
                                              if "level=corpus" in prompt else [])
                assert "answers_question" in prompt and "uncovered_areas" in prompt
                return BroadSupportCheck(verdicts=verdicts, uncovered_areas=uncovered)
        rejected = Counter()
        questions = SilverSetGenerator(FakeLLM(), "m").generate_broad(
            chunks, bundle, corpus_questions=1, population_limit=0, min_points=1, rejected=rejected, topics=[])
        return questions, rejected

    verdicts = [BroadPointVerdict(point_id=1, supported=True, answers_question=True, source_ids=["a.md#chunk-1"]),
                BroadPointVerdict(point_id=2, supported=True, answers_question=False, source_ids=["b.md#chunk-1"])]
    questions, rejected = run(verdicts, [])
    assert questions[0].reference_claims == ["מענק חודשי"] and rejected["broad_point_off_question"] == 1
    questions, rejected = run(verdicts, ["דיור"])
    assert questions == [] and rejected["broad_question_area_uncovered"] == 1


def test_a_variant_without_kept_claims_is_rejected_and_an_answer_or_clarify_variant_is_graded_on_its_own():
    from chatbot_eval.models import GeneratedVariation, VariationBatch
    parent = SilverQuestion(id="Q1", topic="t", question="מה הכללים לגבי מכנסיים, שרוכים ונעליים בטקס?",
                            expected_answer="מכנסיים מקוצרים; שרוך בתוך הנעל; נעליים מצוחצחות.",
                            reference_claims=["מכנסיים מקוצרים", "שרוך בתוך הנעל", "נעליים מצוחצחות"])

    class FakeLLM:
        def generate(self, prompt, schema, model):
            assert "never leave it empty" in prompt and "For answer_or_clarify also fill kept_claim_ids" in prompt
            return VariationBatch(variations=[
                GeneratedVariation(source_question_id="Q1", question_form="natural_user", rationale="r",
                                   question="מה עם השרוכים?"),  # no kept claims: rejected
                GeneratedVariation(source_question_id="Q1", question_form="ambiguous", rationale="r",
                                   question="צריך לקצר את המכנסיים?", required_clarification="באיזה מדים?",
                                   ambiguity_kind="answer_or_clarify", kept_claim_ids=[1]),
            ])

    rejected = Counter()
    variations = SilverSetGenerator(FakeLLM(), "m").generate_variations(
        [parent], variation_budget=2, ambiguous_variation_share=0.5, max_candidate_rounds=1, rejected=rejected)
    assert rejected["missing_kept_claims"] == 1
    assert [v.reference_claims for v in variations] == [["מכנסיים מקוצרים"]]


def test_refit_variant_claims_keeps_only_what_the_variant_asks_and_reports_unchanged():
    from chatbot_eval.models import KeptClaims
    parent = SilverQuestion(id="Q1", topic="t", question="מה הכללים במצעד: לאן מסתכלים ומי מצדיע?", expected_answer="א; ב",
                            reference_claims=["כל טור מסתכל ימינה", "המפקד מצדיע"])
    variant = parent.model_copy(update={"id": "V1", "question": "לאן כל טור מסתכל?", "question_form": QuestionForm.NATURAL_USER,
                                        "parent_question_id": "Q1"})

    class LLM:
        def __init__(self, ids):
            self.ids, self.prompts = ids, []

        def generate(self, prompt, schema, model, **kwargs):
            assert schema is KeptClaims
            self.prompts.append(prompt)
            return KeptClaims(kept_claim_ids=self.ids)

    llm = LLM([1])
    updated, reason = SilverSetGenerator(llm, "m").refit_variant_claims(variant, parent)
    assert reason == "claims_refitted" and updated.reference_claims == ["כל טור מסתכל ימינה"]
    assert updated.review_status == "pending" and "המפקד מצדיע" in updated.reviewer_notes and updated.question == variant.question
    assert "לאן כל טור מסתכל?" in llm.prompts[0]
    assert SilverSetGenerator(LLM([1, 2]), "m").refit_variant_claims(variant, parent) == (None, "unchanged")
    assert SilverSetGenerator(LLM([]), "m").refit_variant_claims(variant, parent) == (None, "invalid_kept_claims")
    assert SilverSetGenerator(LLM([1]), "m").refit_variant_claims(parent, parent) == (None, "not_a_graded_variant")


def test_refit_broad_rebuilds_points_for_the_fixed_question_and_keeps_its_text():
    from chatbot_eval.models import BroadKeyPoint, BroadPointVerdict, BroadSupportCheck, GeneratedBroadQuestion
    chunks, _ = _broad_corpus()
    old = SilverQuestion(id="B1", topic="סיוע לבודדים", question="מה עם מענק ודיור?", expected_answer="חופשה",
                         question_form=QuestionForm.BROAD, broad_level="topic", reference_claims=["חופשה מיוחדת"],
                         min_key_points=1, clarification_acceptable=True)

    class LLM:
        def generate(self, prompt, schema, model, **kwargs):
            if schema is GeneratedBroadQuestion:
                assert "It is\nfixed" in prompt and "מה עם מענק ודיור?" in prompt and "a.md#chunk-1" in prompt
                return GeneratedBroadQuestion(question="שאלה אחרת", level="corpus", min_key_points=1, expected_answer="מענק ודיור.",
                                              key_points=[BroadKeyPoint(point="מענק חודשי", document_ids=["a.md#chunk-1"]),
                                                          BroadKeyPoint(point="בית עובד", document_ids=["b.md#chunk-1"])])
            return BroadSupportCheck(uncovered_areas=[], verdicts=[
                BroadPointVerdict(point_id=1, supported=True, answers_question=True, source_ids=["a.md#chunk-1"]),
                BroadPointVerdict(point_id=2, supported=True, answers_question=True, source_ids=["b.md#chunk-1"])])

    updated, reason = SilverSetGenerator(LLM(), "m").refit_broad(old, chunks, min_points=2)
    assert reason == "broad_refitted" and updated.question == "מה עם מענק ודיור?" and updated.id == "B1"
    assert updated.reference_claims == ["מענק חודשי", "בית עובד"] and updated.broad_level == "topic"
    assert updated.review_status == "pending" and "חופשה מיוחדת" in updated.reviewer_notes


def test_reground_question_fit_command_refits_variants_and_reports(tmp_path, monkeypatch):
    import json
    from chatbot_eval import cli
    from chatbot_eval.io import write_questions
    from chatbot_eval.models import KeptClaims
    from chatbot_eval.stages import common as stages_common

    documents = tmp_path / "docs"
    documents.mkdir()
    (documents / "a.md").write_text("כל טור מסתכל ימינה. המפקד מצדיע.", encoding="utf-8")
    parent = SilverQuestion(id="Q1", topic="t", question="לאן מסתכלים ומי מצדיע?", expected_answer="א; ב",
                            reference_claims=["כל טור מסתכל ימינה", "המפקד מצדיע"], anchor=True)
    variant = parent.model_copy(update={"id": "V1", "question": "לאן מסתכלים?", "question_form": QuestionForm.NATURAL_USER,
                                        "parent_question_id": "Q1", "anchor": False})
    _, jsonl = write_questions([parent, variant], tmp_path / "in")

    class LLM:
        def generate(self, prompt, schema, model, **kwargs):
            return KeptClaims(kept_claim_ids=[1])

    monkeypatch.setenv("GEMINI_API_KEY", "key")
    monkeypatch.setattr(stages_common, "build_llm", lambda *args, **kwargs: LLM())
    config = tmp_path / "config.toml"
    config.write_text("[cache]\nenabled = false\n", encoding="utf-8")
    out = tmp_path / "out"
    assert cli.main(["--config", str(config), "reground", "--question-fit", "--questions", str(jsonl),
                     "--documents", str(documents), "--output", str(out)]) == 0
    rows = {json.loads(l)["id"]: json.loads(l) for l in (out / "silver_questions.jsonl").read_text(encoding="utf-8").splitlines()}
    assert rows["V1"]["reference_claims"] == ["כל טור מסתכל ימינה"] and rows["Q1"]["reference_claims"] == parent.reference_claims
    fit = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))["results"]["question_fit"]
    assert fit == {"outcomes": {"claims_refitted": 1}, "ids_by_outcome": {"claims_refitted": ["V1"]}}
    with pytest.raises(SystemExit, match="use one of them"):
        cli.main(["--config", str(config), "reground", "--question-fit", "--boundary", "--questions", str(jsonl),
                  "--documents", str(documents), "--output", str(tmp_path / "x")])


def test_a_broad_refit_retrieves_each_named_area_and_reground_ids_limits_the_run():
    from chatbot_eval.reground import _AREA_SPLIT
    from chatbot_eval.commands.generate import _id_list
    assert [p.strip() for p in _AREA_SPLIT.split("מה הכללים לגבי שיער, תספורת, עגילים ופטורים?")] == [
        "מה הכללים לגבי שיער", "תספורת", "עגילים", "ופטורים?"]
    assert _id_list("B1, B2\nB3") == {"B1", "B2", "B3"}


def test_a_broad_refit_shows_cited_chunks_to_the_check_and_keeps_an_uncovered_area_as_a_sentence():
    from chatbot_eval.models import BroadKeyPoint, BroadPointVerdict, BroadSupportCheck, GeneratedBroadQuestion
    chunks, _ = _broad_corpus()
    old = SilverQuestion(id="B1", topic="סיוע", question="מה עם מענק, דיור וחניה?", expected_answer="x",
                         question_form=QuestionForm.BROAD, broad_level="topic", reference_claims=["x"], min_key_points=1)
    checks = []

    class LLM:
        def generate(self, prompt, schema, model, **kwargs):
            if schema is GeneratedBroadQuestion:
                return GeneratedBroadQuestion(question="q", level="topic", min_key_points=1, expected_answer="מענק ודיור.",
                                              key_points=[BroadKeyPoint(point="מענק", document_ids=["a.md#chunk-1"]),
                                                          BroadKeyPoint(point="דיור", document_ids=["b.md#chunk-1"])])
            checks.append(prompt)
            return BroadSupportCheck(uncovered_areas=["חניה"], verdicts=[
                BroadPointVerdict(point_id=1, supported=True, answers_question=True, source_ids=["a.md#chunk-1"]),
                BroadPointVerdict(point_id=2, supported=True, answers_question=True, source_ids=["b.md#chunk-1"])])

    updated, reason = SilverSetGenerator(LLM(), "m").refit_broad(old, chunks, min_points=2)
    assert "a.md#chunk-1" in checks[0] and "b.md#chunk-1" in checks[0]
    assert reason == "broad_refitted" and updated.expected_answer.endswith("לגבי חניה לא נמצא מידע במסמכים.")
    assert "not found in the documents; check it" in updated.reviewer_notes
