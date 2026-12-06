"""Tests for incremental regeneration: stale-question detection, new-chunk detection and focused windows."""
import json

import pytest

from chatbot_eval.documents import Chunk
from chatbot_eval.generator import GenerationOptions, SilverSetGenerator
from chatbot_eval.graph import GraphBundle, GraphNode, GraphTopic, KnowledgeGraph, build_edges
from chatbot_eval.incremental import (
    CHUNK_FINGERPRINTS_FILE, mark_stale, new_chunk_ids, read_chunk_fingerprints, stale_questions,
    write_chunk_fingerprints,
)
from chatbot_eval.models import (
    EvidenceQuote, ExpectedBehavior, GeneratedQuestion, QuestionBatch, SilverQuestion, SourceRef,
)


def _question(question_id, file, quote, source_id="a#chunk-1", **fields):
    return SilverQuestion(
        id=question_id, topic="t", question=f"שאלה {question_id}", expected_answer="תשובה",
        reference_claims=["תשובה"], sources=[SourceRef(source_id=source_id, file=file, location="d", excerpt="x")],
        supporting_quotes=[EvidenceQuote(source_id=source_id, quote=quote)] if quote else [], **fields,
    )


def test_a_quote_that_moved_to_another_chunk_is_still_present_but_an_edited_one_is_stale():
    questions = [
        _question("Q-kept", "a.md", "המדיניות חלה מחר על כולם"),
        _question("Q-edited", "a.md", "הכלל הישן חל על כולם"),
        _question("Q-gone", "b.md", "תוכן מקובץ שנמחק"),
    ]
    # The kept quote sits in a different chunk id than before: positions shift, content does not.
    chunks = [Chunk("a#chunk-7", "a.md", "d", "פתיח. המדיניות חלה מחר על כולם. הכלל החדש חל על חלק")]
    stale = stale_questions(questions, chunks)
    assert set(stale) == {"Q-edited", "Q-gone"}
    assert "no longer occurs in a.md" in stale["Q-edited"] and "b.md is gone" in stale["Q-gone"]


def test_abstain_questions_and_clarifications_are_never_stale():
    boundary = _question("Q-b", "a.md", "", expected_behavior=ExpectedBehavior.ABSTAIN)
    assert stale_questions([boundary], [Chunk("c#1", "c.md", "d", "תוכן אחר")]) == {}


def test_marking_keeps_rejected_and_notes_the_reason_once():
    approved = _question("Q1", "a.md", "x y z", review_status="approved", reviewer_notes="בדוק")
    rejected = _question("Q2", "a.md", "x y z", review_status="rejected")
    stale = {"Q1": "quote moved", "Q2": "quote moved"}
    assert mark_stale([approved, rejected], stale) == ["Q1"]
    assert approved.review_status == "needs_reground" and approved.reviewer_notes == "בדוק\nincremental: quote moved"
    assert rejected.review_status == "rejected"
    assert mark_stale([approved], stale) == []


def test_new_chunks_are_found_by_content_not_by_id(tmp_path):
    old = [Chunk("a#chunk-1", "a.md", "d", "פסקה ראשונה"), Chunk("a#chunk-2", "a.md", "d", "פסקה שנייה")]
    path = write_chunk_fingerprints(old, tmp_path)
    assert path.name == CHUNK_FINGERPRINTS_FILE
    previous = read_chunk_fingerprints(path)
    now = [
        Chunk("a#chunk-1", "a.md", "d", "פסקה חדשה לגמרי"), Chunk("a#chunk-2", "a.md", "d", "פסקה ראשונה"),
        Chunk("a#chunk-3", "a.md", "d", "פסקה שנייה"),
    ]
    assert new_chunk_ids(now, previous) == ["a#chunk-1"]


def test_missing_or_foreign_fingerprints_fail_loudly(tmp_path):
    with pytest.raises(ValueError, match="Regenerate once without --incremental"):
        read_chunk_fingerprints(tmp_path / CHUNK_FINGERPRINTS_FILE)
    (tmp_path / CHUNK_FINGERPRINTS_FILE).write_text(json.dumps({"version": 99, "chunks": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="expected 1"):
        read_chunk_fingerprints(tmp_path / CHUNK_FINGERPRINTS_FILE)


def _candidate(source_id, quote):
    return GeneratedQuestion(
        question=f"מה נאמר ב{source_id}?", expected_answer="תשובה", answerable=True, difficulty="easy",
        rationale="r", source_ids=[source_id], reference_claims=["תשובה"],
        supporting_quotes=[EvidenceQuote(source_id=source_id, quote=quote)],
    )


def test_focus_generates_only_for_new_chunks_and_topics_that_contain_them():
    texts = {
        "a#1": "המדיניות הראשונה חלה מחר על כולם", "a#2": "המדיניות השנייה חלה מחרתיים על כולם",
        "b#1": "נושא אחר לגמרי שאין בו שום שינוי חדש",
    }
    chunks = [Chunk(i, i.split("#")[0] + ".md", "d", t) for i, t in texts.items()]
    nodes = [GraphNode(c.id, c.file, c.location, c.text) for c in chunks]
    bundle = GraphBundle(
        KnowledgeGraph(nodes=nodes, edges=build_edges(nodes)),
        [GraphTopic(name="א", description="", importance=5, node_ids=["a#1", "a#2"]),
         GraphTopic(name="ב", description="", importance=5, node_ids=["b#1"])],
    )
    focused_prompts = []

    class LLM:
        def generate(self, prompt, schema, model):
            assert schema is QuestionBatch
            focused_prompts.append(prompt)
            return QuestionBatch(questions=[_candidate("a#2", "המדיניות השנייה חלה מחרתיים")])

    options = GenerationOptions(
        max_questions=2, min_topic_questions=1, max_topic_share=1, unanswerable_ratio=0,
        max_candidate_rounds=1, focus_chunk_ids=("a#2",),
    )
    questions, _ = SilverSetGenerator(LLM(), "test").generate(chunks, options, bundle=bundle)

    assert {q.topic for q in questions} == {"א"}
    assert len(focused_prompts) == 1                      # topic ב has no new chunk, so it makes no call

    focused_prompts.clear()
    SilverSetGenerator(LLM(), "test").generate(
        chunks, GenerationOptions(
            max_questions=2, min_topic_questions=1, max_topic_share=1, unanswerable_ratio=0, max_candidate_rounds=1,
        ), bundle=bundle,
    )
    assert len(focused_prompts) == 2                      # without focus both topics generate


def _focus_world():
    texts = {
        "a#1": "המדיניות הראשונה חלה מחר על כולם", "a#2": "המדיניות השנייה חלה מחרתיים על כולם",
        "b#1": "נושא אחר לגמרי שאין בו שום שינוי חדש",
    }
    chunks = [Chunk(i, i.split("#")[0] + ".md", "d", t) for i, t in texts.items()]
    nodes = [GraphNode(c.id, c.file, c.location, c.text) for c in chunks]
    bundle = GraphBundle(
        KnowledgeGraph(nodes=nodes, edges=build_edges(nodes)),
        [GraphTopic(name="א", description="", importance=5, node_ids=["a#1", "a#2"]),
         GraphTopic(name="ב", description="", importance=5, node_ids=["b#1"])],
    )
    return chunks, bundle


def _broad_topics_asked(options):
    """The topics an incremental run asked broad questions about (None: the corpus-level request)."""
    import re

    from chatbot_eval.models import BroadQuestionBatch

    asked = []

    class LLM:
        def generate(self, prompt, schema, model):
            if schema is QuestionBatch:
                return QuestionBatch(questions=[_candidate("a#2", "המדיניות השנייה חלה מחרתיים")])
            assert schema is BroadQuestionBatch
            asked.append((re.findall(r"TOPIC: (\S+)", prompt) or [None])[0])
            return BroadQuestionBatch(questions=[])

    chunks, bundle = _focus_world()
    generator = SilverSetGenerator(LLM(), "test")
    generator.generate(chunks, options, bundle=bundle)
    return asked, generator.last_generation_diagnostics


def test_an_incremental_run_refreshes_broad_questions_only_for_topics_with_new_chunks_when_asked():
    base = dict(max_questions=2, min_topic_questions=1, max_topic_share=1, unanswerable_ratio=0, max_candidate_rounds=1,
                broad_questions=True, focus_chunk_ids=("a#2",))
    asked, diagnostics = _broad_topics_asked(GenerationOptions(**base, incremental_refresh=True))
    # Before D99 a run with new chunks asked about the whole corpus and every topic ([None, "א", "ב"]) and kept the duplicates.
    assert asked == ["א"] and diagnostics["broad_refresh"] == {"enabled": True, "topics": ["א"], "added": 0}
    asked, diagnostics = _broad_topics_asked(GenerationOptions(**base, incremental_refresh=False))
    assert asked == [] and diagnostics["broad_refresh"] == {"enabled": False, "topics": [], "added": 0}
    # No new chunks focus (a normal run): every level is asked, and the diagnostics have no refresh entry.
    asked, diagnostics = _broad_topics_asked(GenerationOptions(**{**base, "focus_chunk_ids": ()}))
    assert set(asked) == {None, "א", "ב"} and "broad_refresh" not in diagnostics


def _topic_question(question_id, topic, file, form=None, level=""):
    extra = {"question_form": form, "broad_level": level} if form else {}
    return SilverQuestion(
        id=question_id, topic=topic, question=f"שאלה {question_id}", expected_answer="ת", reference_claims=["ת"],
        sources=[SourceRef(source_id=f"{file}#chunk-1", file=file, location="d", excerpt="x")], **extra,
    )


def test_a_new_topic_takes_the_name_earlier_questions_use_for_its_files_and_a_topic_of_new_documents_stays_new():
    from chatbot_eval.incremental import inherit_topic_labels
    from chatbot_eval.models import QuestionForm

    existing = [
        _topic_question("E1", "שכר", "pay.md"), _topic_question("E2", "שכר", "pay.md"), _topic_question("E3", "חופשות", "pay.md"),
        _topic_question("E4", "דיור", "housing.md"), _topic_question("E5", "דיור", "rent.md"), _topic_question("E6", "חופשות", "rent.md"),
        _topic_question("EB", "כללי", "pay.md", QuestionForm.BROAD, "population"),  # broad questions do not vote
        _topic_question("EB2", "כללי", "pay.md", QuestionForm.BROAD, "population"),
        _topic_question("EB3", "כללי", "pay.md", QuestionForm.BROAD, "population"),
    ]
    new = [
        _topic_question("N1", "משכורות והטבות", "pay.md"),       # pay.md: שכר 2, חופשות 1  -> שכר
        _topic_question("N2", "משכורות והטבות", "new_pay.md"),
        _topic_question("N3", "מדיניות חדשה", "brand_new.md"),    # only new files -> stays a new topic
        _topic_question("N4", "דיור ושכירות", "housing.md"),      # housing.md: דיור 1 -> דיור
        _topic_question("N5", "שונות", "rent.md"),                # rent.md: דיור 1, חופשות 1 -> a tie, stays
        _topic_question("N6", "שכר", "pay.md"),                   # a name the set already uses is left alone
        _topic_question("NB", "שאלות כלליות", "pay.md", QuestionForm.BROAD, "corpus"),  # corpus level: fixed topic
        _topic_question("NT", "משכורות והטבות", "pay.md", QuestionForm.BROAD, "topic"),  # topic level: follows its topic
    ]
    report = inherit_topic_labels(existing, new)
    assert report["relabelled"] == {"משכורות והטבות": "שכר", "דיור ושכירות": "דיור"}
    assert report["relabelled_questions"] == 4 and report["ambiguous"] == ["שונות"]
    assert report["new_topics"] == ["מדיניות חדשה"]
    assert {q.id: q.topic for q in new} == {
        "N1": "שכר", "N2": "שכר", "N3": "מדיניות חדשה", "N4": "דיור", "N5": "שונות", "N6": "שכר", "NB": "שאלות כלליות", "NT": "שכר",
    }
