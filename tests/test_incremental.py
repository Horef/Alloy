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
