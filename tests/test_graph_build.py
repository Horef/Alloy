"""Tests for graph_build: per-document signal extraction, theme vocabulary and tagging, topic labels."""
import re

import pytest

from chatbot_eval.documents import Chunk
from chatbot_eval.graph import IncompleteGraph, derive_topic_clusters
from chatbot_eval.graph_build import GraphBuilder, group_chunks_by_document
from chatbot_eval.models import (
    ClusterLabel,
    GraphTopicLabel,
    GraphTopicLabelBatch,
    NodeSignals,
    NodeSignalsBatch,
    ThemeVocabulary,
)


def _ids(prompt):
    return re.findall(r"\[chunk_id: (.*?)\]", prompt)


class SignalLLM:
    def generate(self, prompt, schema, model):
        if schema is NodeSignalsBatch:
            return NodeSignalsBatch(signals=[
                NodeSignals(chunk_id=i, entities=['מע"מ'], keyphrases=["מבנה שכר"], summary=f"s {i}")
                for i in _ids(prompt)
            ])
        if schema is GraphTopicLabelBatch:
            numbers = [int(n) for n in re.findall(r"CLUSTER (\d+)", prompt)]
            return GraphTopicLabelBatch(labels=[
                ClusterLabel(cluster=n, name=f"שכר {n}" if n > 1 else "שכר", description="שאלות שכר") for n in numbers
            ])
        raise AssertionError(schema)


def test_extract_document_signals_returns_one_record_per_chunk_in_order():
    chunks = [Chunk("a#1", "a.md", "d", "x"), Chunk("a#2", "a.md", "d", "y")]
    signals = GraphBuilder(SignalLLM(), "m").extract_document_signals("a.md", chunks, batch_chunks=1)
    assert [s.chunk_id for s in signals] == ["a#1", "a#2"]
    assert all(s.entities == ['מע"מ'] for s in signals)


def test_extraction_degrades_gracefully_when_model_returns_nothing():
    class EmptyLLM:
        def generate(self, prompt, schema, model):
            return NodeSignalsBatch(signals=[])

    chunks = [Chunk("a#1", "a.md", "d", "x")]
    signals = GraphBuilder(EmptyLLM(), "m").extract_document_signals("a.md", chunks, batch_chunks=8)
    assert [s.chunk_id for s in signals] == ["a#1"]
    assert signals[0].entities == [] and signals[0].keyphrases == []


def test_assemble_and_label_produces_prevalence_weighted_topics():
    chunks = [
        Chunk("a#1", "a.md", "d", "טקסט"),
        Chunk("a#2", "a.md", "d", "טקסט"),
        Chunk("b#1", "b.md", "d", "טקסט"),
    ]
    builder = GraphBuilder(SignalLLM(), "m")
    signals = {}
    for f, cs in group_chunks_by_document(chunks).items():
        for s in builder.extract_document_signals(f, cs, batch_chunks=8):
            signals[s.chunk_id] = s
    graph = builder.assemble_graph(chunks, signals, keyphrase_overlap_threshold=0.3, max_hub_share=0.25)
    assert len(graph.nodes) == 3
    clusters = derive_topic_clusters(graph)
    topics = builder.label_topics(graph, clusters)
    assert topics and topics[0].name == "שכר"
    assert all(1 <= t.importance <= 5 for t in topics)


def test_label_topics_falls_back_when_labeling_fails_and_flags_the_graph_incomplete():
    class NoLabelLLM:
        def generate(self, prompt, schema, model):
            if schema is NodeSignalsBatch:
                return NodeSignalsBatch(signals=[
                    NodeSignals(chunk_id=i, entities=["מונח"], keyphrases=["ביטוי"], summary="s")
                    for i in _ids(prompt)
                ])
            raise RuntimeError("labeling unavailable")

    chunks = [Chunk("a#1", "a.md", "d", "x")]
    builder = GraphBuilder(NoLabelLLM(), "m")
    signals = {s.chunk_id: s for s in builder.extract_document_signals("a.md", chunks, batch_chunks=8)}
    graph = builder.assemble_graph(chunks, signals, keyphrase_overlap_threshold=0.3, max_hub_share=0.25)
    with pytest.raises(IncompleteGraph) as raised:
        builder.label_topics(graph, derive_topic_clusters(graph))
    # Deterministic fallback name derived from the cluster signature, usable but never cached.
    assert raised.value.bundle.topics and raised.value.bundle.topics[0].name
    assert raised.value.missing_labels == 1


def _three_cluster_graph():
    from chatbot_eval.graph import GraphNode, KnowledgeGraph

    return KnowledgeGraph([
        GraphNode("a#1", "a.md", "d", "x", entities=["דירוג"]),
        GraphNode("b#1", "b.md", "d", "x", entities=["מענק"]),
        GraphNode("c#1", "c.md", "d", "x", entities=["חופשה"]),
    ], []), [["a#1"], ["b#1"], ["c#1"]]


def test_topic_labels_are_matched_by_cluster_number_so_a_skipped_label_does_not_shift_names():
    class SkippingLLM:
        def generate(self, prompt, schema, model):
            return GraphTopicLabelBatch(labels=[
                ClusterLabel(cluster=2, name="מענקים", description="d"),
                ClusterLabel(cluster=3, name="חופשות", description="d"),
            ])

    graph, clusters = _three_cluster_graph()
    with pytest.raises(IncompleteGraph) as raised:
        GraphBuilder(SkippingLLM(), "m").label_topics(graph, clusters)
    topics = {t.node_ids[0]: t.name for t in raised.value.bundle.topics}
    assert topics["b#1"] == "מענקים" and topics["c#1"] == "חופשות"
    assert topics["a#1"] == "דירוג"  # the unlabeled cluster keeps its deterministic name
    assert raised.value.missing_labels == 1


def test_unnumbered_labels_with_a_count_mismatch_are_not_applied_by_position():
    class ShortLLM:
        def generate(self, prompt, schema, model):
            return GraphTopicLabelBatch(labels=[GraphTopicLabel(name="שם שגוי", description="d")])

    graph, clusters = _three_cluster_graph()
    with pytest.raises(IncompleteGraph) as raised:
        GraphBuilder(ShortLLM(), "m").label_topics(graph, clusters)
    assert "שם שגוי" not in [t.name for t in raised.value.bundle.topics]
    assert raised.value.missing_labels == 3


# --- theme layer (opt-in) -----------------------------------------------------------------------


def test_build_theme_vocabulary_enforces_ceiling_and_drops_blank_names():
    class VocabLLM:
        def generate(self, prompt, schema, model):
            assert schema is ThemeVocabulary
            return ThemeVocabulary(themes=[
                GraphTopicLabel(name="שכר", description="תשלומים"),
                GraphTopicLabel(name="  ", description="ריק"),      # blank name dropped
                GraphTopicLabel(name="חופשות", description="ימי חופשה"),
                GraphTopicLabel(name="חופשה", description="ימי חופשה"),
            ])

    builder = GraphBuilder(VocabLLM(), "m")
    chunks = [Chunk("a#1", "a.md", "d", "x")]
    vocab = builder.build_theme_vocabulary(chunks, ["summary one", "summary two"], max_themes=2)
    names = [t.name for t in vocab.themes]
    assert names == ["שכר", "חופשות"]  # blank removed, then capped at 2, order preserved


def test_build_theme_vocabulary_is_a_noop_without_summaries():
    class ExplodingLLM:
        def generate(self, prompt, schema, model):
            raise AssertionError("must not call the model with no summaries")

    builder = GraphBuilder(ExplodingLLM(), "m")
    vocab = builder.build_theme_vocabulary([Chunk("a#1", "a.md", "d", "x")], ["", "   "], max_themes=20)
    assert vocab.themes == []


def test_build_theme_vocabulary_falls_back_to_empty_on_model_error():
    class FailingLLM:
        def generate(self, prompt, schema, model):
            raise RuntimeError("model down")

    builder = GraphBuilder(FailingLLM(), "m")
    vocab = builder.build_theme_vocabulary([Chunk("a#1", "a.md", "d", "x")], ["real summary"], max_themes=20)
    assert vocab.themes == []


def test_theme_aware_extraction_injects_vocabulary_and_tags_chunks():
    seen_prompts: list[str] = []

    class ThemeLLM:
        def generate(self, prompt, schema, model):
            seen_prompts.append(prompt)
            return NodeSignalsBatch(signals=[
                NodeSignals(chunk_id=i, entities=["e"], summary=f"s {i}", theme="שכר")
                for i in _ids(prompt)
            ])

    vocab = ThemeVocabulary(themes=[
        GraphTopicLabel(name="שכר", description="תשלומים"),
        GraphTopicLabel(name="חופשות", description="ימי חופשה"),
    ])
    chunks = [Chunk("a#1", "a.md", "d", "x")]
    signals = GraphBuilder(ThemeLLM(), "m").extract_document_signals(
        "a.md", chunks, batch_chunks=8, theme_vocabulary=vocab,
    )
    assert signals[0].theme == "שכר"
    # The controlled vocabulary is rendered into the extraction prompt.
    assert "שכר" in seen_prompts[0] and "חופשות" in seen_prompts[0]


def test_extraction_without_vocabulary_leaves_theme_empty():
    chunks = [Chunk("a#1", "a.md", "d", "x")]
    signals = GraphBuilder(SignalLLM(), "m").extract_document_signals("a.md", chunks, batch_chunks=8)
    assert signals[0].theme == ""


def test_failed_extraction_call_reports_incomplete_signals():
    import pytest

    from chatbot_eval.graph import IncompleteExtraction

    class FlakyLLM:
        calls = 0

        def generate(self, prompt, schema, model):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("transient")
            return SignalLLM().generate(prompt, schema, model)

    chunks = [Chunk("a#1", "a.md", "d", "x"), Chunk("a#2", "a.md", "d", "y")]
    with pytest.raises(IncompleteExtraction) as caught:
        GraphBuilder(FlakyLLM(), "m").extract_document_signals("a.md", chunks, batch_chunks=1)
    assert [s.chunk_id for s in caught.value.signals] == ["a#1", "a#2"]
    assert caught.value.signals[0].entities and not caught.value.signals[1].entities


def test_theme_tagging_reuses_base_signals_and_snaps_to_vocabulary():
    from chatbot_eval.models import ThemeAssignment, ThemeAssignmentBatch

    prompts: list[str] = []

    class TagLLM:
        def generate(self, prompt, schema, model):
            assert schema is ThemeAssignmentBatch
            prompts.append(prompt)
            return ThemeAssignmentBatch(assignments=[
                ThemeAssignment(chunk_id="a#1", theme="שכר ותשלומים "),
                ThemeAssignment(chunk_id="a#2", theme="נושא שהומצא"),
            ])

    vocab = ThemeVocabulary(themes=[GraphTopicLabel(name="שכר ותשלומים", description="שכר")])
    chunks = [Chunk("a#1", "a.md", "d", "טקסט על שכר"), Chunk("a#2", "a.md", "d", "טקסט אחר")]
    base = {
        "a#1": NodeSignals(chunk_id="a#1", entities=["שכר"], summary="סיכום שכר"),
        "a#2": NodeSignals(chunk_id="a#2", entities=["אחר"], summary="סיכום אחר"),
    }
    signals = GraphBuilder(TagLLM(), "m").assign_document_themes("a.md", chunks, base, vocab, batch_chunks=8)
    assert [s.theme for s in signals] == ["שכר ותשלומים", ""]
    assert signals[0].entities == ["שכר"] and "סיכום שכר" in prompts[0]
    assert len(prompts) == 1


def test_topic_labels_are_unique_even_when_the_model_repeats_a_name():
    from chatbot_eval.graph import GraphNode, KnowledgeGraph

    class RepeatingLLM:
        def generate(self, prompt, schema, model):
            return GraphTopicLabelBatch(labels=[GraphTopicLabel(name="שכר", description="d")] * 3)

    graph = KnowledgeGraph([
        GraphNode("a#1", "a.md", "d", "x", entities=["דירוג"]),
        GraphNode("b#1", "b.md", "d", "x", entities=["מענק"]),
        GraphNode("c#1", "c.md", "d", "x", entities=["מענק"]),
    ], [])
    topics = GraphBuilder(RepeatingLLM(), "m").label_topics(graph, [["a#1"], ["b#1"], ["c#1"]])
    names = [t.name for t in topics]
    assert len(set(names)) == 3
    assert names[0] == "שכר" and names[1] == "שכר – מענק"


def test_topic_labels_see_the_dominant_theme():
    prompts: list[str] = []

    class LabelLLM:
        def generate(self, prompt, schema, model):
            prompts.append(prompt)
            return GraphTopicLabelBatch(labels=[GraphTopicLabel(name="שכר", description="d")])

    from chatbot_eval.graph import GraphNode, KnowledgeGraph

    graph = KnowledgeGraph([GraphNode("a#1", "a.md", "d", "x", entities=["e"], theme="שכר ותשלומים")], [])
    GraphBuilder(LabelLLM(), "m").label_topics(graph, [["a#1"]])
    assert "theme=שכר ותשלומים" in prompts[0]
