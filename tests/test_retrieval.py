"""Tests for retrieval: Hebrew prefix matching, BM25 weighting, dense fusion and embedding fallbacks."""
from chatbot_eval.documents import Chunk
from chatbot_eval.hebrew_text import dedup_tokens, token_similarity
from chatbot_eval.llm import EmbeddingCountMismatch
from chatbot_eval.retrieval import BM25, CachedEmbedder, ChunkRetriever, ModelEmbedder, index_terms, query_terms


def test_model_embedder_falls_back_to_single_requests_for_aggregating_models():
    calls: list[int] = []

    class Aggregating:
        def embed(self, texts, model):
            calls.append(len(texts))
            if len(texts) > 1:
                raise EmbeddingCountMismatch("Gemini returned an incomplete embedding response")
            return [[float(len(texts[0]))]]

    embedder = ModelEmbedder(Aggregating(), "gemini-embedding-2", concurrency=2)
    assert embedder.embed(["א", "בב", "גגג"]) == [[1.0], [2.0], [3.0]]
    assert embedder.embed(["דדדד", "ה"]) == [[4.0], [1.0]]
    assert calls.count(3) == 1 and all(n == 1 for n in calls if n != 3)


def test_prefixed_and_bare_words_match_but_shared_stems_do_not():
    assert set(index_terms("לעובד")) & set(query_terms("עובד"))
    assert set(index_terms("עובד")) & set(query_terms("לעובד"))
    assert "מעמ" in query_terms('במע"מ')
    # הורה (parent) and מורה (teacher) share the remainder ורה but neither is the other with a prefix.
    assert not set(index_terms("מורה")) & set(query_terms("הורה"))
    assert token_similarity(dedup_tokens("השכר של העובד"), dedup_tokens("שכר של עובד")) == 1.0
    assert token_similarity(dedup_tokens("הורה"), dedup_tokens("מורה")) == 0.0


def test_bm25_downweights_terms_present_in_every_document():
    docs = [["של", "חופשה", "שנתית"], ["של", "שכר"], ["של", "מענק"]]
    scores = BM25(docs).scores(["של", "שכר"])
    assert scores[1] == max(scores)
    assert scores[0] < scores[1]


def test_retriever_matches_prefixed_words_and_omits_unrelated_chunks():
    chunks = [
        Chunk("a#1", "a.md", "d", "זכאות עובד בודד למענק חודשי"),
        Chunk("b#1", "b.md", "d", "שעות פעילות ומסדרים ביחידה"),
    ]
    ranked = ChunkRetriever(chunks).rank("מה מגיע לעובד הבודד?", 5)
    assert [c.id for c in ranked] == ["a#1"]


def test_retriever_fuses_dense_ranking_and_survives_embedding_failure(monkeypatch):
    monkeypatch.setattr("chatbot_eval.retrieval._EMBED_RETRY_DELAY", 0.0)
    chunks = [
        Chunk("a#1", "a.md", "d", "מילה נדירה כאן"),
        Chunk("b#1", "b.md", "d", "טקסט אחר לגמרי"),
    ]

    class Dense:
        def embed(self, texts):
            return [[1.0, 0.0] if "אחר" in text or "שאלה" in text else [0.0, 1.0] for text in texts]

    ranked = ChunkRetriever(chunks, Dense()).rank("שאלה בלי מילים משותפות", 2)
    assert [c.id for c in ranked] == ["b#1", "a#1"]

    class Broken:
        def embed(self, texts):
            raise RuntimeError("no embeddings on this gateway")

    assert [c.id for c in ChunkRetriever(chunks, Broken()).rank("מילה נדירה", 2)] == ["a#1"]


def test_cached_embedder_persists_vectors_across_instances(tmp_path):
    calls: list[list[str]] = []

    class Counting:
        def embed(self, texts):
            calls.append(list(texts))
            return [[float(len(text)), 1.0] for text in texts]

    path = tmp_path / "embeddings" / "m.jsonl"
    first = CachedEmbedder(Counting(), path).embed(["א", "בב", "א"])
    second = CachedEmbedder(Counting(), path).embed(["בב", "א"])
    assert calls == [["א", "בב"]]
    assert first == [[1.0, 1.0], [2.0, 1.0], [1.0, 1.0]]
    assert second == [[2.0, 1.0], [1.0, 1.0]]


def test_retriever_does_not_match_words_that_only_share_a_stem():
    chunks = [
        Chunk("a#1", "a.md", "d", "זכויות מורה בבית הספר"),
        Chunk("b#1", "b.md", "d", "זכויות הורה לילד"),
    ]
    assert [c.id for c in ChunkRetriever(chunks).rank("מה מגיע להורה?", 5)] == ["b#1"]


def test_a_transient_embedding_failure_is_retried_and_a_persistent_one_is_recorded(monkeypatch):
    monkeypatch.setattr("chatbot_eval.retrieval._EMBED_RETRY_DELAY", 0.0)
    chunks = [Chunk("a#1", "a.md", "d", "מילה נדירה כאן"), Chunk("b#1", "b.md", "d", "טקסט אחר לגמרי")]

    class FlakyOnce:
        calls = 0

        def embed(self, texts):
            FlakyOnce.calls += 1
            if FlakyOnce.calls == 1:
                raise RuntimeError("429")
            return [[1.0, 0.0] if "אחר" in text or "שאלה" in text else [0.0, 1.0] for text in texts]

    retriever = ChunkRetriever(chunks, FlakyOnce())
    assert [c.id for c in retriever.rank("שאלה בלי מילים משותפות", 2)] == ["b#1", "a#1"]
    assert retriever.dense_disabled == ""

    class Broken:
        def embed(self, texts):
            raise RuntimeError("down")

    retriever = ChunkRetriever(chunks, Broken())
    retriever.rank("מילה נדירה", 2)
    assert retriever.dense_disabled == "RuntimeError"


def test_dense_ranking_with_normalized_float32_vectors_matches_plain_cosine():
    import math
    import random
    from array import array

    from chatbot_eval.retrieval import dot, unit_vector

    rng = random.Random(7)
    chunks = [Chunk(f"a#{i}", "a.md", "d", f"טקסט {i}") for i in range(40)]
    vectors = {chunk.text: [rng.uniform(-1, 1) for _ in range(16)] for chunk in chunks}
    vectors["שאלה"] = [rng.uniform(-1, 1) for _ in range(16)]
    vectors["טקסט 0"] = [0.0] * 16  # a zero vector scores 0 instead of failing

    class Fixed:
        def embed(self, texts):
            return [vectors[text] for text in texts]

    def cosine(a, b):
        norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
        return sum(x * y for x, y in zip(a, b)) / norm if norm else 0.0

    retriever = ChunkRetriever(chunks, Fixed())
    order = retriever._dense_order("שאלה")
    expected = sorted(range(len(chunks)), key=lambda i: -cosine(vectors["שאלה"], vectors[chunks[i].text]))
    assert order == expected
    stored = retriever._chunk_vectors[1]
    assert isinstance(stored, array) and stored.typecode == "f"
    assert abs(dot(stored, stored) - 1.0) < 1e-5
    assert dot(unit_vector([0.0, 0.0]), unit_vector([1.0, 2.0])) == 0.0


def test_an_embedder_that_dies_mid_run_degrades_later_ranks_to_lexical_without_calling_it_again(monkeypatch):
    monkeypatch.setattr("chatbot_eval.retrieval._EMBED_RETRY_DELAY", 0.0)
    chunks = [
        Chunk("a#1", "a.md", "d", "מילה נדירה כאן"),
        Chunk("b#1", "b.md", "d", "טקסט אחר לגמרי"),
    ]

    class DiesAfterFirstQuery:
        calls = 0

        def embed(self, texts):
            DiesAfterFirstQuery.calls += 1
            if DiesAfterFirstQuery.calls > 2:  # chunk vectors, then the first query
                raise RuntimeError("quota exhausted")
            return [[1.0, 0.0] if "אחר" in text or "שאלה" in text else [0.0, 1.0] for text in texts]

    retriever = ChunkRetriever(chunks, DiesAfterFirstQuery())
    assert [c.id for c in retriever.rank("שאלה בלי מילים משותפות", 2)] == ["b#1", "a#1"]
    assert retriever.dense_disabled == ""
    assert [c.id for c in retriever.rank("מילה נדירה", 2)] == ["a#1"]
    assert retriever.dense_disabled == "RuntimeError"
    calls = DiesAfterFirstQuery.calls
    assert [c.id for c in retriever.rank("מילה נדירה", 2)] == ["a#1"]
    assert DiesAfterFirstQuery.calls == calls
