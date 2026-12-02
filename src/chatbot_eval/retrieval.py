"""Corpus retrieval for question-targeted evidence and duplicate detection.

Lexical retrieval is BM25 over Hebrew-aware tokens: each token is canonicalized like graph entities
(NFKC, niqqud and gershayim removed), and attached one-letter prefixes (ו/ה/ב/ל/כ/מ/ש) are tolerated
only when the other side contains the bare word, so "לעובד" matches "עובד" while "הורה" and "מורה"
(which merely share the remainder "ורה") do not. IDF weighting keeps frequent function words ("של",
"את") from dominating the ranking. When an embedding model is configured, dense cosine ranking is fused with
BM25 by reciprocal rank fusion; embedding failures degrade to lexical-only retrieval.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Protocol, Sequence

from .documents import Chunk
from .graph import _HEBREW_PREFIXES, normalize_entity
from .llm import EmbeddingCountMismatch

logger = logging.getLogger(__name__)

_HEBREW_START = re.compile(r"[\u05d0-\u05ea]")
_RRF_K = 60
_EMBED_MAX_CHARS = 8000
_EMBED_ATTEMPTS = 3
_EMBED_RETRY_DELAY = 1.0
# Index-term marker for "a document token whose prefix-stripped stem is this word".
_STEM_MARK = "~"


def prefix_stems(token: str) -> list[str]:
    """``token`` with one, then two, attached Hebrew prefixes removed (longest first); may be empty.

    These are only candidates: a stem is trusted when the other side of a comparison contains it as
    a word of its own, never because two different words happen to share a remainder.
    """
    if not _HEBREW_START.match(token) or len(token) < 4 or token[0] not in _HEBREW_PREFIXES:
        return []
    stems = [token[1:]]
    if len(token) >= 5 and token[1] in _HEBREW_PREFIXES:
        stems.append(token[2:])
    return stems


def index_terms(text: str) -> list[str]:
    """BM25 terms for a document: its canonical tokens plus a marked term per candidate stem."""
    terms: list[str] = []
    for token in normalize_entity(text).split():
        terms.append(token)
        terms.extend(_STEM_MARK + stem for stem in prefix_stems(token))
    return terms


def query_terms(text: str) -> list[str]:
    """BM25 terms for a query, matching a document token when the two are equal or one is the
    other with prefixes attached ("עובד" ~ "לעובד"), but not when both merely share a stem."""
    terms: list[str] = []
    for token in normalize_entity(text).split():
        terms.extend((token, _STEM_MARK + token, *prefix_stems(token)))
    return terms


def dedup_tokens(text: str) -> set[str]:
    """Canonical tokens of ``text`` for near-duplicate comparison with :func:`token_similarity`."""
    return set(normalize_entity(text).split())


def token_similarity(first: set[str], second: set[str]) -> float:
    """Jaccard similarity of two token sets, equating a prefixed word with a bare word present in
    either set (``השכר`` equals ``שכר``) without merging words that only share a stem."""
    vocabulary = first | second

    def canonical(token: str) -> str:
        return next((stem for stem in prefix_stems(token) if stem in vocabulary), token)

    a, b = {canonical(token) for token in first}, {canonical(token) for token in second}
    union = a | b
    return len(a & b) / len(union) if union else 0.0


class BM25:
    def __init__(self, documents: Sequence[list[str]], *, k1: float = 1.5, b: float = 0.75):
        self._k1, self._b = k1, b
        self._tf = [Counter(tokens) for tokens in documents]
        self._lengths = [len(tokens) for tokens in documents]
        self._average = (sum(self._lengths) / len(self._lengths)) if self._lengths else 0.0
        document_frequency: Counter = Counter()
        for tf in self._tf:
            document_frequency.update(tf.keys())
        total = len(self._tf)
        self._idf = {
            term: math.log(1 + (total - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    def scores(self, query_tokens: list[str]) -> list[float]:
        terms = [term for term in dict.fromkeys(query_tokens) if term in self._idf]
        results = []
        for tf, length in zip(self._tf, self._lengths):
            norm = self._k1 * (1 - self._b + self._b * length / self._average) if self._average else self._k1
            results.append(sum(
                self._idf[term] * tf[term] * (self._k1 + 1) / (tf[term] + norm)
                for term in terms if tf[term]
            ))
        return results


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class ModelEmbedder:
    """Adapts an LLM client exposing ``embed(texts, model)`` to the :class:`Embedder` protocol.

    Some models (e.g. multimodal ``gemini-embedding-2``) fold every input of one request into a
    single vector; when a batch returns the wrong count, this switches to one text per request,
    issued concurrently.
    """

    def __init__(
        self, client, model: str, batch_size: int = 100, concurrency: int = 4, dimensions: int | None = None,
    ):
        self._client, self._model, self._batch_size = client, model, batch_size
        self._concurrency = max(1, concurrency)
        self._dimensions = dimensions
        self._single = batch_size <= 1

    def _request(self, texts: list[str]) -> list[list[float]]:
        if self._dimensions:
            return self._client.embed(texts, self._model, self._dimensions)
        return self._client.embed(texts, self._model)

    def _embed_singly(self, texts: list[str]) -> list[list[float]]:
        with ThreadPoolExecutor(max_workers=min(self._concurrency, len(texts))) as pool:
            return [vectors[0] for vectors in pool.map(lambda text: self._request([text]), texts)]

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if self._single:
            return self._embed_singly(texts)
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            try:
                vectors.extend(self._request(batch))
            except EmbeddingCountMismatch:
                if len(batch) == 1:
                    raise
                logger.info("embedding_model_aggregates_inputs model=%s; switching to one text per request", self._model)
                self._single = True
                return vectors + self._embed_singly(texts[start:])
        return vectors


class CachedEmbedder:
    """Content-addressed embedding store (JSONL) so repeated and resumed runs reuse vectors."""

    def __init__(self, embedder: Embedder, path: Path | None):
        self._embedder, self._path = embedder, path
        self._vectors: dict[str, list[float]] = {}
        self._lock = threading.Lock()
        if path is not None and path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    item = json.loads(line)
                    self._vectors[item["sha256"]] = item["vector"]
                except (ValueError, KeyError, TypeError):
                    logger.warning("embedding_cache_line_invalid path=%s", path)

    def embed(self, texts: list[str]) -> list[list[float]]:
        keys = [hashlib.sha256(text.encode("utf-8")).hexdigest() for text in texts]
        with self._lock:
            missing = list(dict.fromkeys(key for key in keys if key not in self._vectors))
        if missing:
            by_key = {key: text for key, text in zip(keys, texts)}
            # The network call runs outside the lock so concurrent callers are not serialized.
            fresh = self._embedder.embed([by_key[key] for key in missing])
            if len(fresh) != len(missing):
                raise ValueError("embedding model returned a different number of vectors than inputs")
            with self._lock:
                lines = []
                for key, vector in zip(missing, fresh):
                    if key in self._vectors:
                        continue
                    self._vectors[key] = [round(value, 6) for value in vector]
                    lines.append(json.dumps({"sha256": key, "vector": self._vectors[key]}))
                if self._path is not None and lines:
                    self._path.parent.mkdir(parents=True, exist_ok=True)
                    with self._path.open("a", encoding="utf-8") as handle:
                        handle.write("\n".join(lines) + "\n")
        with self._lock:
            return [self._vectors[key] for key in keys]


def embed_with_retry(embedder: Embedder, texts: list[str], attempts: int = _EMBED_ATTEMPTS) -> list[list[float]]:
    """``embedder.embed(texts)``, retried with a growing pause; the last failure is raised.

    A single transient failure (rate limit, timeout) must not switch embeddings off for the run.
    """
    for attempt in range(1, attempts + 1):
        try:
            return embedder.embed(texts)
        except Exception as exc:
            if attempt == attempts:
                raise
            logger.warning("embedding_retry attempt=%d error_type=%s", attempt, type(exc).__name__)
            time.sleep(_EMBED_RETRY_DELAY * attempt)
    raise AssertionError("unreachable")


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


class ChunkRetriever:
    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None):
        self.chunks = chunks
        self._bm25 = BM25([index_terms(chunk.text) for chunk in chunks])
        self._embedder = embedder
        self._chunk_vectors: list[list[float]] | None = None
        self._lock = threading.Lock()
        # Error type name once dense retrieval was switched off for this retriever, else "".
        self.dense_disabled = ""

    def _dense_order(self, query: str) -> list[int]:
        if self._embedder is None:
            return []
        try:
            with self._lock:
                if self._chunk_vectors is None:
                    self._chunk_vectors = embed_with_retry(
                        self._embedder, [chunk.text[:_EMBED_MAX_CHARS] for chunk in self.chunks],
                    )
            query_vector = embed_with_retry(self._embedder, [query[:_EMBED_MAX_CHARS]])[0]
        except Exception as exc:
            logger.warning("embedding_retrieval_failed error_type=%s; using lexical ranking only", type(exc).__name__)
            self._embedder = None
            self.dense_disabled = type(exc).__name__
            return []
        similarities = [cosine(query_vector, vector) for vector in self._chunk_vectors]
        return sorted(range(len(self.chunks)), key=lambda index: -similarities[index])

    def rank(self, query: str, limit: int, files: set[str] | None = None) -> list[Chunk]:
        """Top ``limit`` chunks for ``query``; chunks with no lexical or dense signal are omitted.

        With ``files`` only chunks of those files are ranked, so the limit applies inside them rather
        than to the whole corpus.
        """
        if limit <= 0 or not self.chunks:
            return []
        scores = self._bm25.scores(query_terms(query))
        lexical = [index for index in sorted(range(len(scores)), key=lambda i: -scores[i]) if scores[index] > 0]
        dense = self._dense_order(query)
        if files is not None:
            lexical = [index for index in lexical if self.chunks[index].file in files]
            dense = [index for index in dense if self.chunks[index].file in files]
        if not dense:
            return [self.chunks[index] for index in lexical[:limit]]
        fused: Counter = Counter()
        for order in (lexical, dense):
            for rank, index in enumerate(order):
                fused[index] += 1 / (_RRF_K + rank + 1)
        ranked = sorted(fused, key=lambda index: (-fused[index], index))
        return [self.chunks[index] for index in ranked[:limit]]


class PassageLookup:
    """Chunks of a knowledge base by id, plus lexical top-k search, for the evaluation judge.

    The judge reads full chunk text where a question only stores a 500-character source excerpt,
    and searches the knowledge base for passages that can verify what an answer asserts.
    """

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self._by_id = {chunk.id: chunk for chunk in chunks}
        self._retriever = ChunkRetriever(chunks)

    def get(self, source_id: str) -> Chunk | None:
        return self._by_id.get(source_id)

    def search(self, query: str, limit: int) -> list[Chunk]:
        return self._retriever.rank(query, limit)

    def fingerprint(self) -> str:
        digest = hashlib.sha256()
        for chunk in self.chunks:
            digest.update(f"{chunk.id}\0{chunk.text}\0".encode("utf-8"))
        return digest.hexdigest()
