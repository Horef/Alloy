"""Silver question generation from the corpus graph: quotas, evidence windows, per-window model calls.

`SilverSetGenerator.generate` splits the budget over topics (`allocate_graph_quotas`, or a plan's
quotas), asks the model for candidates per evidence window, and accepts only candidates that pass
`grounding.validate_candidate` and the duplicate checks; optional checks (completeness, closed-book,
corpus-wide boundary) run per candidate. `generate` also produces boundary questions, variants and
(optionally) broad questions. The class is assembled from three mixins that hold the methods which
extend or repair a reviewed set: `variations.VariationsMixin` (`generate_variations`,
`regenerate_variations`), `broad.BroadMixin` (`generate_broad`) and `reground.RegroundMixin`
(`reground_one`, `reground_boundary`, `verify_candidate_completeness`); they use only the base class's model call,
retriever and duplicate helpers and never import this module. `GenerationOptions` carries the run
settings. Every rejection is counted by reason in the diagnostics.

Prompts live in `generation_prompts.py`, evidence selection in `evidence.py`, set operations
(`merge_question_sets`) in `question_sets.py`.
"""
from __future__ import annotations

import json
import math
import logging
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, fields
from typing import Callable
from .broad import BroadMixin
from .contracts import closure_fingerprint
from .documents import Chunk
from .evidence import evidence_windows, nodes_matching_topic, render_chunks, renderable_chunks, window_evidence, window_goals
from .generation_prompts import (
    CLOSED_BOOK_GRADE_PROMPT,
    CLOSED_BOOK_PROMPT,
    QUESTION_PROMPT,
    UNANSWERABLE_CHECK_PROMPT,
    UNANSWERABLE_PROMPT,
    audience_rule,
    render_retry_feedback,
)
from .graph import (
    GraphBundle,
    GraphTopic,
    KnowledgeGraph,
)
from .grounding import DEFAULT_MIN_QUOTE_WORDS, refers_to_document, validate_candidate
from .llm import StructuredLLM
from .models import (
    BOUNDARY_KINDS,
    AnswerabilityCheck,
    ClosedBookAnswer,
    ClosedBookGrade,
    ExpectedBehavior,
    GeneratedQuestion,
    QuestionBatch,
    QuestionForm,
    SilverQuestion,
    SourceRef,
)
from .progress import track
from .planning import information_units
from .question_sets import DuplicateIndex, assign_stable_ids, mark_anchors, parents_without_natural
from .quotas import allocate_graph_quotas, allocate_type_targets, unsupported_types
from .reground import RegroundMixin, boundary_note
from .retrieval import ChunkRetriever, Embedder, dot, embed_with_retry, unit_vector
from .variations import VariationsMixin
from .wording import DEFAULT_WORDING, Wording

logger = logging.getLogger(__name__)


def reground_fingerprint() -> str:
    """Nonsecret identity for the regrounding implementation, for manifests."""
    return closure_fingerprint("generator.py")


def generation_fingerprint() -> str:
    """Nonsecret identity of the generation pipeline (the generator and the graph build it consumes), for resume signatures."""
    return closure_fingerprint("generator.py", "graph_build.py")


@dataclass(frozen=True)
class GenerationOptions:
    max_questions: int
    min_topic_questions: int
    max_topic_share: float
    unanswerable_ratio: float
    user_variation_ratio: float = 0.0
    ambiguous_variation_share: float = 0.33
    max_candidate_rounds: int = 3
    question_type_targets: tuple[tuple[str, float], ...] = ()
    requested_topic: str | None = None
    requested_topic_count: int | None = None
    excluded_questions: tuple[str, ...] = ()
    # When enabled, each accepted answerable canonical question is re-checked against evidence
    # re-selected for that specific question (not just its topic), to catch reference answers left
    # incomplete or wrong by narrow topic-driven chunk selection. Off by default: it costs one extra
    # model call per answerable canonical candidate.
    verify_answer_completeness: bool = False
    completeness_evidence_limit: int = 16
    # Maximum knowledge-graph nodes assembled as evidence for one topic's question batch. The
    # cluster is grown from the topic's seed nodes by descending edge weight, so this bounds how
    # much related, cross-chunk evidence the generator sees per topic.
    max_cluster_nodes: int = 12
    # Cosine similarity at or above which two questions count as duplicates; needs an embedder.
    semantic_duplicate_threshold: float = 0.92
    # Re-check each boundary candidate against evidence retrieved from the whole corpus (one call each).
    verify_unanswerable: bool = False
    unanswerable_evidence_limit: int = 16
    # Record a failed model call as a shortfall and continue instead of aborting the run.
    continue_on_call_failure: bool = False
    variation_batch_size: int = 30
    # Topic workers generating concurrently; output does not depend on this value.
    concurrency: int = 1
    # Most questions requested from one model call; larger quotas are spread over more windows.
    questions_per_call: int = 8
    # Neighbor chunks shown with each focus window as context for integration questions.
    context_nodes: int = 4
    # "off", "tag" (mark questions a model answers fully without evidence), or "reject" them.
    closed_book_check: str = "off"
    # From a generation plan: exact (canonical, variations, boundary) budgets and per-topic quotas.
    planned_budgets: tuple[int, int, int] | None = None
    topic_quotas: tuple[tuple[str, int], ...] = ()
    boundary_quotas: tuple[tuple[str, int], ...] = ()
    # "standard" or "user_facing" (see models.GENERATION_MODES).
    mode: str = "standard"
    # Broad overview questions (corpus, population, and one per topic); see generate_broad.
    broad_questions: bool = False
    broad_corpus_questions: int = 2
    broad_population_limit: int = 8
    broad_min_key_points: int = 3
    # Who the chatbot serves (free text); empty means no audience restriction in the prompts.
    audience: str = ""
    # The domain words of the variation and broad prompts (config [wording]).
    wording: Wording = DEFAULT_WORDING
    # Incremental regeneration: when set, only topics and evidence windows made of these chunks
    # (the new ones) generate questions; their neighbors are shown as context. See incremental.py.
    focus_chunk_ids: tuple[str, ...] = ()
    # With focus_chunk_ids: write a broad question for each topic that received new chunks (the corpus- and
    # population-level ones are not redone); off, an incremental run writes no broad questions (D99).
    incremental_refresh: bool = False

    @classmethod
    def from_settings(cls, settings: object, **overrides) -> GenerationOptions:
        """Options taken from ``settings`` (a `config.Settings`) by field name; ``overrides`` win.

        Not annotated as `Settings`: importing `config` here would put it in the generation fingerprint.
        A field is read from the setting of the same name, or of the name in ``_SETTING_NAMES``;
        fields with no setting (the requested topic, exclusions, plan quotas) come from ``overrides``
        or their default, and a required field with neither raises ``TypeError``.
        """
        values = {}
        for item in fields(cls):
            setting = _SETTING_NAMES.get(item.name, item.name)
            if item.name not in overrides and hasattr(settings, setting):
                values[item.name] = getattr(settings, setting)
        if isinstance(values.get("question_type_targets"), dict):
            values["question_type_targets"] = tuple(values["question_type_targets"].items())
        return cls(**{**values, **overrides})


# Option fields whose setting has a different name.
_SETTING_NAMES = {"mode": "generation_mode", "concurrency": "max_concurrency"}


@dataclass
class _Accepted:
    candidate: GeneratedQuestion
    chunks: list[Chunk]
    closed_book: bool = False


# reject(reason, question): counts the reason and feeds it back into the next prompt.
_Reject = Callable[[str, str], None]

@dataclass
class _TopicResult:
    """Everything one topic worker produced; merged into the run in topic order."""

    type_remaining: Counter = field(default_factory=Counter)
    accepted: list[_Accepted] = field(default_factory=list)
    rejected: Counter = field(default_factory=Counter)
    completeness: Counter = field(default_factory=Counter)
    events: Counter = field(default_factory=Counter)
    rendered: list[str] = field(default_factory=list)
    shortfall: int = 0
    _duplicates: DuplicateIndex | None = None

    @property
    def questions(self) -> list[str]:
        return [item.candidate.question for item in self.accepted]

    def accept(self, item: _Accepted) -> None:
        self.accepted.append(item)
        if self._duplicates is not None:
            self._duplicates.add(item.candidate.question)

    def duplicates(self, excluded: tuple[str, ...]) -> DuplicateIndex:
        """Window policy: the excluded questions plus what this topic accepted so far."""
        if self._duplicates is None:
            self._duplicates = DuplicateIndex([*excluded, *self.questions])
        return self._duplicates


# Identical model-call errors in a row (with continue_on_call_failure) after which generation aborts.
DEFAULT_MAX_CONSECUTIVE_CALL_FAILURES = 5


class RepeatedCallFailure(RuntimeError):
    """The same model-call error repeated until the circuit breaker stopped generation."""


class SilverSetGenerator(VariationsMixin, BroadMixin, RegroundMixin):
    def __init__(
        self, llm: StructuredLLM, model: str, progress_enabled: bool = False,
        *, embedder: Embedder | None = None, min_quote_words: int = DEFAULT_MIN_QUOTE_WORDS,
        max_consecutive_call_failures: int = DEFAULT_MAX_CONSECUTIVE_CALL_FAILURES,
    ):
        self.llm, self.model = llm, model
        self.progress_enabled = progress_enabled
        self.embedder = embedder
        self.min_quote_words = min_quote_words
        self.max_consecutive_call_failures = max_consecutive_call_failures
        self._failure_streak: tuple[tuple[str, str], int] | None = None
        # Kept as a diagnostic side channel so the existing return API remains
        # compatible while callers can inspect bounded-generation shortfalls.
        self.last_generation_diagnostics: dict = {}
        self._degraded: dict[str, str] = {}
        self._retriever_key: tuple | None = None
        self._retriever_value: ChunkRetriever | None = None
        # Topic workers keep their own state; this only guards failure counters shared with variations.
        self._lock = threading.RLock()
        self._retriever_lock = threading.Lock()

    def _retriever(self, chunks: list[Chunk]) -> ChunkRetriever:
        key = tuple((chunk.id, len(chunk.text)) for chunk in chunks)
        with self._retriever_lock:
            if self._retriever_value is None or self._retriever_key != key:
                self._note_dense_state()
                self._retriever_key, self._retriever_value = key, ChunkRetriever(chunks, self.embedder)
            return self._retriever_value

    def _note_dense_state(self) -> None:
        if self._retriever_value is not None and self._retriever_value.dense_disabled:
            self._degraded.setdefault("dense_retrieval_disabled", self._retriever_value.dense_disabled)

    def _degraded_summary(self) -> dict[str, str]:
        """Embedding features that were switched off after repeated failures, with the error type."""
        self._note_dense_state()
        return dict(self._degraded)

    def _map_parallel(self, function, items: list, workers: int, description: str) -> list[tuple]:
        """``[(item, function(item))]`` in input order, computed by up to ``workers`` threads."""
        if workers <= 1 or len(items) <= 1:
            return [
                (item, function(item))
                for item in track(items, enabled=self.progress_enabled, description=description, total=len(items))
            ]
        with ThreadPoolExecutor(max_workers=min(workers, len(items))) as pool:
            futures = {pool.submit(function, item): index for index, item in enumerate(items)}
            results: dict[int, object] = {}
            try:
                for future in track(
                    as_completed(futures), enabled=self.progress_enabled, description=description, total=len(futures),
                ):
                    results[futures[future]] = future.result()
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
        return [(item, results[index]) for index, item in enumerate(items)]

    def _call(self, prompt: str, schema, *, rejected: Counter, tolerate: bool):
        """One structured call; with ``tolerate`` a failure is counted and returns None.

        A persistent failure (quota, authentication) would otherwise burn every remaining round, so
        ``max_consecutive_call_failures`` identical errors in a row abort the run.
        """
        if not tolerate:
            return self.llm.generate(prompt, schema, self.model)
        try:
            result = self.llm.generate(prompt, schema, self.model)
        except Exception as exc:
            logger.error("generation_call_failed schema=%s error_type=%s; continuing", schema.__name__, type(exc).__name__)
            with self._lock:
                rejected["llm_call_failed"] += 1
                signature = (type(exc).__name__, re.sub(r"\d+", "#", str(exc))[:200])
                streak = self._failure_streak[1] + 1 if self._failure_streak and self._failure_streak[0] == signature else 1
                self._failure_streak = (signature, streak)
                if 0 < self.max_consecutive_call_failures <= streak:
                    raise RepeatedCallFailure(
                        f"{streak} consecutive identical model-call failures ({signature[0]}); aborting instead of "
                        "burning the remaining rounds. Fix the cause (quota, credentials, model name) and use --resume.",
                    ) from exc
            return None
        with self._lock:
            self._failure_streak = None
        return result

    def _warm(self, texts: list[str]) -> None:
        """Embed ``texts`` ahead of a locked section so semantic checks there hit the cache only."""
        if self.embedder is None or not texts:
            return
        try:
            embed_with_retry(self.embedder, texts)
        except Exception as exc:
            logger.warning("semantic_dedup_failed error_type=%s; using lexical dedup only", type(exc).__name__)
            self._disable_semantic_dedup(exc)

    def _disable_semantic_dedup(self, exc: Exception) -> None:
        with self._lock:
            self.embedder = None
            self._degraded.setdefault("semantic_dedup_disabled", type(exc).__name__)

    def _semantic_duplicate(self, question: str, pool: list[str], threshold: float) -> bool:
        if self.embedder is None or not pool:
            return False
        try:
            vectors = embed_with_retry(self.embedder, [question, *pool])
        except Exception as exc:
            logger.warning("semantic_dedup_failed error_type=%s; using lexical dedup only", type(exc).__name__)
            self._disable_semantic_dedup(exc)
            return False
        question_vector = unit_vector(vectors[0])
        return any(dot(question_vector, unit_vector(other)) >= threshold for other in vectors[1:])

    def _duplicate_reason(self, question: str, index: DuplicateIndex, semantic_threshold: float) -> str | None:
        """Lexical then semantic duplicate check against everything in ``index``."""
        if index.lexical(question):
            return "duplicate"
        if self._semantic_duplicate(question, index.texts, semantic_threshold):
            return "semantic_duplicate"
        return None

    def _merge_topic(
        self, topic: GraphTopic, result: _TopicResult, accepted: list[SilverQuestion], options: GenerationOptions,
        rejected: Counter, completeness: Counter, events: Counter, *, limit: int | None = None,
    ) -> int:
        """Append a topic's questions in order, dropping cross-topic duplicates; returns how many were added."""
        rejected.update(result.rejected)
        completeness.update(result.completeness)
        events.update(result.events)
        seen = DuplicateIndex(
            question.question for question in accepted if question.question_form == QuestionForm.CANONICAL
        )
        added = 0
        for item in result.accepted:
            if limit is not None and added >= limit:
                rejected["boundary_over_budget"] += 1
                continue
            if self._duplicate_reason(item.candidate.question, seen, options.semantic_duplicate_threshold):
                rejected["cross_topic_duplicate"] += 1
                continue
            question = self._to_silver(item.candidate, topic.name, item.chunks, len(accepted) + 1)
            question.closed_book_answerable = item.closed_book
            accepted.append(question)
            seen.add(question.question)
            added += 1
        return added

    def _answerable_without_evidence(
        self, candidate: GeneratedQuestion, *, rejected: Counter, tolerate: bool,
    ) -> bool:
        """Closed-book leak check: True when a model states every reference claim with no evidence."""
        claims = [claim for claim in candidate.reference_claims if claim.strip()]
        answer = self._call(
            CLOSED_BOOK_PROMPT.format(question=candidate.question), ClosedBookAnswer,
            rejected=rejected, tolerate=tolerate,
        )
        if answer is None or not answer.answer.strip() or not claims:
            return False
        grade = self._call(
            CLOSED_BOOK_GRADE_PROMPT.format(
                question=candidate.question, answer=answer.answer,
                reference_claims=json.dumps(claims, ensure_ascii=False),
            ),
            ClosedBookGrade, rejected=rejected, tolerate=tolerate,
        )
        return grade is not None and grade.claims_correctly_stated >= len(claims)

    def boundary_check(
        self, question: str, chunks: list[Chunk], *, evidence_limit: int, tolerate: bool, rejected: Counter,
        note: str = "",
    ) -> tuple[AnswerabilityCheck | None, dict[str, Chunk]]:
        """The corpus-wide absence check of a boundary question, and the evidence it read (by id).

        The model tries to answer the question from evidence retrieved from the whole corpus by the question text and
        returns its quoted draft (D121); ``note`` is what the question's author believed is missing. ``None`` when there
        is no evidence or the call failed with ``tolerate``.
        """
        evidence = renderable_chunks(self._retriever(chunks).rank(question, evidence_limit))
        if not evidence:
            return None, {}
        check = self._call(
            UNANSWERABLE_CHECK_PROMPT.format(
                question=question, boundary_note=note.strip() or "(none)", evidence=render_chunks(evidence),
            ),
            AnswerabilityCheck, rejected=rejected, tolerate=tolerate,
        )
        return check, {chunk.id: chunk for chunk in evidence}

    def answerable_in_corpus(
        self, question: str, chunks: list[Chunk], *, evidence_limit: int, tolerate: bool, rejected: Counter,
        note: str = "",
    ) -> bool:
        """Corpus-wide absence check for a boundary question: True when the model finds the evidence answers it."""
        check, _ = self.boundary_check(
            question, chunks, evidence_limit=evidence_limit, tolerate=tolerate, rejected=rejected, note=note,
        )
        return check is not None and check.answerable_from_evidence

    def generate(
        self,
        chunks: list[Chunk],
        options: GenerationOptions,
        *,
        bundle: GraphBundle,
    ) -> tuple[list[SilverQuestion], list[GraphTopic]]:
        """Generate a silver question set from a corpus knowledge graph.

        Evidence for each topic is a bounded, connected cluster of graph nodes (the topic's seed
        nodes plus their strongest neighbors), so multi-chunk facts are presented together. Topic
        quotas are proportional to cluster size, preserving Alloy's prevalence philosophy.
        """
        graph = bundle.graph
        topics = list(bundle.topics)
        chunk_by_id = {chunk.id: chunk for chunk in chunks}
        focus = set(options.focus_chunk_ids)
        # Quotas follow the new content: other chunks weigh nothing, and topics without new chunks drop out.
        weights = {
            chunk.id: float(information_units(chunk.text)) if not focus or chunk.id in focus else 0.0
            for chunk in chunks
        }
        if focus:
            topics = [topic for topic in topics if focus.intersection(topic.node_ids)]
        effective_max = options.max_questions
        if options.requested_topic_count is not None:
            if options.requested_topic_count < 1:
                raise ValueError("requested topic count must be positive")
            # The topic count is a total ceiling, including canonical items,
            # variants, and boundary cases.
            effective_max = min(effective_max, options.requested_topic_count)
        if options.planned_budgets is not None:
            answerable_budget, variation_budget, unanswerable_budget = options.planned_budgets
            effective_max = answerable_budget + variation_budget + unanswerable_budget
        else:
            unanswerable_budget = min(round(effective_max * options.unanswerable_ratio), max(0, effective_max - 1))
            variation_budget = min(
                round(effective_max * options.user_variation_ratio),
                max(0, effective_max - unanswerable_budget - 1),
            )
            answerable_budget = max(0, effective_max - unanswerable_budget - variation_budget)
        topic_match: dict = {}
        if options.requested_topic:
            matched = next((t for t in topics if t.name.casefold() == options.requested_topic.casefold()), None)
            if matched is not None:
                topic_match = {"name": options.requested_topic, "match": "graph_topic", "seeds": len(matched.node_ids)}
                requested = matched
            else:
                # Seed with the best BM25 matches (IDF-weighted, Hebrew-aware), then the nodes whose
                # signals overlap the term, so the evidence is about the topic and never the whole corpus.
                seed_limit = 12
                seeds = [chunk.id for chunk in self._retriever(chunks).rank(options.requested_topic, seed_limit)]
                seeds += [i for i in nodes_matching_topic(graph, options.requested_topic, seed_limit) if i not in seeds]
                if not seeds:
                    raise ValueError(
                        f"The requested topic {options.requested_topic!r} matches no document in the corpus; "
                        "use a topic name from the plan or words that occur in the documents."
                    )
                topic_match = {"name": options.requested_topic, "match": "retrieval", "seeds": len(seeds[:seed_limit])}
                requested = GraphTopic(
                    name=options.requested_topic,
                    description=f"User-requested topic: {options.requested_topic}",
                    importance=5,
                    node_ids=seeds[:seed_limit],
                )
                topics.append(requested)
            count = options.requested_topic_count or options.max_questions
            quotas = {topic.name: 0 for topic in topics}
            quotas[requested.name] = min(count, effective_max)
        elif options.topic_quotas:
            quotas = {topic.name: 0 for topic in topics} | dict(options.topic_quotas)
        else:
            quotas = allocate_graph_quotas(
                topics, answerable_budget, options.min_topic_questions, options.max_topic_share, weights,
            )

        accepted: list[SilverQuestion] = []
        rejected = Counter()
        completeness_outcomes = Counter()
        events: Counter = Counter()
        rendered_source_ids: dict[str, list[str]] = {}
        boundary_rendered_source_ids: dict[str, list[str]] = {}
        self._warm(list(options.excluded_questions))

        def run_topic(topic: GraphTopic) -> _TopicResult:
            wanted = min(quotas.get(topic.name, 0), answerable_budget)
            topic_chunks = [chunk_by_id[node_id] for node_id in topic.node_ids if node_id in chunk_by_id]
            result = _TopicResult(type_remaining=allocate_type_targets(wanted, options.question_type_targets, topic_chunks))
            return self._generate_topic(
                topic, wanted, chunks, chunk_by_id, graph, weights, options, result, self._generate_answerable_window,
            )

        # Topics are generated independently and merged in topic order, so the output does not depend
        # on which worker finishes first and a resumed run replays the same prompts.
        topic_results = self._map_parallel(
            run_topic, [topic for topic in topics if quotas.get(topic.name, 0) > 0],
            options.concurrency, "Generating questions",
        )
        for topic, result in topic_results:
            self._merge_topic(topic, result, accepted, options, rejected, completeness_outcomes, events)
            rendered_source_ids[topic.name] = result.rendered

        boundary_topics = [requested] if options.requested_topic else topics
        boundary_requested = unanswerable_budget > 0
        boundary_quotas: dict[str, int] = {}
        if unanswerable_budget and boundary_topics:
            if options.boundary_quotas and not options.requested_topic:
                boundary_quotas = {topic.name: 0 for topic in boundary_topics} | dict(options.boundary_quotas)
            else:
                boundary_quotas = allocate_graph_quotas(
                    boundary_topics, unanswerable_budget, 1 if unanswerable_budget >= len(boundary_topics) else 0,
                    1.0, weights,
                )

            def run_boundary(topic: GraphTopic) -> _TopicResult:
                return self._generate_boundary_topic(
                    topic, boundary_quotas.get(topic.name, 0), chunks, chunk_by_id, graph, weights, options,
                )

            boundary_results = self._map_parallel(
                run_boundary, [topic for topic in boundary_topics if boundary_quotas.get(topic.name, 0) > 0],
                options.concurrency, "Generating boundary cases",
            )
            remaining = unanswerable_budget
            for topic, result in boundary_results:
                remaining -= self._merge_topic(
                    topic, result, accepted, options, rejected, completeness_outcomes, events, limit=remaining,
                )
                boundary_rendered_source_ids[topic.name] = result.rendered
        # Variants come last so that, in user_facing mode, boundary questions get user phrasings too.
        user_facing = options.mode == "user_facing"
        canonical_questions = list(accepted)
        if canonical_questions and (variation_budget or user_facing):
            variations = self.generate_variations(
                canonical_questions,
                variation_budget=variation_budget,
                ambiguous_variation_share=options.ambiguous_variation_share,
                max_candidate_rounds=options.max_candidate_rounds,
                excluded_questions=options.excluded_questions,
                start_number=len(accepted) + 1,
                rejected=rejected,
                batch_size=options.variation_batch_size,
                semantic_duplicate_threshold=options.semantic_duplicate_threshold,
                continue_on_call_failure=options.continue_on_call_failure,
                mode=options.mode,
                boundary_check=(lambda text, parent: self.answerable_in_corpus(
                    text, chunks, evidence_limit=options.unanswerable_evidence_limit,
                    tolerate=options.continue_on_call_failure, rejected=rejected, note=boundary_note(parent),
                )) if options.verify_unanswerable else None,
                wording=options.wording,
            )
            accepted.extend(variations)
        broad_questions: list[SilverQuestion] = []
        broad_refresh: dict = {}
        if options.broad_questions and not options.requested_topic and (not focus or options.incremental_refresh):
            # An incremental run refreshes only the topics that received new chunks (`topics` is already
            # reduced to them); the corpus- and population-level questions need the whole corpus's map.
            broad_questions = self.generate_broad(
                chunks, bundle, corpus_questions=0 if focus else options.broad_corpus_questions,
                population_limit=0 if focus else options.broad_population_limit, min_points=options.broad_min_key_points,
                existing=tuple(q.question for q in accepted) + tuple(options.excluded_questions),
                concurrency=options.concurrency, tolerate=options.continue_on_call_failure, rejected=rejected,
                wording=options.wording, topics=topics if focus else None,
            )
            accepted.extend(broad_questions)
            effective_max += len(broad_questions)
        if focus:
            broad_refresh = {
                "enabled": bool(options.broad_questions and options.incremental_refresh),
                "topics": [topic.name for topic in topics] if options.broad_questions and options.incremental_refresh else [],
                "added": len(broad_questions),
            }
        if user_facing:
            # Every canonical and boundary question gains a natural twin; ambiguous ones are sized as usual.
            ambiguous = round(variation_budget * options.ambiguous_variation_share)
            effective_max += answerable_budget + unanswerable_budget + ambiguous - variation_budget
        if rejected:
            logger.info("question_candidates_rejected counts=%s", dict(rejected))
        accepted = accepted[:effective_max]
        assign_stable_ids(accepted)
        anchors = mark_anchors(accepted, options.mode)
        planned = effective_max
        self.last_generation_diagnostics = {
            "mode": options.mode,
            "planned_total": planned,
            "accepted_total": len(accepted),
            "anchors": anchors,
            "user_facing_total": len(accepted) - anchors if user_facing else len(accepted),
            "broad_by_level": dict(Counter(q.broad_level for q in accepted if q.question_form == QuestionForm.BROAD)),
            **({"broad_refresh": broad_refresh} if broad_refresh else {}),
            "parents_without_natural": parents_without_natural(accepted) if user_facing else None,
            "accepted_by_behavior": dict(Counter(question.expected_behavior.value for question in accepted)),
            "accepted_by_form": dict(Counter(question.question_form.value for question in accepted)),
            "accepted_by_type": dict(Counter(question.question_type.value for question in accepted)),
            "accepted_by_boundary_kind": dict(Counter(
                question.boundary_kind or "unspecified" for question in accepted
                if question.expected_behavior == ExpectedBehavior.ABSTAIN
            )),
            "rejected": dict(rejected),
            "events": dict(events),
            "unallocated": max(0, planned - len(accepted)),
            "unallocated_reason": "topic_cap_capacity" if sum(quotas.values()) < answerable_budget else (
                "candidate_validation_shortfall" if len(accepted) < planned else ""
            ),
            "requested_topic": topic_match,
            "topic_quotas": dict(quotas),
            "topic_shortfalls": {topic.name: result.shortfall for topic, result in topic_results if result.shortfall},
            "boundary_quotas": boundary_quotas,
            "budgets": {"canonical": answerable_budget, "variations": variation_budget, "boundary": unanswerable_budget,
                        "source": "plan" if options.planned_budgets is not None else "ratios"},
            "closed_book_answerable": sum(1 for question in accepted if question.closed_book_answerable),
            "rendered_source_ids": rendered_source_ids,
            "boundary_rendered_source_ids": boundary_rendered_source_ids,
            "boundary_evidence_scope": (
                ("cluster_excerpts+corpus_retrieval_check" if options.verify_unanswerable else "cluster_excerpts")
                if boundary_requested else "not_requested"
            ),
            "knowledge_graph": {
                "nodes": len(graph.nodes),
                "edges": len(graph.edges),
                "edges_by_type": dict(Counter(edge.type for edge in graph.edges)),
                "topics": len(topics),
                "topic_sizes": {topic.name: len(topic.node_ids) for topic in topics},
            },
            "answer_completeness_verification": (
                {"enabled": True, "outcomes": dict(completeness_outcomes)}
                if options.verify_answer_completeness else {"enabled": False}
            ),
        }
        self.last_generation_diagnostics["degraded"] = self._degraded_summary()
        if sum(quotas.values()) < answerable_budget:
            rejected["topic_cap_capacity"] += answerable_budget - sum(quotas.values())
            self.last_generation_diagnostics["rejected"] = dict(rejected)
        if len(accepted) < planned:
            logger.info("generation_shortfall diagnostics=%s", self.last_generation_diagnostics)
        return accepted, topics

    def _generate_answerable_window(
        self,
        topic: GraphTopic,
        relevant: list[Chunk],
        focus: list[str],
        goal: int,
        chunks: list[Chunk],
        options: GenerationOptions,
        result: _TopicResult,
    ) -> int:
        """Refill one answerable evidence window into ``result``; returns the number accepted.

        Uses only this topic's state, so topics can run concurrently and still produce the same output
        for the same model responses.
        """
        rendered_by_id = {chunk.id: chunk for chunk in relevant}
        tolerate = options.continue_on_call_failure
        type_remaining = result.type_remaining

        def make_prompt(count: int, retry_feedback: str) -> str:
            # Targets are per topic, but a window shows only some of its chunks: offer it only the
            # types those chunks can ground, and keep the rest owed to a window that can.
            unsupported = unsupported_types(relevant)
            targets = {
                name: max(0, owed) for name, owed in sorted(type_remaining.items()) if name not in unsupported
            }
            return QUESTION_PROMPT.format(
                count=count, topic=topic.name, focus=", ".join(focus),
                evidence=render_chunks(relevant), audience_rule=audience_rule(options.audience),
                type_targets=json.dumps(targets, ensure_ascii=False) if targets else "best effort",
                retry_feedback=retry_feedback,
            )

        def consider(candidate: GeneratedQuestion, relax_types: bool, reject: _Reject) -> _Accepted | None:
            if not candidate.answerable:
                reject("wrong_answerability", candidate.question)
                return None
            valid, reason = validate_candidate(candidate, rendered_by_id, self.min_quote_words)
            if not reason and refers_to_document(candidate.expected_answer):
                reason = "answer_refers_to_document"
            if not reason:
                reason = self._duplicate_reason(
                    candidate.question, result.duplicates(options.excluded_questions),
                    options.semantic_duplicate_threshold,
                )
            over_target = bool(type_remaining) and type_remaining[candidate.question_type.value] <= 0
            if not reason and over_target and not relax_types:
                reason = "question_type_over_target"
            if reason:
                reject(reason, candidate.question)
                return None
            closed_book = options.closed_book_check != "off" and self._answerable_without_evidence(
                candidate, rejected=result.rejected, tolerate=tolerate,
            )
            if closed_book and options.closed_book_check == "reject":
                reject("answerable_without_evidence", candidate.question)
                return None
            if options.verify_answer_completeness:
                candidate, valid, verdict = self.verify_candidate_completeness(
                    candidate, valid, chunks, evidence_limit=options.completeness_evidence_limit,
                    rejected=result.rejected, tolerate=tolerate,
                )
                result.completeness[verdict.split(":", 1)[0]] += 1
                if verdict.startswith("rejected:"):
                    reject(verdict.split(":", 1)[1], candidate.question)
                    return None
                if verdict.startswith("corrected") and refers_to_document(candidate.expected_answer):
                    reject("answer_refers_to_document", candidate.question)
                    return None
            if over_target:
                result.events["question_type_target_relaxed"] += 1
            if type_remaining:
                type_remaining[candidate.question_type.value] -= 1
            return _Accepted(candidate, valid, closed_book)

        return self._refill_window(goal, options, result, make_prompt, consider)

    def _generate_boundary_topic(
        self,
        topic: GraphTopic,
        quota: int,
        chunks: list[Chunk],
        chunk_by_id: dict[str, Chunk],
        graph: KnowledgeGraph,
        weights: dict[str, float],
        options: GenerationOptions,
    ) -> _TopicResult:
        """Generate ``quota`` boundary questions for one topic, spread over its evidence windows."""
        return self._generate_topic(
            topic, quota, chunks, chunk_by_id, graph, weights, options, _TopicResult(),
            self._generate_boundary_window,
        )

    def _generate_boundary_window(
        self,
        topic: GraphTopic,
        relevant: list[Chunk],
        focus: list[str],
        goal: int,
        chunks: list[Chunk],
        options: GenerationOptions,
        result: _TopicResult,
    ) -> int:
        """Refill one boundary evidence window into ``result``; returns the number accepted."""
        rendered_by_id = {chunk.id: chunk for chunk in relevant}

        def make_prompt(count: int, retry_feedback: str) -> str:
            return UNANSWERABLE_PROMPT.format(
                count=count, topic=topic.name, focus=", ".join(focus),
                evidence=render_chunks(relevant), audience_rule=audience_rule(options.audience),
                retry_feedback=retry_feedback,
            )

        def consider(candidate: GeneratedQuestion, relax_types: bool, reject: _Reject) -> _Accepted | None:
            if candidate.answerable:
                reject("wrong_answerability", candidate.question)
                return None
            valid, reason = validate_candidate(candidate, rendered_by_id, self.min_quote_words)
            if not reason:
                reason = self._duplicate_reason(
                    candidate.question, result.duplicates(options.excluded_questions),
                    options.semantic_duplicate_threshold,
                )
            if reason:
                reject(reason, candidate.question)
                return None
            if options.verify_unanswerable and self.answerable_in_corpus(
                candidate.question, chunks, evidence_limit=options.unanswerable_evidence_limit,
                tolerate=options.continue_on_call_failure, rejected=result.rejected, note=boundary_note(candidate),
            ):
                reject("boundary_answerable_in_corpus", candidate.question)
                return None
            return _Accepted(candidate, valid)

        return self._refill_window(goal, options, result, make_prompt, consider)

    def _generate_topic(
        self,
        topic: GraphTopic,
        quota: int,
        chunks: list[Chunk],
        chunk_by_id: dict[str, Chunk],
        graph: KnowledgeGraph,
        weights: dict[str, float],
        options: GenerationOptions,
        result: _TopicResult,
        generate_window: Callable[..., int],
    ) -> _TopicResult:
        """Spread ``quota`` over the topic's evidence windows; a window's shortfall carries to the next."""
        focus = set(options.focus_chunk_ids)
        node_ids = [node_id for node_id in topic.node_ids if node_id in focus] if focus else topic.node_ids
        windows = evidence_windows(node_ids, options.max_cluster_nodes, quota, options.questions_per_call)
        carry = 0
        for window, goal in zip(windows, window_goals(windows, quota, weights)):
            target = goal + carry
            relevant, focus = window_evidence(window, graph, chunk_by_id, options.context_nodes)
            result.rendered.extend(chunk.id for chunk in relevant if chunk.id not in result.rendered)
            if target <= 0:
                continue
            if not relevant:
                result.rejected["topic_no_rendered_evidence"] += 1
                carry = target
                continue
            carry = target - generate_window(topic, relevant, focus, target, chunks, options, result)
        result.shortfall = carry
        return result

    def _refill_window(
        self,
        goal: int,
        options: GenerationOptions,
        result: _TopicResult,
        make_prompt: Callable[[int, str], str],
        consider: Callable[[GeneratedQuestion, bool, _Reject], _Accepted | None],
    ) -> int:
        """Bounded refill rounds shared by the answerable and boundary windows; returns the number accepted.

        ``make_prompt(count, retry_feedback)`` renders one call. ``consider(candidate, relax_types, reject)``
        returns the accepted question or calls ``reject(reason, question)`` and returns None.
        """
        produced = 0
        retry_feedback: list[str] = []
        # Enough calls to reach the goal at questions_per_call each, plus the configured refill rounds.
        rounds = math.ceil(goal / max(1, options.questions_per_call)) + options.max_candidate_rounds - 1

        def reject(reason: str, question: str) -> None:
            result.rejected[reason] += 1
            retry_feedback.append(f"{reason}: {question[:180]}")

        for round_index in range(rounds):
            missing = goal - produced
            if missing <= 0:
                break
            # Type targets are soft on the final refill round so an evidence window that cannot
            # supply the remaining types still fills its quota.
            relax_types = rounds > 1 and round_index == rounds - 1
            batch = self._call(
                make_prompt(
                    min(missing, options.questions_per_call), render_retry_feedback(retry_feedback, result.questions),
                ),
                QuestionBatch, rejected=result.rejected, tolerate=options.continue_on_call_failure,
            )
            if batch is None:
                continue
            # Every returned candidate is considered, so valid extras can replace invalid ones.
            for candidate in batch.questions:
                if produced >= goal:
                    break
                item = consider(candidate, relax_types, reject)
                if item is None:
                    continue
                result.accept(item)
                produced += 1
        return produced

    @staticmethod
    def _to_silver(candidate: GeneratedQuestion, topic: str, chunks: list[Chunk], number: int) -> SilverQuestion:
        return SilverQuestion(
            id=f"Q{number:04d}", topic=topic, question=candidate.question,
            expected_answer=candidate.expected_answer, answerable=candidate.answerable,
            difficulty=candidate.difficulty, rationale=candidate.rationale,
            question_type=candidate.question_type, reference_claims=candidate.reference_claims,
            supporting_quotes=candidate.supporting_quotes,
            expected_behavior=(ExpectedBehavior.ANSWER if candidate.answerable else ExpectedBehavior.ABSTAIN),
            sources=[SourceRef(source_id=c.id, file=c.file, location=c.location, excerpt=c.text[:500]) for c in chunks],
            boundary_kind=(
                candidate.boundary_kind if not candidate.answerable and candidate.boundary_kind in BOUNDARY_KINDS else ""
            ),
        )
