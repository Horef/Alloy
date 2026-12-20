"""Broad overview questions (corpus level and topic level) with a key-point support check.

`BroadMixin.generate_broad` is mixed into `SilverSetGenerator` (`generator.py`) and uses the model call,
retriever and duplicate helpers of that class.
"""
from __future__ import annotations

import json
import math
from collections import Counter

from .documents import Chunk
from .evidence import document_map, render_chunks, renderable_chunks
from .generation_prompts import (
    BROAD_CHECK_PROMPT,
    BROAD_CORPUS_RULES,
    BROAD_PROMPT,
    BROAD_TOPIC_RULES,
)
from .graph import (
    GraphBundle,
    GraphTopic,
)
from .models import (
    BroadQuestionBatch,
    BroadSupportCheck,
    ExpectedBehavior,
    QuestionForm,
    QuestionType,
    SilverQuestion,
    SourceRef,
)
from .question_sets import DuplicateIndex
from .wording import DEFAULT_WORDING, Wording


class BroadMixin:
    """Broad-question generation methods of `SilverSetGenerator`."""

    def generate_broad(
        self,
        chunks: list[Chunk],
        bundle: GraphBundle,
        *,
        corpus_questions: int = 2,
        population_limit: int = 8,
        min_points: int = 3,
        existing: tuple[str, ...] = (),
        concurrency: int = 1,
        tolerate: bool = False,
        rejected: Counter | None = None,
        wording: Wording = DEFAULT_WORDING,
        topics: list[GraphTopic] | None = None,
    ) -> list[SilverQuestion]:
        """Broad overview questions: corpus- and population-level ones from a map of all documents,
        plus one per topic from that topic's documents and chunk summaries.

        ``topics`` limits the per-topic questions to these topics (default: all of the bundle's); with
        ``corpus_questions`` and ``population_limit`` both 0 no corpus-level call is made.

        Every key point must cite a mapped document and is then checked against the text of the
        cited documents' chunks most related to it; unsupported points are dropped, and a question
        left with fewer than ``min_points`` is rejected. The supported points become the reference
        claims, of which a correct answer must name ``min_key_points``.
        """
        rejected = rejected if rejected is not None else Counter()
        corpus_map, corpus_ids = document_map(chunks, bundle)
        requests: list[tuple] = [(
            "corpus", BROAD_CORPUS_RULES.format(
                corpus_count=corpus_questions, population_limit=population_limit, min_points=min_points,
                population_examples=wording.population_examples,
            ), corpus_map, corpus_ids, "",
        )] if corpus_questions or population_limit else []
        for topic in (bundle.topics if topics is None else topics):
            node_ids = set(topic.node_ids)
            topic_map, topic_ids = document_map(
                chunks, bundle, {chunk.file for chunk in chunks if chunk.id in node_ids}, summaries=6,
            )
            requests.append((
                "topic", BROAD_TOPIC_RULES + f"\nTOPIC: {topic.name} -- {topic.description}",
                topic_map, topic_ids, topic.name,
            ))
        limits = {"corpus": corpus_questions, "population": population_limit, "topic": 1}

        def run(request: tuple) -> list[SilverQuestion]:
            kind, rules, rendered_map, ids, topic_name = request
            batch = self._call(
                BROAD_PROMPT.format(
                    level_rules=rules, min_points=min_points, map=rendered_map,
                    user_noun=wording.user_noun, broad_examples=wording.broad_examples(),
                ),
                BroadQuestionBatch, rejected=rejected, tolerate=tolerate,
            )
            produced: list[SilverQuestion] = []
            counts: Counter = Counter()
            for candidate in batch.questions if batch is not None else []:
                if (candidate.level == "topic") != (kind == "topic") or counts[candidate.level] >= limits[candidate.level]:
                    with self._lock:
                        rejected["broad_level_over_budget"] += 1
                    continue
                question = self._ground_broad(candidate, ids, chunks, topic_name, min_points, rejected, tolerate)
                if question is not None:
                    produced.append(question)
                    counts[candidate.level] += 1
            return produced

        accepted: list[SilverQuestion] = []
        seen = DuplicateIndex(existing)
        for _, produced in self._map_parallel(run, requests, concurrency, "Generating broad questions"):
            for question in produced:
                if seen.lexical(question.question):
                    rejected["broad_duplicate"] += 1
                    continue
                question.id = f"B{len(accepted) + 1:04d}"
                accepted.append(question)
                seen.add(question.question)
        return accepted

    def _ground_broad(
        self, candidate, ids: dict[str, str], chunks: list[Chunk], topic_name: str, min_points: int,
        rejected: Counter, tolerate: bool, allow_uncovered: bool = False,
    ) -> SilverQuestion | None:
        """Check a broad candidate's key points against the text of what they cite; the supported, answering points
        become the reference. A key point may cite documents (D01, mapped by ``ids`` to a file) or chunks (a chunk id):
        cited chunks are always shown to the check. With ``allow_uncovered`` (repairing a question already asked) a
        named area no point covers is kept as a sentence in the reference answer instead of rejecting the question."""
        def reject(reason: str) -> None:
            with self._lock:
                rejected[reason] += 1

        points: list[tuple[str, set[str]]] = []
        for key_point in candidate.key_points:
            files = {ids[document_id] for document_id in key_point.document_ids if document_id in ids}
            if key_point.point.strip() and files:
                points.append((key_point.point.strip(), files))
            else:
                reject("broad_point_without_document")
        if not candidate.question.strip() or len(points) < min_points:
            reject("broad_too_few_points")
            return None
        retriever = self._retriever(chunks)
        by_id = {chunk.id: chunk for chunk in chunks}
        cited_chunks = {point.strip(): [by_id[d] for d in key_point.document_ids if d in by_id]
                        for key_point in candidate.key_points for point in [key_point.point]}
        evidence: list[Chunk] = []
        for point, files in points:
            evidence.extend(chunk for chunk in cited_chunks.get(point, []) if chunk not in evidence)
            related = retriever.rank(point, 2, files)
            related = related or [next(chunk for chunk in chunks if chunk.file in files)]
            evidence.extend(chunk for chunk in related if chunk not in evidence)
        shown = renderable_chunks(evidence)
        shown_by_id = {chunk.id: chunk for chunk in shown}
        check = self._call(
            BROAD_CHECK_PROMPT.format(
                question=candidate.question,
                key_points=json.dumps([{"id": index, "point": point} for index, (point, _) in enumerate(points, 1)], ensure_ascii=False),
                evidence=render_chunks(shown),
            ),
            BroadSupportCheck, rejected=rejected, tolerate=tolerate,
        )
        if check is None:
            return None
        supported: list[str] = []
        sources: list[Chunk] = []
        for verdict in check.verdicts:
            cited = [shown_by_id[source_id] for source_id in verdict.source_ids if source_id in shown_by_id]
            if not verdict.supported or not 1 <= verdict.point_id <= len(points) or not cited:
                reject("broad_point_unsupported")
                continue
            if not verdict.answers_question:
                reject("broad_point_off_question")
                continue
            point = points[verdict.point_id - 1][0]
            if point not in supported:
                supported.append(point)
                sources.extend(chunk for chunk in cited if chunk not in sources)
        if len(supported) < min_points:
            reject("broad_too_few_supported_points")
            return None
        uncovered = [area.strip() for area in check.uncovered_areas if area.strip()]
        if uncovered and not allow_uncovered:
            # A reference without an area the question names would grade a full answer as off-topic (D126).
            reject("broad_question_area_uncovered")
            return None
        return SilverQuestion(
            id="B0000",
            topic=topic_name or "שאלות כלליות",
            question=candidate.question.strip(),
            # The overview answer may state points that were dropped; rebuild it from the supported ones.
            expected_answer=((candidate.expected_answer.strip() if len(supported) == len(candidate.key_points) else "")
                             or "; ".join(supported)) + (f" לגבי {', '.join(uncovered)} לא נמצא מידע במסמכים." if uncovered else ""),
            rationale=" ".join(part for part in (candidate.scope.strip(), candidate.rationale.strip()) if part),
            question_type=(
                QuestionType.CROSS_DOCUMENT if len({chunk.file for chunk in sources}) > 1 else QuestionType.DOCUMENT_WIDE
            ),
            question_form=QuestionForm.BROAD,
            expected_behavior=ExpectedBehavior.ANSWER,
            reference_claims=supported,
            sources=[SourceRef(source_id=c.id, file=c.file, location=c.location, excerpt=c.text[:500]) for c in sources],
            clarification_acceptable=True,
            acceptable_clarification=candidate.acceptable_clarification.strip(),
            min_key_points=max(min(2, len(supported)), min(candidate.min_key_points, math.ceil(len(supported) / 2))),
            broad_level=candidate.level,
        )
