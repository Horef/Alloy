"""Repair of reviewed questions: completeness verification and fresh grounding.

`RegroundMixin` holds `verify_candidate_completeness` and `reground_one`; it is mixed into
`SilverSetGenerator` (`generator.py`) and uses the model call and retriever of that class.
"""
from __future__ import annotations

import json
from collections import Counter

from .documents import Chunk
from .evidence import hinted_chunks, relevant_chunks, render_chunks, renderable_chunks
from .generation_prompts import (
    COMPLETENESS_PROMPT,
    REGROUND_PROMPT,
    UNSUPPORTED_ANSWER_NOTE,
)
from .grounding import validate_candidate
from .models import (
    AnswerCompletenessReview,
    ExpectedBehavior,
    GeneratedQuestion,
    QuestionType,
    RegroundGrounding,
    SilverQuestion,
    SourceRef,
    TopicCandidate,
)


class RegroundMixin:
    """Completeness and re-grounding methods of `SilverSetGenerator`."""

    def verify_candidate_completeness(
        self, candidate: GeneratedQuestion, valid_chunks: list[Chunk], chunks: list[Chunk],
        *, evidence_limit: int = 16, rejected: Counter | None = None, tolerate: bool = False,
        answer_ungrounded: bool = False,
    ) -> tuple[GeneratedQuestion, list[Chunk], str]:
        """Re-check an accepted answerable candidate against question-targeted evidence.

        Initial generation ranks evidence by the broad topic label, so a chunk holding part of the
        answer can be ranked out and the reference answer left incomplete or wrong. This second pass
        re-selects evidence using the concrete question and expected answer (the ``reground``-style
        probe, always re-including the candidate's own cited sources), then asks the model whether
        that broader evidence shows the answer is incomplete or contradicted.

        Returns ``(candidate, chunks, outcome)`` where ``outcome`` is one of:
        - ``"complete"``: the answer is confirmed; the original candidate and chunks are returned.
        - ``"corrected"``: the answer was incomplete/wrong and a validated correction is returned,
          along with the chunks that ground the corrected answer.
        - ``"rejected:<reason>"``: incomplete/wrong with no valid correction; drop the candidate.
        - ``"unverified"``: the verification call failed with ``tolerate``; the candidate is kept.
        The corrected candidate, when returned, still carries the fixed question and must pass the
        same :func:`validate_candidate` checks against the re-selected evidence. With
        ``answer_ungrounded`` (a reviewed answer whose grounding failed) the prompt also asks the model
        to drop statements the evidence does not support.
        """
        probe = TopicCandidate(
            name=candidate.question,
            description=candidate.expected_answer,
            importance=5,
            source_ids=list(candidate.source_ids),
        )
        relevant = renderable_chunks(
            relevant_chunks(probe, chunks, limit=evidence_limit, retriever=self._retriever(chunks)),
        )
        if not relevant:
            # No evidence to verify against; keep the candidate as originally grounded.
            return candidate, valid_chunks, "complete"
        rendered_by_id = {chunk.id: chunk for chunk in relevant}
        review = self._call(
            COMPLETENESS_PROMPT.format(
                question=candidate.question,
                expected_answer=candidate.expected_answer,
                reference_claims=json.dumps(candidate.reference_claims, ensure_ascii=False),
                evidence=render_chunks(relevant),
                grounding_note=UNSUPPORTED_ANSWER_NOTE if answer_ungrounded else "",
            ),
            AnswerCompletenessReview,
            rejected=rejected if rejected is not None else Counter(), tolerate=tolerate,
        )
        if review is None:
            return candidate, valid_chunks, "unverified"
        if review.verdict == "complete":
            return candidate, valid_chunks, "complete"
        if not review.corrected_answer.strip():
            return candidate, valid_chunks, f"rejected:completeness_{review.verdict}_no_correction"
        corrected = candidate.model_copy(update={
            "expected_answer": review.corrected_answer,
            "reference_claims": review.corrected_reference_claims,
            "source_ids": review.corrected_source_ids,
            "supporting_quotes": review.corrected_supporting_quotes,
        })
        corrected_valid, reason = validate_candidate(corrected, rendered_by_id, self.min_quote_words)
        if reason:
            return candidate, valid_chunks, f"rejected:completeness_{review.verdict}_invalid_correction"
        return corrected, corrected_valid, "corrected"

    def reground_one(
        self, question: SilverQuestion, chunks: list[Chunk], *, evidence_limit: int = 12, rewrite: bool = True,
    ) -> tuple[SilverQuestion | None, str | None]:
        """Regenerate only the grounding for one fixed, human-edited answerable question.

        The question text, expected answer, topic, type, and identity are preserved: the model is
        asked for ``source_ids``, ``supporting_quotes`` and ``reference_claims`` only, and the
        candidate is built in code from the fixed text. Returns ``(regrounded_question, None)`` on
        success, ``(rewritten_question, "reference_rewritten")`` when the answer could not be
        grounded as written and was rewritten from the evidence (``rewrite``), or
        ``(None, reason)`` when the question is not eligible or nothing is supported. Reusing
        ``validate_candidate`` guarantees the same verbatim-quote and source-existence checks as
        fresh generation.
        """
        if question.expected_behavior != ExpectedBehavior.ANSWER or not question.answerable:
            return None, "not_an_answerable_answer_task"
        if question.question_type in {
            QuestionType.PERSONAL_BASIC, QuestionType.PERSONAL_INTEGRATION, QuestionType.UNANSWERABLE,
        }:
            return None, "unsupported_question_type"

        # Drive evidence ranking by the (edited) question and answer, and guarantee any
        # previously cited sources are still offered to the model. A reviewer's source hint puts
        # the passages it quotes and the documents it names first.
        hinted = hinted_chunks(question.source_hint, chunks, self._retriever(chunks), question.question) if question.source_hint.strip() else []
        probe = TopicCandidate(
            name=question.question,
            description=question.expected_answer,
            importance=5,
            source_ids=[chunk.id for chunk in hinted] + [source.source_id for source in question.sources if source.source_id],
        )
        relevant = renderable_chunks(
            relevant_chunks(probe, chunks, limit=evidence_limit, retriever=self._retriever(chunks)),
        )
        if not relevant:
            return None, "no_rendered_evidence"
        rendered_by_id = {chunk.id: chunk for chunk in relevant}

        grounding = self.llm.generate(
            REGROUND_PROMPT.format(
                question=question.question,
                expected_answer=question.expected_answer,
                source_hint=question.source_hint.strip() or "(none)",
                evidence=render_chunks(relevant),
            ),
            RegroundGrounding,
            self.model,
            required_fields={"supporting_quotes": 0, "reference_claims": 0, "source_ids": 0},
        )
        # The fixed text is never taken from the model; type-specific checks see the fixed type.
        candidate = GeneratedQuestion(
            question=question.question, expected_answer=question.expected_answer, answerable=True,
            difficulty=question.difficulty, rationale=question.rationale, question_type=question.question_type,
            source_ids=grounding.source_ids, reference_claims=grounding.reference_claims,
            supporting_quotes=grounding.supporting_quotes,
        )
        if not (grounding.source_ids and grounding.supporting_quotes and grounding.reference_claims):
            valid, reason = [], "model_returned_no_grounding"
        else:
            valid, reason = validate_candidate(candidate, rendered_by_id, self.min_quote_words)
        if reason is None:
            return self._regrounded(question, candidate, valid), None
        if not rewrite:
            return None, reason
        # The answer as written is not (fully) supported: rewrite it from question-targeted
        # evidence, or refuse when the evidence supports no answer.
        team_candidate = candidate.model_copy(update={
            "source_ids": list(dict.fromkeys(probe.source_ids)), "supporting_quotes": [], "reference_claims": [],
        })
        corrected, corrected_valid, outcome = self.verify_candidate_completeness(
            team_candidate, [], chunks, evidence_limit=evidence_limit, answer_ungrounded=True,
        )
        if outcome != "corrected":
            return None, reason
        note = f"reference_rewritten: the team answer was not fully supported by the documents; it was: {question.expected_answer}"
        rewritten = self._regrounded(question, corrected, corrected_valid).model_copy(update={
            "expected_answer": corrected.expected_answer,
            "reviewer_notes": f"{question.reviewer_notes.strip()}\n{note}".strip(),
        })
        return rewritten, "reference_rewritten"

    @staticmethod
    def _regrounded(question: SilverQuestion, candidate: GeneratedQuestion, valid: list[Chunk]) -> SilverQuestion:
        return question.model_copy(update={
            "sources": [SourceRef(source_id=c.id, file=c.file, location=c.location, excerpt=c.text[:500]) for c in valid],
            "supporting_quotes": candidate.supporting_quotes,
            "reference_claims": candidate.reference_claims,
            # A regrounded question needs a human to re-approve it.
            "review_status": "pending",
        })
