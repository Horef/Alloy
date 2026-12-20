"""Repair of reviewed questions: completeness verification, fresh grounding and boundary re-checks.

`RegroundMixin` holds `verify_candidate_completeness`, `reground_one` and `reground_boundary`; it is mixed into
`SilverSetGenerator` (`generator.py`) and uses the model call, retriever and `boundary_check` of that class.
"""
from __future__ import annotations

import json
import re
from collections import Counter

from .documents import Chunk
from .evidence import hinted_chunks, relevant_chunks, render_chunks, renderable_chunks
from .generation_prompts import (
    BROAD_REFIT_PROMPT,
    COMPLETENESS_PROMPT,
    REGROUND_PROMPT,
    UNSUPPORTED_ANSWER_NOTE,
    VARIANT_CLAIMS_PROMPT,
)
from .grounding import validate_candidate
from .models import (
    AnswerCompletenessReview,
    GeneratedBroadQuestion,
    KeptClaims,
    QuestionForm,
    ExpectedBehavior,
    GeneratedQuestion,
    QuestionType,
    RegroundGrounding,
    SilverQuestion,
    SourceRef,
    TopicCandidate,
)


# The areas a broad question names: split on commas and on a word that starts with the conjunction ו.
_AREA_SPLIT = re.compile(r"[,،;]|\s(?=ו[\u05d0-\u05ea]{2,})")


def boundary_note(question) -> str:
    """What a boundary question's author believed is missing, for the corpus-wide check: its kind and abstention answer."""
    kind = getattr(question, "boundary_kind", "") or ""
    answer = (getattr(question, "expected_answer", "") or "").strip()
    return f"{kind}: {answer}".strip(": ") if kind or answer else ""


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

    def reground_boundary(
        self, question: SilverQuestion, chunks: list[Chunk], *, evidence_limit: int, verify: bool = True,
    ) -> tuple[SilverQuestion | None, str]:
        """Re-check one abstention question against the whole corpus; an answerable one becomes an answer task (D121).

        The check drafts an answer with verbatim quotes from evidence retrieved by the question; the draft must pass
        `validate_candidate` and (with ``verify``) the completeness check against evidence ranked by the question and
        the draft, which may correct it. Returns ``(question, "boundary_reclassified")`` with the new reference, claims,
        quotes and sources, ``answer`` behaviour, no boundary kind and ``review_status=pending`` (the abstention answer
        kept in ``reviewer_notes``), or ``(None, reason)``: ``not_a_boundary_question``, ``no_evidence_or_check_failed``,
        ``still_unanswerable``, or ``answerable_but_<reason>`` when the model found an answer that does not validate
        (left as it was, for a reviewer).
        """
        if question.expected_behavior != ExpectedBehavior.ABSTAIN or question.question_type in {
            QuestionType.PERSONAL_BASIC, QuestionType.PERSONAL_INTEGRATION,
        }:
            return None, "not_a_boundary_question"
        check, rendered_by_id = self.boundary_check(
            question.question, chunks, evidence_limit=evidence_limit, tolerate=True, rejected=Counter(),
            note=boundary_note(question),
        )
        if check is None:
            return None, "no_evidence_or_check_failed"
        if not check.answerable_from_evidence:
            return None, "still_unanswerable"
        if not (check.answer.strip() and check.supporting_quotes and check.reference_claims):
            return None, "answerable_but_no_draft"
        cited_files = {rendered_by_id[s].file for s in check.supporting_source_ids if s in rendered_by_id}
        candidate = GeneratedQuestion(
            question=question.question, expected_answer=check.answer, answerable=True,
            difficulty=question.difficulty, rationale=question.rationale,
            question_type=QuestionType.CROSS_DOCUMENT if len(cited_files) > 1 else QuestionType.BASIC_KNOWLEDGE,
            source_ids=check.supporting_source_ids, reference_claims=check.reference_claims,
            supporting_quotes=check.supporting_quotes,
        )
        valid, reason = validate_candidate(candidate, rendered_by_id, self.min_quote_words)
        if reason:
            return None, f"answerable_but_{reason}"
        if verify:
            corrected, corrected_valid, outcome = self.verify_candidate_completeness(
                candidate, valid, chunks, evidence_limit=evidence_limit, tolerate=True,
            )
            if outcome.startswith("rejected:"):
                return None, f"answerable_but_{outcome.removeprefix('rejected:')}"
            candidate, valid = corrected, corrected_valid
        note = (f"boundary_reclassified: the documents answer this {question.boundary_kind or 'boundary'} question; "
                f"the abstention answer was: {question.expected_answer}")
        updated = self._regrounded(question, candidate, valid).model_copy(update={
            "expected_answer": candidate.expected_answer, "answerable": True,
            "expected_behavior": ExpectedBehavior.ANSWER, "question_type": candidate.question_type,
            "boundary_kind": "", "closed_book_answerable": False,
            "reviewer_notes": f"{question.reviewer_notes.strip()}\n{note}".strip(),
        })
        return updated, "boundary_reclassified"

    def refit_broad(
        self, question: SilverQuestion, chunks: list[Chunk], *, min_points: int, evidence_limit: int = 24,
    ) -> tuple[SilverQuestion | None, str]:
        """New key points for a fixed broad question that answer it as written (D126), written from the passages
        retrieved for the question (and its current sources) and grounded and checked like generation
        (`_ground_broad`): a map of document titles alone made the model guess which document states a point. Returns ``(question, "broad_refitted")`` with the new reference claims, answer,
        sources and ``min_key_points`` (``pending``; old points in ``reviewer_notes``), ``(None, "unchanged")`` when
        the points are the same, or ``(None, reason)`` when no valid set of points comes back."""
        if question.question_form != QuestionForm.BROAD:
            return None, "not_a_broad_question"
        rejected: Counter = Counter()
        by_id = {chunk.id: chunk for chunk in chunks}
        evidence = [by_id[source.source_id] for source in question.sources if source.source_id in by_id]
        retriever = self._retriever(chunks)
        # Each area the question names gets its own retrieval, so "hair, haircuts, earrings" finds earrings too.
        areas = [part.strip() for part in _AREA_SPLIT.split(question.question) if len(part.strip()) > 2]
        queries = [(f"{question.question} {question.topic}", evidence_limit)]
        if len(areas) > 1:
            queries += [(area, max(3, evidence_limit // len(areas))) for area in areas]
        for query, limit in queries:
            for chunk in retriever.rank(query, limit):
                if chunk not in evidence:
                    evidence.append(chunk)
        evidence = renderable_chunks(evidence)
        if not evidence:
            return None, "no_evidence"
        map_ids = {chunk.id: chunk.file for chunk in evidence}
        candidate = self._call(
            BROAD_REFIT_PROMPT.format(question=question.question, evidence=render_chunks(evidence), min_points=min_points,
                                      level=question.broad_level or "topic", scope=question.topic),
            GeneratedBroadQuestion, rejected=rejected, tolerate=True,
        )
        if candidate is None:
            return None, "call_failed"
        candidate = candidate.model_copy(update={"question": question.question, "level": question.broad_level or "topic"})
        refit = self._ground_broad(candidate, map_ids, chunks, question.topic, min_points, rejected, True, allow_uncovered=True)
        if refit is None:
            return None, "refit_rejected:" + ",".join(sorted(rejected)) if rejected else "refit_rejected"
        if refit.reference_claims == question.reference_claims:
            return None, "unchanged"
        note = "question_fit: broad key points rebuilt for the question as written; they were: " + " | ".join(question.reference_claims)
        if "לא נמצא מידע במסמכים" in refit.expected_answer:
            note += " | question_fit: an area the question names was not found in the documents; check it"
        return question.model_copy(update={
            "reference_claims": refit.reference_claims, "expected_answer": refit.expected_answer,
            "sources": refit.sources, "question_type": refit.question_type, "min_key_points": refit.min_key_points,
            "review_status": "pending", "reviewer_notes": f"{question.reviewer_notes.strip()}\n{note}".strip(),
        }), "broad_refitted"

    def refit_variant_claims(self, variant: SilverQuestion, parent: SilverQuestion) -> tuple[SilverQuestion | None, str]:
        """Re-select the parent's reference claims a natural or answer-or-clarify variant asks for (D126).
        Returns ``(variant, "claims_refitted")`` (``pending``; old claims in ``reviewer_notes``), ``(None,
        "unchanged")``, or ``(None, reason)``."""
        graded = (variant.question_form == QuestionForm.NATURAL_USER and variant.answerable) or (
            variant.question_form == QuestionForm.AMBIGUOUS and variant.clarification_acceptable)
        if not graded or variant.expected_behavior != ExpectedBehavior.ANSWER or not parent.reference_claims:
            return None, "not_a_graded_variant"
        response = self._call(
            VARIANT_CLAIMS_PROMPT.format(
                source_question=parent.question, question=variant.question,
                claims=json.dumps({i: claim for i, claim in enumerate(parent.reference_claims, 1)}, ensure_ascii=False),
            ),
            KeptClaims, rejected=Counter(), tolerate=True,
        )
        if response is None:
            return None, "call_failed"
        ids = sorted(set(response.kept_claim_ids))
        if not ids or any(not 1 <= i <= len(parent.reference_claims) for i in ids):
            return None, "invalid_kept_claims"
        claims = [parent.reference_claims[i - 1] for i in ids]
        if claims == variant.reference_claims:
            return None, "unchanged"
        note = "question_fit: graded claims re-selected for the question as written; they were: " + " | ".join(variant.reference_claims)
        return variant.model_copy(update={
            "reference_claims": claims, "review_status": "pending",
            "reviewer_notes": f"{variant.reviewer_notes.strip()}\n{note}".strip(),
        }), "claims_refitted"

    @staticmethod
    def _regrounded(question: SilverQuestion, candidate: GeneratedQuestion, valid: list[Chunk]) -> SilverQuestion:
        return question.model_copy(update={
            "sources": [SourceRef(source_id=c.id, file=c.file, location=c.location, excerpt=c.text[:500]) for c in valid],
            "supporting_quotes": candidate.supporting_quotes,
            "reference_claims": candidate.reference_claims,
            # A regrounded question needs a human to re-approve it.
            "review_status": "pending",
        })
