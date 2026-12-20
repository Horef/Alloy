"""User-style variants of silver questions: generation, regeneration, grounding checks.

`VariationsMixin` holds `generate_variations` and `regenerate_variations`; it is mixed into
`SilverSetGenerator` (`generator.py`) and uses the model call, retriever and duplicate helpers of that class.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from typing import Callable

from .generation_prompts import (
    USER_FACING_VARIATION_RULES,
    VARIATION_PROMPT,
    render_retry_feedback,
)
from .hebrew_text import normalize_text
from .models import (
    ExpectedBehavior,
    QuestionForm,
    SilverQuestion,
    VariationBatch,
)
from .wording import DEFAULT_WORDING, Wording
from .question_sets import (
    DuplicateIndex,
    assign_stable_ids,
    mark_anchors,
    next_sequential_number,
    parents_without_natural,
)


def _is_simpler(variant: str, parent: str, ratio: float = 0.85, floor: int = 40) -> bool:
    """A natural-user rewrite of a non-trivial question must be noticeably shorter than it."""
    parent_length = len(normalize_text(parent))
    return parent_length < floor or len(normalize_text(variant)) <= ratio * parent_length


def _variation_source(question: SilverQuestion, needs_natural: bool | None) -> dict:
    item: dict = {"id": question.id, "topic": question.topic, "question": question.question}
    if question.answerable:
        item["kind"] = "answerable"
        item["reference_answer"] = question.expected_answer
        item["reference_claims"] = [
            {"id": index, "text": claim} for index, claim in enumerate(question.reference_claims, 1)
        ]
    else:
        item["kind"] = "boundary"
        item["boundary_kind"] = question.boundary_kind or "unspecified"
        item["why_unanswerable"] = question.expected_answer
    if needs_natural is not None:
        item["needs_natural"] = needs_natural
    return item


def _kept_claims(claims: list[str], kept_ids: list[int]) -> list[str] | None:
    """Claims a variant asks for; None when an ID is invalid or none is given (D126: an empty list used to mean
    "all", so a variant whose model forgot the list was graded on points it never asks)."""
    if not kept_ids or any(not 1 <= claim_id <= len(claims) for claim_id in kept_ids):
        return None
    return [claims[claim_id - 1] for claim_id in sorted(set(kept_ids))]


class VariationsMixin:
    """Variant generation methods of `SilverSetGenerator`."""

    def generate_variations(
        self,
        canonical_questions: list[SilverQuestion],
        *,
        variation_budget: int,
        ambiguous_variation_share: float,
        max_candidate_rounds: int,
        excluded_questions: tuple[str, ...] = (),
        start_number: int = 1,
        rejected: Counter | None = None,
        batch_size: int = 30,
        semantic_duplicate_threshold: float = 0.92,
        continue_on_call_failure: bool = False,
        mode: str = "standard",
        existing_variants: tuple[SilverQuestion, ...] | list[SilverQuestion] = (),
        boundary_check: Callable[[str, SilverQuestion], bool] | None = None,
        wording: Wording = DEFAULT_WORDING,
    ) -> list[SilverQuestion]:
        """Derive natural-user and ambiguous variants from canonical questions.

        Shared by ``generate`` and ``revary``. Variants inherit the parent's evidence and are graded
        against it; a natural variant of an answerable parent keeps only the reference claims it still
        asks for. ``standard`` mode spreads ``variation_budget`` over answerable parents.
        ``user_facing`` mode gives every answerable and boundary parent exactly one natural variant and
        uses ``variation_budget`` only to size the ambiguous variants. ``existing_variants`` are kept
        variants that already count toward the budget and coverage; ``boundary_check(text, parent)`` returns True
        when a boundary variant has become answerable from the corpus. Returns the new variants.
        """
        rejected = rejected if rejected is not None else Counter()
        user_facing = mode == "user_facing"
        parents = [
            q for q in canonical_questions
            if q.question_form == QuestionForm.CANONICAL and (
                (q.expected_behavior == ExpectedBehavior.ANSWER and q.answerable)
                or (user_facing and q.expected_behavior == ExpectedBehavior.ABSTAIN)
            )
        ]
        ambiguous_count = round(variation_budget * ambiguous_variation_share)
        natural_count = len(parents) if user_facing else variation_budget - ambiguous_count
        if not parents or natural_count + ambiguous_count <= 0:
            return []
        form_counts: Counter = Counter(variant.question_form.value for variant in existing_variants)
        covered = {
            variant.parent_question_id for variant in existing_variants
            if variant.question_form == QuestionForm.NATURAL_USER
        }
        size = max(1, batch_size)
        batches = [parents[start : start + size] for start in range(0, len(parents), size)]
        accepted: list[SilverQuestion] = []
        # Lexical policy: excluded, every canonical and every variant. Semantic policy: variants only.
        lexical_seen = DuplicateIndex([
            *excluded_questions, *(q.question for q in canonical_questions),
            *(variant.question for variant in existing_variants),
        ])
        semantic_seen = DuplicateIndex(variant.question for variant in existing_variants)
        mode_rules = USER_FACING_VARIATION_RULES if user_facing else ""
        for batch_index, batch_parents in enumerate(batches):
            batches_left = len(batches) - batch_index
            goal_natural = math.ceil((natural_count - form_counts[QuestionForm.NATURAL_USER.value]) / batches_left)
            goal_ambiguous = math.ceil((ambiguous_count - form_counts[QuestionForm.AMBIGUOUS.value]) / batches_left)
            by_id = {q.id: q for q in batch_parents}
            batch_counts: Counter = Counter()
            batch_accepted: list[str] = []
            for _round in range(max_candidate_rounds):
                needing = {q.id for q in batch_parents if q.id not in covered} if user_facing else set()
                missing_natural = (
                    len(needing) if user_facing
                    else max(0, goal_natural - batch_counts[QuestionForm.NATURAL_USER.value])
                )
                missing_ambiguous = max(0, goal_ambiguous - batch_counts[QuestionForm.AMBIGUOUS.value])
                if missing_natural + missing_ambiguous <= 0:
                    break
                rendered = json.dumps(
                    [_variation_source(q, q.id in needing if user_facing else None) for q in batch_parents],
                    ensure_ascii=False,
                )
                variation_batch = self._call(
                    VARIATION_PROMPT.format(
                        count=missing_natural + missing_ambiguous, mode_rules=mode_rules, user_noun=wording.user_noun,
                        natural_count=missing_natural, ambiguous_count=missing_ambiguous,
                        questions=rendered,
                        retry_feedback=render_retry_feedback(
                            [], batch_accepted, "ALREADY ACCEPTED variants (do not repeat or paraphrase them)",
                        ),
                    ),
                    VariationBatch, rejected=rejected, tolerate=continue_on_call_failure,
                )
                if variation_batch is None:
                    continue
                for variation in variation_batch.variations:
                    parent = by_id.get(variation.source_question_id)
                    if not parent or normalize_text(variation.question) == normalize_text(parent.question):
                        rejected["invalid_variation_parent_or_copy"] += 1
                        continue
                    if lexical_seen.lexical(variation.question):
                        rejected["duplicate_variation"] += 1
                        continue
                    form = QuestionForm(variation.question_form)
                    if form == QuestionForm.AMBIGUOUS and not parent.answerable:
                        rejected["ambiguous_from_boundary"] += 1
                        continue
                    if user_facing and form == QuestionForm.NATURAL_USER:
                        if parent.id in covered:
                            rejected["natural_parent_already_covered"] += 1
                            continue
                    else:
                        limit = ambiguous_count if form == QuestionForm.AMBIGUOUS else natural_count
                        goal = goal_ambiguous if form == QuestionForm.AMBIGUOUS else goal_natural
                        if form_counts[form.value] >= limit or batch_counts[form.value] >= goal:
                            rejected["variation_type_over_budget"] += 1
                            continue
                    if not variation.question.strip():
                        rejected["blank_variation"] += 1
                        continue
                    if form == QuestionForm.AMBIGUOUS and not variation.required_clarification.strip():
                        rejected["ambiguous_without_clarification"] += 1
                        continue
                    if form == QuestionForm.NATURAL_USER and variation.required_clarification.strip():
                        rejected["natural_with_clarification"] += 1
                        continue
                    if form == QuestionForm.NATURAL_USER and not _is_simpler(variation.question, parent.question):
                        rejected["natural_not_simpler"] += 1
                        continue
                    claims = None
                    graded = (form == QuestionForm.NATURAL_USER and parent.answerable) or (
                        form == QuestionForm.AMBIGUOUS and variation.ambiguity_kind == "answer_or_clarify")
                    if graded and parent.reference_claims:
                        claims = _kept_claims(parent.reference_claims, variation.kept_claim_ids)
                        if claims is None:
                            rejected["missing_kept_claims" if not variation.kept_claim_ids else "invalid_kept_claims"] += 1
                            continue
                    # Variants paraphrase their parent by design, so the semantic pool is only other variants.
                    if self._semantic_duplicate(
                        variation.question, semantic_seen.texts, semantic_duplicate_threshold,
                    ):
                        rejected["semantic_duplicate_variation"] += 1
                        continue
                    if not parent.answerable and boundary_check is not None and boundary_check(variation.question, parent):
                        rejected["boundary_variant_answerable"] += 1
                        continue
                    accepted.append(self._to_variation(variation, parent, start_number + len(accepted), claims))
                    lexical_seen.add(variation.question)
                    semantic_seen.add(variation.question)
                    batch_accepted.append(variation.question)
                    form_counts[form.value] += 1
                    batch_counts[form.value] += 1
                    if form == QuestionForm.NATURAL_USER:
                        covered.add(parent.id)
        return accepted

    def regenerate_variations(
        self,
        questions: list[SilverQuestion],
        *,
        variation_budget: int | None = None,
        ambiguous_variation_share: float = 0.33,
        max_candidate_rounds: int = 3,
        excluded_questions: tuple[str, ...] = (),
        batch_size: int = 30,
        semantic_duplicate_threshold: float = 0.92,
        continue_on_call_failure: bool = False,
        mode: str = "standard",
        keep_existing: bool = False,
        boundary_check: Callable[[str, SilverQuestion], bool] | None = None,
        wording: Wording = DEFAULT_WORDING,
    ) -> tuple[list[SilverQuestion], dict]:
        """Regenerate only the derived variations on an existing silver set.

        Canonical and boundary questions (their reviewed text, answers, grounding, and IDs) are kept
        untouched. By default existing variants are replaced; with ``keep_existing`` they are kept and
        only missing variants are added (in ``user_facing`` mode: a natural variant for every parent
        that has none). ``variation_budget`` defaults to the number of variants previously present.
        Returns ``(merged_questions, diagnostics)``.
        """
        variant_forms = (QuestionForm.NATURAL_USER, QuestionForm.AMBIGUOUS)
        kept = [q for q in questions if q.question_form not in variant_forms]
        previous_variants = [q for q in questions if q.question_form in variant_forms]
        retained = previous_variants if keep_existing else []
        if variation_budget is not None:
            budget = variation_budget
        elif mode == "user_facing":
            # Natural phrasings cover every parent regardless; by default keep the ambiguous count.
            previous_ambiguous = sum(q.question_form == QuestionForm.AMBIGUOUS for q in previous_variants)
            budget = math.ceil(previous_ambiguous / ambiguous_variation_share) if ambiguous_variation_share else 0
        else:
            budget = len(previous_variants)
        rejected: Counter = Counter()
        variations = self.generate_variations(
            kept,
            variation_budget=budget,
            ambiguous_variation_share=ambiguous_variation_share,
            max_candidate_rounds=max_candidate_rounds,
            excluded_questions=excluded_questions,
            start_number=next_sequential_number(kept + retained),
            rejected=rejected,
            batch_size=batch_size,
            semantic_duplicate_threshold=semantic_duplicate_threshold,
            continue_on_call_failure=continue_on_call_failure,
            mode=mode,
            existing_variants=retained,
            boundary_check=boundary_check,
            wording=wording,
        )
        # Kept questions retain their IDs (a reviewed or regrounded question's content no longer
        # hashes to its ID); only the new variants get IDs, which must not collide with kept ones.
        assign_stable_ids(variations, reserved={q.id for q in kept + retained})
        merged = kept + retained + variations
        anchors = mark_anchors(merged, mode)
        diagnostics = {
            "mode": mode,
            "canonical_kept": len(kept),
            "previous_variants_kept": len(retained),
            "previous_variants_dropped": len(previous_variants) - len(retained),
            "variation_budget": budget,
            "new_variants": len(variations),
            "new_variants_by_form": dict(Counter(v.question_form.value for v in variations)),
            "new_variants_by_ambiguity": dict(Counter(
                ("answer_or_clarify" if v.clarification_acceptable else "must_clarify")
                for v in variations if v.question_form == QuestionForm.AMBIGUOUS
            )),
            "anchors": anchors,
            "parents_without_natural": parents_without_natural(merged) if mode == "user_facing" else None,
            "rejected": dict(rejected),
        }
        return merged, diagnostics

    @staticmethod
    def _to_variation(
        variation, parent: SilverQuestion, number: int, claims: list[str] | None = None,
    ) -> SilverQuestion:
        form = QuestionForm(variation.question_form)
        if form != QuestionForm.AMBIGUOUS:
            # natural_user: the parent's task (answer or abstain) and evidence, in realistic phrasing,
            # graded only on the reference claims the shorter question still asks for.
            return parent.model_copy(update={
                "id": f"Q{number:04d}",
                "question": variation.question,
                "rationale": variation.rationale,
                "question_form": form,
                "reference_claims": parent.reference_claims if claims is None else claims,
                "parent_question_id": parent.id,
                "clarification_acceptable": False,
                "acceptable_clarification": "",
                "anchor": False,
                "review_status": "pending",
                "reviewer_notes": "",
            })
        # Ambiguous: two kinds. "must_clarify" is a pure CLARIFY task (only the follow-up succeeds).
        # "answer_or_clarify" is an ANSWER task whose comprehensive reference answer is the parent's,
        # but where a clarifying question is also accepted (clarification_acceptable=True).
        answer_or_clarify = variation.ambiguity_kind == "answer_or_clarify"
        return parent.model_copy(update={
            "id": f"Q{number:04d}",
            "question": variation.question,
            "expected_answer": parent.expected_answer if answer_or_clarify else variation.required_clarification,
            "rationale": variation.rationale,
            "question_form": form,
            "expected_behavior": ExpectedBehavior.ANSWER if answer_or_clarify else ExpectedBehavior.CLARIFY,
            "reference_claims": (parent.reference_claims if claims is None else claims) if answer_or_clarify else [],
            "parent_question_id": parent.id,
            "clarification_acceptable": answer_or_clarify,
            "acceptable_clarification": variation.required_clarification if answer_or_clarify else "",
            "anchor": False,
            "review_status": "pending",
            "reviewer_notes": "",
        })
