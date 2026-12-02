"""Operations on a set of silver questions: duplicates, anchors, stable ids, merging.

Pure functions over `SilverQuestion` lists: `DuplicateIndex` (the duplicate test every generation path
shares, with the policy per caller), `is_duplicate`, `mark_anchors`, `assign_stable_ids`,
`merge_question_sets` (append a new run to a reviewed set without renumbering reviewed rows).
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Iterable

from .hebrew_text import dedup_tokens, normalize_text, token_similarity
from .models import (
    QuestionForm,
    SilverQuestion,
)


DEFAULT_DUPLICATE_THRESHOLD = 0.78


class DuplicateIndex:
    """Question texts a candidate must not repeat, with each text tokenized once.

    The lexical test is Jaccard similarity on prefix-tolerant Hebrew tokens (``השכר`` equals ``שכר``).
    Which texts go into the index is the caller's policy:

    - answerable and boundary windows: the questions this topic accepted so far plus the excluded
      (previously reviewed) questions; lexical, then semantic against the same texts;
    - cross-topic merge: the canonical questions already in the run, no excluded ones; lexical, then
      semantic;
    - variants: lexical against excluded, every canonical and every kept or new variant; semantic only
      against kept and new variants, since a variant paraphrases its parent by design;
    - broad questions: the excluded questions plus the broad questions accepted so far; lexical only;
    - ``merge_question_sets``: the existing set plus the new questions accepted so far; lexical only.

    The semantic test needs the embedder, which the generator owns; it reads :attr:`texts`.
    """

    def __init__(self, texts: Iterable[str] = (), *, threshold: float = DEFAULT_DUPLICATE_THRESHOLD):
        self.threshold = threshold
        self.texts: list[str] = []
        self._tokens: list[set[str]] = []
        for text in texts:
            self.add(text)

    def add(self, text: str) -> None:
        self.texts.append(text)
        self._tokens.append(dedup_tokens(text))

    def lexical(self, question: str) -> bool:
        tokens = dedup_tokens(question)
        return any(token_similarity(tokens, other) >= self.threshold for other in self._tokens)


def is_duplicate(
    question: str,
    accepted: list[SilverQuestion],
    excluded_questions: tuple[str, ...] = (),
    threshold: float = DEFAULT_DUPLICATE_THRESHOLD,
) -> bool:
    """One-off lexical near-duplicate test of ``question`` against ``accepted`` and the excluded texts."""
    return DuplicateIndex(
        [item.question for item in accepted] + list(excluded_questions), threshold=threshold,
    ).lexical(question)


def mark_anchors(questions: list[SilverQuestion], mode: str) -> int:
    """In user_facing mode a canonical question with a natural variant is that variant's anchor."""
    covered = {q.parent_question_id for q in questions if q.question_form == QuestionForm.NATURAL_USER}
    for question in questions:
        question.anchor = (
            mode == "user_facing" and question.question_form == QuestionForm.CANONICAL and question.id in covered
        )
    return sum(question.anchor for question in questions)


def parents_without_natural(questions: list[SilverQuestion]) -> list[str]:
    return [
        q.id for q in questions
        if q.question_form == QuestionForm.CANONICAL and not q.anchor
    ]


def next_sequential_number(questions: list[SilverQuestion]) -> int:
    numbers = [int(match.group(1)) for q in questions if (match := re.fullmatch(r"Q(\d+)", q.id))]
    return max(numbers, default=0) + 1


def _renumber_sequential(questions: list[SilverQuestion], start: int) -> None:
    """Give ``questions`` fresh run-local IDs from ``start``, remapping parents inside the list."""
    old_to_new = {question.id: f"Q{start + index:04d}" for index, question in enumerate(questions)}
    for question in questions:
        question.id = old_to_new[question.id]
        if question.parent_question_id:
            question.parent_question_id = old_to_new.get(question.parent_question_id, question.parent_question_id)


def assign_stable_ids(questions: list[SilverQuestion], reserved: set[str] | frozenset[str] = frozenset()) -> None:
    """Assign content-derived IDs. ``reserved`` IDs belong to questions outside ``questions``
    (e.g. kept canonical parents) that must neither collide nor be remapped."""
    old_to_new: dict[str, str] = {}
    new_ids: list[str] = []
    used: set[str] = set(reserved)
    for question in questions:
        prefix = "V" if question.parent_question_id else (
            "B" if question.question_form == QuestionForm.BROAD else "U" if not question.answerable else "Q"
        )
        identity = json.dumps(
            {
                "question": normalize_text(question.question),
                "expected_answer": normalize_text(question.expected_answer),
                "question_type": question.question_type.value,
                "question_form": question.question_form.value,
                "source_ids": sorted(source.source_id for source in question.sources),
                "reference_claims": [normalize_text(claim) for claim in question.reference_claims],
                **({"persona_id": question.persona_id} if question.persona_id else {}),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        identifier = f"{prefix}-{hashlib.sha256(identity.encode('utf-8')).hexdigest()[:16]}"
        # Identical content can only collide by coincidence of an unrelated row; keep both, distinctly.
        base, suffix = identifier, 2
        while identifier in used:
            identifier = f"{base}-{suffix}"
            suffix += 1
        used.add(identifier)
        old_to_new.setdefault(question.id, identifier)
        new_ids.append(identifier)
    for question, identifier in zip(questions, new_ids):
        old_parent = question.parent_question_id
        question.id = identifier
        if old_parent:
            question.parent_question_id = old_to_new.get(old_parent, old_parent)


def merge_question_sets(
    existing: list[SilverQuestion],
    new: list[SilverQuestion],
    *,
    stable_question_ids: bool = True,
    duplicate_threshold: float = 0.78,
) -> tuple[list[SilverQuestion], dict]:
    """Append newly generated questions onto an existing silver set.

    Existing questions are kept verbatim, including their IDs, so reviewer decisions, grounding, and
    links to earlier evaluation runs are preserved. A new question is dropped when it near-duplicates
    any existing question OR any already-accepted new question, so re-running a topic-scoped
    generation does not reintroduce questions already present; a new variant whose parent was
    dropped is dropped with it rather than left pointing at a missing parent. New questions get
    content-derived IDs (``stable_question_ids``) or sequential IDs after the existing ones, never
    colliding with an existing ID. Returns ``(merged, diagnostics)``.
    """
    merged = list(existing)
    seen = DuplicateIndex((q.question for q in existing), threshold=duplicate_threshold)
    added: list[SilverQuestion] = []
    dropped_ids: set[str] = set()
    dropped_duplicate = 0
    dropped_orphan = 0
    for question in new:
        if question.parent_question_id and question.parent_question_id in dropped_ids:
            dropped_orphan += 1
            dropped_ids.add(question.id)
            continue
        if seen.lexical(question.question):
            dropped_duplicate += 1
            dropped_ids.add(question.id)
            continue
        merged.append(question)
        seen.add(question.question)
        added.append(question)
    if stable_question_ids:
        assign_stable_ids(added, reserved={q.id for q in existing})
    else:
        _renumber_sequential(added, next_sequential_number(existing))
    diagnostics = {
        "existing_kept": len(existing),
        "new_generated": len(new),
        "new_added": len(added),
        "new_dropped_duplicate": dropped_duplicate,
        "new_dropped_orphan_variant": dropped_orphan,
        "merged_total": len(merged),
    }
    return merged, diagnostics
