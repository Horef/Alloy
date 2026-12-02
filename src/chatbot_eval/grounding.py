"""Candidate validation: verbatim quotes in cited chunks, complete provenance, type rules.

`validate_candidate` is the one gate every generated question passes before it is accepted; it returns
the cited chunks or the rejection reason that the diagnostics count.
"""
from __future__ import annotations

from .documents import Chunk
from .hebrew_text import quote_normalized
from .models import (
    GeneratedQuestion,
    QuestionType,
)

# Fewest words a supporting quote must have. Measured on 4,910 quotes of earlier silver sets: the 5th
# percentile is 10 words and only 0.4% are shorter than 5, so 4 rejects the fragments that "prove" nothing.
DEFAULT_MIN_QUOTE_WORDS = 4


# Attribution phrases the canonical prompt forbids in an answer ("the document says ..."). Only phrases
# that cite the source are listed, so an answer that mentions a document as a thing the user must
# supply ("יש להגיש מסמך חתום") is never rejected. Matched as substrings, so prefixed forms (ולפי) count.
DOCUMENT_REFERENCE_PHRASES = (
    "לפי המסמך", "לפי המסמכים", "על פי המסמך", "על פי המסמכים", "בהתאם למסמך", "בהתאם למסמכים",
    "במסמך מצוין", "במסמך נכתב", "במסמך נאמר", "במסמך מפורט", "במסמך זה", "במסמכים מצוין", "במסמכים נכתב",
    "המסמך קובע", "המסמך מציין", "המסמך מגדיר", "המסמך מפרט", "המסמכים קובעים", "המסמכים מציינים",
    "מצוין במסמך", "נכתב במסמך", "מופיע במסמך", "מפורט במסמך", "מהמסמך עולה",
    "לפי המקורות", "על פי המקורות", "לפי הראיות", "על פי הראיות", "בראיות שסופקו", "במקורות שסופקו",
)


def refers_to_document(answer: str) -> bool:
    """True when ``answer`` cites "the document", "the sources" or "the evidence" instead of stating the fact."""
    text = quote_normalized(answer.replace("־", " "))
    return any(phrase in text for phrase in DOCUMENT_REFERENCE_PHRASES)


def validate_candidate(
    candidate: GeneratedQuestion, chunk_by_id: dict[str, Chunk], min_quote_words: int = DEFAULT_MIN_QUOTE_WORDS,
) -> tuple[list[Chunk], str | None]:
    """Apply deterministic grounding checks before a generated question reaches human review."""
    if not candidate.question.strip():
        return [], "blank_question"
    if not candidate.expected_answer.strip():
        return [], "blank_expected_answer"
    if len(candidate.source_ids) != len(set(candidate.source_ids)):
        return [], "duplicate_source_ids"
    unknown = [source_id for source_id in candidate.source_ids if source_id not in chunk_by_id]
    if unknown:
        return [], "unknown_source_id"
    chunks = [chunk_by_id[source_id] for source_id in candidate.source_ids]
    if not candidate.answerable:
        if candidate.question_type != QuestionType.UNANSWERABLE:
            return [], "invalid_unanswerable_type"
        if not candidate.source_ids:
            return [], "missing_source_ids"
        if any(claim.strip() for claim in candidate.reference_claims):
            return [], "unanswerable_has_reference_claims"
        if candidate.supporting_quotes:
            return [], "unanswerable_has_supporting_quotes"
        return chunks, None
    if candidate.question_type in {QuestionType.PERSONAL_BASIC, QuestionType.PERSONAL_INTEGRATION, QuestionType.UNANSWERABLE}:
        return [], "unsupported_question_type"
    if not chunks or not candidate.supporting_quotes:
        return [], "missing_evidence"
    claims = [claim.strip() for claim in candidate.reference_claims if claim.strip()]
    if not claims:
        return [], "missing_reference_claims"
    if len(claims) != len(set(claims)):
        return [], "duplicate_reference_claims"
    cited = set(candidate.source_ids)
    for evidence in candidate.supporting_quotes:
        source = chunk_by_id.get(evidence.source_id)
        if evidence.source_id not in cited or source is None:
            return [], "quote_source_mismatch"
        quote = quote_normalized(evidence.quote)
        if len(quote) < 3 or quote not in quote_normalized(source.text):
            return [], "quote_not_verbatim"
        if len(quote.split()) < min_quote_words:
            return [], "quote_too_short"
    quoted_sources = {evidence.source_id for evidence in candidate.supporting_quotes}
    if not cited.issubset(quoted_sources):
        return [], "source_without_quote"
    if candidate.question_type == QuestionType.DOCUMENT_WIDE:
        if len(chunks) < 2 or len({chunk.file for chunk in chunks}) != 1:
            return [], "invalid_document_wide_evidence"
    if candidate.question_type == QuestionType.CROSS_DOCUMENT and len({chunk.file for chunk in chunks}) < 2:
        return [], "invalid_cross_document_evidence"
    return chunks, None
