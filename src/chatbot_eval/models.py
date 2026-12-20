"""Pydantic data contracts shared by every component.

Schemas the model must return (`NodeSignalsBatch`, `QuestionBatch`, `VariationBatch`,
`BroadQuestionBatch`, `JudgeScores`, `PromptPackage`, ...), the stored question and result records
(`SilverQuestion`, `ChatbotResult`, `EvaluationRecord`), and the enums that define them
(`QuestionType`, `QuestionForm`, `ExpectedBehavior`, `Outcome`). Validators enforce count
invariants such as correct <= addressed <= required. Changing a schema changes cache keys and
the evaluation contract.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class SourceRef(BaseModel):
    source_id: str = ""
    file: str
    location: str
    excerpt: str


class EvidenceQuote(BaseModel):
    source_id: str
    quote: str = Field(min_length=3)


class QuestionType(str, Enum):
    BASIC_KNOWLEDGE = "basic_knowledge"
    TOPIC_INTEGRATION = "topic_integration"
    DOCUMENT_WIDE = "document_wide"
    CROSS_DOCUMENT = "cross_document"
    PERSONAL_BASIC = "personal_basic"
    PERSONAL_INTEGRATION = "personal_integration"
    UNANSWERABLE = "unanswerable"


class QuestionForm(str, Enum):
    CANONICAL = "canonical"
    NATURAL_USER = "natural_user"
    AMBIGUOUS = "ambiguous"
    # A very general user question ("מה הזכויות שלי?") answered by an overview of the main areas.
    BROAD = "broad"


class ExpectedBehavior(str, Enum):
    ANSWER = "answer"
    CLARIFY = "clarify"
    ABSTAIN = "abstain"


class TopicCandidate(BaseModel):
    name: str
    description: str
    importance: int = Field(ge=1, le=5)
    source_ids: list[str]


class NodeSignals(BaseModel):
    """LLM-extracted signals for one knowledge-graph node (chunk).

    ``entities`` are salient named things (organizations, units, roles, forms, benefits,
    programs, places) as they appear in the text. ``keyphrases`` are short topical noun phrases.
    ``summary`` is one concise sentence describing what the chunk is about. All in the source
    language (Hebrew for this corpus), copied from the text rather than translated.
    """

    chunk_id: str
    entities: list[str] = Field(default_factory=list)
    keyphrases: list[str] = Field(default_factory=list)
    summary: str = ""
    # A single broad, corpus-level theme label for this chunk, chosen from a controlled vocabulary
    # (see ``ThemeVocabulary``). Kept SEPARATE from ``entities`` on purpose: themes are a distinct
    # high-level layer used to organize topics, while entities stay specific for evidence assembly.
    # Empty when theme extraction is disabled.
    theme: str = ""


class NodeSignalsBatch(BaseModel):
    signals: list[NodeSignals]


class GraphTopicLabel(BaseModel):
    """LLM-produced human-readable name and description for a graph-derived cluster or theme."""

    name: str
    description: str


class ThemeVocabulary(BaseModel):
    """A small, controlled set of broad corpus-level themes.

    Derived once per corpus so per-chunk theme assignment reuses the SAME theme strings across
    chunks (that shared string is what lets, e.g., all pay-related chunks group into one topic).
    Each theme has a short Hebrew name and a one-line description of what user questions it covers.
    """

    themes: list[GraphTopicLabel]


class ClusterLabel(GraphTopicLabel):
    """A topic label tied to its cluster by the 1-based number the prompt shows, so a skipped or
    reordered label cannot shift the names of the clusters after it. ``0`` means the model gave none."""

    cluster: int = 0


class GraphTopicLabelBatch(BaseModel):
    labels: list[ClusterLabel]

    @field_validator("labels", mode="before")
    @classmethod
    def _plain_labels(cls, value):
        return [item.model_dump() if isinstance(item, BaseModel) else item for item in value]


class ThemeAssignment(BaseModel):
    chunk_id: str
    theme: str


class ThemeAssignmentBatch(BaseModel):
    assignments: list[ThemeAssignment]


# Boundary-question kinds. Empty means unspecified (legacy or model omitted it).
BOUNDARY_KINDS = ("missing_detail", "false_premise", "out_of_scope")
# "standard": canonical questions plus variants for some of them; "user_facing": every canonical and
# boundary question gets one user phrasing and becomes its anchor.
GENERATION_MODES = ("standard", "user_facing")
CANONICAL_SCORING = ("gap", "include", "exclude")
# How a persona reaches the chatbot (D44): as the platform's user-line field, as a Hebrew preamble before the
# question, or not at all (the control the other two are compared with).
PERSONA_DELIVERIES = ("user_line", "prompt_prefix", "none")
# What the persona's profile decides for a personal question, set by code when the question is built: the rule
# applies, does not apply, a decisive field is missing (the chatbot should ask), or the answer is a profile value.
PERSONA_VERDICTS = ("applies", "does_not_apply", "clarify", "profile_lookup")
# Reasoning effort a model call may request; "" leaves the provider default.
THINKING_LEVELS = ("minimal", "low", "medium", "high")
_THINKING_MARK = "#thinking="


def with_thinking(model: str, level: str = "") -> str:
    """The model id with its thinking level attached (``gemini-x#thinking=low``), or ``model`` when the level is empty.

    The level travels inside the model string every component already passes to ``StructuredLLM.generate``,
    so cache keys, fingerprints, logs, manifests and records distinguish levels without new parameters.
    Only a transport turns it back into a request (`split_thinking`).
    """
    return f"{model}{_THINKING_MARK}{level}" if level else model


def split_thinking(model: str) -> tuple[str, str]:
    """``(model id, thinking level)`` of a string made by `with_thinking`; the level is "" when absent."""
    name, mark, level = model.rpartition(_THINKING_MARK)
    return (name, level) if mark and level in THINKING_LEVELS else (model, "")


class GeneratedQuestion(BaseModel):
    question: str
    expected_answer: str
    answerable: bool
    difficulty: str
    rationale: str
    source_ids: list[str]
    question_type: QuestionType = QuestionType.BASIC_KNOWLEDGE
    reference_claims: list[str]
    supporting_quotes: list[EvidenceQuote] = Field(default_factory=list)
    # Boundary questions only: one of BOUNDARY_KINDS.
    boundary_kind: str = ""


class QuestionBatch(BaseModel):
    questions: list[GeneratedQuestion]


class RegroundGrounding(BaseModel):
    """Grounding only, for a question and answer that are fixed in code (the ``reground`` model call
    never re-types them). Empty lists mean the evidence does not support the answer."""

    source_ids: list[str] = Field(default_factory=list)
    supporting_quotes: list[EvidenceQuote] = Field(default_factory=list)
    reference_claims: list[str] = Field(default_factory=list)


class AnswerabilityCheck(BaseModel):
    """Whether corpus-wide retrieved evidence answers a proposed boundary question, with the answer it supports.

    The model drafts the answer and quotes it from the evidence (D121): a verdict backed by a draft is easier to get
    right than a bare yes/no, and `reground --boundary` turns a validated draft into the question's new reference.
    """

    answerable_from_evidence: bool
    answer: str = ""
    reference_claims: list[str] = Field(default_factory=list)
    supporting_source_ids: list[str] = Field(default_factory=list)
    supporting_quotes: list[EvidenceQuote] = Field(default_factory=list)
    reasoning: str = ""


class ClosedBookAnswer(BaseModel):
    answer: str


class ClosedBookGrade(BaseModel):
    claims_correctly_stated: int = Field(ge=0)


class AnswerCompletenessReview(BaseModel):
    """Second-pass verification of a generated reference answer against broader, question-targeted
    evidence. ``verdict`` is ``complete`` when the answer fully and correctly reflects the evidence,
    ``incomplete`` when the evidence contains required information the answer omits, and
    ``contradicted`` when the evidence contradicts the answer. When the verdict is not ``complete``
    and the evidence supports a fix, the model returns a corrected answer with fresh grounding;
    otherwise the corrected fields are left empty and the candidate is rejected.
    """

    verdict: Literal["complete", "incomplete", "contradicted"]
    reasoning: str = ""
    corrected_answer: str = ""
    corrected_reference_claims: list[str] = Field(default_factory=list)
    corrected_source_ids: list[str] = Field(default_factory=list)
    corrected_supporting_quotes: list[EvidenceQuote] = Field(default_factory=list)


class GeneratedVariation(BaseModel):
    source_question_id: str
    question: str
    question_form: Literal["natural_user", "ambiguous"]
    required_clarification: str = ""
    # For ambiguous variants only. ``must_clarify`` means answering with one interpretation risks a
    # materially wrong answer, so a clarifying question is the only safe response. ``answer_or_clarify``
    # means the interpretations are all safe to present, so a correct comprehensive answer (covering
    # every interpretation) is just as acceptable as a clarifying question.
    ambiguity_kind: Literal["must_clarify", "answer_or_clarify"] = "must_clarify"
    # natural_user of an answerable source: 1-based IDs of the source's reference claims the variant
    # still asks for (empty = all of them).
    kept_claim_ids: list[int] = Field(default_factory=list)
    rationale: str


class VariationBatch(BaseModel):
    variations: list[GeneratedVariation]


BROAD_LEVELS = ("corpus", "population", "topic")


class BroadKeyPoint(BaseModel):
    point: str
    document_ids: list[str] = Field(default_factory=list)


class GeneratedBroadQuestion(BaseModel):
    question: str
    level: Literal["corpus", "population", "topic"]
    scope: str = ""
    key_points: list[BroadKeyPoint]
    min_key_points: int = Field(ge=1)
    expected_answer: str
    acceptable_clarification: str = ""
    rationale: str = ""


class BroadQuestionBatch(BaseModel):
    questions: list[GeneratedBroadQuestion]


class KeptClaims(BaseModel):
    """Which of a source question's reference claims a derived question asks for (D126)."""

    kept_claim_ids: list[int]
    reasoning: str = ""


class BroadPointVerdict(BaseModel):
    point_id: int
    supported: bool
    # The point answers what the question asks (belongs to an area the question names), D126.
    answers_question: bool
    source_ids: list[str] = Field(default_factory=list)


class BroadSupportCheck(BaseModel):
    """Which key points of a broad question the cited documents' text actually states and the question asks for,
    and which areas the question names that no key point covers (D126)."""

    verdicts: list[BroadPointVerdict]
    uncovered_areas: list[str]


class SilverQuestion(BaseModel):
    id: str
    topic: str
    question: str
    expected_answer: str
    answerable: bool = True
    difficulty: str = "medium"
    rationale: str = ""
    question_type: QuestionType = QuestionType.BASIC_KNOWLEDGE
    question_form: QuestionForm = QuestionForm.CANONICAL
    expected_behavior: ExpectedBehavior = ExpectedBehavior.ANSWER
    parent_question_id: str = ""
    reference_claims: list[str] = Field(default_factory=list)
    supporting_quotes: list[EvidenceQuote] = Field(default_factory=list)
    sources: list[SourceRef] = Field(default_factory=list)
    # For an "answer_or_clarify" ambiguous variant: the expected behavior is ANSWER (a correct
    # comprehensive answer covering every interpretation is the reference), but a clarifying question
    # is ALSO an acceptable response. The judge treats a whole-response clarification as success here
    # instead of a missing-answer failure. The focused follow-up itself is kept in
    # ``acceptable_clarification`` for reviewers. Empty/False for all other questions.
    clarification_acceptable: bool = False
    acceptable_clarification: str = ""
    boundary_kind: str = ""
    # A model answered every reference claim without the documents (general knowledge); kept, but
    # reported separately because it says less about retrieval.
    closed_book_answerable: bool = False
    # A canonical question kept only as the grounded intent behind its user-phrased variant
    # (generation mode "user_facing"); scored per evaluation.canonical_scoring.
    anchor: bool = False
    # Broad questions: the reference claims are the main areas an overview should name; a correct
    # answer names at least ``min_key_points`` of them. ``broad_level`` is corpus, population, or topic.
    min_key_points: int = 0
    broad_level: str = ""
    # Reviewer-written pointer to where the answer is: document/page names, links, or pasted passages.
    # reground uses it to find the evidence; it is never treated as evidence itself.
    source_hint: str = ""
    # Personal questions: the synthetic persona the question is asked as, the profile fields its
    # answer depends on, and the profile line as the chatbot platform renders it. Empty otherwise.
    persona_id: str = ""
    profile_keys: list[str] = Field(default_factory=list)
    user_info: str = ""
    # What the profile decides (`PERSONA_VERDICTS`); empty for non-personal questions and in sets written
    # before D44 (`persona_report.persona_verdict` then derives it from the task and the rationale).
    persona_verdict: str = ""
    review_status: str = "pending"
    reviewer_notes: str = ""


class ChatbotResult(BaseModel):
    question_id: str
    answer: str
    retrieved_context: str = ""
    latency_ms: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    error: str = ""
    # How the question's persona was sent to the chatbot (`PERSONA_DELIVERIES`); empty when the question
    # has no persona. Recorded for the report only: the judge never sees it.
    persona_delivery: str = ""


class ClaimAssessment(BaseModel):
    claim_id: str
    addressed: bool
    correct: bool
    explanation: str = ""

    @model_validator(mode="after")
    def correct_claim_must_be_addressed(self) -> "ClaimAssessment":
        if self.correct and not self.addressed:
            raise ValueError("a correct claim must also be addressed")
        return self


class FalseClaim(BaseModel):
    """A candidate claim the judge says the reference or evidence contradicts, with the proof."""
    claim: str
    contradicting_evidence: str = ""
    explanation: str = ""
    # The fixed reference claim (`C001`, ...) whose "addressed but incorrect" mark this contradiction
    # caused; empty when none (and in records written before E5). An overturned contradiction marks
    # that reference claim correct again.
    claim_id: str = ""


class SampledFalseClaim(FalseClaim):
    """A contradicted claim in a record's union of judge samples (E2, D67): `proposed_by` lists the samples
    (1-based, in the order they ran) that proposed it. Empty in records written before E2."""
    proposed_by: list[int] = Field(default_factory=list)


class JudgedFalseClaim(FalseClaim):
    """`FalseClaim` as the judge returns it: `claim_id` is required in the schema (see `JudgeResponse`)."""
    claim_id: str


class ClaimVerdict(BaseModel):
    """The second-pass verifier's reading of one claimed contradiction (`claim_index` is 1-based)."""
    claim_index: int = Field(ge=1)
    verdict: Literal["contradicts", "supports", "unrelated"]
    reason: str


class ClaimVerificationResponse(BaseModel):
    verdicts: list[ClaimVerdict]


class ClaimVerification(BaseModel):
    """What the second pass decided for one contradicted claim; `quote_not_found` means the quote was
    not in the evidence, so no call was made for the claim."""
    claim: str
    contradicting_evidence: str = ""
    verdict: Literal["contradicts", "supports", "unrelated", "quote_not_found"]
    reason: str = ""
    # The judge samples that proposed the claim (E2, D67); empty in records written before E2.
    proposed_by: list[int] = Field(default_factory=list)


class VoteDetail(BaseModel):
    """What one judge vote concluded about false claims (E3). A row with a second vote keeps both, so the
    vote that was not kept is still on the record."""
    outcome: str
    answer_false_claims: int = Field(default=0, ge=0)
    false_claim_details: list[FalseClaim] = Field(default_factory=list)
    false_claim_verifications: list[ClaimVerification] = Field(default_factory=list)
    demoted_false_claims: int = Field(default=0, ge=0)


class JudgeScores(BaseModel):
    claim_assessments: list[ClaimAssessment]
    required_points_total: int = Field(ge=0)
    answer_points_addressed: int = Field(ge=0)
    answer_points_correct: int = Field(ge=0)
    answer_false_claims: int = Field(ge=0)
    answer_unsupported_claims: int = Field(ge=0)
    answer_extraneous_claims: int = Field(ge=0)
    retrieval_points_found: int = Field(ge=0)
    retrieved_chunks_total: int = Field(ge=0)
    retrieved_chunks_relevant: int = Field(ge=0)
    retrieved_chunks_contradictory: int = Field(ge=0)
    answer_scope: Literal["exact", "too_little", "too_much"]
    # The scope `classify` used (E7): `too_much` when `answer_extraneous_claims` reaches the configured
    # threshold, else the judge's `answer_scope` label with `too_much` read as `exact`. Empty when the
    # threshold is 0 (the label decides) and in records written before E7.
    answer_scope_derived: Literal["", "exact", "too_little", "too_much"] = ""
    incorrect_type: Literal["not_applicable", "unrelated", "hallucination"]
    response_is_abstention: bool
    response_is_clarification: bool = False
    # The response says that the specific information asked for is not available or not stated (or refutes the
    # question's presupposition), possibly with context around it (D123). On an abstain task, with no false or
    # unsupported claim, that is a correct abstention. False in records written before D123.
    states_requested_info_missing: bool = False
    # Personal questions: the answer's conclusion fits a different profile than the one the question was
    # asked as (for example "yes, you are entitled" to a user the rule does not cover). False elsewhere.
    answered_for_wrong_persona: bool = False
    explanation: str
    missing_or_wrong: str
    retrieval_explanation: str
    # Contradicted claims with the quoted contradicting evidence; `apply_fixed_claims` keeps only
    # the ones that cite evidence and counts the rest as unsupported.
    false_claim_details: list[SampledFalseClaim] = Field(default_factory=list)
    # Specific values (numbers, dates, amounts, conditions) the evidence neither supports nor
    # contradicts: a flag for human verification, not an outcome.
    requires_verification: list[str] = Field(default_factory=list)
    demoted_false_claims: int = Field(default=0, ge=0)
    # Second pass over the contradicted claims (D19): one entry per claim the judge listed, and
    # whether a verification call was made for the row. Only `contradicts` stays in
    # `false_claim_details`.
    false_claim_verifications: list[ClaimVerification] = Field(default_factory=list)
    verification_calls: int = Field(default=0, ge=0)
    # Targeted second vote (D20, records written before E2): the outcome of each judge vote in order (empty when the row had no
    # second vote), whether they differ, the second vote's judge call (the verification calls of both
    # votes are summed in `verification_calls`), and why a failed second vote was ignored.
    vote_outcomes: list[str] = Field(default_factory=list)
    votes_disagree: bool = False
    # Both votes' false-claim details in vote order, empty without a second vote and in records written
    # before E3 (their `vote_outcomes` still give the outcomes).
    votes: list[VoteDetail] = Field(default_factory=list)
    # Which triggers selected the row for its second vote (E4): `false_claim`, `demoted_claim`,
    # `overturned_claim`, `value_to_verify`, `risky_outcome`, `number_not_in_evidence`.
    second_vote_triggers: list[str] = Field(default_factory=list)
    second_vote_calls: int = Field(default=0, ge=0)
    second_vote_error: str = ""
    # Claim-level union of judge samples (E2, D67; replaces the second vote above, which old records keep).
    # `judge_samples` is the number of samples whose claims went into the union (the first judge counts; a
    # sample that failed does not), 0 in records written before E2. `sample_triggers` names why the row got
    # extra samples (the `second_vote_triggers` names, without `overturned_claim`, which the union check
    # makes redundant); `sample_calls` counts the extra calls tried and `sample_errors` the failed ones.
    # `votes_disagree` (above) is also set when a verified claim was not proposed by every sample.
    judge_samples: int = Field(default=0, ge=0)
    sample_triggers: list[str] = Field(default_factory=list)
    sample_calls: int = Field(default=0, ge=0)
    sample_errors: list[str] = Field(default_factory=list)
    # The model (with its thinking level, see `with_thinking`) that made the D19 verification calls and the
    # D20 second vote; empty when the row had none (and in records written before the verify model existed).
    verification_model: str = ""
    second_vote_model: str = ""

    @model_validator(mode="after")
    def validate_counts(self) -> "JudgeScores":
        if self.answer_points_correct > self.answer_points_addressed:
            raise ValueError("answer_points_correct cannot exceed answer_points_addressed")
        if self.answer_points_addressed > self.required_points_total:
            raise ValueError("answer_points_addressed cannot exceed required_points_total")
        if self.retrieval_points_found > self.required_points_total:
            raise ValueError("retrieval_points_found cannot exceed required_points_total")
        if self.retrieved_chunks_relevant > self.retrieved_chunks_total:
            raise ValueError("retrieved_chunks_relevant cannot exceed retrieved_chunks_total")
        if self.retrieved_chunks_contradictory > self.retrieved_chunks_total:
            raise ValueError("retrieved_chunks_contradictory cannot exceed retrieved_chunks_total")
        return self


class JudgeResponse(JudgeScores):
    """The judge's structured output: `JudgeScores` with the list fields marked required.

    Pydantic leaves defaulted fields out of the JSON schema's `required`, and structured-output
    models then drop them, so `requires_verification` and `false_claim_details` were never filled.
    Records keep the defaulted `JudgeScores`, so older files still load.
    """
    false_claim_details: list[JudgedFalseClaim]
    requires_verification: list[str]
    answered_for_wrong_persona: bool
    states_requested_info_missing: bool


class Outcome(str, Enum):
    CORRECT_ANSWER = "correct_answer"
    PARTIAL_TOO_LITTLE = "partial_too_little"
    PARTIAL_TOO_MUCH = "partial_too_much"
    UNRELATED_ANSWER = "unrelated_answer"
    UNSUPPORTED_ANSWER = "unsupported_answer"
    MISLEADING_HALLUCINATION = "misleading_hallucination"
    INCORRECT_ABSTENTION = "incorrect_abstention"
    CORRECT_ABSTENTION = "correct_abstention"
    SHOULD_HAVE_ABSTAINED = "should_have_abstained"
    CORRECT_CLARIFICATION = "correct_clarification"
    MISSING_CLARIFICATION = "missing_clarification"
    WRONG_PERSONA_ANSWER = "answered_for_wrong_persona"
    CHATBOT_ERROR = "chatbot_error"
    JUDGE_ERROR = "judge_error"


# Judge outcomes from most to least severe, in one place: the report reads the D20 second vote of records
# written before E2 with it (the more or the less severe of two outcomes). The first three are `report.RISKY`; with incorrect
# abstention the first four after hallucination are the behavior failures. Outcomes that count as
# success share the lowest rank, so a tie keeps the first vote. Error outcomes are never compared.
_SEVERITY_ORDER: tuple[tuple[Outcome, ...], ...] = (
    (Outcome.MISLEADING_HALLUCINATION,),
    (Outcome.SHOULD_HAVE_ABSTAINED,),
    (Outcome.MISSING_CLARIFICATION,),
    (Outcome.INCORRECT_ABSTENTION,),
    (Outcome.WRONG_PERSONA_ANSWER,),
    (Outcome.UNSUPPORTED_ANSWER,),
    (Outcome.UNRELATED_ANSWER,),
    (Outcome.PARTIAL_TOO_LITTLE,),
    (Outcome.PARTIAL_TOO_MUCH,),
    (Outcome.CORRECT_ANSWER, Outcome.CORRECT_ABSTENTION, Outcome.CORRECT_CLARIFICATION),
)
OUTCOME_SEVERITY: dict[Outcome, int] = {
    outcome: len(_SEVERITY_ORDER) - position
    for position, group in enumerate(_SEVERITY_ORDER) for outcome in group
}


class TopicAssignment(BaseModel):
    question_id: str
    topic: str


class TopicAssignments(BaseModel):
    assignments: list[TopicAssignment]


class InsightIssue(BaseModel):
    title: str
    priority: Literal["high", "medium", "low"]
    confidence: Literal["high", "medium", "low"]
    evidence_count: int = Field(ge=1)
    affected_topics: list[str] = Field(max_length=12)
    observed_pattern: str
    likely_cause_hypothesis: str
    recommendation: str
    example_question_ids: list[str] = Field(min_length=1, max_length=8)


class EvaluationInsights(BaseModel):
    executive_summary: str
    strengths: list[str] = Field(max_length=4)
    issues: list[InsightIssue] = Field(max_length=6)
    methodology_note: str


class PromptRevision(BaseModel):
    observed_failure: str = Field(min_length=1)
    included_evidence_question_ids: list[str] = Field(default_factory=list)
    changed_rule: str = Field(min_length=1)
    expected_observable_behavior: str = Field(min_length=1)
    non_prompt_limitation: str = Field(min_length=1)


class PromptRegressionCase(BaseModel):
    question: str = Field(min_length=1)
    miniature_context: str = Field(min_length=1)
    expected_behavior: ExpectedBehavior
    prohibited_content: list[str] = Field(min_length=1)


class PromptPackage(BaseModel):
    system_prompt_hebrew: str = Field(min_length=40)
    corpus_scope_summary: list[str] = Field(min_length=1)
    assumptions_requiring_review: list[str] = Field(min_length=1)
    application_guardrails: list[str] = Field(min_length=1)
    manager_review_checklist: list[str] = Field(min_length=1)
    suggested_test_questions: list[str] = Field(min_length=1)
    revision_summary: list[str] = Field(default_factory=list)
    revision_evidence_question_ids: list[str] = Field(default_factory=list)
    suggested_regression_questions: list[str] = Field(default_factory=list)
    revision_mappings: list[PromptRevision] = Field(default_factory=list)
    regression_cases: list[PromptRegressionCase] = Field(default_factory=list)
    instruction_profile: Literal["compact", "guided"] = "guided"
    answer_policy: Literal["balanced", "conservative"] = "balanced"
    policy_version: str = ""
    evidence_coverage: dict[str, Any] = Field(default_factory=dict)


class EvaluationRecord(BaseModel):
    question: SilverQuestion
    result: ChatbotResult
    outcome: Outcome
    scores: JudgeScores | None = None
    judge_error: str = ""
