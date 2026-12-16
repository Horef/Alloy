"""Settings: a frozen `Settings` dataclass loaded from TOML, with secrets from the environment.

`load_settings(config_path, require_api_key=True)` reads the TOML file, loads a `.env` from the
config file's folder, takes the key for the selected transport (`direct`, `apigee`, `openai`) from the
environment variable the config names (`bedrock` uses the AWS credential chain instead), and returns `Settings.validate()`d settings, so a bad value fails before any paid call. Every TOML
key read here must also be in `config.example.toml` and the README parameter table (a test checks).
"""
from __future__ import annotations

import os
import math
import string
import datetime as dt
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from .models import CANONICAL_SCORING, GENERATION_MODES, THINKING_LEVELS, with_thinking
from .rule_bars import DEFAULT_BARS, RuleMatchBars
from .wording import DEFAULT_WORDING, TEMPLATE_PLACEHOLDERS, Wording


# `direct`: Google Gemini API; `apigee`: Gemini through an API gateway; `openai`: any OpenAI-compatible
# chat-completions endpoint; `bedrock`: AWS Bedrock Converse API.
TRANSPORTS = frozenset({"direct", "apigee", "openai", "bedrock"})


@dataclass(frozen=True)
class Settings:
    api_key: str
    gemini_transport: str
    apigee_api_key: str
    apigee_base_url: str
    generation_model: str
    judge_model: str
    max_questions: int
    chunk_chars: int
    chunk_overlap_chars: int
    unanswerable_ratio: float
    user_variation_ratio: float
    ambiguous_variation_share: float
    max_candidate_rounds: int
    question_type_targets: dict[str, float]
    min_topic_questions: int
    max_topic_share: float
    verify_answer_completeness: bool
    completeness_evidence_limit: int
    graph_extraction_batch_chunks: int
    keyphrase_overlap_threshold: float
    max_hub_share: float
    max_graph_topics: int
    min_cluster_nodes: int
    max_cluster_nodes: int
    min_cluster_edge_weight: float
    max_cluster_size: int
    topic_mode: str
    extract_themes: bool
    max_theme_vocabulary: int
    prompt_max_document_chars: int
    prompt_max_evaluation_chars: int
    prompt_max_auxiliary_chars: int
    cache_enabled: bool
    cache_directory: str
    request_timeout_seconds: int
    max_retries: int
    chatbot_max_retries: int
    chatbot_retry_base_seconds: float
    chatbot_pacing_seconds: float
    chatbot_max_response_bytes: int
    chatbot_require_json_content_type: bool
    judge_max_answer_chars: int
    judge_max_context_chars: int
    judge_max_evidence_chars: int
    judge_kb_passages: int
    insights_max_prompt_chars: int
    gemini_request_timeout_seconds: int
    max_concurrency: int
    progress_enabled: bool
    log_file: str
    log_level: str
    prompt_instruction_profile: str = "guided"
    prompt_answer_policy: str = "balanced"
    embedding_model: str = ""
    embedding_dimensions: int = 768
    semantic_duplicate_threshold: float = 0.92
    verify_unanswerable: bool = True
    unanswerable_evidence_limit: int = 16
    closed_book_check: str = "tag"
    continue_on_call_failure: bool = True
    variation_batch_size: int = 30
    questions_per_call: int = 8
    seed: int | None = 7
    context_nodes: int = 4
    planning_coverage_target: float = 0.35
    planning_claims_per_question: float = 3.2
    planning_margin_of_error: float = 0.20
    planning_max_topic_coverage: float = 0.6
    planning_variation_share: float = 0.5
    planning_min_boundary_per_topic: int = 2
    planning_user_facing_target: int = 0
    generation_mode: str = "user_facing"
    canonical_scoring: str = "gap"
    bootstrap_iterations: int = 1000
    bootstrap_seed: int = 0
    broad_questions: bool = True
    incremental_refresh: bool = True
    broad_corpus_questions: int = 2
    broad_population_limit: int = 8
    broad_min_key_points: int = 3
    min_quote_words: int = 4
    max_consecutive_call_failures: int = 5
    audience: str = ""
    retry_deadline_seconds: float = 0.0
    conversion_backend: str = "local"
    conversion_model: str = "gemini-3.1-flash-lite"
    conversion_thinking_level: str = "low"
    conversion_pages_per_call: int = 4
    conversion_min_recall: float = 0.9
    conversion_min_precision: float = 0.8
    conversion_ocr: str = "auto"
    conversion_ocr_languages: str = "heb+eng"
    conversion_trust: str = "auto"
    conversion_layer_threshold: float = 0.3
    jobs_max_concurrent: int = 2
    openai_api_key: str = ""
    openai_base_url: str = ""
    openai_auth_header: str = "Authorization"
    openai_structured_output: str = "json_schema"
    bedrock_region: str = ""
    bedrock_profile: str = ""
    bedrock_max_tokens: int = 4096
    personalization_profile_schema: str = ""
    personalization_as_of: str = ""
    personalization_max_rules: int = 0
    personalization_personas_per_rule: int = 4
    personalization_personal_basic_questions: int = 0
    personalization_seed: int = 0
    personalization_rule_prefilter: bool = True
    personalization_rule_redraft: bool = True
    personalization_question_context_max_share: float = 0.05
    personalization_clarify_decision_max_copy: int = 9
    judge_verify_false_claims: bool = True
    judge_verify_evidence_chars: int = 4000
    judge_claim_passages: int = 4
    judge_samples: int = 2
    judge_samples_numbers: bool = True
    too_much_extraneous_claims: int = 3
    generation_thinking_level: str = "medium"
    judge_thinking_level: str = "low"
    verify_model: str = "gemini-4-neon"
    verify_thinking_level: str = ""
    prompt_model: str = ""
    prompt_thinking_level: str = ""
    insights_model: str = ""
    insights_thinking_level: str = ""
    wording: Wording = DEFAULT_WORDING
    rule_merge: RuleMatchBars = DEFAULT_BARS

    @property
    def conversion_target(self) -> str:
        """`conversion.model` with `conversion.thinking_level` attached (see `models.with_thinking`)."""
        return with_thinking(self.conversion_model, self.conversion_thinking_level)

    @property
    def generation_target(self) -> str:
        """The generation model with its thinking level: what every generation call passes as ``model``."""
        return with_thinking(self.generation_model, self.generation_thinking_level)

    @property
    def judge_target(self) -> str:
        """The judge model with its thinking level."""
        return with_thinking(self.judge_model, self.judge_thinking_level)

    @property
    def verify_target(self) -> str:
        """The model for the second-pass contradiction check of the claims the judge samples proposed, with its thinking
        level; empty when ``verify_model`` is empty (the evaluator then uses the judge model)."""
        return with_thinking(self.verify_model, self.verify_thinking_level) if self.verify_model else ""

    @property
    def prompt_target(self) -> str:
        """The model of `generate-prompt`'s one prompt-package call (and its repair), with its thinking level; the
        generation model and level when ``prompt_model`` is empty. Topic discovery stays on the generation model (D120)."""
        return with_thinking(self.prompt_model, self.prompt_thinking_level) if self.prompt_model else self.generation_target

    @property
    def insights_target(self) -> str:
        """The model of the optional cross-result insights call, with its thinking level; the judge model and level
        when ``insights_model`` is empty (D120)."""
        return with_thinking(self.insights_model, self.insights_thinking_level) if self.insights_model else self.judge_target

    def planning_parameters(self):
        from .planning import PlanningParameters

        return PlanningParameters(
            coverage_target=self.planning_coverage_target,
            claims_per_question=self.planning_claims_per_question,
            margin_of_error=self.planning_margin_of_error,
            max_topic_coverage=self.planning_max_topic_coverage,
            variation_share=self.planning_variation_share,
            ambiguous_share=self.ambiguous_variation_share,
            boundary_share=self.unanswerable_ratio,
            min_boundary_per_topic=self.planning_min_boundary_per_topic,
            user_facing_target=self.planning_user_facing_target,
            questions_per_call=self.questions_per_call,
            mode=self.generation_mode,
            broad_estimate=(
                self.broad_corpus_questions + self.broad_population_limit if self.broad_questions else -1
            ),
        )

    def validate(self) -> "Settings":
        errors: list[str] = []
        if not 0 < self.semantic_duplicate_threshold <= 1:
            errors.append("generation.semantic_duplicate_threshold must be in (0, 1]")
        if self.unanswerable_evidence_limit < 1:
            errors.append("generation.unanswerable_evidence_limit must be positive")
        if self.embedding_dimensions < 0:
            errors.append("generation.embedding_dimensions must be non-negative (0 = model default)")
        if self.variation_batch_size < 1:
            errors.append("generation.variation_batch_size must be positive")
        if self.closed_book_check not in {"off", "tag", "reject"}:
            errors.append("generation.closed_book_check must be off, tag, or reject")
        if self.generation_mode not in GENERATION_MODES:
            errors.append("generation.mode must be standard or user_facing")
        if self.canonical_scoring not in CANONICAL_SCORING:
            errors.append("evaluation.canonical_scoring must be gap, include, or exclude")
        if self.bootstrap_iterations < 0:
            errors.append("evaluation.bootstrap_iterations must be 0 (off) or positive")
        if min(self.broad_corpus_questions, self.broad_population_limit) < 0 or not 1 <= self.broad_min_key_points <= 8:
            errors.append("generation.broad_* counts must be non-negative and broad_min_key_points in [1, 8]")
        if self.max_consecutive_call_failures < 0:
            errors.append("generation.max_consecutive_call_failures must be at least 0")
        if not 0 <= self.min_quote_words <= 50:
            errors.append("generation.min_quote_words must be between 0 and 50")
        if len(self.audience) > 500:
            errors.append("generation.audience must be at most 500 characters")
        if not 1 <= self.questions_per_call <= 20:
            errors.append("generation.questions_per_call must be in [1, 20]")
        if self.context_nodes < 0:
            errors.append("generation.context_nodes must be non-negative")
        if not 0 < self.planning_coverage_target <= 1 or not 0 < self.planning_max_topic_coverage <= 1:
            errors.append("planning.coverage_target and planning.max_topic_coverage must be in (0, 1]")
        if self.planning_claims_per_question <= 0:
            errors.append("planning.claims_per_question must be positive")
        if not 0 <= self.planning_margin_of_error < 1:
            errors.append("planning.margin_of_error must be in [0, 1) (0 disables the per-topic floor)")
        if self.planning_variation_share < 0 or self.planning_min_boundary_per_topic < 0:
            errors.append("planning.variation_share and planning.min_boundary_per_topic must be non-negative")
        if self.planning_user_facing_target < 0:
            errors.append("planning.user_facing_target must be non-negative (0 disables it)")
        if self.prompt_instruction_profile not in {"compact", "guided"}:
            errors.append("generation.prompt_instruction_profile must be compact or guided")
        if self.prompt_answer_policy not in {"balanced", "conservative"}:
            errors.append("generation.prompt_answer_policy must be balanced or conservative")
        if self.gemini_transport not in TRANSPORTS:
            errors.append(f"gemini.transport must be one of {', '.join(sorted(TRANSPORTS))}")
        if self.gemini_transport == "apigee" and not self.apigee_base_url.startswith("https://"):
            errors.append("gemini.apigee_base_url must be an HTTPS gateway URL")
        if self.gemini_transport == "openai" and not self.openai_base_url.startswith(("https://", "http://")):
            errors.append("gemini.openai_base_url must be an HTTP(S) URL when transport is openai")
        if self.openai_structured_output not in {"json_schema", "json_object"}:
            errors.append("gemini.openai_structured_output must be json_schema or json_object")
        if self.bedrock_max_tokens < 1:
            errors.append("gemini.bedrock_max_tokens must be positive")
        if self.personalization_as_of:
            try:
                dt.date.fromisoformat(self.personalization_as_of)
            except ValueError:
                errors.append("personalization.as_of must be empty or a YYYY-MM-DD date")
        if self.personalization_max_rules < 0 or self.personalization_personal_basic_questions < 0:
            errors.append("personalization.max_rules and personalization.personal_basic_questions must be non-negative")
        if self.personalization_personas_per_rule < 1:
            errors.append("personalization.personas_per_rule must be positive")
        if self.personalization_clarify_decision_max_copy < 0:
            errors.append("personalization.clarify_decision_max_copy must be 0 (check off) or a positive number of words")
        if not 0 <= self.personalization_question_context_max_share <= 1:
            errors.append("personalization.question_context_max_share must be between 0 (check off) and 1")
        if not self.openai_auth_header.strip():
            errors.append("gemini.openai_auth_header must not be empty")
        if not self.generation_model.strip() or not self.judge_model.strip():
            errors.append("generation_model and judge_model must not be empty")
        for key, value in (
            ("gemini.generation_thinking_level", self.generation_thinking_level),
            ("conversion.thinking_level", self.conversion_thinking_level),
            ("gemini.judge_thinking_level", self.judge_thinking_level),
            ("gemini.verify_thinking_level", self.verify_thinking_level),
            ("gemini.prompt_thinking_level", self.prompt_thinking_level),
            ("gemini.insights_thinking_level", self.insights_thinking_level),
        ):
            if value and value not in THINKING_LEVELS:
                errors.append(f"{key} must be empty or one of {', '.join(THINKING_LEVELS)}")
        if self.verify_thinking_level and not self.verify_model.strip():
            errors.append("gemini.verify_thinking_level needs gemini.verify_model (empty verify_model uses the judge model and its level)")
        for role, fallback in (("prompt", "generation"), ("insights", "judge")):
            if getattr(self, f"{role}_thinking_level") and not getattr(self, f"{role}_model").strip():
                errors.append(f"gemini.{role}_thinking_level needs gemini.{role}_model (empty {role}_model uses the {fallback} model and its level)")
        if self.max_questions < 1:
            errors.append("generation.max_questions must be positive")
        if self.chunk_chars < 80:
            errors.append("generation.chunk_chars must be at least 80")
        if not 0 <= self.chunk_overlap_chars < self.chunk_chars:
            errors.append("generation.chunk_overlap_chars must be in [0, chunk_chars)")
        if self.min_topic_questions < 0:
            errors.append("generation.min_topic_questions must be non-negative")
        if not 0 < self.max_topic_share <= 1:
            errors.append("generation.max_topic_share must be in (0, 1]")
        if self.completeness_evidence_limit < 1:
            errors.append("generation.completeness_evidence_limit must be positive")
        if self.graph_extraction_batch_chunks < 1:
            errors.append("generation.graph_extraction_batch_chunks must be positive")
        if not 0 < self.keyphrase_overlap_threshold <= 1:
            errors.append("generation.keyphrase_overlap_threshold must be in (0, 1]")
        if not 0 < self.max_hub_share <= 1:
            errors.append("generation.max_hub_share must be in (0, 1]")
        if self.max_graph_topics < 1:
            errors.append("generation.max_graph_topics must be positive")
        if self.min_cluster_nodes < 1:
            errors.append("generation.min_cluster_nodes must be positive")
        if self.max_cluster_nodes < 1:
            errors.append("generation.max_cluster_nodes must be positive")
        if self.min_cluster_edge_weight <= 0:
            errors.append("generation.min_cluster_edge_weight must be positive")
        if self.max_cluster_size < 1:
            errors.append("generation.max_cluster_size must be positive")
        if self.topic_mode not in {"entity", "theme"}:
            errors.append("generation.topic_mode must be 'entity' or 'theme'")
        if self.max_theme_vocabulary < 1:
            errors.append("generation.max_theme_vocabulary must be positive")
        if min(
            self.prompt_max_document_chars,
            self.prompt_max_evaluation_chars,
            self.prompt_max_auxiliary_chars,
        ) < 1000:
            errors.append("prompt generation character limits must be at least 1000")
        if not self.cache_directory.strip():
            errors.append("cache.directory must not be empty")
        if not 0 <= self.unanswerable_ratio < 1:
            errors.append("generation.unanswerable_ratio must be in [0, 1)")
        if not 0 <= self.user_variation_ratio < 1:
            errors.append("generation.user_variation_ratio must be in [0, 1)")
        if self.unanswerable_ratio + self.user_variation_ratio >= 1:
            errors.append("unanswerable_ratio + user_variation_ratio must be below 1")
        if not 0 <= self.ambiguous_variation_share <= 1:
            errors.append("generation.ambiguous_variation_share must be in [0, 1]")
        if self.max_candidate_rounds < 1:
            errors.append("generation.max_candidate_rounds must be positive")
        allowed_types = {"basic_knowledge", "topic_integration", "document_wide", "cross_document"}
        unknown_types = sorted(set(self.question_type_targets) - allowed_types)
        if unknown_types:
            errors.append(f"generation.question_type_targets has unsupported types: {unknown_types}")
        if any(not math.isfinite(value) or value < 0 for value in self.question_type_targets.values()):
            errors.append("generation.question_type_targets values must be non-negative")
        if self.question_type_targets and abs(sum(self.question_type_targets.values()) - 1.0) > 0.001:
            errors.append("generation.question_type_targets values must sum to 1")
        if self.request_timeout_seconds <= 0:
            errors.append("evaluation.request_timeout_seconds must be positive")
        if self.max_retries < 0:
            errors.append("evaluation.max_retries must be non-negative")
        if self.chatbot_max_retries < 0:
            errors.append("evaluation.chatbot_max_retries must be non-negative")
        if any(not math.isfinite(value) or value < 0 for value in (self.chatbot_retry_base_seconds, self.chatbot_pacing_seconds)):
            errors.append("chatbot retry and pacing durations must be non-negative")
        if self.chatbot_max_response_bytes < 1024:
            errors.append("evaluation.chatbot_max_response_bytes must be at least 1024")
        if self.judge_max_answer_chars < 100 or self.judge_max_context_chars < 100:
            errors.append("judge input character limits must be at least 100")
        if self.judge_max_evidence_chars < 100:
            errors.append("evaluation.judge_max_evidence_chars must be at least 100")
        if self.judge_kb_passages < 0:
            errors.append("evaluation.judge_kb_passages must not be negative")
        if self.judge_claim_passages < 0:
            errors.append("evaluation.judge_claim_passages must not be negative")
        if self.judge_verify_evidence_chars < 200:
            errors.append("evaluation.judge_verify_evidence_chars must be at least 200")
        if not 1 <= self.judge_samples <= 10:
            errors.append("evaluation.judge_samples must be between 1 (one judge pass per row) and 10")
        if self.too_much_extraneous_claims < 0:
            errors.append("evaluation.too_much_extraneous_claims must not be negative (0 uses the judge's scope label)")
        if self.insights_max_prompt_chars < 1000:
            errors.append("evaluation.insights_max_prompt_chars must be at least 1000")
        if self.gemini_request_timeout_seconds <= 0:
            errors.append("evaluation.gemini_request_timeout_seconds must be positive")
        if not math.isfinite(self.retry_deadline_seconds) or self.retry_deadline_seconds < 0:
            errors.append("evaluation.retry_deadline_seconds must be non-negative (0 = no deadline)")
        if self.conversion_backend not in {"local", "gemini"}:
            errors.append("conversion.backend must be local or gemini")
        if not self.conversion_model.strip() or not self.conversion_ocr_languages.strip():
            errors.append("conversion.model and conversion.ocr_languages must not be empty")
        if not 1 <= self.conversion_pages_per_call <= 50:
            errors.append("conversion.pages_per_call must be in [1, 50]")
        if not 0 < self.conversion_min_recall <= 1 or not 0 < self.conversion_min_precision <= 1:
            errors.append("conversion.min_text_recall and conversion.min_text_precision must be in (0, 1]")
        if self.conversion_ocr not in {"auto", "off"}:
            errors.append("conversion.ocr must be auto or off")
        if self.conversion_trust not in {"auto", "model", "text_layer"}:
            errors.append("conversion.trust must be auto, model or text_layer")
        if not 0 < self.conversion_layer_threshold <= 1:
            errors.append("conversion.layer_distrust_threshold must be in (0, 1]")
        if self.jobs_max_concurrent < 1:
            errors.append("jobs.max_concurrent must be positive")
        if self.max_concurrency < 1:
            errors.append("evaluation.max_concurrency must be positive")
        if self.log_level.upper() not in {"DEBUG", "INFO", "WARNING", "ERROR"}:
            errors.append("runtime.log_level must be DEBUG, INFO, WARNING, or ERROR")
        errors.extend(_wording_errors(self.wording))
        errors.extend(_bars_errors(self.rule_merge))
        if errors:
            raise ValueError("Invalid configuration: " + "; ".join(errors))
        return self


class _ReadSection(dict):
    """A TOML table that remembers which keys were asked for (`_get` goes through `.get`)."""

    def __init__(self, table: dict[str, Any]) -> None:
        super().__init__(table)
        self.read: set[str] = set()

    def get(self, key, default=None):
        self.read.add(key)
        return super().get(key, default)


class _ReadTable(dict):
    """The parsed TOML file; `unknown_keys()` lists what no setting asked for, so a typo or a removed key is
    never silently ignored (D79). The known keys are the ones `load_settings` reads: no list to keep."""

    def __init__(self, data: dict[str, Any]) -> None:
        super().__init__({k: _ReadSection(v) if isinstance(v, dict) else v for k, v in data.items()})
        self.asked: set[str] = set()

    def get(self, section, default=None):
        self.asked.add(section)
        return super().get(section, default)

    def unknown_keys(self) -> list[str]:
        unknown = []
        for section, value in self.items():
            if not isinstance(value, _ReadSection):
                unknown.append(section)
            else:
                known = value.read if section in self.asked else set()
                unknown.extend(f"{section}.{key}" for key in value if key not in known)
        return sorted(unknown)


# Keys that earlier versions read; the message says what replaced them.
REMOVED_KEYS = {
    "generation.batch_chunks": "removed with the LLM topic discovery (D37); graph_extraction_batch_chunks sets the extraction batch",
    "generation.filter_closed_book_answerable": "replaced by generation.closed_book_check (reject = true)",
    "generation.stable_question_ids": "removed (D80): question ids are always content-derived",
}


def _wording_errors(wording: Wording) -> list[str]:
    errors = []
    for item in fields(Wording):
        value = getattr(wording, item.name)
        if isinstance(value, tuple):
            if any(not text.strip() for text in value):
                errors.append(f"wording.{item.name} must not contain an empty text")
        elif not value.strip():
            errors.append(f"wording.{item.name} must not be empty")
    if not wording.broad_example_questions:
        errors.append("wording.broad_example_questions needs at least one question")
    for name, allowed in TEMPLATE_PLACEHOLDERS.items():  # a misspelt placeholder would otherwise fail in the middle of a run (D104)
        used = {field for _, field, _, _ in string.Formatter().parse(getattr(wording, name)) if field is not None}
        if used - allowed:
            errors.append(f"wording.{name} may use only {', '.join('{' + word + '}' for word in sorted(allowed))}")
    if "%" not in wording.date_format or dt.date(2001, 2, 3).strftime(wording.date_format) == wording.date_format:
        errors.append("wording.date_format must be a strftime format with at least one directive (for example %d.%m.%Y)")
    try:
        wording.persona_prefix.format(user_info="", question="")
    except (KeyError, IndexError, ValueError):
        errors.append("wording.persona_prefix may use only {user_info} and {question}")
    else:
        if "{user_info}" not in wording.persona_prefix or "{question}" not in wording.persona_prefix:
            errors.append("wording.persona_prefix must contain {user_info} and {question}")
    return errors


def _bars_errors(bars: RuleMatchBars) -> list[str]:
    errors = []
    for item in fields(RuleMatchBars):
        value = getattr(bars, item.name)
        if item.name == "same_file_numbers":
            if value < 1:
                errors.append("rule_merge.same_file_numbers must be at least 1")
        elif not 0 < value <= 1:
            errors.append(f"rule_merge.{item.name} must be in (0, 1]")
    return errors


def _load_table(data: dict[str, Any], section: str, cls):
    """The `[section]` table as a `cls` dataclass: one key per field, typed like the field's default (D81, D90).

    Nothing is listed here, so a field added to the dataclass is read, validated for its type and checked against
    unknown keys without a change to the loader.
    """
    default = cls()
    values = {}
    for item in fields(cls):
        fallback = getattr(default, item.name)
        value = _get(data, section, item.name, fallback)
        if isinstance(fallback, tuple):
            if not isinstance(value, (list, tuple)) or any(not isinstance(text, str) for text in value):
                raise ValueError(f"{section}.{item.name} must be a list of texts")
            values[item.name] = tuple(value)
        elif isinstance(fallback, str):
            if not isinstance(value, str):
                raise ValueError(f"{section}.{item.name} must be a text")
            values[item.name] = value
        else:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or (isinstance(fallback, int) and not isinstance(value, int)):
                raise ValueError(f"{section}.{item.name} must be a {'whole number' if isinstance(fallback, int) else 'number'}")
            values[item.name] = type(fallback)(value)
    return cls(**values)


def _get(data: dict[str, Any], section: str, key: str, default: Any) -> Any:
    section_value = data.get(section, {})
    if not isinstance(section_value, dict):
        raise ValueError(f"Configuration section [{section}] must be a table")
    return section_value.get(key, default)


def _as_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false")
    return value


def load_settings(config_path: Path, require_api_key: bool = True) -> Settings:
    config_path = config_path.resolve()
    with config_path.open("rb") as handle:
        data = _ReadTable(tomllib.load(handle))
    load_dotenv(config_path.parent / ".env")
    section = data.get("evaluation", {})
    retired = [key for key in ("second_vote", "second_vote_numbers") if isinstance(section, dict) and key in section]
    if retired:
        raise ValueError(
            f"evaluation.{' and evaluation.'.join(retired)} no longer exist (D67): the second vote became extra judge "
            "samples whose claims are united; set evaluation.judge_samples (1 turns it off) and evaluation.judge_samples_numbers"
        )
    transport = str(_get(data, "gemini", "transport", "direct")).strip().lower()
    key_name = str(_get(data, "gemini", "api_key_env", "GEMINI_API_KEY"))
    apigee_key_name = str(_get(data, "gemini", "apigee_api_key_env", "APIGEE_API_KEY"))
    openai_key_name = str(_get(data, "gemini", "openai_api_key_env", "OPENAI_API_KEY")).strip()
    api_key = os.getenv(key_name, "")
    apigee_api_key = os.getenv(apigee_key_name, "")
    openai_api_key = os.getenv(openai_key_name, "") if openai_key_name else ""
    selected_key_name, selected_key = {
        "apigee": (apigee_key_name, apigee_api_key),
        "openai": (openai_key_name, openai_api_key),
        # Bedrock credentials come from the AWS credential chain (environment, profile, role).
        "bedrock": ("", "unused"),
    }.get(transport, (key_name, api_key))
    # An empty openai_api_key_env means the endpoint needs no key (for example a local server).
    if transport == "openai" and not openai_key_name:
        selected_key = "unused"
    if require_api_key and not selected_key:
        raise ValueError(
            f"Missing {selected_key_name}. Copy .env.example to {config_path.parent / '.env'} "
            "and set the key there."
        )
    settings = Settings(
        api_key=api_key,
        gemini_transport=transport,
        apigee_api_key=apigee_api_key,
        apigee_base_url=str(_get(data, "gemini", "apigee_base_url", "")).strip().rstrip("/"),
        generation_model=str(_get(data, "gemini", "generation_model", "gemini-4-hydrogen")),
        judge_model=str(_get(data, "gemini", "judge_model", "gemini-4-hydrogen")),
        generation_thinking_level=str(_get(data, "gemini", "generation_thinking_level", "medium")).strip().lower(),
        judge_thinking_level=str(_get(data, "gemini", "judge_thinking_level", "low")).strip().lower(),
        verify_model=str(_get(data, "gemini", "verify_model", "gemini-4-neon")).strip(),
        verify_thinking_level=str(_get(data, "gemini", "verify_thinking_level", "")).strip().lower(),
        prompt_model=str(_get(data, "gemini", "prompt_model", "")).strip(),
        prompt_thinking_level=str(_get(data, "gemini", "prompt_thinking_level", "")).strip().lower(),
        insights_model=str(_get(data, "gemini", "insights_model", "")).strip(),
        insights_thinking_level=str(_get(data, "gemini", "insights_thinking_level", "")).strip().lower(),
        max_questions=int(_get(data, "generation", "max_questions", 30)),
        chunk_chars=int(_get(data, "generation", "chunk_chars", 2000)),
        chunk_overlap_chars=int(_get(data, "generation", "chunk_overlap_chars", 200)),
        unanswerable_ratio=float(_get(data, "generation", "unanswerable_ratio", 0.1)),
        user_variation_ratio=float(_get(data, "generation", "user_variation_ratio", 0.3)),
        ambiguous_variation_share=float(_get(data, "generation", "ambiguous_variation_share", 0.33)),
        max_candidate_rounds=int(_get(data, "generation", "max_candidate_rounds", 3)),
        question_type_targets={
            str(key): float(value)
            for key, value in dict(_get(data, "generation", "question_type_targets", {})).items()
        },
        min_topic_questions=int(_get(data, "generation", "min_topic_questions", 1)),
        max_topic_share=float(_get(data, "generation", "max_topic_share", 0.35)),
        verify_answer_completeness=_as_bool(
            _get(data, "generation", "verify_answer_completeness", True),
            "generation.verify_answer_completeness",
        ),
        completeness_evidence_limit=int(_get(data, "generation", "completeness_evidence_limit", 16)),
        graph_extraction_batch_chunks=int(_get(data, "generation", "graph_extraction_batch_chunks", 8)),
        keyphrase_overlap_threshold=float(_get(data, "generation", "keyphrase_overlap_threshold", 0.3)),
        max_hub_share=float(_get(data, "generation", "max_hub_share", 0.25)),
        max_graph_topics=int(_get(data, "generation", "max_graph_topics", 40)),
        min_cluster_nodes=int(_get(data, "generation", "min_cluster_nodes", 1)),
        max_cluster_nodes=int(_get(data, "generation", "max_cluster_nodes", 12)),
        min_cluster_edge_weight=float(_get(data, "generation", "min_cluster_edge_weight", 2.0)),
        max_cluster_size=int(_get(data, "generation", "max_cluster_size", 40)),
        topic_mode=str(_get(data, "generation", "topic_mode", "theme")),
        extract_themes=_as_bool(_get(data, "generation", "extract_themes", False), "generation.extract_themes"),
        max_theme_vocabulary=int(_get(data, "generation", "max_theme_vocabulary", 20)),
        prompt_max_document_chars=int(_get(data, "generation", "prompt_max_document_chars", 100_000)),
        prompt_max_evaluation_chars=int(_get(data, "generation", "prompt_max_evaluation_chars", 60_000)),
        prompt_max_auxiliary_chars=int(_get(data, "generation", "prompt_max_auxiliary_chars", 30_000)),
        cache_enabled=_as_bool(_get(data, "cache", "enabled", True), "cache.enabled"),
        cache_directory=str(_get(data, "cache", "directory", ".chatbot_eval_cache")),
        request_timeout_seconds=int(_get(data, "evaluation", "request_timeout_seconds", 60)),
        max_retries=int(_get(data, "evaluation", "max_retries", 2)),
        chatbot_max_retries=int(_get(data, "evaluation", "chatbot_max_retries", 2)),
        chatbot_retry_base_seconds=float(_get(data, "evaluation", "chatbot_retry_base_seconds", 0.5)),
        chatbot_pacing_seconds=float(_get(data, "evaluation", "chatbot_pacing_seconds", 0.0)),
        chatbot_max_response_bytes=int(_get(data, "evaluation", "chatbot_max_response_bytes", 5_000_000)),
        chatbot_require_json_content_type=_as_bool(
            _get(data, "evaluation", "chatbot_require_json_content_type", True),
            "evaluation.chatbot_require_json_content_type",
        ),
        judge_max_answer_chars=int(_get(data, "evaluation", "judge_max_answer_chars", 20_000)),
        judge_max_context_chars=int(_get(data, "evaluation", "judge_max_context_chars", 60_000)),
        judge_max_evidence_chars=int(_get(data, "evaluation", "judge_max_evidence_chars", 30_000)),
        judge_kb_passages=int(_get(data, "evaluation", "judge_kb_passages", 6)),
        insights_max_prompt_chars=int(_get(data, "evaluation", "insights_max_prompt_chars", 80_000)),
        gemini_request_timeout_seconds=int(_get(data, "evaluation", "gemini_request_timeout_seconds", 120)),
        max_concurrency=int(_get(data, "evaluation", "max_concurrency", 1)),
        progress_enabled=_as_bool(_get(data, "runtime", "progress_enabled", True), "runtime.progress_enabled"),
        log_file=str(_get(data, "runtime", "log_file", "")),
        log_level=str(_get(data, "runtime", "log_level", "INFO")),
        prompt_instruction_profile=str(_get(data, "generation", "prompt_instruction_profile", "guided")),
        prompt_answer_policy=str(_get(data, "generation", "prompt_answer_policy", "balanced")),
        embedding_model=str(_get(data, "generation", "embedding_model", "")).strip(),
        embedding_dimensions=int(_get(data, "generation", "embedding_dimensions", 768)),
        semantic_duplicate_threshold=float(_get(data, "generation", "semantic_duplicate_threshold", 0.92)),
        verify_unanswerable=_as_bool(
            _get(data, "generation", "verify_unanswerable", True), "generation.verify_unanswerable",
        ),
        unanswerable_evidence_limit=int(_get(data, "generation", "unanswerable_evidence_limit", 16)),
        closed_book_check=str(_get(data, "generation", "closed_book_check", "tag")).strip().lower(),
        continue_on_call_failure=_as_bool(
            _get(data, "generation", "continue_on_call_failure", True), "generation.continue_on_call_failure",
        ),
        variation_batch_size=int(_get(data, "generation", "variation_batch_size", 30)),
        questions_per_call=int(_get(data, "generation", "questions_per_call", 8)),
        seed=_seed(_get(data, "gemini", "seed", 7)),
        context_nodes=int(_get(data, "generation", "context_nodes", 4)),
        planning_coverage_target=float(_get(data, "planning", "coverage_target", 0.35)),
        planning_claims_per_question=float(_get(data, "planning", "claims_per_question", 3.2)),
        planning_margin_of_error=float(_get(data, "planning", "margin_of_error", 0.20)),
        planning_max_topic_coverage=float(_get(data, "planning", "max_topic_coverage", 0.6)),
        planning_variation_share=float(_get(data, "planning", "variation_share", 0.5)),
        planning_min_boundary_per_topic=int(_get(data, "planning", "min_boundary_per_topic", 2)),
        planning_user_facing_target=int(_get(data, "planning", "user_facing_target", 0)),
        generation_mode=str(_get(data, "generation", "mode", "user_facing")).strip().lower(),
        canonical_scoring=str(_get(data, "evaluation", "canonical_scoring", "gap")).strip().lower(),
        bootstrap_iterations=int(_get(data, "evaluation", "bootstrap_iterations", 1000)),
        bootstrap_seed=int(_get(data, "evaluation", "bootstrap_seed", 0)),
        broad_questions=_as_bool(_get(data, "generation", "broad_questions", True), "generation.broad_questions"),
        incremental_refresh=_as_bool(_get(data, "generation", "incremental_refresh", True), "generation.incremental_refresh"),
        broad_corpus_questions=int(_get(data, "generation", "broad_corpus_questions", 2)),
        broad_population_limit=int(_get(data, "generation", "broad_population_limit", 8)),
        broad_min_key_points=int(_get(data, "generation", "broad_min_key_points", 3)),
        min_quote_words=int(_get(data, "generation", "min_quote_words", 4)),
        max_consecutive_call_failures=int(_get(data, "generation", "max_consecutive_call_failures", 5)),
        audience=" ".join(str(_get(data, "generation", "audience", "")).split()),
        retry_deadline_seconds=float(_get(data, "evaluation", "retry_deadline_seconds", 0.0)),
        conversion_backend=str(_get(data, "conversion", "backend", "local")).strip().lower(),
        conversion_model=str(_get(data, "conversion", "model", "gemini-3.1-flash-lite")).strip(),
        conversion_thinking_level=str(_get(data, "conversion", "thinking_level", "low")).strip().lower(),
        conversion_pages_per_call=int(_get(data, "conversion", "pages_per_call", 4)),
        conversion_min_recall=float(_get(data, "conversion", "min_text_recall", 0.9)),
        conversion_min_precision=float(_get(data, "conversion", "min_text_precision", 0.8)),
        conversion_ocr=str(_get(data, "conversion", "ocr", "auto")).strip().lower(),
        conversion_ocr_languages=str(_get(data, "conversion", "ocr_languages", "heb+eng")).strip(),
        conversion_trust=str(_get(data, "conversion", "trust", "auto")).strip().lower(),
        conversion_layer_threshold=float(_get(data, "conversion", "layer_distrust_threshold", 0.3)),
        jobs_max_concurrent=int(_get(data, "jobs", "max_concurrent", 2)),
        openai_api_key=openai_api_key,
        openai_base_url=str(_get(data, "gemini", "openai_base_url", "")).strip().rstrip("/"),
        openai_auth_header=str(_get(data, "gemini", "openai_auth_header", "Authorization")).strip(),
        openai_structured_output=str(_get(data, "gemini", "openai_structured_output", "json_schema")).strip().lower(),
        bedrock_region=str(_get(data, "gemini", "bedrock_region", "")).strip(),
        bedrock_profile=str(_get(data, "gemini", "bedrock_profile", "")).strip(),
        bedrock_max_tokens=int(_get(data, "gemini", "bedrock_max_tokens", 4096)),
        personalization_profile_schema=str(_get(data, "personalization", "profile_schema", "")).strip(),
        personalization_as_of=str(_get(data, "personalization", "as_of", "")).strip(),
        personalization_max_rules=int(_get(data, "personalization", "max_rules", 0)),
        personalization_personas_per_rule=int(_get(data, "personalization", "personas_per_rule", 4)),
        personalization_personal_basic_questions=int(_get(data, "personalization", "personal_basic_questions", 0)),
        personalization_seed=int(_get(data, "personalization", "seed", 0)),
        personalization_question_context_max_share=float(_get(data, "personalization", "question_context_max_share", 0.05)),
        personalization_clarify_decision_max_copy=int(_get(data, "personalization", "clarify_decision_max_copy", 9)),
        personalization_rule_prefilter=_as_bool(
            _get(data, "personalization", "rule_prefilter", True), "personalization.rule_prefilter",
        ),
        personalization_rule_redraft=_as_bool(
            _get(data, "personalization", "rule_redraft", True), "personalization.rule_redraft",
        ),
        judge_verify_false_claims=_as_bool(
            _get(data, "evaluation", "judge_verify_false_claims", True), "evaluation.judge_verify_false_claims",
        ),
        judge_verify_evidence_chars=int(_get(data, "evaluation", "judge_verify_evidence_chars", 4000)),
        judge_claim_passages=int(_get(data, "evaluation", "judge_claim_passages", 4)),
        judge_samples=int(_get(data, "evaluation", "judge_samples", 2)),
        judge_samples_numbers=_as_bool(
            _get(data, "evaluation", "judge_samples_numbers", True), "evaluation.judge_samples_numbers",
        ),
        too_much_extraneous_claims=int(_get(data, "evaluation", "too_much_extraneous_claims", 3)),
        wording=_load_table(data, "wording", Wording),
        rule_merge=_load_table(data, "rule_merge", RuleMatchBars),
    )
    unknown = data.unknown_keys()
    if unknown:
        raise ValueError(
            f"Unknown keys in {config_path.name}: "
            + "; ".join(f"{key} ({REMOVED_KEYS[key]})" if key in REMOVED_KEYS else key for key in unknown)
            + ". Fix the spelling or delete them (a key the program does not read would be ignored without a message)."
        )
    return settings.validate()


def _seed(value: Any) -> int | None:
    # A negative or empty seed disables seeding (fresh sampling on every call).
    if value in ("", None) or (isinstance(value, int) and value < 0):
        return None
    return int(value)
