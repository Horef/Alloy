"""The personalization stages: `profile-check`, `personas` and `generate-personal`.

`profile-check` and `personas` are offline and need no settings (`settings` may be None); `generate-personal`
extracts profile-conditioned rules from the documents with a model and asks them as synthetic personas.
Each is `run_<stage>(request, settings, progress=None)` returning a JSON-serialisable result (D91).
"""
from __future__ import annotations

import datetime as dt
import json
import logging
from pathlib import Path

from pydantic import BaseModel

from ..artifacts import RunManifest, atomic_write_text, input_inventory
from ..conditions import extract_rules, write_rules
from ..config import Settings
from ..io import write_questions
from ..personal_questions import build_personal_questions
from ..personas import pair_coverage, synthesize_personas, write_personas
from ..profiles import (
    derive, label_warnings, load_profile_schema, missing_keys, profile_errors, schema_fingerprint, unknown_keys,
    unlisted_value_keys,
)
from ..progress import ProgressCallback, note, reporting
from .base import CachedRequest, Stage, StageRequest, StageResult
from .common import make_analysis_cache, open_llm

logger = logging.getLogger(__name__)


# --- profile-check -----------------------------------------------------------------------------

class ProfileCheckRequest(StageRequest):
    schema_path: Path
    profile: Path | None = None  # a profile JSON as the chatbot receives it; only field names are reported
    as_of: str | None = None  # YYYY-MM-DD for derived fields; default today


class FieldSummary(BaseModel):
    key: str
    type: str
    use: str


class DerivedSummary(BaseModel):
    key: str
    derivation: str
    source: str


class ProfileCheckResult(StageResult):
    schema_path: Path
    field_count: int
    derived_count: int
    condition_key_count: int
    groups: dict[str, list[FieldSummary]]  # fields by their group ("-" for none)
    derived: list[DerivedSummary]
    aliased: list[str]  # keys with words the documents use
    constraints: list[str]  # kinds of the persona constraints
    warnings: list[str]  # names that read badly in a question (D85); advice, never an error
    profile_path: Path | None = None
    as_of: str | None = None  # set when a profile was checked
    errors: list[str] = []
    missing: list[str] = []
    unlisted_values: list[str] = []
    unknown_fields: list[str] = []
    derived_status: dict[str, bool] = {}  # derived key -> computable from the profile
    ok: bool = True  # False when the profile has errors (the CLI's exit status 1)


def run_profile_check(
    request: ProfileCheckRequest, settings: Settings | None = None, progress: ProgressCallback | None = None,
) -> ProfileCheckResult:
    """Summarise the schema and, when a profile is given, list its problems."""
    with reporting("profile-check", progress):
        schema = load_profile_schema(request.schema_path)
        groups: dict[str, list[FieldSummary]] = {}
        for item in schema.fields:
            groups.setdefault(item.group or "-", []).append(FieldSummary(key=item.key, type=item.type, use=item.use))
        aliased = [item.key for item in schema.fields if item.aliases or item.label_aliases]
        aliased += [item.key for item in schema.derived if item.label_aliases]
        result = ProfileCheckResult(
            schema_path=request.schema_path, field_count=len(schema.fields), derived_count=len(schema.derived),
            condition_key_count=len(schema.condition_keys()), groups=groups,
            derived=[DerivedSummary(key=item.key, derivation=item.derivation, source=item.source) for item in schema.derived],
            aliased=aliased, constraints=[constraint.kind for constraint in schema.constraints],
            warnings=list(label_warnings(schema)),
        )
        if not request.profile:
            return result
        profile = json.loads(request.profile.read_text(encoding="utf-8"))
        if not isinstance(profile, dict):
            raise ValueError(f"{request.profile}: a profile must be a JSON object")
        as_of = dt.date.fromisoformat(request.as_of) if request.as_of else dt.date.today()
        errors = profile_errors(schema, profile)
        result.profile_path, result.as_of, result.errors = request.profile, str(as_of), errors
        result.missing = list(missing_keys(schema, profile))
        result.unlisted_values = list(unlisted_value_keys(schema, profile))
        result.unknown_fields = list(unknown_keys(schema, profile))
        result.derived_status = {key: value is not None for key, value in derive(schema, profile, as_of).items()}
        result.ok = not errors
        return result


# --- personas ------------------------------------------------------------------------------------

class PersonasRequest(StageRequest):
    schema_path: Path
    output: Path = Path("outputs/personas")
    as_of: str | None = None  # the date the personas' derived values hold at; default today (pin it: answers depend on it)
    seed: int = 0
    strength: int = 2  # 1: every value appears; 2: every pair of values of two fields appears
    max_personas: int = 200


class PersonasResult(StageResult):
    as_of: str
    persona_count: int
    dimension_count: int  # condition fields the personas vary
    pairs_covered: int
    pairs_total: int
    uncovered_combinations: int
    personas_path: Path
    summary_path: Path
    diagnostics: dict


def run_personas(
    request: PersonasRequest, settings: Settings | None = None, progress: ProgressCallback | None = None,
) -> PersonasResult:
    """Write personas.jsonl and personas_summary.json for a schema."""
    with reporting("personas", progress):
        schema = load_profile_schema(request.schema_path)
        as_of = dt.date.fromisoformat(request.as_of) if request.as_of else dt.date.today()
        if request.max_personas < 1:
            raise ValueError("--max-personas must be positive")
        note("Synthesizing personas", "covering the condition values")
        personas, diagnostics = synthesize_personas(
            schema, as_of, seed=request.seed, strength=request.strength, max_personas=request.max_personas,
        )
        covered, total = pair_coverage(schema, personas)
        diagnostics["value_pairs_covered"] = {"covered": covered, "total": total}
        path = write_personas(personas, request.output / "personas.jsonl")
        summary = request.output / "personas_summary.json"
        atomic_write_text(summary, json.dumps(diagnostics, ensure_ascii=False, indent=2) + "\n")
        return PersonasResult(
            as_of=str(as_of), persona_count=len(personas), dimension_count=len(diagnostics["dimensions"]),
            pairs_covered=covered, pairs_total=total, uncovered_combinations=diagnostics["uncovered_combinations"],
            personas_path=path, summary_path=summary, diagnostics=diagnostics,
        )


# --- generate-personal ---------------------------------------------------------------------------

class GeneratePersonalRequest(CachedRequest):
    documents: Path
    output: Path = Path("outputs/personal")
    profile_schema: Path | None = None  # default: settings.personalization_profile_schema
    as_of: str | None = None  # default: settings.personalization_as_of, then today
    max_rules: int | None = None  # keep at most N rules spread across files (0 = all); default from settings
    personas_per_rule: int | None = None
    personal_basic: int | None = None  # also write N personal_basic questions; default from settings
    no_prefilter: bool = False  # send every chunk to rule extraction
    max_concurrency: int | None = None


class GeneratePersonalResult(StageResult):
    as_of: str
    question_count: int
    rule_count: int
    persona_count: int
    chunks_total: int
    chunks_skipped_by_prefilter: int
    model_calls: int  # rule-extraction calls (the question calls are counted in the diagnostics)
    questions_csv: Path
    questions_jsonl: Path
    rules_path: Path
    personas_path: Path
    diagnostics_path: Path
    diagnostics: dict  # rule-extraction and question accounting: every skip and rejection with its reason


def run_generate_personal(
    request: GeneratePersonalRequest, settings: Settings, progress: ProgressCallback | None = None,
) -> GeneratePersonalResult:
    """Rules from the documents, rule-driven personas and personal questions; one manifest records the stages."""
    with reporting("generate-personal", progress):
        llm, call_cache = open_llm(request, settings)
        schema_path = request.profile_schema
        if schema_path is None:
            if not settings.personalization_profile_schema:
                raise ValueError("generate-personal needs --profile-schema or personalization.profile_schema")
            schema_path = Path(settings.personalization_profile_schema)
            if not schema_path.is_absolute():
                schema_path = (request.config_dir or Path.cwd()).resolve() / schema_path
        as_of_text = request.as_of or settings.personalization_as_of
        as_of = dt.date.fromisoformat(as_of_text) if as_of_text else dt.date.today()
        choose = lambda requested, configured: configured if requested is None else requested
        max_rules = choose(request.max_rules, settings.personalization_max_rules)
        per_rule = choose(request.personas_per_rule, settings.personalization_personas_per_rule)
        basic = choose(request.personal_basic, settings.personalization_personal_basic_questions)
        concurrency = choose(request.max_concurrency, settings.max_concurrency)
        prefilter = settings.personalization_rule_prefilter and not request.no_prefilter
        if max_rules < 0 or basic < 0 or per_rule < 1 or concurrency < 1:
            raise ValueError("--max-rules and --personal-basic must be non-negative; --personas-per-rule and --max-concurrency positive")
        schema = load_profile_schema(schema_path)
        cache = make_analysis_cache(request, settings)
        seed = settings.personalization_seed
        output = request.output
        with RunManifest(
            output, command="generate-personal", settings=settings, inputs=[request.documents, schema_path],
            parameters={
                "as_of": as_of.isoformat(), "schema_fingerprint": schema_fingerprint(schema), "max_rules": max_rules,
                "personas_per_rule": per_rule, "personal_basic": basic, "rule_prefilter": prefilter, "rule_redraft": settings.personalization_rule_redraft, "seed": seed,
                "question_context_max_share": settings.personalization_question_context_max_share,
                "clarify_decision_max_copy": settings.personalization_clarify_decision_max_copy,
            },
        ) as manifest:
            note("Reading documents", "chunking the corpus")
            chunks, _ = cache.load_chunks(request.documents, settings.chunk_chars, settings.chunk_overlap_chars, True)
            note("Extracting rules", f"{len(chunks)} chunks")
            extraction = extract_rules(
                chunks, schema, llm, settings.generation_target, cache=cache, transport=settings.gemini_transport,
                prefilter=prefilter, max_rules=max_rules, max_concurrency=concurrency, seed=seed,
                bars=settings.rule_merge, redraft=settings.personalization_rule_redraft,
            )
            note("Building personal questions", f"{len(extraction.rules)} rules")
            base, _ = synthesize_personas(schema, as_of, seed=seed)
            result = build_personal_questions(
                extraction.rules, chunks, schema, llm, settings.generation_target, as_of, base,
                seed=seed, personas_per_rule=per_rule, personal_basic=basic, max_concurrency=concurrency,
                wording=settings.wording, context_max_share=settings.personalization_question_context_max_share,
                decision_max_copy=settings.personalization_clarify_decision_max_copy,
            )
            csv_path, jsonl_path = write_questions(result.questions, output)
            rules_path = write_rules(extraction.rules, output / "profile_rules.jsonl")
            personas_path = write_personas(result.personas, output / "personas.jsonl")
            diagnostics = {"rules": extraction.diagnostics, "questions": result.diagnostics}
            diagnostics_path = output / "personal_diagnostics.json"
            atomic_write_text(diagnostics_path, json.dumps(diagnostics, ensure_ascii=False, indent=2) + "\n")
            manifest.complete(
                question_count=len(result.questions), rule_count=len(extraction.rules), persona_count=len(result.personas),
                personal_diagnostics=diagnostics, cache=cache.summary(),
                llm_call_cache=call_cache.summary() if call_cache is not None else {"enabled": False},
                outputs=input_inventory([csv_path, jsonl_path, rules_path, personas_path, diagnostics_path]),
            )
        stats = extraction.diagnostics
        logger.info("command_completed command=generate-personal questions=%d output=%s", len(result.questions), output)
        return GeneratePersonalResult(
            as_of=str(as_of), question_count=len(result.questions), rule_count=len(extraction.rules),
            persona_count=len(result.personas), chunks_total=stats["chunks_total"],
            chunks_skipped_by_prefilter=stats["chunks_skipped_by_prefilter"], model_calls=stats["llm_calls"],
            questions_csv=csv_path, questions_jsonl=jsonl_path, rules_path=rules_path, personas_path=personas_path,
            diagnostics_path=diagnostics_path, diagnostics=diagnostics,
        )


STAGES = [
    Stage("profile-check", "Validate a profile schema and, optionally, a synthetic profile against it", ProfileCheckRequest,
          ProfileCheckResult, run_profile_check, calls_model=False, needs_settings=False),
    Stage("personas", "Write deterministic synthetic personas covering the profile schema's condition values", PersonasRequest,
          PersonasResult, run_personas, calls_model=False, needs_settings=False),
    Stage("generate-personal", "Extract profile-conditioned rules from the documents and ask them as synthetic personas",
          GeneratePersonalRequest, GeneratePersonalResult, run_generate_personal, calls_model=True),
]
