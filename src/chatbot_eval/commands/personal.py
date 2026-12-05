"""Personalization commands: `profile-check`, `personas` and `generate-personal`.

`profile-check` and `personas` are offline and need no config file; `generate-personal` extracts
profile-conditioned rules from the documents with a model and asks them as synthetic personas.
"""
from __future__ import annotations


import json
import logging
from pathlib import Path

from ..artifacts import (
    RunManifest, atomic_write_text, input_inventory,
)
from ..conditions import extract_rules, write_rules
from ..io import write_questions
from ..personal_questions import build_personal_questions
from ..personas import pair_coverage, synthesize_personas, write_personas
from ..profiles import derive, label_warnings, load_profile_schema, missing_keys, profile_errors, schema_fingerprint, unknown_keys, unlisted_value_keys

from .common import (
    Command, make_analysis_cache, open_llm, progress_on,
)

logger = logging.getLogger(__name__)


def _personas(args, settings) -> int:
    """Write personas.jsonl and personas_summary.json for a schema."""
    import datetime as dt

    schema = load_profile_schema(args.schema)
    as_of = dt.date.fromisoformat(args.as_of) if args.as_of else dt.date.today()
    if args.max_personas < 1:
        raise ValueError("--max-personas must be positive")
    personas, diagnostics = synthesize_personas(
        schema, as_of, seed=args.seed, strength=args.strength, max_personas=args.max_personas,
    )
    covered, total = pair_coverage(schema, personas)
    diagnostics["value_pairs_covered"] = {"covered": covered, "total": total}
    path = write_personas(personas, args.output / "personas.jsonl")
    summary = args.output / "personas_summary.json"
    atomic_write_text(summary, json.dumps(diagnostics, ensure_ascii=False, indent=2) + "\n")
    print(f"Wrote {len(personas)} synthetic personas over {len(diagnostics['dimensions'])} condition fields "
          f"({covered}/{total} value pairs covered) as of {as_of}.\nPersonas: {path}\nSummary: {summary}")
    if diagnostics["uncovered_combinations"]:
        print(f"Note: {diagnostics['uncovered_combinations']} combinations left uncovered; raise --max-personas.")
    return 0


def _generate_personal(args, settings) -> int:
    """Rules from the documents, rule-driven personas and personal questions; one manifest records the stages."""
    llm, call_cache = open_llm(args, settings)
    progress_enabled = progress_on(args, settings)
    import datetime as dt

    schema_path = args.profile_schema
    if schema_path is None:
        if not settings.personalization_profile_schema:
            raise ValueError("generate-personal needs --profile-schema or personalization.profile_schema")
        schema_path = Path(settings.personalization_profile_schema)
        if not schema_path.is_absolute():
            schema_path = args.config.resolve().parent / schema_path
    as_of_text = args.as_of or settings.personalization_as_of
    as_of = dt.date.fromisoformat(as_of_text) if as_of_text else dt.date.today()
    choose = lambda cli_value, configured: configured if cli_value is None else cli_value
    max_rules = choose(args.max_rules, settings.personalization_max_rules)
    per_rule = choose(args.personas_per_rule, settings.personalization_personas_per_rule)
    basic = choose(args.personal_basic, settings.personalization_personal_basic_questions)
    concurrency = choose(args.max_concurrency, settings.max_concurrency)
    prefilter = settings.personalization_rule_prefilter and not args.no_prefilter
    if max_rules < 0 or basic < 0 or per_rule < 1 or concurrency < 1:
        raise ValueError("--max-rules and --personal-basic must be non-negative; --personas-per-rule and --max-concurrency positive")
    schema = load_profile_schema(schema_path)
    cache = make_analysis_cache(args, settings)
    seed = settings.personalization_seed
    with RunManifest(
        args.output, command=args.command, settings=settings, inputs=[args.documents, schema_path],
        parameters={
            "as_of": as_of.isoformat(), "schema_fingerprint": schema_fingerprint(schema), "max_rules": max_rules,
            "personas_per_rule": per_rule, "personal_basic": basic, "rule_prefilter": prefilter, "seed": seed,
        },
    ) as manifest:
        chunks, _ = cache.load_chunks(args.documents, settings.chunk_chars, settings.chunk_overlap_chars, progress_enabled)
        extraction = extract_rules(
            chunks, schema, llm, settings.generation_target, cache=cache, transport=settings.gemini_transport,
            prefilter=prefilter, max_rules=max_rules, max_concurrency=concurrency, seed=seed,
            bars=settings.rule_merge,
        )
        base, _ = synthesize_personas(schema, as_of, seed=seed)
        result = build_personal_questions(
            extraction.rules, chunks, schema, llm, settings.generation_target, as_of, base,
            seed=seed, personas_per_rule=per_rule, personal_basic=basic, max_concurrency=concurrency,
        )
        csv_path, jsonl_path = write_questions(result.questions, args.output)
        rules_path = write_rules(extraction.rules, args.output / "profile_rules.jsonl")
        personas_path = write_personas(result.personas, args.output / "personas.jsonl")
        diagnostics = {"rules": extraction.diagnostics, "questions": result.diagnostics}
        diagnostics_path = args.output / "personal_diagnostics.json"
        atomic_write_text(diagnostics_path, json.dumps(diagnostics, ensure_ascii=False, indent=2) + "\n")
        manifest.complete(
            question_count=len(result.questions), rule_count=len(extraction.rules), persona_count=len(result.personas),
            personal_diagnostics=diagnostics, cache=cache.summary(),
            llm_call_cache=call_cache.summary() if call_cache is not None else {"enabled": False},
            outputs=input_inventory([csv_path, jsonl_path, rules_path, personas_path, diagnostics_path]),
        )
    stats = extraction.diagnostics
    print(
        f"Extracted {len(extraction.rules)} rules from {stats['chunks_total']} chunks "
        f"({stats['chunks_skipped_by_prefilter']} skipped by the prefilter, {stats['llm_calls']} model calls) "
        f"and wrote {len(result.questions)} questions for {len(result.personas)} personas as of {as_of}.\n"
        f"Silver CSV: {csv_path}\nProvenance JSONL: {jsonl_path}\nRules: {rules_path}\nPersonas: {personas_path}\n"
        f"Diagnostics: {diagnostics_path}"
    )
    if not extraction.rules:
        print("No rules were extracted; check the schema's condition fields against the documents (see diagnostics).")
    logger.info("command_completed command=generate-personal questions=%d output=%s", len(result.questions), args.output)
    return 0


def _profile_check(args, settings) -> int:
    """Print the schema summary and the problems of an optional profile; exit status 1 on problems."""
    import datetime as dt

    schema = load_profile_schema(args.schema)
    groups: dict[str, list[str]] = {}
    for item in schema.fields:
        groups.setdefault(item.group or "-", []).append(f"{item.key} ({item.type}, {item.use})")
    print(f"Schema {args.schema}: {len(schema.fields)} fields, {len(schema.derived)} derived, "
          f"{len(schema.condition_keys())} usable as conditions.")
    for group, items in groups.items():
        print(f"  {group}: " + ", ".join(items))
    if schema.derived:
        print("  derived: " + ", ".join(f"{item.key} ({item.derivation} {item.source})" for item in schema.derived))
    aliased = [item.key for item in schema.fields if item.aliases or item.label_aliases]
    aliased += [item.key for item in schema.derived if item.label_aliases]
    if aliased:
        print("  aliases (words the documents use): " + ", ".join(aliased))
    if schema.constraints:
        print("  persona constraints: " + ", ".join(constraint.kind for constraint in schema.constraints))
    for warning in label_warnings(schema):  # advice about names in question text (D85); never changes the exit status
        print(f"  warning: {warning}")
    if not args.profile:
        return 0
    profile = json.loads(args.profile.read_text(encoding="utf-8"))
    if not isinstance(profile, dict):
        raise ValueError(f"{args.profile}: a profile must be a JSON object")
    as_of = dt.date.fromisoformat(args.as_of) if args.as_of else dt.date.today()
    errors = profile_errors(schema, profile)
    derived = derive(schema, profile, as_of)
    print(f"Profile {args.profile}: {len(errors)} problem(s).")
    for error in errors:
        print(f"  error: {error}")
    if missing := missing_keys(schema, profile):
        print("  missing (allowed): " + ", ".join(missing))
    if unlisted := unlisted_value_keys(schema, profile):
        print("  value not in the listed values (open_values, so allowed; extend the list?): " + ", ".join(unlisted))
    if extra := unknown_keys(schema, profile):
        print("  not in the schema: " + ", ".join(extra))
    if derived:
        print(f"  derived at {as_of}: " + ", ".join(f"{key} {'ok' if value is not None else 'not computable'}" for key, value in derived.items()))
    return 1 if errors else 0


COMMANDS = {
    "profile-check": Command(_profile_check, needs_settings=False),
    "personas": Command(_personas, needs_settings=False),
    "generate-personal": Command(_generate_personal),
}
