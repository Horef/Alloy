"""Personalization commands: `profile-check`, `personas` and `generate-personal`.

Each parses its arguments into a stage request (`stages.personal`), runs the stage and prints what it returned;
`profile-check` and `personas` are offline and need no config file.
"""
from __future__ import annotations

from ..stages.personal import (
    GeneratePersonalRequest, PersonasRequest, ProfileCheckRequest, run_generate_personal, run_personas, run_profile_check,
)

from .common import Command, cli_progress, request_from_args


def _personas(args, settings) -> int:
    result = run_personas(request_from_args(PersonasRequest, args, schema_path=args.schema), settings, cli_progress(args, settings))
    print(f"Wrote {result.persona_count} synthetic personas over {result.dimension_count} condition fields "
          f"({result.pairs_covered}/{result.pairs_total} value pairs covered) as of {result.as_of}.\n"
          f"Personas: {result.personas_path}\nSummary: {result.summary_path}")
    if result.uncovered_combinations:
        print(f"Note: {result.uncovered_combinations} combinations left uncovered; raise --max-personas.")
    return 0


def _generate_personal(args, settings) -> int:
    result = run_generate_personal(request_from_args(GeneratePersonalRequest, args), settings, cli_progress(args, settings))
    print(
        f"Extracted {result.rule_count} rules from {result.chunks_total} chunks "
        f"({result.chunks_skipped_by_prefilter} skipped by the prefilter, {result.model_calls} model calls) "
        f"and wrote {result.question_count} questions for {result.persona_count} personas as of {result.as_of}.\n"
        f"Silver CSV: {result.questions_csv}\nProvenance JSONL: {result.questions_jsonl}\nRules: {result.rules_path}\n"
        f"Personas: {result.personas_path}\nDiagnostics: {result.diagnostics_path}"
    )
    if not result.rule_count:
        print("No rules were extracted; check the schema's condition fields against the documents (see diagnostics).")
    return 0


def _profile_check(args, settings) -> int:
    """Print the schema summary and the problems of an optional profile; exit status 1 on problems."""
    result = run_profile_check(request_from_args(ProfileCheckRequest, args, schema_path=args.schema), settings, cli_progress(args, settings))
    print(f"Schema {result.schema_path}: {result.field_count} fields, {result.derived_count} derived, "
          f"{result.condition_key_count} usable as conditions.")
    for group, items in result.groups.items():
        print(f"  {group}: " + ", ".join(f"{item.key} ({item.type}, {item.use})" for item in items))
    if result.derived:
        print("  derived: " + ", ".join(f"{item.key} ({item.derivation} {item.source})" for item in result.derived))
    if result.aliased:
        print("  aliases (words the documents use): " + ", ".join(result.aliased))
    if result.constraints:
        print("  persona constraints: " + ", ".join(result.constraints))
    for warning in result.warnings:  # advice about names in question text (D85); never changes the exit status
        print(f"  warning: {warning}")
    if result.profile_path is None:
        return 0
    print(f"Profile {result.profile_path}: {len(result.errors)} problem(s).")
    for error in result.errors:
        print(f"  error: {error}")
    if result.missing:
        print("  missing (allowed): " + ", ".join(result.missing))
    if result.unlisted_values:
        print("  value not in the listed values (open_values, so allowed; extend the list?): " + ", ".join(result.unlisted_values))
    if result.unknown_fields:
        print("  not in the schema: " + ", ".join(result.unknown_fields))
    if result.derived_status:
        print(f"  derived at {result.as_of}: " + ", ".join(f"{key} {'ok' if ok else 'not computable'}" for key, ok in result.derived_status.items()))
    return 0 if result.ok else 1


COMMANDS = {
    "profile-check": Command(_profile_check, needs_settings=False),
    "personas": Command(_personas, needs_settings=False),
    "generate-personal": Command(_generate_personal),
}
