"""Command-line entry point (`chatbot-eval`): parses arguments and wires the components together.

`build_parser()` defines the commands (`generate`, `plan`, `generate-prompt`, `evaluate`,
`evaluate-file`, `review-export`, `review-merge`, `revary`, `reground`, `add-broad`,
`convert-pdf`, `report`, `profile-check`, `personas`, `generate-personal`) and their options. `main(argv)` loads settings, builds the model stack
(`build_llm` picks the Gemini, OpenAI-compatible or Bedrock client; plus the seeded call cache and the generation journal), the corpus cache and the
chatbot adapter, runs the command, and records it in a run manifest. Commands that need no model do
not construct a client. Every command and option must appear in the README (a test checks).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
from collections import Counter
from dataclasses import replace
from pathlib import Path

from .adapters import HttpChatbotAdapter
from .artifacts import (
    EvaluationCheckpoint, RunManifest, StructuredCallCheckpoint, evaluation_fingerprint, atomic_write_text, file_sha256, input_inventory,
)
from .cache import CorpusAnalysisCache
from .config import load_settings
from .conditions import extract_rules, write_rules
from .evaluator import Evaluator, judge_contract_fingerprint
from .generator import GenerationOptions, SilverSetGenerator, generation_fingerprint, reground_fingerprint
from .graph import GraphBundle, derive_theme_clusters, derive_topic_clusters
from .graph_build import (
    GraphBuilder, graph_build_fingerprint, group_chunks_by_document, signals_fingerprint,
    theme_tagging_fingerprint, theme_vocabulary_fingerprint,
)
from .history import (
    discover_previous_run, read_current_prompt, read_evaluation_insights,
    read_evaluation_contract, read_evaluation_records,
)
from .insights import generate_insights, insights_fingerprint, write_insights
from .io import read_questions, write_evaluations, write_questions
from .llm import CachedStructuredLLM
from .llm_providers import build_llm
from .logging_utils import configure_logging
from .models import ChatbotResult, Outcome, QuestionForm, SECOND_VOTE_MODES, SilverQuestion, ThemeVocabulary
from .pdf_markdown import convert_path
from .personal_questions import build_personal_questions
from .personas import pair_coverage, synthesize_personas, write_personas
from .profiles import derive, load_profile_schema, missing_keys, profile_errors, schema_fingerprint, unknown_keys, unlisted_value_keys
from .planning import GenerationPlan, build_plan, plan_quotas, suggest_graph_parameters
from .prompt_generator import SystemPromptGenerator, prompt_generation_fingerprint, write_prompt_package
from .question_sets import assign_stable_ids, merge_question_sets
from .progress import track
from .prompt_policy import POLICY_VERSION
from .report import write_report
from .retrieval import CachedEmbedder, ModelEmbedder, PassageLookup
from .review import MergeDiagnostics, merge_review_file, write_review_file
from .results_io import ImportDiagnostics, ResultColumns, read_premade_results
from .contracts import cache_identity, model_endpoint, model_identity, records_hash
from .topics import infer_topics, topic_inference_fingerprint

logger = logging.getLogger(__name__)


def _ensure_config(path: Path) -> None:
    if path.exists():
        return
    example = Path("config.example.toml")
    if example.exists() and path.name == "config.toml":
        shutil.copyfile(example, path)
        raise SystemExit(f"Created {path}. Review it, create .env from .env.example, then rerun.")
    raise SystemExit(f"Config file not found: {path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="chatbot-eval", description="Generate and evaluate chatbot question sets")
    parser.add_argument("--config", type=Path, default=Path("config.toml"))
    parser.add_argument("--no-progress", action="store_true", help="Disable progress bars for production/non-interactive runs")
    parser.add_argument("--log-file", type=Path, help="Write operational logs to this file")
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], help="Logging verbosity")
    commands = parser.add_subparsers(dest="command", required=True)

    generate = commands.add_parser("generate", help="Generate a reviewable silver question set")
    generate.add_argument("--documents", type=Path, required=True)
    generate.add_argument("--output", type=Path, default=Path("outputs/questions"))
    generate.add_argument("--max-questions", type=int)
    generate.add_argument("--topic", help="Restrict generation to this requested topic")
    generate.add_argument("--topic-count", type=int, help="Maximum questions for --topic")
    generate.add_argument("--unanswerable-ratio", type=float)
    generate.add_argument("--user-variation-ratio", type=float, help="Share of the total set reserved for realistic user phrasings")
    generate.add_argument("--ambiguous-variation-share", type=float, help="Share of user variations that should require clarification")
    generate.add_argument("--sequential-ids", action="store_true", help="Use legacy Q0001-style run-local IDs")
    generate.add_argument(
        "--verify-answer-completeness", dest="verify_answer_completeness", action="store_true", default=None,
        help="Re-check each generated reference answer against question-targeted evidence to catch answers made incomplete by topic-driven chunk selection (one extra model call per answerable question)",
    )
    generate.add_argument(
        "--no-verify-answer-completeness", dest="verify_answer_completeness", action="store_false",
        help="Disable answer-completeness verification even if enabled in config",
    )
    generate.add_argument(
        "--exclude-questions", type=Path,
        help="Existing silver CSV/JSONL whose questions must not be generated again",
    )
    generate.add_argument(
        "--merge-into", type=Path,
        help="Existing silver CSV/JSONL to append the newly generated questions onto (existing questions and IDs kept verbatim, near-duplicates and their orphaned variants dropped). Ideal with --topic to add a focused subset.",
    )
    generate.add_argument("--resume", action="store_true", help="Resume successful structured generation calls")
    generate.add_argument("--checkpoint", type=Path, help="Generation-call checkpoint; defaults inside output")
    plan_source = generate.add_mutually_exclusive_group()
    plan_source.add_argument("--plan", type=Path, help="generation_plan.json from `plan` (possibly hand-edited); sets exact budgets and per-topic quotas, overriding --max-questions and the ratios")
    plan_source.add_argument("--auto-plan", action="store_true", help="Size the set automatically from the corpus (see `plan`) and save the plan in the output directory")
    generate.add_argument("--max-concurrency", type=int, help="Concurrent workers for knowledge-graph extraction, per-topic question generation, and embeddings; default is config value 1")
    _add_cache_arguments(generate)

    plan = commands.add_parser(
        "plan",
        help="Measure a knowledge base and propose an editable question-set size and split (generation_plan.json)",
    )
    plan.add_argument("--documents", type=Path, required=True)
    plan.add_argument("--output", type=Path, default=Path("outputs/plan"))
    plan.add_argument("--auto-graph", action="store_true", help="Apply the suggested topic granularity and window size instead of the configured ones")
    plan.add_argument("--max-concurrency", type=int, help="Concurrent workers for knowledge-graph extraction")
    plan.add_argument(
        "--themes-from", type=Path,
        help="Earlier generation_plan.json whose theme vocabulary to keep, so after document edits only the changed documents are re-tagged and unchanged themes keep their names",
    )
    _add_cache_arguments(plan)

    generate_prompt = commands.add_parser("generate-prompt", help="Generate a reviewable Hebrew system prompt from a document base")
    generate_prompt.add_argument("--documents", type=Path, required=True)
    generate_prompt.add_argument("--output", type=Path, default=Path("outputs/prompt"))
    generate_prompt.add_argument("--assistant-name", default="העוזר הדיגיטלי")
    generate_prompt.add_argument("--audience", default="משתמשי הארגון")
    generate_prompt.add_argument("--previous-run", type=Path, help="Previous Alloy output directory or evaluation_details.jsonl used as improvement evidence")
    generate_prompt.add_argument("--insights", type=Path, help="Optional evaluation_insights.json; overrides insights discovered in --previous-run")
    generate_prompt.add_argument("--current-prompt", type=Path, help="Current prompt file, prompt_package.json, or prompt output directory")
    generate_prompt.add_argument("--instruction-profile", choices=["compact", "guided"])
    generate_prompt.add_argument("--answer-policy", choices=["balanced", "conservative"])
    _add_cache_arguments(generate_prompt)

    evaluate = commands.add_parser("evaluate", help="Call a chatbot and judge its responses")
    evaluate.add_argument("--questions", type=Path, required=True)
    evaluate.add_argument("--chatbot-url", required=True)
    evaluate.add_argument("--deployment-id", default="", help="Nonsecret identity for chatbot prompt/model/tenant deployment; change when behavior or routing changes")
    evaluate.add_argument("--output", type=Path, default=Path("outputs/evaluation"))
    evaluate.add_argument("--question-field", default="question")
    evaluate.add_argument("--answer-field", default="answer", help="Dotted response path, e.g. data.answer")
    evaluate.add_argument("--context-field", default="retrieved_context", help="Dotted response path")
    evaluate.add_argument("--header", action="append", default=[], help="HTTP header as Name=Value; repeatable")
    evaluate.add_argument("--approved-only", action="store_true")
    evaluate.add_argument("--generate-insights", action="store_true", help="Generate an optional Hebrew cross-result insights block")
    evaluate.add_argument("--hide-correct-answer-metrics", action="store_true", help="Hide correct-answer metrics from the report summary and topic table")
    evaluate.add_argument("--resume", action="store_true", help="Resume completed rows from a compatible checkpoint")
    evaluate.add_argument("--checkpoint", type=Path, help="Checkpoint JSONL path; defaults inside the output directory")
    evaluate.add_argument("--compare-with", type=Path, help="Previous Alloy output directory or evaluation_details.jsonl to compare in the report")
    evaluate.add_argument("--soft-compare", action="store_true", help="Show approximate deltas on matched questions even when the benchmark or evaluation contract changed; warnings remain but are informational")
    evaluate.add_argument("--retry-errors", action="store_true", help="Retry checkpointed chatbot/judge errors while preserving successes")
    evaluate.add_argument("--max-concurrency", type=int, help="Concurrent chatbot/judge workers; default is config value 1")
    evaluate.add_argument("--documents", type=Path, help="Document root the questions were generated from; the judge then reads full source chunks and knowledge-base passages instead of 500-character excerpts")
    evaluate.add_argument("--second-vote", choices=SECOND_VOTE_MODES, help="Judge uncertain rows a second time and keep the harsher or the more lenient outcome, or off; default is config evaluation.second_vote")
    _add_cache_arguments(evaluate)

    evaluate_file = commands.add_parser("evaluate-file", help="Judge premade chatbot questions and answers")
    evaluate_file.add_argument("--results", type=Path, required=True, help="Input .xlsx, .csv, or .jsonl file")
    evaluate_file.add_argument("--sheet", help="Excel sheet name; defaults to the active sheet")
    evaluate_file.add_argument("--output", type=Path, default=Path("outputs/file-evaluation"))
    evaluate_file.add_argument("--question-column")
    evaluate_file.add_argument("--expected-answer-column")
    evaluate_file.add_argument("--answer-column")
    evaluate_file.add_argument("--source-column")
    evaluate_file.add_argument("--id-column")
    evaluate_file.add_argument("--topic-column")
    evaluate_file.add_argument("--answerable-column")
    evaluate_file.add_argument("--error-column")
    evaluate_file.add_argument("--expected-behavior-column")
    evaluate_file.add_argument("--question-form-column")
    evaluate_file.add_argument("--parent-question-id-column")
    evaluate_file.add_argument("--question-type-column")
    evaluate_file.add_argument("--difficulty-column")
    evaluate_file.add_argument("--reference-claims-column")
    evaluate_file.add_argument("--supporting-quotes-column")
    evaluate_file.add_argument("--reference-sources-column")
    evaluate_file.add_argument("--infer-topics", action="store_true", help="Infer consistent Hebrew topics with Gemini when no topic column exists")
    evaluate_file.add_argument("--generate-insights", action="store_true", help="Generate an optional Hebrew cross-result insights block")
    evaluate_file.add_argument("--hide-correct-answer-metrics", action="store_true", help="Hide correct-answer metrics from the report summary and topic table")
    evaluate_file.add_argument("--strict", action="store_true", help="Fail if any imported row is invalid or skipped")
    evaluate_file.add_argument("--resume", action="store_true", help="Resume completed rows from a compatible checkpoint")
    evaluate_file.add_argument("--checkpoint", type=Path, help="Checkpoint JSONL path; defaults inside the output directory")
    evaluate_file.add_argument("--compare-with", type=Path, help="Previous Alloy output directory or evaluation_details.jsonl to compare in the report")
    evaluate_file.add_argument("--soft-compare", action="store_true", help="Show approximate deltas on matched questions even when the benchmark or evaluation contract changed; warnings remain but are informational")
    evaluate_file.add_argument("--retry-errors", action="store_true", help="Retry checkpointed judge errors while preserving other rows")
    evaluate_file.add_argument("--max-concurrency", type=int, help="Concurrent judge workers; default is config value 1")
    evaluate_file.add_argument("--documents", type=Path, help="Document root the questions were generated from; the judge then reads full source chunks and knowledge-base passages instead of 500-character excerpts")
    evaluate_file.add_argument("--second-vote", choices=SECOND_VOTE_MODES, help="Judge uncertain rows a second time and keep the harsher or the more lenient outcome, or off; default is config evaluation.second_vote")
    _add_cache_arguments(evaluate_file)

    review_export = commands.add_parser(
        "review-export", help="Export a human-readable review file from a generated silver question set",
    )
    review_export.add_argument("--questions", type=Path, required=True, help="Silver CSV or JSONL to export for review")
    review_export.add_argument("--output", type=Path, default=Path("outputs/review"), help="Destination for the review CSV/.md")
    review_export.add_argument("--name", default="questions_for_review", help="Base filename (stem) for the exported CSV/.md, e.g. 'questions_for_review_corpus_a'")
    review_export.add_argument("--hebrew-columns", action="store_true", help="Write Hebrew column headers for reviewers (the 'id' column stays English); review-merge reads either language")
    review_export.add_argument("--include-anchors", action="store_true", help="Also export anchor (canonical intent) rows; by default they appear only as each variant's parent_question")

    review_merge = commands.add_parser(
        "review-merge",
        help="Merge an edited human review file back onto the canonical silver set, preserving technical columns",
    )
    review_merge.add_argument("--canonical", type=Path, required=True, help="Original silver JSONL/CSV that holds all technical columns")
    review_merge.add_argument("--review", type=Path, required=True, help="Edited questions_for_review.csv")
    review_merge.add_argument("--output", type=Path, default=Path("outputs/questions-reviewed"), help="Destination for the merged silver CSV/JSONL")

    revary = commands.add_parser(
        "revary",
        help="Regenerate only the derived user variations (natural-user and ambiguous) on an existing silver set, keeping canonical and boundary questions",
    )
    revary.add_argument("--questions", type=Path, required=True, help="Silver CSV/JSONL whose variations should be regenerated")
    revary.add_argument("--output", type=Path, default=Path("outputs/questions-revaried"), help="Destination for the refreshed silver CSV/JSONL")
    revary.add_argument("--variation-count", type=int, help="Total variants to generate; defaults to the number previously present")
    revary.add_argument("--ambiguous-variation-share", type=float, help="Share of variants that should be ambiguous; defaults to config value")
    revary.add_argument("--exclude-questions", type=Path, help="Existing silver CSV/JSONL whose questions must not be reproduced as variants")
    revary.add_argument("--mode", choices=["standard", "user_facing"], help="Variation mode; defaults to config generation.mode. user_facing gives every canonical and boundary question one natural phrasing and makes it an anchor")
    revary.add_argument("--keep-existing", action="store_true", help="Keep existing variants (and their review state) and only add missing ones")
    revary.add_argument("--documents", type=Path, help="Document root; with generation.verify_unanswerable, boundary rewrites are re-checked against the whole corpus")
    _add_cache_arguments(revary)

    reground = commands.add_parser(
        "reground",
        help="Regenerate only the grounding (sources, quotes, reference claims) for human-edited questions against the documents",
    )
    reground.add_argument("--questions", type=Path, required=True, help="Silver CSV/JSONL containing questions to re-ground")
    reground.add_argument("--documents", type=Path, required=True, help="Document root the questions were generated from")
    reground.add_argument("--output", type=Path, default=Path("outputs/questions-regrounded"), help="Destination for the regrounded silver CSV/JSONL")
    reground.add_argument("--all", action="store_true", help="Re-ground every answerable question, not only those marked needs_reground")
    reground.add_argument("--evidence-limit", type=int, default=12, help="Maximum candidate chunks offered to the model per question")
    reground.add_argument(
        "--no-rewrite", action="store_true",
        help="Refuse an answer that cannot be grounded as written instead of rewriting it from the documents",
    )
    _add_cache_arguments(reground)

    add_broad = commands.add_parser(
        "add-broad",
        help="Add broad overview questions (corpus, population, and per-topic) to an existing silver set without regenerating it",
    )
    add_broad.add_argument("--questions", type=Path, required=True, help="Silver CSV/JSONL to extend; its existing broad questions are replaced")
    add_broad.add_argument("--documents", type=Path, required=True, help="Document root the set was generated from")
    add_broad.add_argument("--output", type=Path, default=Path("outputs/questions-broad"), help="Destination for the extended silver CSV/JSONL")
    add_broad.add_argument("--plan", type=Path, help="generation_plan.json the set was generated with, so the same topics are used")
    add_broad.add_argument("--max-concurrency", type=int, help="Concurrent broad-question calls; default is config value")
    _add_cache_arguments(add_broad)

    convert = commands.add_parser(
        "convert-pdf", help="Convert PDFs to Markdown for the knowledge base (local and offline, or Gemini-assisted)",
    )
    convert.add_argument("--input", type=Path, required=True, help="A PDF file or a folder searched recursively for PDFs")
    convert.add_argument("--output", type=Path, default=Path("outputs/markdown"), help="Destination folder; the input layout is mirrored as .md files")
    convert.add_argument("--backend", choices=["local", "gemini"], help="Conversion backend; default is config conversion.backend")
    convert.add_argument("--pages-per-call", type=int, help="Pages sent per Gemini call; default is config value")
    convert.add_argument("--ocr", choices=["auto", "off"], help="OCR pages without a usable text layer with Tesseract when installed")
    convert.add_argument("--max-concurrency", type=int, help="Concurrent Gemini calls per document; default is config value")
    _add_cache_arguments(convert)

    report = commands.add_parser("report", help="Regenerate a report from completed Alloy evaluation JSONL")
    report.add_argument("--results", type=Path, required=True, help="Current output directory or evaluation_details.jsonl")
    report.add_argument("--output", type=Path, default=Path("outputs/report"))
    report.add_argument("--compare-with", type=Path, help="Previous output directory or evaluation_details.jsonl")
    report.add_argument("--insights", type=Path, help="Optional evaluation_insights.json or its output directory")
    report.add_argument("--hide-correct-answer-metrics", action="store_true")
    report.add_argument("--soft-compare", action="store_true", help="Show approximate deltas on matched questions even when the benchmark or evaluation contract changed; warnings remain but are informational")

    profile_check = commands.add_parser(
        "profile-check", help="Validate a profile schema and, optionally, a synthetic profile JSON against it (offline, no config needed)",
    )
    profile_check.add_argument("--schema", type=Path, required=True, help="Profile schema TOML or JSON (see profile_schema.example.toml)")
    profile_check.add_argument("--profile", type=Path, help="A profile JSON as the chatbot receives it; only field names are printed, never values")
    profile_check.add_argument("--as-of", help="Date (YYYY-MM-DD) for derived fields; default today")

    personas = commands.add_parser(
        "personas", help="Write deterministic synthetic personas covering the profile schema's condition values (offline, no config needed)",
    )
    personas.add_argument("--schema", type=Path, required=True, help="Profile schema TOML or JSON")
    personas.add_argument("--output", type=Path, default=Path("outputs/personas"), help="Destination for personas.jsonl and personas_summary.json")
    personas.add_argument("--as-of", help="Date (YYYY-MM-DD) the personas' derived values hold at; default today. Pin it: answers depend on it")
    personas.add_argument("--seed", type=int, default=0, help="Seed of the covering-array search")
    personas.add_argument("--strength", type=int, choices=[1, 2], default=2, help="1: every value appears; 2: every pair of values of two fields appears")
    personas.add_argument("--max-personas", type=int, default=200, help="Upper bound; combinations left uncovered are reported")

    personal = commands.add_parser(
        "generate-personal",
        help="Generate personal_integration questions: extract profile-conditioned rules from the documents and ask them as synthetic personas",
    )
    personal.add_argument("--documents", type=Path, required=True, help="Document root to extract rules from")
    personal.add_argument("--output", type=Path, default=Path("outputs/personal"), help="Destination for the silver CSV/JSONL, profile_rules.jsonl, personas.jsonl and diagnostics")
    personal.add_argument("--profile-schema", type=Path, help="Profile schema TOML or JSON; default is config personalization.profile_schema")
    personal.add_argument("--as-of", help="Date (YYYY-MM-DD) the personas' derived values hold at; default is config personalization.as_of, then today")
    personal.add_argument("--max-rules", type=int, help="Keep at most N rules, spread across files (cost cap, 0 = all); default is config personalization.max_rules")
    personal.add_argument("--personas-per-rule", type=int, help="Personas per rule; default is config personalization.personas_per_rule")
    personal.add_argument("--personal-basic", type=int, help="Also write N personal_basic questions answered from the persona alone; default is config personalization.personal_basic_questions")
    personal.add_argument("--no-prefilter", action="store_true", help="Send every chunk to rule extraction instead of only chunks naming a profile field or value")
    personal.add_argument("--max-concurrency", type=int, help="Concurrent rule-extraction and question calls; default is config value")
    _add_cache_arguments(personal)
    return parser


def _personas(args) -> int:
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


def _generate_personal(args, settings, llm, call_cache, progress_enabled: bool) -> int:
    """Rules from the documents, rule-driven personas and personal questions; one manifest records the stages."""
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
    cache = _analysis_cache(args, settings)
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


def _profile_check(args) -> int:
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


def _add_cache_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--cache-dir", type=Path, help="Override the shared local workflow cache directory")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--refresh-cache", action="store_true", help="Recompute and replace matching workflow cache entries")
    group.add_argument("--no-cache", action="store_true", help="Do not read or write the workflow cache")
    parser.add_argument(
        "--keep-stale-cache", action="store_true",
        help="Keep superseded cache entries. By default the cache is swept after a run so entries "
             "no longer matching the current corpus and settings are deleted.",
    )


def _graph_settings(settings) -> dict:
    return {
        "max_cluster_size": settings.max_cluster_size, "max_graph_topics": settings.max_graph_topics,
        "max_cluster_nodes": settings.max_cluster_nodes,
    }


def _make_plan(chunks, bundle: GraphBundle, settings) -> GenerationPlan:
    graph = {"used": _graph_settings(settings), "suggested": suggest_graph_parameters(
        len(chunks), questions_per_call=settings.questions_per_call,
    )}
    return build_plan(
        chunks, bundle.topics, settings.planning_parameters(), graph=graph,
        theme_vocabulary=bundle.theme_vocabulary,
    )


def _plan_vocabulary(plan: GenerationPlan | None) -> ThemeVocabulary | None:
    """The theme vocabulary a plan pins, or None to derive one."""
    if plan is None or not plan.theme_vocabulary:
        return None
    return ThemeVocabulary.model_validate({"themes": plan.theme_vocabulary})


def _write_plan(plan: GenerationPlan, output_dir: Path) -> Path:
    path = output_dir / "generation_plan.json"
    atomic_write_text(path, plan.model_dump_json(indent=2) + "\n")
    return path


def _print_plan(plan: GenerationPlan) -> None:
    totals = plan.totals
    print(
        f"Corpus: {plan.corpus['documents']} documents, {plan.corpus['chunks']} chunks, "
        f"{plan.corpus['information_units']} information units, {plan.corpus['topics']} topics.\n"
        f"Proposed set: {totals['total']} questions = {totals['canonical']} canonical + "
        f"{totals['natural_user']} natural + {totals['ambiguous']} ambiguous + {totals['boundary']} boundary "
        f"(~{totals['estimated_model_calls']} model calls with all checks)."
    )
    for topic in plan.topics:
        print(f"  {topic.canonical:4d} canonical {topic.boundary:3d} boundary  {topic.chunks:3d} chunks  {topic.name}")
    suggested = plan.graph.get("suggested", {})
    if suggested and {k: suggested[k] for k in plan.graph["used"]} != plan.graph["used"]:
        print(f"Suggested graph settings (use `plan --auto-graph` to apply): {suggested}")


def _workflow_cache(args, settings, corpus_root: Path | None = None) -> CorpusAnalysisCache:
    if getattr(args, "cache_dir", None) is not None:
        directory = args.cache_dir
    else:
        configured = Path(settings.cache_directory)
        directory = configured if configured.is_absolute() else args.config.resolve().parent / configured
    enabled = settings.cache_enabled and not getattr(args, "no_cache", False)
    if enabled and corpus_root is not None and directory.resolve().is_relative_to(corpus_root.resolve()):
        raise ValueError("The cache directory must be outside --documents so cache files cannot become corpus inputs")
    return CorpusAnalysisCache(
        directory,
        enabled=enabled,
        refresh=getattr(args, "refresh_cache", False),
        prune=not getattr(args, "keep_stale_cache", False),
        model_identity=cache_identity(settings),
    )


def _call_cache(args, settings, llm) -> CachedStructuredLLM | None:
    """Persistent response cache for seeded calls; unseeded sampling is never served from cache."""
    if settings.seed is None:
        return None
    cache = _workflow_cache(args, settings)
    if not cache.enabled:
        return None
    identity = hashlib.sha256(json.dumps(cache_identity(settings), sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return CachedStructuredLLM(llm, cache.directory / "llm_calls" / f"{identity}.jsonl", read=not cache.refresh)


def _embedder(settings, llm, cache: CorpusAnalysisCache, concurrency: int = 4) -> CachedEmbedder | None:
    """Optional embedding model for hybrid retrieval and semantic dedup, with a persistent store."""
    if not settings.embedding_model:
        return None
    path = None
    if cache.enabled:
        identity = hashlib.sha256(json.dumps({
            "model": settings.embedding_model, "dimensions": settings.embedding_dimensions,
            "transport": settings.gemini_transport,
            "endpoint": model_endpoint(settings, direct=""),
        }, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        path = cache.directory / "embeddings" / f"{identity}.jsonl"
    return CachedEmbedder(ModelEmbedder(
        llm, settings.embedding_model, concurrency=concurrency, dimensions=settings.embedding_dimensions or None,
    ), path)


def _analysis_cache(args, settings) -> CorpusAnalysisCache:
    if getattr(args, "output", None) and args.output.resolve().is_relative_to(args.documents.resolve()):
        raise ValueError("The output directory must be outside --documents")
    return _workflow_cache(args, settings, args.documents)


def _judge_knowledge_base(args, settings, cache, progress_enabled: bool) -> PassageLookup | None:
    """The knowledge base the evaluation judge reads full evidence from (``--documents``), if given."""
    if args.documents is None:
        return None
    if args.output.resolve().is_relative_to(args.documents.resolve()):
        raise ValueError("The output directory must be outside --documents")
    chunks, _ = cache.load_chunks(args.documents, settings.chunk_chars, settings.chunk_overlap_chars, progress_enabled)
    return PassageLookup(chunks)


def _judge_evidence_contract(settings, knowledge_base: PassageLookup | None) -> dict:
    """Judge-evidence settings and the knowledge-base identity, part of the evaluation contract."""
    return {
        "max_evidence_chars": settings.judge_max_evidence_chars,
        "kb_passages": settings.judge_kb_passages if knowledge_base else 0,
        "claim_passages": settings.judge_claim_passages if knowledge_base else 0,
        "verify_false_claims": settings.judge_verify_false_claims,
        "verify_evidence_chars": settings.judge_verify_evidence_chars,
        "too_much_extraneous_claims": settings.too_much_extraneous_claims,
        "second_vote": settings.second_vote,
        "second_vote_numbers": settings.second_vote_numbers if settings.second_vote != "off" else False,
        "verify_model": settings.verify_target if settings.judge_verify_false_claims or settings.second_vote != "off" else "",
        "knowledge_base_sha256": knowledge_base.fingerprint() if knowledge_base else "",
    }


def _second_vote_totals(records) -> dict:
    """Second-vote counts (D20) and the models that made the verification calls (D19) and second votes, for the run manifest."""
    scored = [record.scores for record in records if record.scores]
    return {
        "second_vote_calls": sum(scores.second_vote_calls for scores in scored),
        "votes_disagree": sum(scores.votes_disagree for scores in scored),
        "second_vote_errors": sum(bool(scores.second_vote_error) for scores in scored),
        "verification_models": sorted({scores.verification_model for scores in scored if scores.verification_model}),
        "second_vote_models": sorted({scores.second_vote_model for scores in scored if scores.second_vote_model}),
    }


def _build_graph_bundle(
    chunks, cache, settings, llm, progress_enabled, *, max_concurrency: int = 1,
    theme_vocabulary: ThemeVocabulary | None = None,
) -> GraphBundle:
    """Build (or reuse) the corpus knowledge graph and its labeled topics.

    Node signals are extracted incrementally per document (unchanged documents reuse cached
    signals); the assembled graph and its topic labels are then cached as a unit. This is the
    single entry point both ``generate`` and ``generate-prompt`` use so they share one graph.
    Per-document signal extraction is the parallelizable step: with ``max_concurrency > 1`` the
    cache extracts cache-missed documents in a thread pool. A supplied ``theme_vocabulary`` (pinned
    by a plan) is used instead of deriving one from the current corpus.
    """
    builder = GraphBuilder(llm, settings.generation_target, progress_enabled)
    chunks_by_document = group_chunks_by_document(chunks)

    # Theme layer: theme mode implies theme extraction. Build the controlled theme vocabulary once
    # from per-chunk summaries, then tag each chunk with one theme in a cheap follow-up pass.
    theme_mode = settings.topic_mode == "theme"
    want_themes = theme_mode or settings.extract_themes
    base_signals = cache.load_node_signals(
        chunks_by_document,
        model=settings.generation_target, transport=settings.gemini_transport,
        batch_chunks=settings.graph_extraction_batch_chunks,
        implementation_sha256=signals_fingerprint(),
        extract=lambda document, doc_chunks: builder.extract_document_signals(
            document, doc_chunks, settings.graph_extraction_batch_chunks,
        ),
        max_concurrency=max_concurrency,
    )
    signals = base_signals
    if want_themes:
        summaries = [base_signals[c.id].summary for c in chunks if c.id in base_signals]
        if theme_vocabulary is None or not theme_vocabulary.themes:
            theme_vocabulary = cache.load_theme_vocabulary(
                chunks, model=settings.generation_target, transport=settings.gemini_transport,
                max_themes=settings.max_theme_vocabulary, implementation_sha256=theme_vocabulary_fingerprint(),
                build=lambda: builder.build_theme_vocabulary(chunks, summaries, settings.max_theme_vocabulary),
            )
        else:
            logger.info("theme_vocabulary_pinned themes=%d", len(theme_vocabulary.themes))
        if not theme_vocabulary.themes:
            logger.warning("theme_vocabulary_empty; topics fall back to entity clustering")
        else:
            # Keying each document on its base signals means re-extracted signals are re-tagged.
            base_keys = {
                document: hashlib.sha256(json.dumps(
                    [base_signals[c.id].model_dump(mode="json") for c in doc_chunks if c.id in base_signals],
                    ensure_ascii=False, sort_keys=True,
                ).encode("utf-8")).hexdigest()
                for document, doc_chunks in chunks_by_document.items()
            }
            signals = cache.load_node_signals(
                chunks_by_document,
                model=settings.generation_target, transport=settings.gemini_transport,
                batch_chunks=settings.graph_extraction_batch_chunks,
                implementation_sha256=theme_tagging_fingerprint(),
                extract=lambda document, doc_chunks: builder.assign_document_themes(
                    document, doc_chunks, base_signals, theme_vocabulary,
                    settings.graph_extraction_batch_chunks * 3,
                ),
                max_concurrency=max_concurrency,
                theme_signature="|".join(sorted(t.name for t in theme_vocabulary.themes)),
                document_key_extra=base_keys,
            )

    def build() -> GraphBundle:
        graph = builder.assemble_graph(
            chunks, signals, keyphrase_overlap_threshold=settings.keyphrase_overlap_threshold,
        )
        if theme_mode:
            clusters = derive_theme_clusters(
                graph, max_topics=settings.max_graph_topics,
                max_cluster_size=settings.max_cluster_size,
                min_cluster_edge_weight=settings.min_cluster_edge_weight,
            )
        else:
            clusters = derive_topic_clusters(
                graph, min_cluster_nodes=settings.min_cluster_nodes, max_topics=settings.max_graph_topics,
                min_cluster_edge_weight=settings.min_cluster_edge_weight,
                max_cluster_size=settings.max_cluster_size,
            )
        topics = builder.label_topics(graph, clusters)
        return GraphBundle(graph, topics)

    bundle = cache.load_graph(
        chunks, signals,
        model=settings.generation_target, transport=settings.gemini_transport,
        keyphrase_overlap_threshold=settings.keyphrase_overlap_threshold,
        max_topics=settings.max_graph_topics, min_cluster_nodes=settings.min_cluster_nodes,
        clustering_params={
            "min_cluster_edge_weight": settings.min_cluster_edge_weight,
            "max_cluster_size": settings.max_cluster_size,
            "topic_mode": settings.topic_mode,
        },
        implementation_sha256=graph_build_fingerprint(),
        build=build,
    )
    if want_themes and theme_vocabulary is not None:
        bundle.theme_vocabulary = [theme.model_dump(mode="json") for theme in theme_vocabulary.themes]
    return bundle


def _graph_topics_as_candidates(bundle: GraphBundle):
    """Adapt graph topics to the ``TopicCandidate`` shape the prompt generator expects.

    ``generate-prompt`` reasons over topic name/description/importance and the source IDs behind
    each topic; a graph topic's ``node_ids`` are exactly those source IDs, so the adapter is a
    faithful, lossless projection that lets the prompt pipeline stay unchanged.
    """
    from .models import TopicCandidate

    return [
        TopicCandidate(
            name=topic.name, description=topic.description,
            importance=topic.importance, source_ids=list(topic.node_ids),
        )
        for topic in bundle.topics
    ]


def _headers(values: list[str]) -> dict[str, str]:
    result = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Invalid --header {value!r}; expected Name=Value")
        key, content = value.split("=", 1)
        result[key] = os.path.expandvars(content)
    return result


def _optional_insights(args, records, llm, model, *, cache, settings):
    status = {"status": "disabled", "records_sha256": records_hash(records)}
    status_path = args.output / "evaluation_insights_status.json"
    def save():
        args.insights_status = status.copy()
        atomic_write_text(status_path, json.dumps(status, ensure_ascii=False, indent=2))
    if not args.generate_insights:
        save()
        return None, None
    try:
        insights = cache.load_insights(
            records, model=model, transport=settings.gemini_transport,
            max_prompt_chars=settings.insights_max_prompt_chars,
            implementation_sha256=insights_fingerprint(),
            discover=lambda: generate_insights(records, llm, model, max_prompt_chars=settings.insights_max_prompt_chars),
        )
        path = write_insights(insights, args.output)
        status.update(status="generated", insights_sha256=file_sha256(path))
        save()
        return insights, path
    except Exception as exc:
        logger.error("insight_generation_failed error_type=%s; continuing without insights", type(exc).__name__)
        status.update(status="failed", error_type=type(exc).__name__)
        save()
        return None, None


def _write_generation_diagnostics(diagnostics: dict, output_dir: Path) -> Path:
    """Persist final generation accounting without changing the generator API."""
    path = output_dir / "generation_diagnostics.json"
    atomic_write_text(path, json.dumps(diagnostics, ensure_ascii=False, indent=2) + "\n")
    return path


def _checkpointed_evaluation(
    args, items, evaluator: Evaluator, *, premade: bool, contract: dict,
):
    run_signature = hashlib.sha256(
        json.dumps(contract, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    fingerprints = {
        question.id: evaluation_fingerprint(question, result if premade else None, contract=contract)
        for question, result in items
    }
    checkpoint = EvaluationCheckpoint(
        args.checkpoint or args.output / "evaluation_checkpoint.jsonl",
        fingerprints,
        resume=args.resume,
        run_signature=run_signature,
        rows={question.id: (question, result if premade else None) for question, result in items},
    )
    completed = checkpoint.load() if args.resume else {}
    judge_retries = []
    if args.retry_errors:
        retry_ids = {
            identifier for identifier, record in completed.items()
            if record.outcome == Outcome.JUDGE_ERROR
            or (not premade and record.outcome == Outcome.CHATBOT_ERROR)
        }
        for identifier in sorted(retry_ids):
            previous = completed.pop(identifier)
            if not premade and previous.outcome == Outcome.JUDGE_ERROR:
                judge_retries.append((previous.question, previous.result))
        logger.info("evaluation_retry_errors selected_count=%d", len(retry_ids))
    retry_judge_ids = {q.id for q, _ in judge_retries}
    pending = [(question, result) for question, result in items
               if question.id not in completed and question.id not in retry_judge_ids]
    logger.info(
        "evaluation_resume_state completed=%d pending=%d checkpoint=%s",
        len(completed), len(pending), checkpoint.path,
    )
    if premade:
        new_records = evaluator.judge_results(pending, on_record=checkpoint.append) if pending else []
    else:
        new_records = evaluator.evaluate([question for question, _ in pending], on_record=checkpoint.append) if pending else []
    if judge_retries:
        new_records.extend(evaluator.judge_results(judge_retries, on_record=checkpoint.append))
    for question, _ in items:
        if question.id in completed:
            completed[question.id].question.topic = question.topic
    by_id = {**completed, **{record.question.id: record for record in new_records}}
    return [by_id[question.id] for question, _ in items], len(completed), checkpoint.path


def _convert_pdf(args, settings, llm, progress_enabled: bool, call_cache=None) -> int:
    backend = args.backend or settings.conversion_backend
    pages_per_call = settings.conversion_pages_per_call if args.pages_per_call is None else args.pages_per_call
    concurrency = settings.max_concurrency if args.max_concurrency is None else args.max_concurrency
    if pages_per_call < 1 or concurrency < 1:
        raise ValueError("--pages-per-call and --max-concurrency must be positive")
    if not args.input.exists():
        raise ValueError(f"Input not found: {args.input}")
    if args.input.is_dir() and args.output.resolve().is_relative_to(args.input.resolve()):
        raise ValueError("The output folder must be outside --input, or the PDFs and their Markdown would both be read as corpus")
    ocr = args.ocr or settings.conversion_ocr
    # Reports live in a hidden folder so the output can be used directly as --documents.
    report_dir = args.output / ".alloy"
    with RunManifest(
        report_dir, command=args.command, settings=settings, inputs=[args.input],
        parameters={"backend": backend, "pages_per_call": pages_per_call, "ocr": ocr, "max_concurrency": concurrency},
    ) as manifest:
        reports = convert_path(
            args.input, args.output, backend=backend, llm=llm, model=settings.conversion_target,
            pages_per_call=pages_per_call, min_recall=settings.conversion_min_recall,
            min_precision=settings.conversion_min_precision, ocr=ocr,
            ocr_languages=settings.conversion_ocr_languages, max_concurrency=concurrency,
            progress=lambda files: track(files, enabled=progress_enabled, description="Converting PDFs", total=len(files)),
        )
        report_path = report_dir / "conversion_report.json"
        atomic_write_text(report_path, json.dumps(reports, ensure_ascii=False, indent=2) + "\n")
        converted = [report for report in reports if "error" not in report]
        manifest.complete(
            converted=len(converted), failed=len(reports) - len(converted),
            pages_needing_ocr={r["source"]: r["pages_needing_ocr"] for r in converted if r["pages_needing_ocr"]},
            llm_call_cache=call_cache.summary() if call_cache is not None else {"enabled": False},
            outputs=input_inventory([path for path in args.output.rglob("*.md") if ".alloy" not in path.parts]),
        )
    methods: Counter = Counter()
    for report in converted:
        methods.update(report["methods"])
    print(
        f"Converted {len(converted)} of {len(reports)} PDFs to Markdown in {args.output} ({backend}); "
        f"pages by method: {dict(methods)}.\nReport: {report_path}"
    )
    needing_ocr = sum(len(report["pages_needing_ocr"]) for report in converted)
    if needing_ocr:
        print(f"{needing_ocr} page(s) had no text layer and need OCR (install Tesseract with Hebrew data, or use --backend gemini).")
    if len(converted) < len(reports):
        print("Some PDFs failed to convert; see the report.")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if getattr(args, "retry_errors", False) and not args.resume:
        raise ValueError("--retry-errors requires --resume")
    if args.command == "generate" and args.resume and args.refresh_cache:
        raise ValueError("generate --resume cannot be combined with --refresh-cache; start a fresh run instead")
    if args.command == "profile-check":
        return _profile_check(args)
    if args.command == "personas":
        return _personas(args)
    _ensure_config(args.config)
    offline_commands = {"report", "review-export", "review-merge"}
    if args.command == "convert-pdf":
        configured = load_settings(args.config, require_api_key=False)
        if (args.backend or configured.conversion_backend) == "local":
            offline_commands.add("convert-pdf")
    settings = load_settings(args.config, require_api_key=args.command not in offline_commands)
    if getattr(args, "second_vote", None):
        settings = replace(settings, second_vote=args.second_vote)
    log_path = args.log_file or (Path(settings.log_file) if settings.log_file else None)
    configure_logging(log_path, args.log_level or settings.log_level)
    progress_enabled = settings.progress_enabled and not args.no_progress
    logger.info("command_started command=%s progress_enabled=%s", args.command, progress_enabled)
    if args.command == "report":
        records = read_evaluation_records(args.results)
        previous_records = read_evaluation_records(args.compare_with) if args.compare_with else None
        current_contract = read_evaluation_contract(args.results)
        previous_contract = read_evaluation_contract(args.compare_with) if args.compare_with else None
        insights = read_evaluation_insights(args.insights) if args.insights else None
        inputs = [args.results] + ([args.compare_with] if args.compare_with else []) + ([args.insights] if args.insights else [])
        with RunManifest(
            args.output, command=args.command, settings=settings, inputs=inputs,
            parameters={
                "compare_with": bool(args.compare_with),
                "show_correct_answer_metrics": not args.hide_correct_answer_metrics,
                "soft_compare": args.soft_compare,
            },
        ) as manifest:
            summary_json, report_html = write_report(
                records, args.output, insights,
                show_correct_answer_metrics=not args.hide_correct_answer_metrics,
                previous_records=previous_records,
                current_contract=current_contract, previous_contract=previous_contract,
                soft_compare=args.soft_compare, canonical_scoring=settings.canonical_scoring,
            )
            manifest.complete(record_count=len(records), outputs=input_inventory([summary_json, report_html]))
        print(f"Generated report from {len(records)} completed records.\nSummary: {summary_json}\nReport: {report_html}")
        if previous_records:
            print(f"Compared with {len(previous_records)} previous records.")
        return 0

    if args.command == "review-export":
        questions = read_questions(args.questions)
        with RunManifest(
            args.output, command=args.command, settings=settings, inputs=[args.questions],
            parameters={"question_count": len(questions), "hebrew_columns": args.hebrew_columns, "name": args.name},
        ) as manifest:
            review_csv, review_md = write_review_file(
                questions, args.output, hebrew_columns=args.hebrew_columns, basename=args.name,
                include_anchors=args.include_anchors,
            )
            manifest.complete(
                question_count=len(questions),
                outputs=input_inventory([review_csv, review_md]),
            )
        exported = len(questions) if args.include_anchors else sum(not q.anchor for q in questions)
        print(
            f"Exported {exported} questions for human review"
            + (f" ({len(questions) - exported} anchors shown as parent_question)" if exported < len(questions) else "")
            + f".\nEdit this file: {review_csv}\nRead-only view: {review_md}\n"
            "After review, run 'review-merge' with the original silver file to rebuild the full technical set."
        )
        logger.info("command_completed command=review-export question_count=%d output=%s", len(questions), args.output)
        return 0

    if args.command == "review-merge":
        canonical = read_questions(args.canonical)
        merge_diagnostics = MergeDiagnostics()
        merged = merge_review_file(canonical, args.review, diagnostics=merge_diagnostics)
        with RunManifest(
            args.output, command=args.command, settings=settings, inputs=[args.canonical, args.review],
            parameters={"merge_diagnostics": merge_diagnostics.as_dict()},
        ) as manifest:
            csv_path, jsonl_path = write_questions(merged, args.output)
            manifest.complete(
                question_count=len(merged),
                merge_diagnostics=merge_diagnostics.as_dict(),
                outputs=input_inventory([csv_path, jsonl_path]),
            )
        print(
            f"Merged {len(merged)} reviewed questions from {merge_diagnostics.canonical_total} canonical.\n"
            f"Reviewer removed {merge_diagnostics.deleted_by_reviewer}; edited {merge_diagnostics.content_edited}; "
            f"{merge_diagnostics.factual_edits_flagged} factual edits flagged for re-grounding.\n"
            f"Reviewed silver CSV: {csv_path}\nProvenance JSONL: {jsonl_path}"
        )
        if merge_diagnostics.factual_edits_flagged:
            print(
                "Note: questions whose question/expected_answer text was edited had their approval "
                "downgraded to 'needs_reground' because stored sources and claims may no longer match."
            )
        logger.info("command_completed command=review-merge merged=%d output=%s", len(merged), args.output)
        return 0

    if args.command == "convert-pdf" and "convert-pdf" in offline_commands:
        return _convert_pdf(args, settings, None, progress_enabled)

    llm = build_llm(settings)
    call_cache = _call_cache(args, settings, llm)
    if call_cache is not None:
        llm = call_cache
    if args.command == "convert-pdf":
        return _convert_pdf(args, settings, llm, progress_enabled, call_cache)

    if args.command == "generate-personal":
        return _generate_personal(args, settings, llm, call_cache, progress_enabled)

    if args.command == "generate-prompt":
        profile = args.instruction_profile or settings.prompt_instruction_profile
        answer_policy = args.answer_policy or settings.prompt_answer_policy
        previous_records = None
        previous_insights = None
        if args.previous_run:
            previous_records, previous_insights = discover_previous_run(args.previous_run)
        if args.insights:
            previous_insights = read_evaluation_insights(args.insights)
        current_prompt = read_current_prompt(args.current_prompt) if args.current_prompt else ""
        cache = _analysis_cache(args, settings)
        prompt_inputs = [args.documents]
        prompt_inputs.extend(path for path in (args.previous_run, args.insights, args.current_prompt) if path)
        with RunManifest(
            args.output, command=args.command, settings=settings, inputs=prompt_inputs,
            parameters={
                "assistant_name": args.assistant_name, "audience": args.audience,
                "uses_previous_results": bool(previous_records),
                "uses_previous_insights": bool(previous_insights),
                "uses_current_prompt": bool(current_prompt), "instruction_profile": profile, "answer_policy": answer_policy,
                "prompt_generation_fingerprint": prompt_generation_fingerprint(), "policy_version": POLICY_VERSION,
                "cache_enabled": cache.enabled, "refresh_cache": cache.refresh,
            },
        ) as manifest:
            chunks, chunk_key = cache.load_chunks(
                args.documents, settings.chunk_chars, settings.chunk_overlap_chars, progress_enabled,
            )
            bundle = _build_graph_bundle(chunks, cache, settings, llm, progress_enabled)
            topics = _graph_topics_as_candidates(bundle)
            prompt_generator = SystemPromptGenerator(
                llm, settings.generation_target,
                document_context_chars=settings.prompt_max_document_chars,
                evaluation_context_chars=settings.prompt_max_evaluation_chars,
                auxiliary_context_chars=settings.prompt_max_auxiliary_chars,
                instruction_profile=profile, answer_policy=answer_policy,
            )
            package = cache.load_prompt_package(
                chunk_key=chunk_key, topics=topics,
                assistant_name=args.assistant_name, audience=args.audience,
                previous_records=previous_records or [], previous_insights=previous_insights,
                current_prompt=current_prompt, model=settings.generation_target,
                transport=settings.gemini_transport,
                document_context_chars=settings.prompt_max_document_chars,
                evaluation_context_chars=settings.prompt_max_evaluation_chars,
                auxiliary_context_chars=settings.prompt_max_auxiliary_chars,
                instruction_profile=profile, answer_policy=answer_policy,
                implementation_sha256=prompt_generation_fingerprint(),
                generate=lambda: prompt_generator.generate(
                    chunks, topics, assistant_name=args.assistant_name, audience=args.audience,
                    previous_records=previous_records, previous_insights=previous_insights,
                    current_prompt=current_prompt,
                ),
            )
            prompt_path, package_path = write_prompt_package(package, args.output)
            manifest.complete(
                topic_count=len(topics), chunk_count=len(chunks),
                prompt_generation_fingerprint=prompt_generation_fingerprint(), policy_version=package.policy_version,
                cache=cache.summary(),
                outputs=input_inventory([prompt_path, package_path]),
            )
        print(f"Generated a reviewable system prompt across {len(topics)} discovered topics.")
        print(f"System prompt: {prompt_path}\nReview package: {package_path}")
        logger.info("command_completed command=generate-prompt topic_count=%d output=%s", len(topics), args.output)
        return 0

    if args.command == "revary":
        questions = read_questions(args.questions)
        excluded_questions = ()
        if args.exclude_questions:
            excluded_questions = tuple(q.question for q in read_questions(args.exclude_questions))
        ambiguous_share = (
            settings.ambiguous_variation_share if args.ambiguous_variation_share is None
            else args.ambiguous_variation_share
        )
        if not 0 <= ambiguous_share <= 1:
            raise ValueError("--ambiguous-variation-share must be in [0, 1]")
        if args.variation_count is not None and args.variation_count < 0:
            raise ValueError("--variation-count must be non-negative")
        mode = args.mode or settings.generation_mode
        cache = _workflow_cache(args, settings)
        with RunManifest(
            args.output, command=args.command, settings=settings,
            inputs=[args.questions] + ([args.documents] if args.documents else []),
            parameters={
                "total_questions": len(questions),
                "variation_count": args.variation_count,
                "ambiguous_variation_share": ambiguous_share,
                "mode": mode, "keep_existing": args.keep_existing,
                "verify_boundary_variants": bool(args.documents and settings.verify_unanswerable),
                "generation_fingerprint": generation_fingerprint(),
            },
        ) as manifest:
            generator = SilverSetGenerator(
                llm, settings.generation_target, progress_enabled,
                embedder=_embedder(settings, llm, cache), min_quote_words=settings.min_quote_words,
                max_consecutive_call_failures=settings.max_consecutive_call_failures,
            )
            boundary_check = None
            if args.documents and settings.verify_unanswerable:
                chunks, _ = _analysis_cache(args, settings).load_chunks(
                    args.documents, settings.chunk_chars, settings.chunk_overlap_chars, progress_enabled,
                )
                revary_rejected: Counter = Counter()
                boundary_check = lambda text: generator.answerable_in_corpus(  # noqa: E731
                    text, chunks, evidence_limit=settings.unanswerable_evidence_limit,
                    tolerate=settings.continue_on_call_failure, rejected=revary_rejected,
                )
            merged, revary_diagnostics = generator.regenerate_variations(
                questions,
                variation_budget=args.variation_count,
                ambiguous_variation_share=ambiguous_share,
                max_candidate_rounds=settings.max_candidate_rounds,
                excluded_questions=excluded_questions,
                stable_question_ids=settings.stable_question_ids,
                batch_size=settings.variation_batch_size,
                semantic_duplicate_threshold=settings.semantic_duplicate_threshold,
                continue_on_call_failure=settings.continue_on_call_failure,
                mode=mode, keep_existing=args.keep_existing, boundary_check=boundary_check,
            )
            if boundary_check is not None:
                revary_diagnostics["boundary_check_rejected"] = dict(revary_rejected)
            csv_path, jsonl_path = write_questions(merged, args.output)
            manifest.complete(
                question_count=len(merged), revary_diagnostics=revary_diagnostics,
                llm_call_cache=call_cache.summary() if call_cache is not None else {"enabled": False},
                outputs=input_inventory([csv_path, jsonl_path]),
            )
        print(
            f"Regenerated variations ({mode}): kept {revary_diagnostics['canonical_kept']} canonical"
            f" and {revary_diagnostics['previous_variants_kept']} existing variants, "
            f"dropped {revary_diagnostics['previous_variants_dropped']} old variants, "
            f"created {revary_diagnostics['new_variants']} new "
            f"({revary_diagnostics['new_variants_by_form']}); {revary_diagnostics['anchors']} anchors.\n"
            f"Silver CSV: {csv_path}\nProvenance JSONL: {jsonl_path}\n"
            "New variants are review_status=pending; review and approve them before evaluating."
        )
        logger.info("command_completed command=revary question_count=%d output=%s", len(merged), args.output)
        return 0

    if args.command == "reground":
        all_questions = read_questions(args.questions)
        if args.all:
            targets = [q for q in all_questions if q.answerable and q.expected_behavior.value == "answer"]
        else:
            targets = [q for q in all_questions if q.review_status.lower() == "needs_reground"]
        if not targets:
            selector = "answerable answer-task" if args.all else "needs_reground"
            raise SystemExit(f"No {selector} questions found in {args.questions}; nothing to re-ground.")
        cache = _analysis_cache(args, settings)
        with RunManifest(
            args.output, command=args.command, settings=settings,
            inputs=[args.questions, args.documents],
            parameters={
                "target_count": len(targets), "total_questions": len(all_questions),
                "reground_all": args.all, "evidence_limit": args.evidence_limit, "rewrite": not args.no_rewrite,
                "reground_fingerprint": reground_fingerprint(),
                "cache_enabled": cache.enabled, "refresh_cache": cache.refresh,
            },
        ) as manifest:
            chunks, _ = cache.load_chunks(
                args.documents, settings.chunk_chars, settings.chunk_overlap_chars, progress_enabled,
            )
            generator = SilverSetGenerator(
                llm, settings.generation_target, progress_enabled, embedder=_embedder(settings, llm, cache), min_quote_words=settings.min_quote_words,
                max_consecutive_call_failures=settings.max_consecutive_call_failures,
            )
            target_ids = {q.id for q in targets}
            regrounded_count = 0
            rewritten_ids: list[str] = []
            failures: list[dict] = []
            merged: list[SilverQuestion] = []
            for question in all_questions:
                if question.id not in target_ids:
                    merged.append(question)
                    continue
                updated, reason = generator.reground_one(
                    question, chunks, evidence_limit=args.evidence_limit, rewrite=not args.no_rewrite,
                )
                if updated is not None:
                    merged.append(updated)
                    regrounded_count += 1
                    if reason == "reference_rewritten":
                        rewritten_ids.append(question.id)
                else:
                    # Keep the original row untouched; record why it could not be regrounded.
                    merged.append(question)
                    failures.append({"id": question.id, "reason": reason})
                    logger.warning("reground_failed id=%s reason=%s", question.id, reason)
            csv_path, jsonl_path = write_questions(merged, args.output)
            manifest.complete(
                question_count=len(merged), regrounded=regrounded_count,
                rewritten=len(rewritten_ids), rewritten_ids=rewritten_ids[:200],
                failed=len(failures), failures=failures[:50],
                reground_fingerprint=reground_fingerprint(),
                cache=cache.summary(),
                outputs=input_inventory([csv_path, jsonl_path]),
            )
        print(
            f"Re-grounded {regrounded_count}/{len(targets)} targeted questions"
            f"{f' ({len(rewritten_ids)} with the answer rewritten from the documents)' if rewritten_ids else ''}.\n"
            f"Silver CSV: {csv_path}\nProvenance JSONL: {jsonl_path}"
        )
        if failures:
            print(
                f"{len(failures)} question(s) could not be re-grounded and were left unchanged "
                "(still marked needs_reground). See run_manifest.json for reasons."
            )
        print(
            "Re-grounded questions were reset to review_status=pending; review and approve them "
            "before evaluating with --approved-only."
        )
        logger.info("command_completed command=reground regrounded=%d output=%s", regrounded_count, args.output)
        return 0

    if args.command == "add-broad":
        questions = read_questions(args.questions)
        broad_plan = GenerationPlan.model_validate_json(args.plan.read_text(encoding="utf-8")) if args.plan else None
        if broad_plan is not None:
            settings = replace(settings, **broad_plan.graph["used"])
        concurrency = settings.max_concurrency if args.max_concurrency is None else args.max_concurrency
        if concurrency < 1:
            raise ValueError("--max-concurrency must be positive")
        cache = _analysis_cache(args, settings)
        kept = [q for q in questions if q.question_form != QuestionForm.BROAD]
        with RunManifest(
            args.output, command=args.command, settings=settings,
            inputs=[args.questions, args.documents] + ([args.plan] if args.plan else []),
            parameters={
                "broad_corpus_questions": settings.broad_corpus_questions,
                "broad_population_limit": settings.broad_population_limit,
                "broad_min_key_points": settings.broad_min_key_points,
                "replaced_broad": len(questions) - len(kept),
            },
        ) as manifest:
            chunks, _ = cache.load_chunks(args.documents, settings.chunk_chars, settings.chunk_overlap_chars, progress_enabled)
            bundle = _build_graph_bundle(
                chunks, cache, settings, llm, progress_enabled, max_concurrency=concurrency,
                theme_vocabulary=_plan_vocabulary(broad_plan),
            )
            generator = SilverSetGenerator(llm, settings.generation_target, progress_enabled, embedder=_embedder(settings, llm, cache),
                                       min_quote_words=settings.min_quote_words,
                                       max_consecutive_call_failures=settings.max_consecutive_call_failures)
            rejected: Counter = Counter()
            broad = generator.generate_broad(
                chunks, bundle, corpus_questions=settings.broad_corpus_questions,
                population_limit=settings.broad_population_limit, min_points=settings.broad_min_key_points,
                existing=tuple(q.question for q in kept), concurrency=concurrency,
                tolerate=settings.continue_on_call_failure, rejected=rejected,
            )
            if settings.stable_question_ids:
                assign_stable_ids(broad, reserved={q.id for q in kept})
            csv_path, jsonl_path = write_questions(kept + broad, args.output)
            diagnostics = {
                "added": len(broad), "by_level": dict(Counter(q.broad_level for q in broad)),
                "rejected": dict(rejected),
            }
            manifest.complete(
                question_count=len(kept) + len(broad), broad_diagnostics=diagnostics, cache=cache.summary(),
                llm_call_cache=call_cache.summary() if call_cache is not None else {"enabled": False},
                outputs=input_inventory([csv_path, jsonl_path]),
            )
        print(
            f"Added {len(broad)} broad questions ({diagnostics['by_level']}) to {len(kept)} existing ones.\n"
            f"Silver CSV: {csv_path}\nProvenance JSONL: {jsonl_path}"
        )
        logger.info("command_completed command=add-broad added=%d output=%s", len(broad), args.output)
        return 0

    if args.command == "plan":
        concurrency = settings.max_concurrency if args.max_concurrency is None else args.max_concurrency
        if concurrency < 1:
            raise ValueError("--max-concurrency must be positive")
        if args.auto_graph:
            chunks_for_size, _ = _analysis_cache(args, settings).load_chunks(
                args.documents, settings.chunk_chars, settings.chunk_overlap_chars, False,
            )
            suggested = suggest_graph_parameters(len(chunks_for_size), questions_per_call=settings.questions_per_call)
            settings = replace(settings, **{key: suggested[key] for key in _graph_settings(settings)})
        pinned_themes = _plan_vocabulary(
            GenerationPlan.model_validate_json(args.themes_from.read_text(encoding="utf-8")) if args.themes_from else None,
        )
        if args.themes_from and pinned_themes is None:
            raise ValueError(f"{args.themes_from} has no theme vocabulary to reuse")
        cache = _analysis_cache(args, settings)
        with RunManifest(
            args.output, command=args.command, settings=settings,
            inputs=[args.documents] + ([args.themes_from] if args.themes_from else []),
            parameters={
                "auto_graph": args.auto_graph, "planning": settings.planning_parameters().__dict__,
                "themes_from": bool(args.themes_from),
            },
        ) as manifest:
            chunks, _ = cache.load_chunks(args.documents, settings.chunk_chars, settings.chunk_overlap_chars, progress_enabled)
            bundle = _build_graph_bundle(
                chunks, cache, settings, llm, progress_enabled, max_concurrency=concurrency, theme_vocabulary=pinned_themes,
            )
            generation_plan = _make_plan(chunks, bundle, settings)
            plan_path = _write_plan(generation_plan, args.output)
            manifest.complete(totals=generation_plan.totals, cache=cache.summary(), outputs=input_inventory([plan_path]))
        _print_plan(generation_plan)
        print(f"Plan: {plan_path}\nEdit per-topic numbers or totals as needed, then run: generate --plan {plan_path}")
        return 0

    if args.command == "generate":
        if args.topic and (args.plan or args.auto_plan):
            raise ValueError("--plan/--auto-plan size the whole corpus; do not combine them with --topic")
        generation_plan = GenerationPlan.model_validate_json(args.plan.read_text(encoding="utf-8")) if args.plan else None
        if generation_plan is not None:
            # The plan's quotas only fit the topics its graph settings produce.
            settings = replace(settings, **generation_plan.graph["used"])
        maximum = settings.max_questions if args.max_questions is None else args.max_questions
        if maximum < 1:
            raise ValueError("--max-questions must be positive")
        ratio = settings.unanswerable_ratio if args.unanswerable_ratio is None else args.unanswerable_ratio
        if not 0 <= ratio < 1:
            raise ValueError("--unanswerable-ratio must be in [0, 1)")
        variation_ratio = settings.user_variation_ratio if args.user_variation_ratio is None else args.user_variation_ratio
        ambiguous_share = settings.ambiguous_variation_share if args.ambiguous_variation_share is None else args.ambiguous_variation_share
        if not 0 <= variation_ratio < 1:
            raise ValueError("--user-variation-ratio must be in [0, 1)")
        if not 0 <= ambiguous_share <= 1:
            raise ValueError("--ambiguous-variation-share must be in [0, 1]")
        if ratio + variation_ratio >= 1:
            raise ValueError("unanswerable_ratio + user_variation_ratio must be below 1")
        if args.topic_count is not None and args.topic_count < 1:
            raise ValueError("--topic-count must be positive")
        manifest_inputs = [args.documents] + [
            path for path in (args.exclude_questions, args.merge_into, args.plan) if path
        ]
        cache = _analysis_cache(args, settings)
        with RunManifest(
            args.output, command=args.command, settings=settings, inputs=manifest_inputs,
            parameters={
                "max_questions": maximum, "topic": args.topic, "topic_count": args.topic_count,
                "unanswerable_ratio": ratio, "user_variation_ratio": variation_ratio,
                "ambiguous_variation_share": ambiguous_share,
                "stable_question_ids": settings.stable_question_ids and not args.sequential_ids,
                "question_type_targets": settings.question_type_targets,
                "verify_answer_completeness": (
                    settings.verify_answer_completeness if args.verify_answer_completeness is None
                    else args.verify_answer_completeness
                ),
                "max_concurrency": settings.max_concurrency if args.max_concurrency is None else args.max_concurrency,
                "embedding_model": settings.embedding_model,
                "verify_unanswerable": settings.verify_unanswerable,
                "closed_book_check": settings.closed_book_check,
                "audience": settings.audience,
                "seed": settings.seed,
                "continue_on_call_failure": settings.continue_on_call_failure,
                "min_quote_words": settings.min_quote_words,
                "max_consecutive_call_failures": settings.max_consecutive_call_failures,
                "cache_enabled": cache.enabled, "refresh_cache": cache.refresh,
                "resume": args.resume,
            },
        ) as manifest:
            chunks, chunk_key = cache.load_chunks(
                args.documents, settings.chunk_chars, settings.chunk_overlap_chars, progress_enabled,
            )
            excluded_questions = ()
            if args.exclude_questions:
                excluded_questions = tuple(q.question for q in read_questions(args.exclude_questions))
                logger.info("generation_exclusions_loaded count=%d", len(excluded_questions))
            merge_into_questions = read_questions(args.merge_into) if args.merge_into else []
            if merge_into_questions:
                # Avoid regenerating questions already present in the target set.
                excluded_questions = excluded_questions + tuple(q.question for q in merge_into_questions)
                logger.info("generation_merge_target_loaded count=%d", len(merge_into_questions))
            options = GenerationOptions(
                max_questions=maximum, batch_chunks=settings.batch_chunks,
                min_topic_questions=settings.min_topic_questions, max_topic_share=settings.max_topic_share,
                unanswerable_ratio=ratio, user_variation_ratio=variation_ratio,
                ambiguous_variation_share=ambiguous_share,
                max_candidate_rounds=settings.max_candidate_rounds,
                stable_question_ids=settings.stable_question_ids and not args.sequential_ids,
                question_type_targets=tuple(settings.question_type_targets.items()),
                requested_topic=args.topic, requested_topic_count=args.topic_count,
                excluded_questions=excluded_questions,
                verify_answer_completeness=(
                    settings.verify_answer_completeness if args.verify_answer_completeness is None
                    else args.verify_answer_completeness
                ),
                completeness_evidence_limit=settings.completeness_evidence_limit,
                max_cluster_nodes=settings.max_cluster_nodes,
                semantic_duplicate_threshold=settings.semantic_duplicate_threshold,
                verify_unanswerable=settings.verify_unanswerable,
                unanswerable_evidence_limit=settings.unanswerable_evidence_limit,
                closed_book_check=settings.closed_book_check,
                continue_on_call_failure=settings.continue_on_call_failure,
                variation_batch_size=settings.variation_batch_size,
                questions_per_call=settings.questions_per_call,
                context_nodes=settings.context_nodes,
                mode=settings.generation_mode,
                broad_questions=settings.broad_questions,
                broad_corpus_questions=settings.broad_corpus_questions,
                broad_population_limit=settings.broad_population_limit,
                broad_min_key_points=settings.broad_min_key_points,
                audience=settings.audience,
                concurrency=settings.max_concurrency if args.max_concurrency is None else args.max_concurrency,
            )
            # The knowledge graph is built (incrementally) before the question-generation calls, and
            # is not part of the checkpointed generation calls: its own per-document signal cache and
            # graph cache already make it cheap to reuse across runs.
            graph_concurrency = settings.max_concurrency if args.max_concurrency is None else args.max_concurrency
            if graph_concurrency < 1:
                raise ValueError("--max-concurrency must be positive")
            bundle = _build_graph_bundle(
                chunks, cache, settings, llm, progress_enabled, max_concurrency=graph_concurrency,
                theme_vocabulary=_plan_vocabulary(generation_plan),
            )
            plan_path = None
            if args.auto_plan:
                generation_plan = _make_plan(chunks, bundle, settings)
                plan_path = _write_plan(generation_plan, args.output)
                _print_plan(generation_plan)
            if generation_plan is not None:
                budgets, topic_quotas, boundary_quotas = plan_quotas(generation_plan, bundle.topics)
                options = replace(
                    options, planned_budgets=budgets, topic_quotas=topic_quotas, boundary_quotas=boundary_quotas,
                    max_cluster_nodes=settings.max_cluster_nodes,
                )
                manifest.data["parameters"]["plan"] = {"totals": generation_plan.totals, "source": (
                    str(args.plan) if args.plan else "auto"
                )}
            generation_signature = hashlib.sha256(json.dumps({
                "chunk_key": chunk_key,
                # Concurrency does not change the output, so a run may resume with a different value.
                "options": {key: value for key, value in options.__dict__.items() if key != "concurrency"},
                "topics": [t.name for t in bundle.topics],
                "model": settings.generation_target,
                "embedding_model": settings.embedding_model,
                "seed": settings.seed,
                "min_quote_words": settings.min_quote_words,
                "transport": settings.gemini_transport, "model_identity": model_identity(settings),
                "implementation": generation_fingerprint(),
            }, ensure_ascii=False, sort_keys=True, default=list).encode("utf-8")).hexdigest()
            generation_checkpoint = args.checkpoint or args.output / "generation_checkpoint.jsonl"
            generation_llm = StructuredCallCheckpoint(
                generation_checkpoint, llm, signature=generation_signature, resume=args.resume,
            )
            generator = SilverSetGenerator(
                generation_llm, settings.generation_target, progress_enabled,
                embedder=_embedder(settings, llm, cache, concurrency=graph_concurrency),
                min_quote_words=settings.min_quote_words,
                max_consecutive_call_failures=settings.max_consecutive_call_failures,
            )
            questions, topics = generator.generate(chunks, options, bundle=bundle)
            generation_diagnostics = dict(generator.last_generation_diagnostics)
            if bundle.theme_vocabulary:
                generation_diagnostics["theme_vocabulary"] = [theme["name"] for theme in bundle.theme_vocabulary]
            merge_diagnostics = None
            if merge_into_questions:
                questions, merge_diagnostics = merge_question_sets(
                    merge_into_questions, questions,
                    stable_question_ids=settings.stable_question_ids and not args.sequential_ids,
                )
                generation_diagnostics["merge"] = merge_diagnostics
            csv_path, jsonl_path = write_questions(questions, args.output)
            diagnostics_path = _write_generation_diagnostics(generation_diagnostics, args.output)
            manifest.complete(
                question_count=len(questions), topic_count=len(topics), chunk_count=len(chunks),
                generation_diagnostics=generation_diagnostics,
                cache=cache.summary(),
                resumed_generation=args.resume,
                llm_call_cache=call_cache.summary() if call_cache is not None else {"enabled": False},
                outputs=input_inventory(
                    [csv_path, jsonl_path, diagnostics_path, generation_checkpoint] + ([plan_path] if plan_path else []),
                ),
            )
        if merge_diagnostics:
            print(
                f"Generated {merge_diagnostics['new_generated']} questions and merged into "
                f"{merge_diagnostics['existing_kept']} existing "
                f"({merge_diagnostics['new_added']} added, {merge_diagnostics['new_dropped_duplicate']} dropped as duplicates); "
                f"{merge_diagnostics['merged_total']} total."
            )
        else:
            print(f"Generated {len(questions)} questions across {len(topics)} discovered topics.")
        print(f"Review CSV: {csv_path}\nProvenance JSONL: {jsonl_path}\nGeneration diagnostics: {diagnostics_path}")
        generated_count = merge_diagnostics["new_generated"] if merge_diagnostics else len(questions)
        requested_total = generation_diagnostics.get("planned_total", maximum)
        if generated_count < requested_total:
            print(
                f"Note: generated fewer than planned ({generated_count}/{requested_total}); "
                "see topic_shortfalls and rejected in the generation diagnostics."
            )
        logger.info("command_completed command=generate question_count=%d output=%s", len(questions), args.output)
        return 0

    if args.command == "evaluate-file":
        previous_records = read_evaluation_records(args.compare_with) if args.compare_with else None
        previous_contract = read_evaluation_contract(args.compare_with) if args.compare_with else None
        columns = ResultColumns(
            question=args.question_column, expected_answer=args.expected_answer_column,
            answer=args.answer_column, source=args.source_column, id=args.id_column,
            topic=args.topic_column, answerable=args.answerable_column, error=args.error_column,
            expected_behavior=args.expected_behavior_column, question_form=args.question_form_column,
            parent_question_id=args.parent_question_id_column, question_type=args.question_type_column,
            difficulty=args.difficulty_column, reference_claims=args.reference_claims_column,
            supporting_quotes=args.supporting_quotes_column, reference_sources=args.reference_sources_column,
        )
        import_diagnostics = ImportDiagnostics()
        pairs = read_premade_results(
            args.results, sheet_name=args.sheet, columns=columns, progress_enabled=progress_enabled,
            strict=args.strict, diagnostics=import_diagnostics,
        )
        if settings.canonical_scoring == "exclude":
            pairs = [(question, result) for question, result in pairs if not question.anchor]
        concurrency = settings.max_concurrency if args.max_concurrency is None else args.max_concurrency
        if concurrency < 1:
            raise ValueError("--max-concurrency must be positive")
        cache = _workflow_cache(args, settings, args.documents)
        judge_kb = _judge_knowledge_base(args, settings, cache, progress_enabled)

        class NeverCalledAdapter:
            def ask(self, question: SilverQuestion) -> ChatbotResult:
                raise RuntimeError("Premade evaluation must not invoke a chatbot")

        with RunManifest(
            args.output, command=args.command, settings=settings,
            inputs=[args.results] + ([args.compare_with] if args.compare_with else []) + ([args.documents] if args.documents else []),
            parameters={
                "sheet": args.sheet, "infer_topics": args.infer_topics, "import_diagnostics": import_diagnostics.as_dict(),
                "generate_insights": args.generate_insights, "resume": args.resume, "strict": args.strict,
                "compare_with": bool(args.compare_with), "soft_compare": args.soft_compare, "retry_errors": args.retry_errors,
                "max_concurrency": concurrency,
            },
        ) as manifest:
            if args.infer_topics:
                candidates = [q for q, _ in pairs if q.topic in {"", "premade", "לא סווג"}]
                assignments = cache.load_question_topics(
                    candidates, model=settings.judge_target, transport=settings.gemini_transport,
                    batch_size=250, implementation_sha256=topic_inference_fingerprint(),
                    discover=lambda: infer_topics(
                        pairs, llm, settings.judge_target, progress_enabled=progress_enabled,
                    ),
                )
                for question in candidates:
                    question.topic = assignments.get(question.id, "לא סווג")
            contract = {
                "kind": "premade", "judge_model": settings.judge_target,
                "transport": settings.gemini_transport,
                "judge_implementation": judge_contract_fingerprint(), "model_identity": model_identity(settings),
                "max_answer_chars": settings.judge_max_answer_chars,
                "max_context_chars": settings.judge_max_context_chars,
                **_judge_evidence_contract(settings, judge_kb),
            }
            records, resumed_count, checkpoint_path = _checkpointed_evaluation(
                args, pairs, Evaluator(
                    NeverCalledAdapter(), llm, settings.judge_target, progress_enabled,
                    max_answer_chars=settings.judge_max_answer_chars,
                    max_context_chars=settings.judge_max_context_chars,
                    max_concurrency=concurrency, knowledge_base=judge_kb,
                    max_evidence_chars=settings.judge_max_evidence_chars,
                    kb_passages=settings.judge_kb_passages,
                    claim_passages=settings.judge_claim_passages,
                    verify_false_claims=settings.judge_verify_false_claims,
                    verify_evidence_chars=settings.judge_verify_evidence_chars,
                    second_vote=settings.second_vote, verify_model=settings.verify_target,
                vote_on_unsupported_numbers=settings.second_vote_numbers,
                too_much_extraneous_claims=settings.too_much_extraneous_claims,
                ), premade=True, contract=contract,
            )
            insights, insights_path = _optional_insights(
                args, records, llm, settings.judge_target, cache=cache, settings=settings,
            )
            details_csv, details_jsonl = write_evaluations(records, args.output)
            summary_json, report_html = write_report(
                records, args.output, insights,
                show_correct_answer_metrics=not args.hide_correct_answer_metrics,
                previous_records=previous_records,
                current_contract=contract, previous_contract=previous_contract,
                soft_compare=args.soft_compare, canonical_scoring=settings.canonical_scoring,
            )
            output_paths = [details_csv, details_jsonl, summary_json, report_html, checkpoint_path, args.output / "evaluation_insights_status.json"]
            if insights_path:
                output_paths.append(insights_path)
            manifest.complete(
                record_count=len(records), resumed_count=resumed_count, insights_status=args.insights_status,
                cache=cache.summary(), **_second_vote_totals(records),
                outputs=input_inventory(output_paths),
            )
        print(f"Evaluated {len(records)} premade results.\nDetails: {details_csv}\nRaw details: {details_jsonl}\nSummary: {summary_json}\nReport: {report_html}")
        if insights_path:
            print(f"Insights: {insights_path}")
        logger.info("command_completed command=evaluate-file record_count=%d output=%s", len(records), args.output)
        return 0

    previous_records = read_evaluation_records(args.compare_with) if args.compare_with else None
    previous_contract = read_evaluation_contract(args.compare_with) if args.compare_with else None
    questions = read_questions(args.questions)
    if args.approved_only:
        approved = [q for q in questions if q.review_status.lower() == "approved"]
        # Anchors are not shown to reviewers; one is in scope when its user-phrased variant is approved.
        approved_parents = {q.parent_question_id for q in approved}
        questions = approved + [
            q for q in questions if q.anchor and q.review_status.lower() != "approved" and q.id in approved_parents
        ]
    if settings.canonical_scoring == "exclude":
        questions = [question for question in questions if not question.anchor]
    if not questions:
        raise ValueError("No questions selected for evaluation")
    concurrency = settings.max_concurrency if args.max_concurrency is None else args.max_concurrency
    if concurrency < 1:
        raise ValueError("--max-concurrency must be positive")
    request_headers = _headers(args.header)
    cache = _workflow_cache(args, settings, args.documents)
    judge_kb = _judge_knowledge_base(args, settings, cache, progress_enabled)
    adapter = HttpChatbotAdapter(
        args.chatbot_url, args.question_field, args.answer_field, args.context_field,
        settings.request_timeout_seconds, request_headers,
        max_retries=settings.chatbot_max_retries,
        retry_base_seconds=settings.chatbot_retry_base_seconds,
        pacing_seconds=settings.chatbot_pacing_seconds,
        max_response_bytes=settings.chatbot_max_response_bytes,
        require_json_content_type=settings.chatbot_require_json_content_type,
        retry_deadline_seconds=settings.retry_deadline_seconds,
    )
    with RunManifest(
        args.output, command=args.command, settings=settings,
        inputs=[args.questions] + ([args.compare_with] if args.compare_with else []) + ([args.documents] if args.documents else []),
        parameters={
            "chatbot_url_sha256": hashlib.sha256(args.chatbot_url.encode()).hexdigest(),
            "question_field": args.question_field, "answer_field": args.answer_field,
            "context_field": args.context_field, "approved_only": args.approved_only,
            "generate_insights": args.generate_insights, "resume": args.resume,
            "compare_with": bool(args.compare_with), "soft_compare": args.soft_compare, "retry_errors": args.retry_errors,
            "max_concurrency": concurrency,
        },
    ) as manifest:
        items = [(question, ChatbotResult(question_id=question.id, answer="")) for question in questions]
        contract = {
            "kind": "live", "judge_model": settings.judge_target,
            "transport": settings.gemini_transport,
            "judge_implementation": judge_contract_fingerprint(), "model_identity": model_identity(settings),
            "max_answer_chars": settings.judge_max_answer_chars,
            "max_context_chars": settings.judge_max_context_chars,
            **_judge_evidence_contract(settings, judge_kb),
            "chatbot_url_sha256": hashlib.sha256(args.chatbot_url.encode()).hexdigest(),
            "question_field": args.question_field, "answer_field": args.answer_field,
            "context_field": args.context_field,
            "header_names": sorted(request_headers), "deployment_id": args.deployment_id,
            "request_timeout_seconds": settings.request_timeout_seconds,
            "chatbot_max_retries": settings.chatbot_max_retries,
            "chatbot_pacing_seconds": settings.chatbot_pacing_seconds,
            "chatbot_retry_base_seconds": settings.chatbot_retry_base_seconds,
            "chatbot_max_response_bytes": settings.chatbot_max_response_bytes,
            "chatbot_require_json_content_type": settings.chatbot_require_json_content_type,
            "retry_deadline_seconds": settings.retry_deadline_seconds,
            "max_concurrency": concurrency,
        }
        manifest.data["evaluation_contract"] = contract
        records, resumed_count, checkpoint_path = _checkpointed_evaluation(
            args, items, Evaluator(
                adapter, llm, settings.judge_target, progress_enabled,
                max_answer_chars=settings.judge_max_answer_chars,
                max_context_chars=settings.judge_max_context_chars,
                max_concurrency=concurrency, knowledge_base=judge_kb,
                max_evidence_chars=settings.judge_max_evidence_chars,
                kb_passages=settings.judge_kb_passages,
                claim_passages=settings.judge_claim_passages,
                verify_false_claims=settings.judge_verify_false_claims,
                verify_evidence_chars=settings.judge_verify_evidence_chars,
                second_vote=settings.second_vote, verify_model=settings.verify_target,
                vote_on_unsupported_numbers=settings.second_vote_numbers,
                too_much_extraneous_claims=settings.too_much_extraneous_claims,
            ), premade=False, contract=contract,
        )
        insights, insights_path = _optional_insights(
            args, records, llm, settings.judge_target, cache=cache, settings=settings,
        )
        details_csv, details_jsonl = write_evaluations(records, args.output)
        summary_json, report_html = write_report(
            records, args.output, insights,
            show_correct_answer_metrics=not args.hide_correct_answer_metrics,
            previous_records=previous_records,
            current_contract=contract, previous_contract=previous_contract,
            soft_compare=args.soft_compare, canonical_scoring=settings.canonical_scoring,
        )
        output_paths = [details_csv, details_jsonl, summary_json, report_html, checkpoint_path, args.output / "evaluation_insights_status.json"]
        if insights_path:
            output_paths.append(insights_path)
        manifest.complete(
            record_count=len(records), resumed_count=resumed_count, insights_status=args.insights_status,
            cache=cache.summary(), **_second_vote_totals(records),
            outputs=input_inventory(output_paths),
        )
    print(f"Evaluated {len(records)} questions.\nDetails: {details_csv}\nRaw details: {details_jsonl}\nSummary: {summary_json}\nReport: {report_html}")
    if insights_path:
        print(f"Insights: {insights_path}")
    logger.info("command_completed command=evaluate record_count=%d output=%s", len(records), args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
