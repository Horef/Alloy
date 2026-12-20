"""Command-line entry point (`chatbot-eval`): parses arguments, loads settings and dispatches.

`build_parser()` defines the commands (`generate`, `plan`, `generate-prompt`, `evaluate`,
`evaluate-file`, `review-export`, `review-merge`, `calibration-export`, `calibration-merge`, `revary`,
`reground`, `add-broad`,
`convert-pdf`, `add-documents`, `report`, `profile-check`, `personas`, `generate-personal`) and their options.
`main(argv)` validates flag combinations, loads the settings and logging, and calls the command's
`run(args, settings)` from `commands.COMMANDS`; the command modules in `commands/` build the model
stack, caches and chatbot adapter and record the run in a manifest. Commands that need no model do
not construct a client. Every command and option must appear in the README (a test checks).
"""
from __future__ import annotations

import argparse
import logging
import re
import shutil
from dataclasses import fields, replace
from pathlib import Path

from .commands import COMMANDS
from .commands.common import progress_on
from .config import load_settings
from .logging_utils import configure_logging
from .models import PERSONA_DELIVERIES
from .results_io import ResultColumns

logger = logging.getLogger(__name__)


def _ensure_config(path: Path) -> None:
    if path.exists():
        return
    example = Path("config.example.toml")
    if example.exists() and path.name == "config.toml":
        shutil.copyfile(example, path)
        raise SystemExit(f"Created {path}. Review it, create .env from .env.example, then rerun.")
    raise SystemExit(f"Config file not found: {path}")


class _Parser(argparse.ArgumentParser):
    """An argument parser that explains the options which were replaced (the `--*-column` options of evaluate-file)."""

    def parse_args(self, args=None, namespace=None):
        parsed, extra = self.parse_known_args(args, namespace)
        if extra:
            self.error(_unrecognized(extra))
        return parsed


def _unrecognized(extra: list[str]) -> str:
    notes = []
    for token in extra:
        old = re.fullmatch(r"--([a-z][a-z-]*)-column(?:=.*)?", token)
        if old and old.group(1).replace("-", "_") in {item.name for item in fields(ResultColumns)}:
            notes.append(f"{token.split('=')[0]} was replaced by --column {old.group(1).replace('-', '_')}=HEADER")
    return "; ".join(notes) if notes else "unrecognized arguments: " + " ".join(extra)


def _parent(*arguments) -> argparse.ArgumentParser:
    """A parser with no help of its own, whose options several commands share (`parents=[...]`)."""
    parent = argparse.ArgumentParser(add_help=False)
    for flags, options in arguments:
        parent.add_argument(*flags, **options)
    return parent


def _cache_parent() -> argparse.ArgumentParser:
    parent = argparse.ArgumentParser(add_help=False)
    parent.add_argument("--cache-dir", type=Path, help="Override the shared local workflow cache directory")
    group = parent.add_mutually_exclusive_group()
    group.add_argument("--refresh-cache", action="store_true", help="Recompute and replace matching workflow cache entries")
    group.add_argument("--no-cache", action="store_true", help="Do not read or write the workflow cache")
    parent.add_argument(
        "--keep-stale-cache", action="store_true",
        help="Keep superseded cache entries. By default the cache is swept after a run so entries "
             "no longer matching the current corpus and settings are deleted.",
    )
    return parent


def _concurrency_parent(workers: str) -> argparse.ArgumentParser:
    """`--max-concurrency`; ``workers`` says what runs concurrently in this command."""
    return _parent((("--max-concurrency",), {
        "type": int, "help": f"Concurrent {workers}; default is config evaluation.max_concurrency",
    }))


def _resume_parent(resume_help: str) -> argparse.ArgumentParser:
    return _parent(
        (("--resume",), {"action": "store_true", "help": resume_help}),
        (("--checkpoint",), {"type": Path, "help": "Checkpoint JSONL path; defaults inside the output directory"}),
    )


def _comparison_parent() -> argparse.ArgumentParser:
    return _parent(
        (("--compare-with",), {"type": Path, "help": "Previous Alloy output directory or evaluation_details.jsonl to compare in the report"}),
        (("--soft-compare",), {"action": "store_true", "help": "Show approximate deltas on matched questions even when the benchmark or evaluation contract changed; warnings remain but are informational"}),
        (("--hide-correct-answer-metrics",), {"action": "store_true", "help": "Hide correct-answer metrics from the report summary and topic table"}),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="chatbot-eval", description="Generate and evaluate chatbot question sets")
    parser.add_argument("--config", type=Path, default=Path("config.toml"))
    parser.add_argument("--no-progress", action="store_true", help="Disable progress bars for production/non-interactive runs")
    parser.add_argument("--log-file", type=Path, help="Write operational logs to this file")
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], help="Logging verbosity")
    commands = parser.add_subparsers(dest="command", required=True)

    generate = commands.add_parser(
        "generate", help="Generate a reviewable silver question set",
        parents=[_cache_parent(), _concurrency_parent("workers for knowledge-graph extraction, per-topic question generation, and embeddings"), _resume_parent("Resume successful structured generation calls")],
    )
    generate.add_argument("--documents", type=Path, required=True)
    generate.add_argument("--output", type=Path, default=Path("outputs/questions"))
    generate.add_argument("--max-questions", type=int)
    generate.add_argument("--topic", help="Restrict generation to this requested topic")
    generate.add_argument("--topic-count", type=int, help="Maximum questions for --topic")
    generate.add_argument("--unanswerable-ratio", type=float)
    generate.add_argument("--user-variation-ratio", type=float, help="Share of the total set reserved for realistic user phrasings")
    generate.add_argument("--ambiguous-variation-share", type=float, help="Share of user variations that should require clarification")
    generate.add_argument(
        "--verify-answer-completeness", dest="verify_answer_completeness", action="store_true", default=None,
        help="Re-check each generated reference answer against question-targeted evidence to catch answers made incomplete by topic-driven chunk selection (one extra model call per answerable question)",
    )
    generate.add_argument(
        "--no-verify-answer-completeness", dest="verify_answer_completeness", action="store_false",
        help="Disable answer-completeness verification for this run (it is on by default)",
    )
    generate.add_argument(
        "--incremental-refresh", dest="incremental_refresh", action="store_true", default=None,
        help="With --incremental: write a broad question for each topic that received new chunks and give a new topic the name earlier questions use for the same files (on by default, generation.incremental_refresh)",
    )
    generate.add_argument(
        "--no-incremental-refresh", dest="incremental_refresh", action="store_false",
        help="With --incremental: write no broad questions and keep the rebuilt graph's topic names",
    )
    generate.add_argument(
        "--exclude-questions", type=Path,
        help="Existing silver CSV/JSONL whose questions must not be generated again",
    )
    generate.add_argument(
        "--merge-into", type=Path,
        help="Existing silver CSV/JSONL to append the newly generated questions onto (existing questions and IDs kept verbatim, near-duplicates and their orphaned variants dropped). Ideal with --topic to add a focused subset.",
    )
    generate.add_argument(
        "--incremental", action="store_true",
        help="With --merge-into: after the documents changed, mark existing questions whose source text is gone or edited as needs_reground and generate only from new or edited chunks (needs the chunk_fingerprints.json written beside the --merge-into set)",
    )
    plan_source = generate.add_mutually_exclusive_group()
    plan_source.add_argument("--plan", type=Path, help="generation_plan.json from `plan` (possibly hand-edited); sets exact budgets and per-topic quotas, overriding --max-questions and the ratios")
    plan_source.add_argument("--auto-plan", action="store_true", help="Size the set automatically from the corpus (see `plan`) and save the plan in the output directory")

    plan = commands.add_parser(
        "plan",
        help="Measure a knowledge base and propose an editable question-set size and split (generation_plan.json)",
        parents=[_cache_parent(), _concurrency_parent("workers for knowledge-graph extraction")],
    )
    plan.add_argument("--documents", type=Path, required=True)
    plan.add_argument("--output", type=Path, default=Path("outputs/plan"))
    plan.add_argument("--auto-graph", action="store_true", help="Apply the suggested topic granularity and window size instead of the configured ones")
    plan.add_argument(
        "--themes-from", type=Path,
        help="Earlier generation_plan.json whose theme vocabulary to keep, so after document edits only the changed documents are re-tagged and unchanged themes keep their names",
    )

    generate_prompt = commands.add_parser(
        "generate-prompt", help="Generate a reviewable Hebrew system prompt from a document base", parents=[_cache_parent()],
    )
    generate_prompt.add_argument("--documents", type=Path, required=True)
    generate_prompt.add_argument("--output", type=Path, default=Path("outputs/prompt"))
    generate_prompt.add_argument("--assistant-name", help="Name of the assistant in the prompt; default is config wording.assistant_name")
    generate_prompt.add_argument("--audience", help="Who the assistant serves; default is config wording.audience")
    generate_prompt.add_argument("--previous-run", type=Path, help="Previous Alloy output directory or evaluation_details.jsonl used as improvement evidence")
    generate_prompt.add_argument("--insights", type=Path, help="Optional evaluation_insights.json; overrides insights discovered in --previous-run")
    generate_prompt.add_argument("--current-prompt", type=Path, help="Current prompt file, prompt_package.json, or prompt output directory")
    generate_prompt.add_argument("--instruction-profile", choices=["compact", "guided"])
    generate_prompt.add_argument("--answer-policy", choices=["balanced", "conservative"])

    evaluate = commands.add_parser(
        "evaluate", help="Call a chatbot and judge its responses",
        parents=[_cache_parent(), _concurrency_parent("chatbot/judge workers"), _resume_parent("Resume completed rows from a compatible checkpoint"), _comparison_parent()],
    )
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
    evaluate.add_argument("--retry-errors", action="store_true", help="Retry checkpointed chatbot/judge errors while preserving successes")
    evaluate.add_argument("--rejudge-changed", action="store_true", help="With --resume, evaluate again the questions that changed since the checkpoint instead of failing")
    evaluate.add_argument("--documents", type=Path, help="Document root the questions were generated from; the judge then reads full source chunks and knowledge-base passages instead of 500-character excerpts")
    evaluate.add_argument("--judge-samples", type=int, help="Judge samples for uncertain rows (the first judge plus N-1 more, whose contradicted claims are united and checked once; 1 turns the extra samples off); default is config evaluation.judge_samples")
    evaluate.add_argument("--persona-delivery", choices=PERSONA_DELIVERIES, help="How a personal question's profile reaches the chatbot: a separate request property (user_line, needs --user-line-field), a preamble in the question (prompt_prefix), or not at all (none, the control); required when the set has personal questions")
    evaluate.add_argument("--user-line-field", help="Flat request property that carries the profile line for --persona-delivery user_line")

    evaluate_file = commands.add_parser(
        "evaluate-file", help="Judge premade chatbot questions and answers",
        parents=[_cache_parent(), _concurrency_parent("judge workers"), _resume_parent("Resume completed rows from a compatible checkpoint"), _comparison_parent()],
    )
    evaluate_file.add_argument("--results", type=Path, required=True, help="Input .xlsx, .csv, or .jsonl file")
    evaluate_file.add_argument("--sheet", help="Excel sheet name; defaults to the active sheet")
    evaluate_file.add_argument("--output", type=Path, default=Path("outputs/file-evaluation"))
    evaluate_file.add_argument(
        "--column", action="append", default=[], metavar="FIELD=HEADER",
        help="Use the file header HEADER for the field FIELD instead of the automatic match; repeatable. Fields: "
             + ", ".join(item.name for item in fields(ResultColumns)),
    )
    evaluate_file.add_argument("--infer-topics", action="store_true", help="Infer consistent Hebrew topics with Gemini when no topic column exists")
    evaluate_file.add_argument("--generate-insights", action="store_true", help="Generate an optional Hebrew cross-result insights block")
    evaluate_file.add_argument("--strict", action="store_true", help="Fail if any imported row is invalid or skipped")
    evaluate_file.add_argument("--retry-errors", action="store_true", help="Retry checkpointed judge errors while preserving other rows")
    evaluate_file.add_argument("--rejudge-changed", action="store_true", help="With --resume, judge again the rows whose question or answer changed since the checkpoint instead of failing")
    evaluate_file.add_argument("--documents", type=Path, help="Document root the questions were generated from; the judge then reads full source chunks and knowledge-base passages instead of 500-character excerpts")
    evaluate_file.add_argument("--judge-samples", type=int, help="Judge samples for uncertain rows (the first judge plus N-1 more, whose contradicted claims are united and checked once; 1 turns the extra samples off); default is config evaluation.judge_samples")
    evaluate_file.add_argument("--persona-delivery", choices=PERSONA_DELIVERIES, help="How the file's personal questions reached the chatbot, for rows with no persona_delivery column value (prompt_prefix, user_line or none); required when such rows exist")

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

    calibration_export = commands.add_parser(
        "calibration-export",
        help="Draw a stratified sample of an evaluation run for two human reviewers, with the judge's verdicts hidden",
    )
    calibration_export.add_argument("--results", type=Path, required=True, help="Evaluation output directory or evaluation_details.jsonl to sample")
    calibration_export.add_argument("--output", type=Path, default=Path("outputs/calibration"), help="Destination for the reviewer CSV, the sampling sidecar and the guide")
    calibration_export.add_argument("--sample-size", type=int, default=150, help="Rows to sample (150-200 gives roughly +-0.1 on kappa); a run with fewer judged rows is sampled whole")
    calibration_export.add_argument("--min-per-stratum", type=int, default=5, help="Rows every stratum contributes at least (or all of it, when smaller)")
    calibration_export.add_argument("--oversample-factor", type=float, default=5.0, help="How many times its share the rare strata (hallucination, votes_disagree, requires_verification, overturned) get; at least 1")
    calibration_export.add_argument("--seed", type=int, default=0, help="Sampling seed; the same run and options always draw the same rows")
    calibration_export.add_argument("--hebrew-columns", action="store_true", help="Write Hebrew column headers for reviewers (the 'id' column stays English); calibration-merge reads either language")

    calibration_merge = commands.add_parser(
        "calibration-merge",
        help="Score the judge against the filled calibration files: kappa, confusion matrix, precision/recall, weighted estimates",
    )
    calibration_merge.add_argument("--results", type=Path, required=True, help="The same evaluation output directory or evaluation_details.jsonl that was sampled")
    calibration_merge.add_argument("--review", type=Path, nargs="+", required=True, help="Filled calibration_sample.csv; several files (one per reviewer) are combined cell by cell")
    calibration_merge.add_argument("--sampling", type=Path, help="calibration_sampling.json from calibration-export (default: next to the first --review file)")
    calibration_merge.add_argument("--output", type=Path, default=Path("outputs/calibration-report"), help="Destination for calibration_report.md and .json")

    revary = commands.add_parser(
        "revary",
        help="Regenerate only the derived user variations (natural-user and ambiguous) on an existing silver set, keeping canonical and boundary questions",
        parents=[_cache_parent()],
    )
    revary.add_argument("--questions", type=Path, required=True, help="Silver CSV/JSONL whose variations should be regenerated")
    revary.add_argument("--output", type=Path, default=Path("outputs/questions-revaried"), help="Destination for the refreshed silver CSV/JSONL")
    revary.add_argument("--variation-count", type=int, help="Total variants to generate; defaults to the number previously present")
    revary.add_argument("--ambiguous-variation-share", type=float, help="Share of variants that should be ambiguous; defaults to config value")
    revary.add_argument("--exclude-questions", type=Path, help="Existing silver CSV/JSONL whose questions must not be reproduced as variants")
    revary.add_argument("--mode", choices=["standard", "user_facing"], help="Variation mode; defaults to config generation.mode. user_facing gives every canonical and boundary question one natural phrasing and makes it an anchor")
    revary.add_argument("--keep-existing", action="store_true", help="Keep existing variants (and their review state) and only add missing ones")
    revary.add_argument("--documents", type=Path, help="Document root; with generation.verify_unanswerable, boundary rewrites are re-checked against the whole corpus")

    reground = commands.add_parser(
        "reground",
        help="Regenerate only the grounding (sources, quotes, reference claims) for human-edited questions against the documents",
        parents=[_cache_parent(), _concurrency_parent("re-grounded questions")],
    )
    reground.add_argument("--questions", type=Path, required=True, help="Silver CSV/JSONL containing questions to re-ground")
    reground.add_argument("--documents", type=Path, required=True, help="Document root the questions were generated from")
    reground.add_argument("--output", type=Path, default=Path("outputs/questions-regrounded"), help="Destination for the regrounded silver CSV/JSONL")
    reground.add_argument("--all", action="store_true", help="Re-ground every answerable question, not only those marked needs_reground")
    reground.add_argument("--ids", help="Only these question ids, from a file with one id per line or a comma-separated list")
    reground.add_argument("--question-fit", action="store_true", help="Rebuild what each broad question and graded variant is graded on from its own wording, keeping the text (D126)")
    reground.add_argument("--boundary", action="store_true", help="Re-check every abstention question against the whole corpus; one the documents answer becomes an answer task with a grounded reference (D121)")
    reground.add_argument("--evidence-limit", type=int, default=None, help="Maximum candidate chunks offered to the model per question (default 12; with --boundary, generation.unanswerable_evidence_limit)")
    reground.add_argument(
        "--no-rewrite", action="store_true",
        help="Refuse an answer that cannot be grounded as written instead of rewriting it from the documents",
    )

    add_broad = commands.add_parser(
        "add-broad",
        help="Add broad overview questions (corpus, population, and per-topic) to an existing silver set without regenerating it",
        parents=[_cache_parent(), _concurrency_parent("broad-question calls")],
    )
    add_broad.add_argument("--questions", type=Path, required=True, help="Silver CSV/JSONL to extend; its existing broad questions are replaced")
    add_broad.add_argument("--documents", type=Path, required=True, help="Document root the set was generated from")
    add_broad.add_argument("--output", type=Path, default=Path("outputs/questions-broad"), help="Destination for the extended silver CSV/JSONL")
    add_broad.add_argument("--plan", type=Path, help="generation_plan.json the set was generated with, so the same topics are used")

    convert = commands.add_parser(
        "convert-pdf", help="Convert PDFs to Markdown for the knowledge base (local and offline, or Gemini-assisted)",
        parents=[_cache_parent(), _concurrency_parent("Gemini calls per document")],
    )
    convert.add_argument("--input", type=Path, required=True, help="A PDF file or a folder searched recursively for PDFs")
    convert.add_argument("--output", type=Path, default=Path("outputs/markdown"), help="Destination folder; the input layout is mirrored as .md files")
    convert.add_argument("--backend", choices=["local", "gemini"], help="Conversion backend; default is config conversion.backend")
    convert.add_argument("--pages-per-call", type=int, help="Pages sent per Gemini call; default is config value")
    convert.add_argument("--ocr", choices=["auto", "off"], help="OCR pages without a usable text layer with Tesseract when installed")
    convert.add_argument("--trust", choices=["auto", "model", "text_layer"], help="Who wins when a Gemini page disagrees with the PDF's text layer: auto (the model when the layer looks broken), model, or text_layer; default is config conversion.trust")
    convert.add_argument("--only", type=Path, nargs="+", help="Convert just these PDFs (each inside --input) instead of every PDF under it")
    convert.add_argument("--root", type=Path, help="Folder the source names and the output layout are relative to (default: --input, or the file's folder); use it to convert one file of a corpus into the corpus layout")

    add_documents = commands.add_parser(
        "add-documents",
        help="Add new PDF or Markdown documents to a corpus: copy, convert, generate questions for the new chunks, export them for review",
        parents=[_cache_parent(), _concurrency_parent("Gemini calls per document and generation calls")],
    )
    add_documents.add_argument("--files", type=Path, nargs="+", required=True, help="The new original files (PDF or Markdown)")
    add_documents.add_argument("--originals", type=Path, required=True, help="The corpus's folder of original files; the new files are copied here, existing files are never changed")
    add_documents.add_argument("--markdown", type=Path, required=True, help="The corpus's Markdown folder (what generate --documents reads); PDFs are converted into it")
    add_documents.add_argument("--questions", type=Path, required=True, help="The current question set (.jsonl or .csv); chunk_fingerprints.json must be beside it")
    add_documents.add_argument("--output", type=Path, required=True, help="Where this run writes: generated/ (the merged set), new/, review/ and the run manifest")
    add_documents.add_argument("--max-questions", type=int, required=True, help="Question budget for the new documents")
    add_documents.add_argument("--subfolder", default="", help="Put the files in this subfolder of the originals and Markdown folders")
    add_documents.add_argument("--overwrite", action="store_true", help="Replace a different file of the same name instead of refusing")
    add_documents.add_argument("--backend", choices=["local", "gemini"], help="Conversion backend; default is config conversion.backend")
    add_documents.add_argument("--pages-per-call", type=int, help="Pages sent per Gemini call; default is config value")
    add_documents.add_argument("--ocr", choices=["auto", "off"], help="OCR pages without a usable text layer with Tesseract when installed")
    add_documents.add_argument("--trust", choices=["auto", "model", "text_layer"], help="Who wins when a Gemini page disagrees with the PDF's text layer; default is config conversion.trust")
    add_documents.add_argument(
        "--incremental-refresh", dest="incremental_refresh", action="store_true", default=None,
        help="Broad question per topic that received new chunks, and topic names kept consistent (default is config generation.incremental_refresh)",
    )
    add_documents.add_argument("--no-incremental-refresh", dest="incremental_refresh", action="store_false", help="Neither of those")
    add_documents.add_argument("--hebrew-columns", action="store_true", help="Hebrew column headers in the review file")

    report = commands.add_parser(
        "report", help="Regenerate a report from completed Alloy evaluation JSONL", parents=[_comparison_parent()],
    )
    report.add_argument("--results", type=Path, required=True, help="Current output directory or evaluation_details.jsonl")
    report.add_argument("--output", type=Path, default=Path("outputs/report"))
    report.add_argument("--insights", type=Path, help="Optional evaluation_insights.json or its output directory")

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
        parents=[_cache_parent(), _concurrency_parent("rule-extraction and question calls")],
    )
    personal.add_argument("--documents", type=Path, required=True, help="Document root to extract rules from")
    personal.add_argument("--output", type=Path, default=Path("outputs/personal"), help="Destination for the silver CSV/JSONL, profile_rules.jsonl, personas.jsonl and diagnostics")
    personal.add_argument("--profile-schema", type=Path, help="Profile schema TOML or JSON; default is config personalization.profile_schema")
    personal.add_argument("--as-of", help="Date (YYYY-MM-DD) the personas' derived values hold at; default is config personalization.as_of, then today")
    personal.add_argument("--max-rules", type=int, help="Keep at most N rules, spread across files (cost cap, 0 = all); default is config personalization.max_rules")
    personal.add_argument("--personas-per-rule", type=int, help="Personas per rule; default is config personalization.personas_per_rule")
    personal.add_argument("--personal-basic", type=int, help="Also write N personal_basic questions answered from the persona alone; default is config personalization.personal_basic_questions")
    personal.add_argument("--no-prefilter", action="store_true", help="Send every chunk to rule extraction instead of only chunks naming a profile field or value")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if getattr(args, "retry_errors", False) and not args.resume:
        raise ValueError("--retry-errors requires --resume")
    if getattr(args, "rejudge_changed", False) and not args.resume:
        raise ValueError("--rejudge-changed requires --resume")
    if args.command == "generate" and args.resume and args.refresh_cache:
        raise ValueError("generate --resume cannot be combined with --refresh-cache; start a fresh run instead")
    command = COMMANDS[args.command]
    if not command.needs_settings:
        return command.run(args, None)
    _ensure_config(args.config)
    settings = load_settings(args.config, require_api_key=command.requires_api_key(args))
    if getattr(args, "judge_samples", None) is not None:
        settings = replace(settings, judge_samples=args.judge_samples).validate()
    log_path = args.log_file or (Path(settings.log_file) if settings.log_file else None)
    configure_logging(log_path, args.log_level or settings.log_level)
    logger.info("command_started command=%s progress_enabled=%s", args.command, progress_on(args, settings))
    return command.run(args, settings)


if __name__ == "__main__":
    raise SystemExit(main())
