"""Commands that judge a chatbot and report: `evaluate`, `evaluate-file` and `report`.

`evaluate` calls a live chatbot over HTTP, `evaluate-file` judges premade answers from a spreadsheet,
and `report` rebuilds the report from completed evaluation records without a model. The helpers above
the commands: `evaluate-file` is the `stages.evaluate` stage, whose helpers `evaluate` shares.
"""
from __future__ import annotations


import hashlib
import logging
import os

from ..adapters import HttpChatbotAdapter
from ..artifacts import (
    RunManifest, input_inventory,
)
from ..evaluator import judge_contract_fingerprint
from ..history import (
    read_evaluation_insights,
    read_evaluation_contract, read_evaluation_records,
)
from ..io import read_questions, write_evaluations
from ..models import ChatbotResult
from ..report import write_report
from ..results_io import ResultColumns
from ..contracts import model_identity

from ..progress import reporting
from ..stages.evaluate import (
    EvaluateFileRequest, check_persona_delivery, checkpointed_evaluation, judge_evidence_contract, judge_knowledge_base,
    judge_sample_totals, make_evaluator, optional_insights, persona_contract, run_evaluate_file, wording_contract,
)
from .common import Command, cli_progress, make_workflow_cache, never, open_llm, request_from_args

logger = logging.getLogger(__name__)


def _headers(values: list[str]) -> dict[str, str]:
    result = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Invalid --header {value!r}; expected Name=Value")
        key, content = value.split("=", 1)
        result[key] = os.path.expandvars(content)
    return result


def _evaluate(args, settings) -> int:
    with reporting("evaluate", cli_progress(args, settings)):  # the bars are one consumer of the progress events
        return _evaluate_live(args, settings)


def _evaluate_live(args, settings) -> int:
    llm, _ = open_llm(args, settings)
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
    check_persona_delivery(questions, args.persona_delivery, args.user_line_field)
    cache = make_workflow_cache(args, settings, args.documents)
    judge_kb = judge_knowledge_base(args.documents, args.output, settings, cache)
    adapter = HttpChatbotAdapter(
        args.chatbot_url, args.question_field, args.answer_field, args.context_field,
        settings.request_timeout_seconds, request_headers,
        max_retries=settings.chatbot_max_retries,
        retry_base_seconds=settings.chatbot_retry_base_seconds,
        pacing_seconds=settings.chatbot_pacing_seconds,
        max_response_bytes=settings.chatbot_max_response_bytes,
        require_json_content_type=settings.chatbot_require_json_content_type,
        retry_deadline_seconds=settings.retry_deadline_seconds,
        persona_delivery=args.persona_delivery, user_line_field=args.user_line_field,
        persona_prefix=settings.wording.persona_prefix, placeholder_answers=settings.wording.placeholder_answers,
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
            "rejudge_changed": args.rejudge_changed,
            "max_concurrency": concurrency,
            "persona_delivery": args.persona_delivery, "user_line_field": args.user_line_field,
        },
    ) as manifest:
        items = [(question, ChatbotResult(question_id=question.id, answer="")) for question in questions]
        contract = {
            "kind": "live", "judge_model": settings.judge_target,
            "transport": settings.gemini_transport,
            "judge_implementation": judge_contract_fingerprint(), "model_identity": model_identity(settings),
            "max_answer_chars": settings.judge_max_answer_chars,
            "max_context_chars": settings.judge_max_context_chars,
            **judge_evidence_contract(settings, judge_kb),
            "chatbot_url_sha256": hashlib.sha256(args.chatbot_url.encode()).hexdigest(),
            "question_field": args.question_field, "answer_field": args.answer_field,
            "context_field": args.context_field,
            "header_names": sorted(request_headers), "deployment_id": args.deployment_id,
            "request_timeout_seconds": settings.request_timeout_seconds,
            **wording_contract(settings),
            "chatbot_max_retries": settings.chatbot_max_retries,
            "chatbot_pacing_seconds": settings.chatbot_pacing_seconds,
            "chatbot_retry_base_seconds": settings.chatbot_retry_base_seconds,
            "chatbot_max_response_bytes": settings.chatbot_max_response_bytes,
            "chatbot_require_json_content_type": settings.chatbot_require_json_content_type,
            "retry_deadline_seconds": settings.retry_deadline_seconds,
            "max_concurrency": concurrency,
            **persona_contract(questions, args.persona_delivery, args.user_line_field, settings.wording.persona_prefix),
            **wording_contract(settings),
        }
        manifest.data["evaluation_contract"] = contract
        records, resumed_count, checkpoint_path = checkpointed_evaluation(
            args, items, make_evaluator(adapter, llm, settings, judge_kb, concurrency), premade=False, contract=contract,
        )
        insights, insights_path, insights_status = optional_insights(
            args.output, args.generate_insights, records, llm, settings.insights_target, cache=cache, settings=settings,
        )
        details_csv, details_jsonl = write_evaluations(records, args.output)
        summary_json, report_html = write_report(
            records, args.output, insights,
            show_correct_answer_metrics=not args.hide_correct_answer_metrics,
            previous_records=previous_records,
            current_contract=contract, previous_contract=previous_contract,
            soft_compare=args.soft_compare, canonical_scoring=settings.canonical_scoring,
            bootstrap_iterations=settings.bootstrap_iterations, bootstrap_seed=settings.bootstrap_seed,
        )
        output_paths = [details_csv, details_jsonl, summary_json, report_html, checkpoint_path, args.output / "evaluation_insights_status.json"]
        if insights_path:
            output_paths.append(insights_path)
        manifest.complete(
            record_count=len(records), resumed_count=resumed_count, insights_status=insights_status,
            cache=cache.summary(), **judge_sample_totals(records),
            outputs=input_inventory(output_paths),
        )
    print(f"Evaluated {len(records)} questions.\nDetails: {details_csv}\nRaw details: {details_jsonl}\nSummary: {summary_json}\nReport: {report_html}")
    if insights_path:
        print(f"Insights: {insights_path}")
    logger.info("command_completed command=evaluate record_count=%d output=%s", len(records), args.output)
    return 0


def _evaluate_file(args, settings) -> int:
    columns = ResultColumns.from_mappings(args.column)  # `--column FIELD=HEADER` -> a field-to-header mapping
    request = request_from_args(
        EvaluateFileRequest, args, columns={field: header for field, header in vars(columns).items() if header},
    )
    result = run_evaluate_file(request, settings, cli_progress(args, settings))
    print(
        f"Evaluated {result.record_count} premade results.\nDetails: {result.details_csv}\n"
        f"Raw details: {result.details_jsonl}\nSummary: {result.summary_json}\nReport: {result.report_html}"
    )
    if result.insights_path:
        print(f"Insights: {result.insights_path}")
    return 0


def _report(args, settings) -> int:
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
            bootstrap_iterations=settings.bootstrap_iterations, bootstrap_seed=settings.bootstrap_seed,
        )
        manifest.complete(record_count=len(records), outputs=input_inventory([summary_json, report_html]))
    print(f"Generated report from {len(records)} completed records.\nSummary: {summary_json}\nReport: {report_html}")
    if previous_records:
        print(f"Compared with {len(previous_records)} previous records.")
    return 0


COMMANDS = {
    "evaluate": Command(_evaluate),
    "evaluate-file": Command(_evaluate_file),
    "report": Command(_report, requires_api_key=never),
}
