"""Commands that judge a chatbot and report: `evaluate`, `evaluate-file` and `report`.

`evaluate` calls a live chatbot over HTTP, `evaluate-file` judges premade answers from a spreadsheet,
and `report` rebuilds the report from completed evaluation records without a model. The helpers above
the commands build the judge's evidence contract, checkpoint the evaluation and run the optional insights.
"""
from __future__ import annotations


import hashlib
import json
import logging
import os

from ..adapters import HttpChatbotAdapter
from ..artifacts import (
    EvaluationCheckpoint, RunManifest, evaluation_fingerprint, atomic_write_text, file_sha256, input_inventory,
)
from ..evaluator import Evaluator, judge_contract_fingerprint
from ..history import (
    read_evaluation_insights,
    read_evaluation_contract, read_evaluation_records,
)
from ..insights import generate_insights, insights_fingerprint, write_insights
from ..io import read_questions, write_evaluations
from ..labels import UNCLASSIFIED_TOPIC
from ..wording import DEFAULT_WORDING
from ..models import ChatbotResult, Outcome, PERSONA_DELIVERIES, SilverQuestion
from ..report import write_report
from ..retrieval import PassageLookup
from ..results_io import ImportDiagnostics, ResultColumns, read_premade_results
from ..contracts import model_identity, records_hash
from ..topics import infer_topics, topic_inference_fingerprint

from .common import (
    Command, make_workflow_cache, never,
    open_llm, progress_on,
)

logger = logging.getLogger(__name__)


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
        "judge_samples": settings.judge_samples,
        "judge_samples_numbers": settings.judge_samples_numbers if settings.judge_samples > 1 else False,
        "verify_model": settings.verify_target if settings.judge_verify_false_claims else "",
        "knowledge_base_sha256": knowledge_base.fingerprint() if knowledge_base else "",
    }


def _judge_sample_totals(records) -> dict:
    """Judge-sample counts (E2, D67) and the models that made the verification calls (D19), for the run manifest.
    `judge_mode` lists the judging contracts the rows were written under: `claim_union` (E2) or `second_vote` (D20, records from before E2)."""
    scored = [record.scores for record in records if record.scores]
    modes = sorted({"claim_union" if scores.judge_samples else "second_vote" for scores in scored})
    return {
        "judge_mode": modes,
        "judge_sample_rows": sum(scores.judge_samples > 1 for scores in scored),
        "judge_sample_calls": sum(scores.sample_calls for scores in scored),
        "judge_sample_errors": sum(len(scores.sample_errors) for scores in scored),
        "votes_disagree": sum(scores.votes_disagree for scores in scored),
        "second_vote_calls": sum(scores.second_vote_calls for scores in scored),
        "second_vote_errors": sum(bool(scores.second_vote_error) for scores in scored),
        "verification_models": sorted({scores.verification_model for scores in scored if scores.verification_model}),
    }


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


def check_persona_delivery(questions: list[SilverQuestion], delivery: str | None, user_line_field: str | None) -> None:
    """Fail before any chatbot call when personal questions have no stated way to reach the chatbot (D44),
    or the delivery options contradict each other. No default: the strategy changes what is measured."""
    if any(question.persona_id for question in questions) and not delivery:
        raise ValueError(
            f"The questions include personal questions: pass --persona-delivery ({', '.join(PERSONA_DELIVERIES)}); "
            "'none' asks without the profile, as the control"
        )
    if delivery == "user_line" and not user_line_field:
        raise ValueError("--persona-delivery user_line needs --user-line-field (the request property for the profile line)")
    if user_line_field and delivery != "user_line":
        raise ValueError("--user-line-field applies only with --persona-delivery user_line")


def _wording_contract(settings) -> dict:
    """The chatbot's placeholder answers decide which rows are chatbot errors, so a changed list is part of the
    contract; the default list adds nothing, so runs of earlier configs stay comparable."""
    if settings.wording.placeholder_answers == DEFAULT_WORDING.placeholder_answers:
        return {}
    digest = hashlib.sha256(json.dumps(settings.wording.placeholder_answers, ensure_ascii=False).encode()).hexdigest()
    return {"placeholder_answers_sha256": digest}


def _persona_contract(
    questions: list[SilverQuestion], delivery: str | None, user_line_field: str | None, persona_prefix: str,
) -> dict:
    """How the profile reaches the chatbot, part of the contract only when the set has personal questions, so
    runs of plain sets stay comparable with earlier ones."""
    if not any(question.persona_id for question in questions):
        return {}
    return {
        "persona_delivery": delivery, "user_line_field": user_line_field,
        "persona_prefix_sha256": hashlib.sha256(persona_prefix.encode()).hexdigest(),
    }


def _evaluate(args, settings) -> int:
    llm, _ = open_llm(args, settings)
    progress_enabled = progress_on(args, settings)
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
            **_judge_evidence_contract(settings, judge_kb),
            "chatbot_url_sha256": hashlib.sha256(args.chatbot_url.encode()).hexdigest(),
            "question_field": args.question_field, "answer_field": args.answer_field,
            "context_field": args.context_field,
            "header_names": sorted(request_headers), "deployment_id": args.deployment_id,
            "request_timeout_seconds": settings.request_timeout_seconds,
            **_wording_contract(settings),
            "chatbot_max_retries": settings.chatbot_max_retries,
            "chatbot_pacing_seconds": settings.chatbot_pacing_seconds,
            "chatbot_retry_base_seconds": settings.chatbot_retry_base_seconds,
            "chatbot_max_response_bytes": settings.chatbot_max_response_bytes,
            "chatbot_require_json_content_type": settings.chatbot_require_json_content_type,
            "retry_deadline_seconds": settings.retry_deadline_seconds,
            "max_concurrency": concurrency,
            **_persona_contract(questions, args.persona_delivery, args.user_line_field, settings.wording.persona_prefix),
            **_wording_contract(settings),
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
                judge_samples=settings.judge_samples, verify_model=settings.verify_target,
                sample_on_unsupported_numbers=settings.judge_samples_numbers,
                too_much_extraneous_claims=settings.too_much_extraneous_claims,
                placeholder_answers=settings.wording.placeholder_answers,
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
            bootstrap_iterations=settings.bootstrap_iterations, bootstrap_seed=settings.bootstrap_seed,
        )
        output_paths = [details_csv, details_jsonl, summary_json, report_html, checkpoint_path, args.output / "evaluation_insights_status.json"]
        if insights_path:
            output_paths.append(insights_path)
        manifest.complete(
            record_count=len(records), resumed_count=resumed_count, insights_status=args.insights_status,
            cache=cache.summary(), **_judge_sample_totals(records),
            outputs=input_inventory(output_paths),
        )
    print(f"Evaluated {len(records)} questions.\nDetails: {details_csv}\nRaw details: {details_jsonl}\nSummary: {summary_json}\nReport: {report_html}")
    if insights_path:
        print(f"Insights: {insights_path}")
    logger.info("command_completed command=evaluate record_count=%d output=%s", len(records), args.output)
    return 0


def _evaluate_file(args, settings) -> int:
    llm, _ = open_llm(args, settings)
    progress_enabled = progress_on(args, settings)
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
        strict=args.strict, diagnostics=import_diagnostics, placeholder_answers=settings.wording.placeholder_answers,
    )
    if settings.canonical_scoring == "exclude":
        pairs = [(question, result) for question, result in pairs if not question.anchor]
    check_persona_delivery(
        [question for question, result in pairs if not result.persona_delivery], args.persona_delivery, None,
    )
    for question, result in pairs:
        # A delivery recorded in the file wins; the option states it for files that do not.
        if question.persona_id and not result.persona_delivery:
            result.persona_delivery = args.persona_delivery or ""
    concurrency = settings.max_concurrency if args.max_concurrency is None else args.max_concurrency
    if concurrency < 1:
        raise ValueError("--max-concurrency must be positive")
    cache = make_workflow_cache(args, settings, args.documents)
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
            candidates = [q for q, _ in pairs if q.topic in {"", "premade", UNCLASSIFIED_TOPIC}]
            assignments = cache.load_question_topics(
                candidates, model=settings.judge_target, transport=settings.gemini_transport,
                batch_size=250, implementation_sha256=topic_inference_fingerprint(),
                discover=lambda: infer_topics(
                    pairs, llm, settings.judge_target, progress_enabled=progress_enabled,
                ),
            )
            for question in candidates:
                question.topic = assignments.get(question.id, UNCLASSIFIED_TOPIC)
        contract = {
            "kind": "premade", "judge_model": settings.judge_target,
            "transport": settings.gemini_transport,
            "judge_implementation": judge_contract_fingerprint(), "model_identity": model_identity(settings),
            "max_answer_chars": settings.judge_max_answer_chars,
            "max_context_chars": settings.judge_max_context_chars,
            **_judge_evidence_contract(settings, judge_kb),
            **_wording_contract(settings),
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
                judge_samples=settings.judge_samples, verify_model=settings.verify_target,
                sample_on_unsupported_numbers=settings.judge_samples_numbers,
                too_much_extraneous_claims=settings.too_much_extraneous_claims,
                placeholder_answers=settings.wording.placeholder_answers,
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
            bootstrap_iterations=settings.bootstrap_iterations, bootstrap_seed=settings.bootstrap_seed,
        )
        output_paths = [details_csv, details_jsonl, summary_json, report_html, checkpoint_path, args.output / "evaluation_insights_status.json"]
        if insights_path:
            output_paths.append(insights_path)
        manifest.complete(
            record_count=len(records), resumed_count=resumed_count, insights_status=args.insights_status,
            cache=cache.summary(), **_judge_sample_totals(records),
            outputs=input_inventory(output_paths),
        )
    print(f"Evaluated {len(records)} premade results.\nDetails: {details_csv}\nRaw details: {details_jsonl}\nSummary: {summary_json}\nReport: {report_html}")
    if insights_path:
        print(f"Insights: {insights_path}")
    logger.info("command_completed command=evaluate-file record_count=%d output=%s", len(records), args.output)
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
