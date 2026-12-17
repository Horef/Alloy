"""The `evaluate-file` stage and the evaluation helpers `evaluate` shares with it.

`run_evaluate_file` judges premade chatbot answers from a spreadsheet, CSV or JSONL file against their reference answers,
checkpoints the rows, writes the details, summary and report, and returns a JSON-serialisable result with the counts,
the rows the import skipped and why, and the output paths (D91). The helpers build the judge's evidence contract,
checkpoint an evaluation (`checkpointed_evaluation`, resume and retry of errors), run the optional insights and
construct the `Evaluator`; the live `evaluate` command uses the same ones.
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import replace
from pathlib import Path

from ..adapters import ChatbotAdapter
from ..artifacts import (
    LEGACY_IGNORED_ROW_METADATA, EvaluationCheckpoint, RunManifest, atomic_write_text, evaluation_fingerprint, file_sha256,
    input_inventory,
)
from ..config import Settings
from ..contracts import model_identity, records_hash
from ..evaluator import Evaluator, judge_contract_fingerprint
from ..history import read_evaluation_contract, read_evaluation_records
from ..insights import generate_insights, insights_fingerprint, write_insights
from ..io import write_evaluations
from ..labels import UNCLASSIFIED_TOPIC
from ..models import ChatbotResult, Outcome, PERSONA_DELIVERIES, SilverQuestion
from ..progress import ProgressCallback, note, reporting
from ..report import write_report
from ..results_io import ImportDiagnostics, ResultColumns, read_premade_results
from ..retrieval import PassageLookup
from ..topics import infer_topics, topic_inference_fingerprint
from ..wording import DEFAULT_WORDING
from .base import CachedRequest, Stage, StageResult
from .common import make_workflow_cache, open_llm

logger = logging.getLogger(__name__)


def judge_knowledge_base(documents: Path | None, output: Path, settings, cache) -> PassageLookup | None:
    """The knowledge base the evaluation judge reads full evidence from (``documents``), if given."""
    if documents is None:
        return None
    if output.resolve().is_relative_to(documents.resolve()):
        raise ValueError("The output directory must be outside --documents")
    chunks, _ = cache.load_chunks(documents, settings.chunk_chars, settings.chunk_overlap_chars, True)
    return PassageLookup(chunks)


def judge_evidence_contract(settings, knowledge_base: PassageLookup | None) -> dict:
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


def judge_sample_totals(records) -> dict:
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


def wording_contract(settings) -> dict:
    """The chatbot's placeholder answers decide which rows are chatbot errors, so a changed list is part of the
    contract; the default list adds nothing, so runs of earlier configs stay comparable."""
    if settings.wording.placeholder_answers == DEFAULT_WORDING.placeholder_answers:
        return {}
    digest = hashlib.sha256(json.dumps(settings.wording.placeholder_answers, ensure_ascii=False).encode()).hexdigest()
    return {"placeholder_answers_sha256": digest}


def persona_contract(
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


def optional_insights(output: Path, generate: bool, records, llm, model, *, cache, settings):
    """(insights, path, status): the optional cross-result insights, never failing the run; the status is written beside them."""
    status = {"status": "disabled", "records_sha256": records_hash(records), "model": model if generate else ""}
    status_path = output / "evaluation_insights_status.json"

    def save():
        atomic_write_text(status_path, json.dumps(status, ensure_ascii=False, indent=2))

    if not generate:
        save()
        return None, None, status.copy()
    try:
        insights = cache.load_insights(
            records, model=model, transport=settings.gemini_transport,
            max_prompt_chars=settings.insights_max_prompt_chars,
            implementation_sha256=insights_fingerprint(),
            discover=lambda: generate_insights(records, llm, model, max_prompt_chars=settings.insights_max_prompt_chars),
        )
        path = write_insights(insights, output)
        status.update(status="generated", insights_sha256=file_sha256(path))
        save()
        return insights, path, status.copy()
    except Exception as exc:
        logger.error("insight_generation_failed error_type=%s; continuing without insights", type(exc).__name__)
        status.update(status="failed", error_type=type(exc).__name__)
        save()
        return None, None, status.copy()


def make_evaluator(adapter: ChatbotAdapter, llm, settings, judge_kb: PassageLookup | None, concurrency: int) -> Evaluator:
    """The judge for a run: every judge setting comes from ``settings``."""
    return Evaluator(
        adapter, llm, settings.judge_target, True,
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
    )


def checkpointed_evaluation(
    options, items, evaluator: Evaluator, *, premade: bool, contract: dict,
):
    """Evaluate ``items`` through a checkpoint; ``options`` has `output`, `checkpoint`, `resume`, `retry_errors` and
    optionally `rejudge_changed`."""
    run_signature = hashlib.sha256(
        json.dumps(contract, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    fingerprints = {
        question.id: evaluation_fingerprint(question, result if premade else None, contract=contract)
        for question, result in items
    }
    checkpoint = EvaluationCheckpoint(
        options.checkpoint or options.output / "evaluation_checkpoint.jsonl",
        fingerprints,
        resume=options.resume,
        run_signature=run_signature,
        rows={question.id: (question, result if premade else None) for question, result in items},
        rejudge_changed=getattr(options, "rejudge_changed", False),
        legacy_fingerprints={
            question.id: evaluation_fingerprint(
                question, result, contract=contract, ignored_metadata=LEGACY_IGNORED_ROW_METADATA)
            for question, result in items
        } if premade else None,
    )
    completed = checkpoint.load() if options.resume else {}
    if checkpoint.changed:
        logger.info("evaluation_rejudge_changed count=%d", len(checkpoint.changed))
    judge_retries = []
    if options.retry_errors:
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


# --- evaluate-file ---------------------------------------------------------------------------------

class EvaluateFileRequest(CachedRequest):
    results: Path  # .xlsx, .csv or .jsonl with questions, reference answers and saved chatbot answers
    sheet: str | None = None
    output: Path = Path("outputs/file-evaluation")
    columns: dict[str, str] = {}  # FIELD -> file header, for fields the automatic match by alias does not find
    infer_topics: bool = False
    generate_insights: bool = False
    hide_correct_answer_metrics: bool = False
    strict: bool = False  # fail if any imported row is invalid or skipped
    resume: bool = False
    checkpoint: Path | None = None
    compare_with: Path | None = None
    soft_compare: bool = False
    retry_errors: bool = False
    rejudge_changed: bool = False  # with resume: judge rows whose question or answer changed again (D122)
    max_concurrency: int | None = None
    documents: Path | None = None  # the corpus the questions were generated from: the judge reads full source chunks
    judge_samples: int | None = None
    persona_delivery: str | None = None


class EvaluateFileResult(StageResult):
    record_count: int
    resumed_count: int
    imported: dict  # total / accepted / skipped rows of the file and the reason of each skipped one
    skipped_rows: int
    details_csv: Path
    details_jsonl: Path
    summary_json: Path
    report_html: Path
    insights_path: Path | None = None
    insights_status: dict
    judge_totals: dict  # judge-sample counts and the verification models


def run_evaluate_file(
    request: EvaluateFileRequest, settings: Settings, progress: ProgressCallback | None = None,
) -> EvaluateFileResult:
    with reporting("evaluate-file", progress):
        return _evaluate_file(request, settings)


def _evaluate_file(request: EvaluateFileRequest, settings: Settings) -> EvaluateFileResult:
    if request.judge_samples is not None:
        settings = replace(settings, judge_samples=request.judge_samples).validate()
    llm, _ = open_llm(request, settings)
    previous_records = read_evaluation_records(request.compare_with) if request.compare_with else None
    previous_contract = read_evaluation_contract(request.compare_with) if request.compare_with else None
    columns = ResultColumns.from_mappings([f"{field}={header}" for field, header in request.columns.items()])
    import_diagnostics = ImportDiagnostics()
    note("Reading the results file", str(request.results.name))
    pairs = read_premade_results(
        request.results, sheet_name=request.sheet, columns=columns, progress_enabled=True,
        strict=request.strict, diagnostics=import_diagnostics, placeholder_answers=settings.wording.placeholder_answers,
    )
    if settings.canonical_scoring == "exclude":
        pairs = [(question, result) for question, result in pairs if not question.anchor]
    check_persona_delivery(
        [question for question, result in pairs if not result.persona_delivery], request.persona_delivery, None,
    )
    for question, result in pairs:
        # A delivery recorded in the file wins; the option states it for files that do not.
        if question.persona_id and not result.persona_delivery:
            result.persona_delivery = request.persona_delivery or ""
    concurrency = settings.max_concurrency if request.max_concurrency is None else request.max_concurrency
    if concurrency < 1:
        raise ValueError("--max-concurrency must be positive")
    cache = make_workflow_cache(request, settings, request.documents)
    judge_kb = judge_knowledge_base(request.documents, request.output, settings, cache)

    class NeverCalledAdapter:
        def ask(self, question: SilverQuestion) -> ChatbotResult:
            raise RuntimeError("Premade evaluation must not invoke a chatbot")

    output = request.output
    with RunManifest(
        output, command="evaluate-file", settings=settings,
        inputs=[request.results] + ([request.compare_with] if request.compare_with else []) + ([request.documents] if request.documents else []),
        parameters={
            "sheet": request.sheet, "infer_topics": request.infer_topics, "import_diagnostics": import_diagnostics.as_dict(),
            "generate_insights": request.generate_insights, "resume": request.resume, "strict": request.strict,
            "compare_with": bool(request.compare_with), "soft_compare": request.soft_compare, "retry_errors": request.retry_errors,
            "rejudge_changed": request.rejudge_changed,
            "max_concurrency": concurrency,
        },
    ) as manifest:
        if request.infer_topics:
            note("Inferring topics", f"{len(pairs)} questions")
            candidates = [q for q, _ in pairs if q.topic in {"", "premade", UNCLASSIFIED_TOPIC}]
            assignments = cache.load_question_topics(
                candidates, model=settings.judge_target, transport=settings.gemini_transport,
                batch_size=250, implementation_sha256=topic_inference_fingerprint(),
                discover=lambda: infer_topics(pairs, llm, settings.judge_target, progress_enabled=True),
            )
            for question in candidates:
                question.topic = assignments.get(question.id, UNCLASSIFIED_TOPIC)
        contract = {
            "kind": "premade", "judge_model": settings.judge_target,
            "transport": settings.gemini_transport,
            "judge_implementation": judge_contract_fingerprint(), "model_identity": model_identity(settings),
            "max_answer_chars": settings.judge_max_answer_chars,
            "max_context_chars": settings.judge_max_context_chars,
            **judge_evidence_contract(settings, judge_kb),
            **wording_contract(settings),
        }
        records, resumed_count, checkpoint_path = checkpointed_evaluation(
            request, pairs, make_evaluator(NeverCalledAdapter(), llm, settings, judge_kb, concurrency),
            premade=True, contract=contract,
        )
        insights, insights_path, insights_status = optional_insights(
            output, request.generate_insights, records, llm, settings.insights_target, cache=cache, settings=settings,
        )
        details_csv, details_jsonl = write_evaluations(records, output)
        note("Writing the report", f"{len(records)} records")
        summary_json, report_html = write_report(
            records, output, insights,
            show_correct_answer_metrics=not request.hide_correct_answer_metrics,
            previous_records=previous_records,
            current_contract=contract, previous_contract=previous_contract,
            soft_compare=request.soft_compare, canonical_scoring=settings.canonical_scoring,
            bootstrap_iterations=settings.bootstrap_iterations, bootstrap_seed=settings.bootstrap_seed,
        )
        output_paths = [details_csv, details_jsonl, summary_json, report_html, checkpoint_path, output / "evaluation_insights_status.json"]
        if insights_path:
            output_paths.append(insights_path)
        totals = judge_sample_totals(records)
        manifest.complete(
            record_count=len(records), resumed_count=resumed_count, insights_status=insights_status,
            cache=cache.summary(), **totals,
            outputs=input_inventory(output_paths),
        )
    logger.info("command_completed command=evaluate-file record_count=%d output=%s", len(records), output)
    return EvaluateFileResult(
        record_count=len(records), resumed_count=resumed_count, imported=import_diagnostics.as_dict(),
        skipped_rows=import_diagnostics.skipped, details_csv=details_csv, details_jsonl=details_jsonl,
        summary_json=summary_json, report_html=report_html, insights_path=insights_path,
        insights_status=insights_status, judge_totals=totals,
    )


STAGES = [
    Stage("evaluate-file", "Judge premade chatbot questions and answers from a spreadsheet, CSV or JSONL file",
          EvaluateFileRequest, EvaluateFileResult, run_evaluate_file, calls_model=True),
]
