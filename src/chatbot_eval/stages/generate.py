"""The `plan` and `generate` stages, and the helpers the other generation commands share.

`run_plan` measures a knowledge base and proposes an editable question-set size and split (`generation_plan.json`);
`run_generate` builds the silver question set (optionally sized by a plan, merged into an earlier set, or limited to
new chunks). Both read the corpus through the shared caches, call a model, write their outputs and a run manifest,
and return a JSON-serialisable result (D91). The helpers (`graph_settings`, `make_plan`, `plan_vocabulary`,
`write_plan`, `graph_topics_as_candidates`, `write_generation_diagnostics`) are also used by `generate-prompt`,
`revary`, `reground` and `add-broad`.
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, is_dataclass, replace
from pathlib import Path

from ..artifacts import RunManifest, StructuredCallCheckpoint, atomic_write_text, input_inventory
from ..config import Settings
from ..contracts import model_identity
from ..generator import GenerationOptions, SilverSetGenerator, generation_fingerprint
from ..graph import GraphBundle
from ..incremental import (
    CHUNK_FINGERPRINTS_FILE, inherit_topic_labels, mark_stale, new_chunk_ids, read_chunk_fingerprints, stale_questions,
    write_chunk_fingerprints,
)
from ..io import read_questions, write_questions
from ..models import SilverQuestion, ThemeVocabulary, TopicCandidate
from ..planning import GenerationPlan, build_plan, plan_quotas, suggest_graph_parameters
from ..progress import ProgressCallback, note, reporting
from ..question_sets import merge_question_sets
from .base import CachedRequest, Stage, StageResult
from .common import build_graph_bundle, make_analysis_cache, make_embedder, open_llm

logger = logging.getLogger(__name__)


def graph_settings(settings) -> dict:
    return {
        "max_cluster_size": settings.max_cluster_size, "max_graph_topics": settings.max_graph_topics,
        "max_cluster_nodes": settings.max_cluster_nodes,
    }


def make_plan(chunks, bundle: GraphBundle, settings) -> GenerationPlan:
    graph = {"used": graph_settings(settings), "suggested": suggest_graph_parameters(
        len(chunks), questions_per_call=settings.questions_per_call,
    )}
    return build_plan(
        chunks, bundle.topics, settings.planning_parameters(), graph=graph,
        theme_vocabulary=bundle.theme_vocabulary,
    )


def plan_vocabulary(plan: GenerationPlan | None) -> ThemeVocabulary | None:
    """The theme vocabulary a plan pins, or None to derive one."""
    if plan is None or not plan.theme_vocabulary:
        return None
    return ThemeVocabulary.model_validate({"themes": plan.theme_vocabulary})


def write_plan(plan: GenerationPlan, output_dir: Path) -> Path:
    path = output_dir / "generation_plan.json"
    atomic_write_text(path, plan.model_dump_json(indent=2) + "\n")
    return path


def graph_topics_as_candidates(bundle: GraphBundle):
    """Adapt graph topics to the ``TopicCandidate`` shape the prompt generator expects.

    ``generate-prompt`` reasons over topic name/description/importance and the source IDs behind
    each topic; a graph topic's ``node_ids`` are exactly those source IDs, so the adapter is a
    faithful, lossless projection that lets the prompt pipeline stay unchanged.
    """
    return [
        TopicCandidate(
            name=topic.name, description=topic.description,
            importance=topic.importance, source_ids=list(topic.node_ids),
        )
        for topic in bundle.topics
    ]


def write_generation_diagnostics(diagnostics: dict, output_dir: Path) -> Path:
    """Persist final generation accounting without changing the generator API."""
    path = output_dir / "generation_diagnostics.json"
    atomic_write_text(path, json.dumps(diagnostics, ensure_ascii=False, indent=2) + "\n")
    return path


def _json_value(value):
    """`json.dumps` fallback for the option values: a tuple is a list, a dataclass (the wording) a dict."""
    return asdict(value) if is_dataclass(value) else list(value)


# --- plan -----------------------------------------------------------------------------------------

class PlanRequest(CachedRequest):
    documents: Path
    output: Path = Path("outputs/plan")
    auto_graph: bool = False  # apply the suggested topic granularity and window size instead of the configured ones
    max_concurrency: int | None = None
    themes_from: Path | None = None  # an earlier plan whose theme vocabulary to keep


class PlanResult(StageResult):
    plan_path: Path
    plan: GenerationPlan  # corpus measures, per-topic quotas, totals, the graph settings used and suggested


def run_plan(request: PlanRequest, settings: Settings, progress: ProgressCallback | None = None) -> PlanResult:
    with reporting("plan", progress):
        llm, _ = open_llm(request, settings)
        concurrency = settings.max_concurrency if request.max_concurrency is None else request.max_concurrency
        if concurrency < 1:
            raise ValueError("--max-concurrency must be positive")
        if request.auto_graph:
            chunks_for_size, _ = make_analysis_cache(request, settings).load_chunks(
                request.documents, settings.chunk_chars, settings.chunk_overlap_chars, False,
            )
            suggested = suggest_graph_parameters(len(chunks_for_size), questions_per_call=settings.questions_per_call)
            settings = replace(settings, **{key: suggested[key] for key in graph_settings(settings)})
        pinned_themes = plan_vocabulary(
            GenerationPlan.model_validate_json(request.themes_from.read_text(encoding="utf-8")) if request.themes_from else None,
        )
        if request.themes_from and pinned_themes is None:
            raise ValueError(f"{request.themes_from} has no theme vocabulary to reuse")
        cache = make_analysis_cache(request, settings)
        with RunManifest(
            request.output, command="plan", settings=settings,
            inputs=[request.documents] + ([request.themes_from] if request.themes_from else []),
            parameters={
                "auto_graph": request.auto_graph, "planning": settings.planning_parameters().__dict__,
                "themes_from": bool(request.themes_from),
            },
        ) as manifest:
            chunks, _ = cache.load_chunks(request.documents, settings.chunk_chars, settings.chunk_overlap_chars, True)
            note("Building the knowledge graph", f"{len(chunks)} chunks")
            bundle = build_graph_bundle(
                chunks, cache, settings, llm, True, max_concurrency=concurrency, theme_vocabulary=pinned_themes,
            )
            note("Planning", f"{len(bundle.topics)} topics")
            generation_plan = make_plan(chunks, bundle, settings)
            plan_path = write_plan(generation_plan, request.output)
            manifest.complete(totals=generation_plan.totals, cache=cache.summary(), outputs=input_inventory([plan_path]))
        return PlanResult(plan_path=plan_path, plan=generation_plan)


# --- generate ---------------------------------------------------------------------------------------

class GenerateRequest(CachedRequest):
    documents: Path
    output: Path = Path("outputs/questions")
    max_questions: int | None = None
    topic: str | None = None  # restrict generation to this requested topic
    topic_count: int | None = None
    unanswerable_ratio: float | None = None
    user_variation_ratio: float | None = None
    ambiguous_variation_share: float | None = None
    verify_answer_completeness: bool | None = None  # None: the setting decides
    incremental_refresh: bool | None = None  # with `incremental`: refresh broad questions and topic names; None: the setting decides
    exclude_questions: Path | None = None
    merge_into: Path | None = None
    incremental: bool = False
    resume: bool = False
    checkpoint: Path | None = None
    plan: Path | None = None  # a generation_plan.json (possibly hand-edited)
    auto_plan: bool = False
    max_concurrency: int | None = None


class GenerateResult(StageResult):
    generated: bool  # False when `incremental` found no new chunks and nothing was generated
    question_count: int  # questions in the output set
    topic_count: int
    chunk_count: int
    requested_total: int | None = None  # the planned (or requested) number of questions
    generated_count: int | None = None  # new questions this run produced (before merging)
    merge: dict | None = None  # with merge_into: existing kept, new added, duplicates dropped
    incremental_report: dict | None = None  # with incremental: new chunks, stale questions and why
    plan: GenerationPlan | None = None  # the plan `auto_plan` made
    questions_csv: Path
    questions_jsonl: Path
    diagnostics_path: Path
    chunk_fingerprints_path: Path
    checkpoint_path: Path | None = None
    plan_path: Path | None = None
    diagnostics: dict  # per-topic shortfalls, rejection reasons and the other accounting


def run_generate(request: GenerateRequest, settings: Settings, progress: ProgressCallback | None = None) -> GenerateResult:
    with reporting("generate", progress):
        return _generate(request, settings)


def _generate(request: GenerateRequest, settings: Settings) -> GenerateResult:
    llm, call_cache = open_llm(request, settings)
    if request.topic and (request.plan or request.auto_plan):
        raise ValueError("--plan/--auto-plan size the whole corpus; do not combine them with --topic")
    generation_plan = GenerationPlan.model_validate_json(request.plan.read_text(encoding="utf-8")) if request.plan else None
    if generation_plan is not None:
        # The plan's quotas only fit the topics its graph settings produce.
        settings = replace(settings, **generation_plan.graph["used"])
    maximum = settings.max_questions if request.max_questions is None else request.max_questions
    if maximum < 1:
        raise ValueError("--max-questions must be positive")
    ratio = settings.unanswerable_ratio if request.unanswerable_ratio is None else request.unanswerable_ratio
    if not 0 <= ratio < 1:
        raise ValueError("--unanswerable-ratio must be in [0, 1)")
    variation_ratio = settings.user_variation_ratio if request.user_variation_ratio is None else request.user_variation_ratio
    ambiguous_share = (
        settings.ambiguous_variation_share if request.ambiguous_variation_share is None else request.ambiguous_variation_share
    )
    if not 0 <= variation_ratio < 1:
        raise ValueError("--user-variation-ratio must be in [0, 1)")
    if not 0 <= ambiguous_share <= 1:
        raise ValueError("--ambiguous-variation-share must be in [0, 1]")
    if ratio + variation_ratio >= 1:
        raise ValueError("unanswerable_ratio + user_variation_ratio must be below 1")
    if request.topic_count is not None and request.topic_count < 1:
        raise ValueError("--topic-count must be positive")
    if request.incremental and not request.merge_into:
        raise ValueError("--incremental compares the corpus with an earlier run, so it needs --merge-into")
    manifest_inputs = [request.documents] + [
        path for path in (request.exclude_questions, request.merge_into, request.plan) if path
    ]
    cache = make_analysis_cache(request, settings)
    verify_completeness = (
        settings.verify_answer_completeness if request.verify_answer_completeness is None
        else request.verify_answer_completeness
    )
    concurrency = settings.max_concurrency if request.max_concurrency is None else request.max_concurrency
    refresh = settings.incremental_refresh if request.incremental_refresh is None else request.incremental_refresh
    output = request.output
    with RunManifest(
        output, command="generate", settings=settings, inputs=manifest_inputs,
        parameters={
            "max_questions": maximum, "topic": request.topic, "topic_count": request.topic_count,
            "unanswerable_ratio": ratio, "user_variation_ratio": variation_ratio,
            "ambiguous_variation_share": ambiguous_share,
            "question_type_targets": settings.question_type_targets,
            "verify_answer_completeness": verify_completeness,
            "max_concurrency": concurrency,
            "embedding_model": settings.embedding_model,
            "verify_unanswerable": settings.verify_unanswerable,
            "closed_book_check": settings.closed_book_check,
            "audience": settings.audience,
            "seed": settings.seed,
            "continue_on_call_failure": settings.continue_on_call_failure,
            "min_quote_words": settings.min_quote_words,
            "max_consecutive_call_failures": settings.max_consecutive_call_failures,
            "cache_enabled": cache.enabled, "refresh_cache": cache.refresh,
            "resume": request.resume, "incremental": request.incremental,
            "incremental_refresh": refresh if request.incremental else None,
        },
    ) as manifest:
        note("Reading documents", "chunking the corpus")
        chunks, chunk_key = cache.load_chunks(request.documents, settings.chunk_chars, settings.chunk_overlap_chars, True)
        excluded_questions = ()
        if request.exclude_questions:
            excluded_questions = tuple(q.question for q in read_questions(request.exclude_questions))
            logger.info("generation_exclusions_loaded count=%d", len(excluded_questions))
        merge_into_questions = read_questions(request.merge_into) if request.merge_into else []
        if merge_into_questions:
            # Avoid regenerating questions already present in the target set.
            excluded_questions = excluded_questions + tuple(q.question for q in merge_into_questions)
            logger.info("generation_merge_target_loaded count=%d", len(merge_into_questions))
        focus_chunk_ids: tuple[str, ...] = ()
        incremental_diagnostics = None
        if request.incremental:
            previous = read_chunk_fingerprints(request.merge_into.parent / CHUNK_FINGERPRINTS_FILE)
            stale = stale_questions(merge_into_questions, chunks)
            marked = mark_stale(merge_into_questions, stale)
            focus_chunk_ids = tuple(new_chunk_ids(chunks, previous))
            incremental_diagnostics = {
                "new_chunks": len(focus_chunk_ids), "stale_questions": len(stale),
                "marked_needs_reground": marked, "stale_reasons": stale,
            }
            logger.info("incremental_compared new_chunks=%d stale=%d marked=%d", len(focus_chunk_ids), len(stale), len(marked))
            if not focus_chunk_ids:
                return _finish_without_generation(request, manifest, merge_into_questions, chunks, incremental_diagnostics)
        options = GenerationOptions.from_settings(
            settings,
            max_questions=maximum,
            unanswerable_ratio=ratio, user_variation_ratio=variation_ratio,
            ambiguous_variation_share=ambiguous_share,
            requested_topic=request.topic, requested_topic_count=request.topic_count,
            excluded_questions=excluded_questions, focus_chunk_ids=focus_chunk_ids,
            verify_answer_completeness=verify_completeness,
            concurrency=concurrency, incremental_refresh=refresh,
        )
        # The knowledge graph is built (incrementally) before the question-generation calls, and
        # is not part of the checkpointed generation calls: its own per-document signal cache and
        # graph cache already make it cheap to reuse across runs.
        graph_concurrency = concurrency
        if graph_concurrency < 1:
            raise ValueError("--max-concurrency must be positive")
        note("Building the knowledge graph", f"{len(chunks)} chunks")
        bundle = build_graph_bundle(
            chunks, cache, settings, llm, True, max_concurrency=graph_concurrency,
            theme_vocabulary=plan_vocabulary(generation_plan),
        )
        plan_path = None
        auto_plan = None
        if request.auto_plan:
            note("Planning", f"{len(bundle.topics)} topics")
            generation_plan = auto_plan = make_plan(chunks, bundle, settings)
            plan_path = write_plan(generation_plan, output)
        if generation_plan is not None:
            budgets, topic_quotas, boundary_quotas = plan_quotas(generation_plan, bundle.topics)
            options = replace(
                options, planned_budgets=budgets, topic_quotas=topic_quotas, boundary_quotas=boundary_quotas,
                max_cluster_nodes=settings.max_cluster_nodes,
            )
            manifest.data["parameters"]["plan"] = {"totals": generation_plan.totals, "source": (
                str(request.plan) if request.plan else "auto"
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
        }, ensure_ascii=False, sort_keys=True, default=_json_value).encode("utf-8")).hexdigest()
        generation_checkpoint = request.checkpoint or output / "generation_checkpoint.jsonl"
        generation_llm = StructuredCallCheckpoint(
            generation_checkpoint, llm, signature=generation_signature, resume=request.resume,
        )
        generator = SilverSetGenerator(
            generation_llm, settings.generation_target, True,
            embedder=make_embedder(settings, llm, cache, concurrency=graph_concurrency),
            min_quote_words=settings.min_quote_words,
            max_consecutive_call_failures=settings.max_consecutive_call_failures,
        )
        note("Generating questions", f"{len(bundle.topics)} topics")
        questions, topics = generator.generate(chunks, options, bundle=bundle)
        generation_diagnostics = dict(generator.last_generation_diagnostics)
        if bundle.theme_vocabulary:
            generation_diagnostics["theme_vocabulary"] = [theme["name"] for theme in bundle.theme_vocabulary]
        merge_diagnostics = None
        topic_refresh = None
        if incremental_diagnostics:
            # Topic names: a new topic about a theme the set already has takes the name the set uses for those files;
            # a topic about new documents is reported as new. Before the merge, while `questions` holds only the new ones.
            topic_refresh = (
                {"enabled": True, **inherit_topic_labels(merge_into_questions, questions)} if refresh else {"enabled": False}
            ) | {"broad": generation_diagnostics.get("broad_refresh", {})}
        if merge_into_questions:
            questions, merge_diagnostics = merge_question_sets(
                merge_into_questions, questions,
            )
            generation_diagnostics["merge"] = merge_diagnostics
        if incremental_diagnostics:
            incremental_diagnostics["topic_refresh"] = topic_refresh
            generation_diagnostics["incremental"] = incremental_diagnostics
        csv_path, jsonl_path = write_questions(questions, output)
        fingerprints_path = write_chunk_fingerprints(chunks, output)
        diagnostics_path = write_generation_diagnostics(generation_diagnostics, output)
        manifest.complete(
            question_count=len(questions), topic_count=len(topics), chunk_count=len(chunks),
            generation_diagnostics=generation_diagnostics,
            cache=cache.summary(),
            resumed_generation=request.resume,
            llm_call_cache=call_cache.summary() if call_cache is not None else {"enabled": False},
            outputs=input_inventory(
                [csv_path, jsonl_path, fingerprints_path, diagnostics_path, generation_checkpoint]
                + ([plan_path] if plan_path else []),
            ),
        )
    generated_count = merge_diagnostics["new_generated"] if merge_diagnostics else len(questions)
    requested_total = generation_diagnostics.get("planned_total", maximum)
    logger.info("command_completed command=generate question_count=%d output=%s", len(questions), output)
    return GenerateResult(
        generated=True, question_count=len(questions), topic_count=len(topics), chunk_count=len(chunks),
        requested_total=requested_total, generated_count=generated_count, merge=merge_diagnostics,
        incremental_report=incremental_diagnostics, plan=auto_plan, questions_csv=csv_path, questions_jsonl=jsonl_path,
        diagnostics_path=diagnostics_path, chunk_fingerprints_path=fingerprints_path,
        checkpoint_path=generation_checkpoint, plan_path=plan_path, diagnostics=generation_diagnostics,
    )


def _finish_without_generation(
    request: GenerateRequest, manifest, existing: list[SilverQuestion], chunks, incremental_diagnostics: dict,
) -> GenerateResult:
    """`incremental` found no new chunks: write the existing set, with stale questions marked, and stop."""
    csv_path, jsonl_path = write_questions(existing, request.output)
    fingerprints_path = write_chunk_fingerprints(chunks, request.output)
    diagnostics = {"incremental": incremental_diagnostics}
    diagnostics_path = write_generation_diagnostics(diagnostics, request.output)
    manifest.complete(
        question_count=len(existing), topic_count=0, chunk_count=len(chunks), generation_diagnostics=diagnostics,
        outputs=input_inventory([csv_path, jsonl_path, fingerprints_path, diagnostics_path]),
    )
    logger.info("command_completed command=generate question_count=%d output=%s", len(existing), request.output)
    return GenerateResult(
        generated=False, question_count=len(existing), topic_count=0, chunk_count=len(chunks),
        incremental_report=incremental_diagnostics, questions_csv=csv_path, questions_jsonl=jsonl_path,
        diagnostics_path=diagnostics_path, chunk_fingerprints_path=fingerprints_path, diagnostics=diagnostics,
    )


STAGES = [
    Stage("plan", "Measure a knowledge base and propose an editable question-set size and split", PlanRequest,
          PlanResult, run_plan, calls_model=True),
    Stage("generate", "Generate a reviewable silver question set from the documents", GenerateRequest, GenerateResult,
          run_generate, calls_model=True),
]
