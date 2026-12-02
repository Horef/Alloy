"""Commands that build or extend a silver question set from the documents.

`generate`, `plan`, `generate-prompt`, `revary`, `reground` and `add-broad`: each reads the corpus
through the shared caches, calls a model, and writes its outputs and a run manifest. The helpers above
the commands size and print the generation plan and write the generation diagnostics.
"""
from __future__ import annotations


import hashlib
import json
import logging
from collections import Counter
from dataclasses import replace
from pathlib import Path

from ..artifacts import (
    RunManifest, StructuredCallCheckpoint, atomic_write_text, input_inventory,
)
from ..generator import GenerationOptions, SilverSetGenerator, generation_fingerprint, reground_fingerprint
from ..graph import GraphBundle
from ..history import (
    discover_previous_run, read_current_prompt, read_evaluation_insights,
)
from ..io import read_questions, write_questions
from ..models import QuestionForm, SilverQuestion, ThemeVocabulary, TopicCandidate
from ..planning import GenerationPlan, build_plan, plan_quotas, suggest_graph_parameters
from ..prompt_generator import SystemPromptGenerator, prompt_generation_fingerprint, write_prompt_package
from ..question_sets import assign_stable_ids, merge_question_sets
from ..prompt_policy import POLICY_VERSION
from ..contracts import model_identity

from .common import (
    Command, build_graph_bundle, make_analysis_cache, make_embedder, make_workflow_cache, open_llm, progress_on,
)

logger = logging.getLogger(__name__)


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


def _graph_topics_as_candidates(bundle: GraphBundle):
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


def _write_generation_diagnostics(diagnostics: dict, output_dir: Path) -> Path:
    """Persist final generation accounting without changing the generator API."""
    path = output_dir / "generation_diagnostics.json"
    atomic_write_text(path, json.dumps(diagnostics, ensure_ascii=False, indent=2) + "\n")
    return path


def _generate(args, settings) -> int:
    llm, call_cache = open_llm(args, settings)
    progress_enabled = progress_on(args, settings)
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
    cache = make_analysis_cache(args, settings)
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
        bundle = build_graph_bundle(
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
            embedder=make_embedder(settings, llm, cache, concurrency=graph_concurrency),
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


def _plan(args, settings) -> int:
    llm, _ = open_llm(args, settings)
    progress_enabled = progress_on(args, settings)
    concurrency = settings.max_concurrency if args.max_concurrency is None else args.max_concurrency
    if concurrency < 1:
        raise ValueError("--max-concurrency must be positive")
    if args.auto_graph:
        chunks_for_size, _ = make_analysis_cache(args, settings).load_chunks(
            args.documents, settings.chunk_chars, settings.chunk_overlap_chars, False,
        )
        suggested = suggest_graph_parameters(len(chunks_for_size), questions_per_call=settings.questions_per_call)
        settings = replace(settings, **{key: suggested[key] for key in _graph_settings(settings)})
    pinned_themes = _plan_vocabulary(
        GenerationPlan.model_validate_json(args.themes_from.read_text(encoding="utf-8")) if args.themes_from else None,
    )
    if args.themes_from and pinned_themes is None:
        raise ValueError(f"{args.themes_from} has no theme vocabulary to reuse")
    cache = make_analysis_cache(args, settings)
    with RunManifest(
        args.output, command=args.command, settings=settings,
        inputs=[args.documents] + ([args.themes_from] if args.themes_from else []),
        parameters={
            "auto_graph": args.auto_graph, "planning": settings.planning_parameters().__dict__,
            "themes_from": bool(args.themes_from),
        },
    ) as manifest:
        chunks, _ = cache.load_chunks(args.documents, settings.chunk_chars, settings.chunk_overlap_chars, progress_enabled)
        bundle = build_graph_bundle(
            chunks, cache, settings, llm, progress_enabled, max_concurrency=concurrency, theme_vocabulary=pinned_themes,
        )
        generation_plan = _make_plan(chunks, bundle, settings)
        plan_path = _write_plan(generation_plan, args.output)
        manifest.complete(totals=generation_plan.totals, cache=cache.summary(), outputs=input_inventory([plan_path]))
    _print_plan(generation_plan)
    print(f"Plan: {plan_path}\nEdit per-topic numbers or totals as needed, then run: generate --plan {plan_path}")
    return 0


def _generate_prompt(args, settings) -> int:
    llm, _ = open_llm(args, settings)
    progress_enabled = progress_on(args, settings)
    profile = args.instruction_profile or settings.prompt_instruction_profile
    answer_policy = args.answer_policy or settings.prompt_answer_policy
    previous_records = None
    previous_insights = None
    if args.previous_run:
        previous_records, previous_insights = discover_previous_run(args.previous_run)
    if args.insights:
        previous_insights = read_evaluation_insights(args.insights)
    current_prompt = read_current_prompt(args.current_prompt) if args.current_prompt else ""
    cache = make_analysis_cache(args, settings)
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
        bundle = build_graph_bundle(chunks, cache, settings, llm, progress_enabled)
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


def _revary(args, settings) -> int:
    llm, call_cache = open_llm(args, settings)
    progress_enabled = progress_on(args, settings)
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
    cache = make_workflow_cache(args, settings)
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
            embedder=make_embedder(settings, llm, cache), min_quote_words=settings.min_quote_words,
            max_consecutive_call_failures=settings.max_consecutive_call_failures,
        )
        boundary_check = None
        if args.documents and settings.verify_unanswerable:
            chunks, _ = make_analysis_cache(args, settings).load_chunks(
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


def _reground(args, settings) -> int:
    llm, _ = open_llm(args, settings)
    progress_enabled = progress_on(args, settings)
    all_questions = read_questions(args.questions)
    if args.all:
        targets = [q for q in all_questions if q.answerable and q.expected_behavior.value == "answer"]
    else:
        targets = [q for q in all_questions if q.review_status.lower() == "needs_reground"]
    if not targets:
        selector = "answerable answer-task" if args.all else "needs_reground"
        raise SystemExit(f"No {selector} questions found in {args.questions}; nothing to re-ground.")
    cache = make_analysis_cache(args, settings)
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
            llm, settings.generation_target, progress_enabled, embedder=make_embedder(settings, llm, cache), min_quote_words=settings.min_quote_words,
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


def _add_broad(args, settings) -> int:
    llm, call_cache = open_llm(args, settings)
    progress_enabled = progress_on(args, settings)
    questions = read_questions(args.questions)
    broad_plan = GenerationPlan.model_validate_json(args.plan.read_text(encoding="utf-8")) if args.plan else None
    if broad_plan is not None:
        settings = replace(settings, **broad_plan.graph["used"])
    concurrency = settings.max_concurrency if args.max_concurrency is None else args.max_concurrency
    if concurrency < 1:
        raise ValueError("--max-concurrency must be positive")
    cache = make_analysis_cache(args, settings)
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
        bundle = build_graph_bundle(
            chunks, cache, settings, llm, progress_enabled, max_concurrency=concurrency,
            theme_vocabulary=_plan_vocabulary(broad_plan),
        )
        generator = SilverSetGenerator(llm, settings.generation_target, progress_enabled, embedder=make_embedder(settings, llm, cache),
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


COMMANDS = {
    "generate": Command(_generate),
    "plan": Command(_plan),
    "generate-prompt": Command(_generate_prompt),
    "revary": Command(_revary),
    "reground": Command(_reground),
    "add-broad": Command(_add_broad),
}
