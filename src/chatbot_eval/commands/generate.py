"""Commands that build or extend a silver question set from the documents.

`generate`, `plan`, `generate-prompt`, `revary`, `reground` and `add-broad`: each reads the corpus
through the shared caches, calls a model, and writes its outputs and a run manifest. The helpers above
the commands size and print the generation plan and write the generation diagnostics.
"""
from __future__ import annotations


import logging
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from ..artifacts import (
    RunManifest, input_inventory,
)
from ..generator import SilverSetGenerator, boundary_note, generation_fingerprint, reground_fingerprint
from ..history import (
    discover_previous_run, read_current_prompt, read_evaluation_insights,
)
from ..io import read_questions, write_questions
from ..models import QuestionForm, SilverQuestion
from ..planning import GenerationPlan
from ..prompt_generator import SystemPromptGenerator, prompt_generation_fingerprint, write_prompt_package
from ..question_sets import assign_stable_ids
from ..prompt_policy import POLICY_VERSION

from ..stages.generate import (
    GenerateRequest, PlanRequest, graph_topics_as_candidates, plan_vocabulary, run_generate,
    run_plan,
)
from .common import (
    Command, build_graph_bundle, cli_progress, make_analysis_cache, make_embedder, make_workflow_cache, open_llm,
    progress_on, request_from_args,
)

logger = logging.getLogger(__name__)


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


def _generate(args, settings) -> int:
    result = run_generate(request_from_args(GenerateRequest, args), settings, cli_progress(args, settings))
    if result.plan is not None:
        _print_plan(result.plan)
    if not result.generated:
        report = result.incremental_report
        print(
            f"Incremental: no new chunks, nothing generated; {len(report['marked_needs_reground'])} "
            f"of {result.question_count} existing questions marked needs_reground (run `reground` on the output).\n"
            f"Review CSV: {result.questions_csv}\nProvenance JSONL: {result.questions_jsonl}\n"
            f"Generation diagnostics: {result.diagnostics_path}"
        )
        return 0
    if result.merge:
        merge = result.merge
        print(
            f"Generated {merge['new_generated']} questions and merged into "
            f"{merge['existing_kept']} existing "
            f"({merge['new_added']} added, {merge['new_dropped_duplicate']} dropped as duplicates); "
            f"{merge['merged_total']} total."
        )
    else:
        print(f"Generated {result.question_count} questions across {result.topic_count} discovered topics.")
    if result.incremental_report:
        report = result.incremental_report
        print(
            f"Incremental: {report['new_chunks']} new chunks; "
            f"{len(report['marked_needs_reground'])} existing questions marked needs_reground "
            "(run `reground` on the output)."
        )
    print(f"Review CSV: {result.questions_csv}\nProvenance JSONL: {result.questions_jsonl}\nGeneration diagnostics: {result.diagnostics_path}")
    if result.generated_count < result.requested_total:
        print(
            f"Note: generated fewer than planned ({result.generated_count}/{result.requested_total}); "
            "see topic_shortfalls and rejected in the generation diagnostics."
        )
    return 0


def _plan(args, settings) -> int:
    result = run_plan(request_from_args(PlanRequest, args), settings, cli_progress(args, settings))
    _print_plan(result.plan)
    print(f"Plan: {result.plan_path}\nEdit per-topic numbers or totals as needed, then run: generate --plan {result.plan_path}")
    return 0


def _generate_prompt(args, settings) -> int:
    llm, _ = open_llm(args, settings)
    progress_enabled = progress_on(args, settings)
    profile = args.instruction_profile or settings.prompt_instruction_profile
    answer_policy = args.answer_policy or settings.prompt_answer_policy
    assistant_name = args.assistant_name or settings.wording.assistant_name
    audience = args.audience or settings.wording.audience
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
            "assistant_name": assistant_name, "audience": audience,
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
        topics = graph_topics_as_candidates(bundle)
        prompt_generator = SystemPromptGenerator(
            llm, settings.prompt_target,
            document_context_chars=settings.prompt_max_document_chars,
            evaluation_context_chars=settings.prompt_max_evaluation_chars,
            auxiliary_context_chars=settings.prompt_max_auxiliary_chars,
            instruction_profile=profile, answer_policy=answer_policy,
            placeholder_answers=settings.wording.placeholder_answers,
            decisions=settings.wording.prompt_decisions, referrals=settings.wording.emergency_referrals,
        )
        package = cache.load_prompt_package(
            chunk_key=chunk_key, topics=topics,
            assistant_name=assistant_name, audience=audience,
            previous_records=previous_records or [], previous_insights=previous_insights,
            current_prompt=current_prompt, model=settings.prompt_target,
            transport=settings.gemini_transport,
            document_context_chars=settings.prompt_max_document_chars,
            evaluation_context_chars=settings.prompt_max_evaluation_chars,
            auxiliary_context_chars=settings.prompt_max_auxiliary_chars,
            instruction_profile=profile, answer_policy=answer_policy,
            decisions=settings.wording.prompt_decisions, referrals=settings.wording.emergency_referrals,
            implementation_sha256=prompt_generation_fingerprint(),
            generate=lambda: prompt_generator.generate(
                chunks, topics, assistant_name=assistant_name, audience=audience,
                previous_records=previous_records, previous_insights=previous_insights,
                current_prompt=current_prompt,
            ),
        )
        prompt_path, package_path = write_prompt_package(package, args.output)
        manifest.complete(
            topic_count=len(topics), chunk_count=len(chunks), prompt_model=settings.prompt_target,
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
            boundary_check = lambda text, parent: generator.answerable_in_corpus(  # noqa: E731
                text, chunks, evidence_limit=settings.unanswerable_evidence_limit,
                tolerate=settings.continue_on_call_failure, rejected=revary_rejected, note=boundary_note(parent),
            )
        merged, revary_diagnostics = generator.regenerate_variations(
            questions,
            variation_budget=args.variation_count,
            ambiguous_variation_share=ambiguous_share,
            max_candidate_rounds=settings.max_candidate_rounds,
            excluded_questions=excluded_questions,
            batch_size=settings.variation_batch_size,
            semantic_duplicate_threshold=settings.semantic_duplicate_threshold,
            continue_on_call_failure=settings.continue_on_call_failure,
            mode=mode, keep_existing=args.keep_existing, boundary_check=boundary_check,
            wording=settings.wording,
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
    if sum(map(bool, (args.boundary, args.all, args.question_fit))) > 1:
        raise SystemExit("--boundary, --question-fit and --all select different questions; use one of them.")
    llm, _ = open_llm(args, settings)
    progress_enabled = progress_on(args, settings)
    all_questions = read_questions(args.questions)
    by_id = {q.id: q for q in all_questions}
    if args.boundary:
        targets = [q for q in all_questions if q.expected_behavior.value == "abstain"]
        selector = "abstention-task"
    elif args.question_fit:
        targets = [q for q in all_questions if q.question_form == QuestionForm.BROAD or (
            q.expected_behavior.value == "answer" and q.parent_question_id in by_id and (
                q.question_form == QuestionForm.NATURAL_USER or
                (q.question_form == QuestionForm.AMBIGUOUS and q.clarification_acceptable)))]
        selector = "broad or graded variant"
    elif args.all:
        targets = [q for q in all_questions if q.answerable and q.expected_behavior.value == "answer"]
        selector = "answerable answer-task"
    else:
        targets = [q for q in all_questions if q.review_status.lower() == "needs_reground"]
        selector = "needs_reground"
    if args.ids:
        wanted = _id_list(args.ids)
        targets = [q for q in targets if q.id in wanted]
        selector += f" (limited by --ids to {len(wanted)} ids)"
    if not targets:
        raise SystemExit(f"No {selector} questions found in {args.questions}; nothing to re-ground.")
    concurrency = settings.max_concurrency if args.max_concurrency is None else args.max_concurrency
    if concurrency < 1:
        raise SystemExit("--max-concurrency must be positive")
    evidence_limit = args.evidence_limit if args.evidence_limit is not None else (
        settings.unanswerable_evidence_limit if args.boundary else 12)
    cache = make_analysis_cache(args, settings)
    with RunManifest(
        args.output, command=args.command, settings=settings,
        inputs=[args.questions, args.documents],
        parameters={
            "target_count": len(targets), "total_questions": len(all_questions),
            "reground_all": args.all, "boundary": args.boundary, "question_fit": args.question_fit, "ids": args.ids or "",
            "evidence_limit": evidence_limit,
            "rewrite": not args.no_rewrite, "max_concurrency": concurrency,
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

        def one(question: SilverQuestion):
            if args.question_fit:
                if question.question_form == QuestionForm.BROAD:
                    return generator.refit_broad(question, chunks, min_points=settings.broad_min_key_points,
                                                 evidence_limit=args.evidence_limit or 24)
                return generator.refit_variant_claims(question, by_id[question.parent_question_id])
            if args.boundary:
                return generator.reground_boundary(
                    question, chunks, evidence_limit=evidence_limit, verify=settings.verify_answer_completeness,
                )
            return generator.reground_one(question, chunks, evidence_limit=evidence_limit, rewrite=not args.no_rewrite)

        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            outcomes = dict(zip((q.id for q in targets), pool.map(one, targets)))
        regrounded_count = 0
        rewritten_ids: list[str] = []
        failures: list[dict] = []
        merged: list[SilverQuestion] = []
        for question in all_questions:
            if question.id not in outcomes:
                merged.append(question)
                continue
            updated, reason = outcomes[question.id]
            if updated is not None:
                merged.append(updated)
                regrounded_count += 1
                if reason == "reference_rewritten":
                    rewritten_ids.append(question.id)
            else:
                # Keep the original row untouched; record why it could not be regrounded.
                merged.append(question)
                failures.append({"id": question.id, "reason": reason})
                if not args.boundary:
                    logger.warning("reground_failed id=%s reason=%s", question.id, reason)
        boundary = _boundary_report(all_questions, outcomes) if args.boundary else {}
        question_fit = _outcome_report(outcomes) if args.question_fit else {}
        csv_path, jsonl_path = write_questions(merged, args.output)
        manifest.complete(
            question_count=len(merged), regrounded=regrounded_count,
            rewritten=len(rewritten_ids), rewritten_ids=rewritten_ids[:200],
            failed=len(failures), failures=failures[:50] if not (args.boundary or args.question_fit) else [],
            boundary=boundary, question_fit=question_fit,
            reground_fingerprint=reground_fingerprint(),
            cache=cache.summary(),
            outputs=input_inventory([csv_path, jsonl_path]),
        )
    if args.question_fit:
        print(
            f"Re-fitted {len(targets)} broad questions and graded variants to their own wording: "
            f"outcomes {question_fit['outcomes']}.\nSilver CSV: {csv_path}\nProvenance JSONL: {jsonl_path}"
        )
    elif args.boundary:
        print(
            f"Re-checked {len(targets)} abstention questions against the whole corpus: "
            f"{boundary['reclassified']} answered by the documents became answer tasks with a grounded reference; "
            f"outcomes {boundary['outcomes']}.\nSilver CSV: {csv_path}\nProvenance JSONL: {jsonl_path}"
        )
        if boundary["family_disagreements"]:
            print(f"{len(boundary['family_disagreements'])} question/variant pair(s) got different verdicts; "
                  "see run_manifest.json (boundary.family_disagreements).")
    else:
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


def _id_list(value: str) -> set[str]:
    """Question ids from `--ids`: a file with one id per line, or ids separated by commas."""
    path = Path(value)
    text = path.read_text(encoding="utf-8") if path.is_file() else value
    return {part.strip() for part in text.replace(",", "\n").splitlines() if part.strip()}


def _outcome_report(outcomes: dict) -> dict:
    """Counts by outcome and the ids of every outcome except ``unchanged``, for a `reground` manifest."""
    reasons = {qid: reason for qid, (_, reason) in outcomes.items()}
    by_reason: dict[str, list[str]] = {}
    for qid, reason in reasons.items():
        if reason != "unchanged":
            by_reason.setdefault(reason, []).append(qid)
    return {"outcomes": dict(Counter(reasons.values())), "ids_by_outcome": by_reason}


def _boundary_report(questions: list[SilverQuestion], outcomes: dict) -> dict:
    """`reground --boundary` outcomes for the manifest: counts by reason, the reclassified ids, the ids per reason
    other than still-unanswerable, and question/variant pairs (by ``parent_question_id``) that got different verdicts."""
    reasons = {qid: reason for qid, (_, reason) in outcomes.items()}
    flipped = {qid for qid, reason in reasons.items() if reason == "boundary_reclassified"}
    by_reason: dict[str, list[str]] = {}
    for qid, reason in reasons.items():
        if reason not in {"still_unanswerable"}:
            by_reason.setdefault(reason, []).append(qid)
    pairs = [
        {"question_id": q.id, "parent_question_id": q.parent_question_id,
         "reclassified": q.id if q.id in flipped else q.parent_question_id}
        for q in questions
        if q.id in reasons and q.parent_question_id in reasons and (q.id in flipped) != (q.parent_question_id in flipped)
    ]
    return {"reclassified": len(flipped), "outcomes": dict(Counter(reasons.values())),
            "ids_by_outcome": by_reason, "family_disagreements": pairs}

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
            theme_vocabulary=plan_vocabulary(broad_plan),
        )
        generator = SilverSetGenerator(llm, settings.generation_target, progress_enabled, embedder=make_embedder(settings, llm, cache),
                                   min_quote_words=settings.min_quote_words,
                                   max_consecutive_call_failures=settings.max_consecutive_call_failures)
        rejected: Counter = Counter()
        broad = generator.generate_broad(
            chunks, bundle, corpus_questions=settings.broad_corpus_questions,
            population_limit=settings.broad_population_limit, min_points=settings.broad_min_key_points,
            existing=tuple(q.question for q in kept), concurrency=concurrency,
            tolerate=settings.continue_on_call_failure, rejected=rejected, wording=settings.wording,
        )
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
