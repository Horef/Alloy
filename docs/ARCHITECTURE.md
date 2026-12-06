# Architecture
Status: current (verified 2026-10-23)

Updated 2026-10-23. Only the boundaries and invariants that every change must keep, and an index of
the design reference. How each component works and why is in [design/](design/overview.md), one
file per component; the file-level map is generated in [MAP.md](MAP.md). The
[README](../README.md) is the user manual.

## Overview

Alloy has two halves that share data contracts but no runtime state. **Generation** turns a
document corpus into a *silver* Hebrew question set (chunks → knowledge graph → topics → validated
candidates → variants), which people review. **Evaluation** sends approved questions to a chatbot
or reads saved answers, has an LLM judge score each answer claim by claim, classifies the scores
with deterministic code, and reports metrics. A system-prompt generator and optional insights reuse
the same pieces. The system map and design principles are in
[design/overview.md](design/overview.md).

## Boundaries and invariants

Enforced by `python tools/docmap.py check` (`[[tool.docmap.forbid]]` in `pyproject.toml`):

- Only `llm.py` imports the Gemini SDK (`google`) and only `llm_providers.py` imports `boto3`
  (lazily, an optional extra). Every other module depends on the `StructuredLLM` protocol, so the
  whole suite runs offline with fakes, and any provider that implements the protocol can be used.
- No module imports `cli.py`, and nothing but `cli.py` imports the `commands/` package (one module per command group, dispatched
  through `commands.COMMANDS`). Together they are the only code that wires components together.

Enforced by tests:

- **Model output is a proposal; code decides.** Canonical and boundary questions are accepted only
  if their quotes occur verbatim in the cited chunks (`grounding.validate_candidate`); broad
  questions carry no quotes, and each key point is instead checked against the text of the cited
  documents' chunks (`generator.generate_broad`); judge totals are recomputed from
  per-claim assessments (`evaluator.apply_fixed_claims`) and outcomes come from `classify`; prompt
  packages pass `validate_prompt_package`. Every rejection is counted under a named reason
  (`tests/test_generator.py`, `test_evaluator.py`, `test_prompt_generator.py`).
- **Errors are not quality.** Chatbot and judge failures become `chatbot_error` / `judge_error`
  and are excluded from every quality denominator (`tests/test_report.py`).
- **Cache keys change whenever outputs would change**, and only then: keys fingerprint prompts,
  schemas and deterministic code with `contracts.closure_fingerprint`, which hashes the import
  closure of the stage's entry modules and ignores comments and docstrings (`tests/test_cache.py`, `test_contracts.py`). The cache directory must lie outside the
  corpus (`tests/test_cli.py`).
- **Reproducible output.** Seeded calls, content-hash IDs and a fixed merge order; concurrency does
  not change the result (`tests/test_generator.py`).
- **Checks that cost calls are on by default (D87) and each can be turned off**; every one reports its outcome in the
  diagnostics or manifest (`tests/test_config.py`, `test_generator.py`).
- **Secrets never reach artifacts.** API keys come only from the environment and are removed from
  run manifests (`tests/test_artifacts.py`); logs carry counts and IDs, not content
  (`tests/test_llm.py` for quota logging).
- **Every stage is a function of a typed request** (D91): `stages.run_<stage>(request, settings, progress)` returns a
  JSON-serialisable result and writes the same outputs and manifest whoever calls it; the CLI only parses and prints
  (`tests/test_stages.py`). Stages import no argparse (`pyproject.toml` forbid rule).
- **Docs follow the code.** Every setting, CLI option and module is documented
  (`tests/test_docs_consistency.py`).

By convention (reviewed, not tested):

- Every prompt treats documents, questions and answers as untrusted data and asks for Hebrew output;
  the model is never given tools (automatic function calling is disabled).
- Corpora, outputs, caches, `.env` and `config.toml` are never committed (`.gitignore`); caches
  contain document text and are protected like the corpus.

## Design reference

1. [What Alloy does, in one page](design/overview.md#1-what-alloy-does-in-one-page)
2. [System map](design/overview.md#2-system-map)
3. [Design principles that cut across every component](design/overview.md#3-design-principles-that-cut-across-every-component)
4. [Configuration and entry points](design/configuration.md)
5. [The model layer (`llm.py`, `llm_providers.py`)](design/model-layer.md)
6. [Ingestion and chunking (`documents.py`, `pdf_markdown.py`, `layer_reliability.py`)](design/ingestion.md)
7. [The corpus knowledge graph (`graph_build.py`, `graph.py`)](design/graph.md)
8. [Retrieval and Hebrew text rules (`retrieval.py`, `hebrew_text.py`)](design/retrieval.md)
9. [Caching, identity, and invalidation (`cache.py`, `contracts.py`)](design/caching.md)
10. [Automatic sizing (`planning.py`)](design/planning.md)
11. [Question generation (`generator.py`, `generation_prompts.py`, `evidence.py`, `grounding.py`, `question_sets.py`, `quotas.py`, `apportion.py`, `variations.py`, `broad.py`, `reground.py`, `incremental.py`)](design/generation.md)
12. [Human review and set maintenance (`review.py`)](design/review.md)
13. [Evaluation (`adapters.py`, `results_io.py`, `question_ids.py`, `evaluator.py`, `judge_prompts.py`)](design/evaluation.md)
14. [Metrics and reporting (`metrics.py`, `report.py`)](design/reporting.md)
15. [Insights and topic inference (`insights.py`, `topics.py`)](design/insights-and-topics.md)
16. [System-prompt generation (`prompt_generator.py`, `prompt_policy.py`)](design/prompt-generation.md)
17. [Artifacts, reliability, and observability (`artifacts.py`, `io.py`)](design/artifacts.md)
18. [Security and data handling](design/security.md)
19. [Known limitations](design/limitations.md)
22. [Personalization (`profiles.py`, `personas.py`, `conditions.py`, `rules.py`, `rule_quotes.py`, `rule_population.py`, `rule_conflicts.py`, `rule_dedup.py`, `rule_bars.py`, `personal_questions.py`, `question_context.py`, `persona_report.py`)](design/personalization.md)
23. [Judge calibration (`calibration.py`, `stats.py`)](design/calibration.md)
24. [The service layer (`stages/`, `progress.py`)](design/service.md)

Sections 22 to 24 were added after the split. Section 21, [References](design/references.md), lists the works cited as [R1], [R2], and so on.
Sections keep their original numbers, so "section 9" still means caching. The original section 20,
the fixes made while this reference was written, is a dated record in
[archive/architecture-review-fixes.md](archive/architecture-review-fixes.md).
