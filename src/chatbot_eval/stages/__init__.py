"""The stages of Alloy as a service layer: typed requests, JSON-serialisable results, progress events, and a registry (D91).

Every stage is `run_<stage>(request, settings, progress=None) -> result`: the request and result are pydantic models
with plain fields (no argparse), `progress` is an optional callback receiving `progress.ProgressEvent`s, and the
stage writes its outputs and run manifest exactly as the CLI always did. The CLI commands in `commands/` only parse
arguments into a request, call the stage and print its result; a website or script calls the same functions.

`STAGES` maps a stage's name (the CLI command) to its `Stage` record (request and result models, the run function, whether
it can call a model); `describe_stages()` lists them as JSON with both schemas, which is what a frontend renders forms from.
Covered: profile-check, personas, generate-personal, plan, generate, evaluate-file, review-export, convert-pdf, add-documents
(which runs convert-pdf, generate and review-export in turn, D97).
Modules: `personal`, `generate`, `evaluate`, `review`, `convert`, `documents`; `base` has the request, result and `Stage` types and
`common` the setup they share (model client, caches, graph bundle). `jobs.JobRunner` runs any registered stage
in the background for a web backend (D98); it is not a stage.
"""
from __future__ import annotations

from . import convert, documents, evaluate, generate, personal, review
from .base import Stage

STAGES: dict[str, Stage] = {}
for _module in (personal, generate, evaluate, review, convert, documents):
    for _stage in _module.STAGES:
        assert _stage.name not in STAGES, f"stage {_stage.name} is defined twice"
        STAGES[_stage.name] = _stage


def describe_stages() -> list[dict]:
    """Every stage as JSON (name, summary, calls_model, needs_settings, request_schema, result_schema), in registry order."""
    return [stage.describe() for stage in STAGES.values()]
