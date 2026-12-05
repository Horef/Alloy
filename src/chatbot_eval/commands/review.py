"""Human-review commands: `review-export` writes the file a reviewer edits, `review-merge` rebuilds the set.

Both are offline: they read and write question files and a run manifest and never call a model. `review-export` is the
`stages.review` stage; `review-merge` is still a command function.
"""
from __future__ import annotations


import logging

from ..artifacts import (
    RunManifest, input_inventory,
)
from ..io import read_questions, write_questions
from ..review import MergeDiagnostics, merge_review_file
from ..stages.review import ReviewExportRequest, run_review_export

from .common import Command, cli_progress, never, request_from_args

logger = logging.getLogger(__name__)


def _review_export(args, settings) -> int:
    result = run_review_export(request_from_args(ReviewExportRequest, args), settings, cli_progress(args, settings))
    print(
        f"Exported {result.exported_count} questions for human review"
        + (f" ({result.anchors_hidden} anchors shown as parent_question)" if result.anchors_hidden else "")
        + f".\nEdit this file: {result.review_csv}\nRead-only view: {result.review_md}\n"
        "After review, run 'review-merge' with the original silver file to rebuild the full technical set."
    )
    return 0


def _review_merge(args, settings) -> int:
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


COMMANDS = {
    "review-export": Command(_review_export, requires_api_key=never),
    "review-merge": Command(_review_merge, requires_api_key=never),
}
