"""The `review-export` stage: the file a human reviewer edits, written from a silver question set.

Offline: it reads and writes question files and a run manifest and never calls a model (D91).
"""
from __future__ import annotations

import logging
from pathlib import Path

from ..artifacts import RunManifest, input_inventory
from ..config import Settings
from ..io import read_questions
from ..progress import ProgressCallback, reporting
from ..review import write_review_file
from .base import Stage, StageRequest, StageResult

logger = logging.getLogger(__name__)


class ReviewExportRequest(StageRequest):
    questions: Path  # the silver CSV or JSONL to export
    output: Path = Path("outputs/review")
    name: str = "questions_for_review"  # base filename (stem) of the exported CSV and Markdown
    hebrew_columns: bool = False  # Hebrew column headers for the reviewers (the `id` column stays English)
    include_anchors: bool = False  # also export anchor rows; by default they appear only as each variant's parent_question


class ReviewExportResult(StageResult):
    question_count: int  # questions in the set
    exported_count: int  # rows the reviewer edits
    anchors_hidden: int  # anchors shown only as their variant's parent_question
    review_csv: Path
    review_md: Path


def run_review_export(
    request: ReviewExportRequest, settings: Settings | None = None, progress: ProgressCallback | None = None,
) -> ReviewExportResult:
    with reporting("review-export", progress):
        questions = read_questions(request.questions)
        with RunManifest(
            request.output, command="review-export", settings=settings, inputs=[request.questions],
            parameters={"question_count": len(questions), "hebrew_columns": request.hebrew_columns, "name": request.name},
        ) as manifest:
            review_csv, review_md = write_review_file(
                questions, request.output, hebrew_columns=request.hebrew_columns, basename=request.name,
                include_anchors=request.include_anchors,
            )
            manifest.complete(
                question_count=len(questions),
                outputs=input_inventory([review_csv, review_md]),
            )
        exported = len(questions) if request.include_anchors else sum(not q.anchor for q in questions)
        logger.info("command_completed command=review-export question_count=%d output=%s", len(questions), request.output)
        return ReviewExportResult(
            question_count=len(questions), exported_count=exported, anchors_hidden=len(questions) - exported,
            review_csv=review_csv, review_md=review_md,
        )


STAGES = [
    Stage("review-export", "Export a human-readable review file from a generated silver question set", ReviewExportRequest,
          ReviewExportResult, run_review_export, calls_model=False),
]
