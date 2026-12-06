"""The `add-documents` stage: new original files into an existing corpus and its reviewed question set (D97).

A domain admin adds a document to a running corpus. The stage runs the steps that otherwise take four commands
and keeps each one's result: it copies the originals into the originals folder (never changing an existing
file; a different file of the same name is refused unless `overwrite`), converts the PDFs into the Markdown folder
(`convert-pdf`, merged into that folder's report, D96), generates questions for the new chunks only
(`generate --merge-into SET --incremental` with a question budget) and exports the new rows for review
(`review-export`). It adds no logic of its own to those stages: it calls `run_convert_pdf`, `run_generate` and
`run_review_export` and reports what they report. Nothing is written to the earlier question set; the merged set
is a new file under `output`.
"""
from __future__ import annotations

import hashlib
import logging
import os
import tempfile
from pathlib import Path, PurePosixPath

from pydantic import BaseModel

from ..artifacts import RunManifest, input_inventory
from ..config import Settings
from ..incremental import CHUNK_FINGERPRINTS_FILE, read_chunk_fingerprints
from ..io import read_questions, write_questions
from ..progress import ProgressCallback, note, reporting
from .base import CachedRequest, Stage, StageResult
from .convert import ConvertPdfRequest, ConvertPdfResult, run_convert_pdf
from .generate import GenerateRequest, GenerateResult, run_generate
from .review import ReviewExportRequest, ReviewExportResult, run_review_export

logger = logging.getLogger(__name__)

PDF_SUFFIXES = {".pdf"}
MARKDOWN_SUFFIXES = {".md", ".markdown"}


class AddDocumentsRequest(CachedRequest):
    files: list[Path]  # the new original files: PDF or Markdown
    originals: Path  # the corpus's folder of original files
    markdown: Path  # the corpus's Markdown folder (what `generate --documents` reads)
    questions: Path  # the current question set (.jsonl or .csv); its folder holds chunk_fingerprints.json
    output: Path  # where this run writes: generated/ (the merged set), new/, review/ and the run manifest
    max_questions: int  # the question budget for the new documents (a task-scale number: no default)
    subfolder: str = ""  # put the files in this subfolder of the originals and Markdown folders
    overwrite: bool = False  # replace a different file of the same name instead of refusing
    backend: str | None = None  # conversion backend, "local" or "gemini"; default settings.conversion_backend
    pages_per_call: int | None = None
    ocr: str | None = None
    trust: str | None = None  # conversion trust mode (auto, model, text_layer); default settings.conversion_trust
    max_concurrency: int | None = None
    incremental_refresh: bool | None = None  # broad question per topic with new chunks and consistent topic names; None: the setting
    hebrew_columns: bool = False  # Hebrew column headers in the review file


class CopiedFile(BaseModel):
    name: str  # path relative to the originals folder
    original: Path  # where the original now is
    status: str  # "copied", "unchanged" (an identical file was already there) or "replaced" (overwrite)
    markdown: Path | None = None  # for a Markdown original: its copy in the Markdown folder


class AddDocumentsResult(StageResult):
    files: list[CopiedFile]
    convert: ConvertPdfResult | None = None  # None when no file was a PDF
    generate: GenerateResult
    review: ReviewExportResult | None = None  # None when no question was added
    new_question_ids: list[str]  # ids the merged set has and the earlier set had not
    stale_marked: list[str]  # earlier questions the change marked `needs_reground` (an edited or replaced file)
    questions_jsonl: Path  # the merged set (the earlier set is untouched)
    new_questions_jsonl: Path | None = None  # just the new rows, what the review file was exported from


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _copy(source: Path, target: Path) -> None:
    """Copy ``source`` to ``target`` so that ``target`` is never seen half written."""
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.")
    try:
        with os.fdopen(handle, "wb") as out:
            out.write(source.read_bytes())
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _plan_copies(request: AddDocumentsRequest) -> list[tuple[Path, Path, str, Path | None]]:
    """Check every file before anything is written: (source, original target, status, markdown target)."""
    subfolder = PurePosixPath(request.subfolder)
    if subfolder.is_absolute() or ".." in subfolder.parts or any(part.startswith(".") for part in subfolder.parts):
        raise ValueError(f"--subfolder must be a plain relative folder name, not {request.subfolder!r}")
    if not request.files:
        raise ValueError("No files to add")
    if request.max_questions < 1:
        raise ValueError("--max-questions must be positive")
    for folder, label in ((request.originals, "originals"), (request.markdown, "markdown")):
        if not folder.is_dir():
            raise ValueError(f"The {label} folder does not exist: {folder}")
    if request.markdown.resolve().is_relative_to(request.originals.resolve()) or request.originals.resolve().is_relative_to(
        request.markdown.resolve(),
    ):
        raise ValueError("The originals and the Markdown folder must be separate folders, or the PDFs and their Markdown would both be read as corpus")
    if not request.questions.is_file():
        raise ValueError(f"Question set not found: {request.questions}")
    read_chunk_fingerprints(request.questions.parent / CHUNK_FINGERPRINTS_FILE)  # fails loudly, before anything is copied
    plan: list[tuple[Path, Path, str, Path | None]] = []
    claimed: dict[Path, Path] = {}
    for source in request.files:
        if not source.is_file():
            raise ValueError(f"File not found: {source}")
        suffix = source.suffix.lower()
        if suffix not in PDF_SUFFIXES | MARKDOWN_SUFFIXES:
            raise ValueError(f"{source.name}: only PDF and Markdown files can be added, not {suffix or 'files without an extension'}")
        if source.name.startswith("."):
            raise ValueError(f"{source.name}: hidden files are never read as corpus")
        target = request.originals / request.subfolder / source.name
        markdown_target = request.markdown / request.subfolder / (source.name if suffix in MARKDOWN_SUFFIXES else source.with_suffix(".md").name)
        for path in (target, markdown_target):
            if path in claimed:
                raise ValueError(f"{source.name} and {claimed[path].name} would both be written to {path}")
            claimed[path] = source
        if target.exists():
            if _digest(target) == _digest(source):
                status = "unchanged"
            elif request.overwrite:
                status = "replaced"
            else:
                raise ValueError(f"{target} already exists and differs from {source}; pass overwrite to replace it")
        else:
            status = "copied"
        # What is already at the Markdown target: derived from this very PDF (fine), or somebody else's file.
        if markdown_target.exists() and not request.overwrite:
            if suffix in MARKDOWN_SUFFIXES and _digest(markdown_target) != _digest(source):
                raise ValueError(f"{markdown_target} already exists and differs from {source}; pass overwrite to replace it")
            if suffix in PDF_SUFFIXES and status == "copied":
                raise ValueError(f"{markdown_target} already exists in the Markdown folder, not as the conversion of an earlier original; pass overwrite to replace it")
        plan.append((source, target, status, markdown_target if suffix in MARKDOWN_SUFFIXES else None))
    return plan


def run_add_documents(
    request: AddDocumentsRequest, settings: Settings, progress: ProgressCallback | None = None,
) -> AddDocumentsResult:
    with reporting("add-documents", progress):
        plan = _plan_copies(request)
        existing_ids = {question.id for question in read_questions(request.questions)}
        with RunManifest(
            request.output, command="add-documents", settings=settings, inputs=list(request.files) + [request.questions],
            parameters={
                "originals": str(request.originals), "markdown": str(request.markdown), "subfolder": request.subfolder,
                "max_questions": request.max_questions, "overwrite": request.overwrite,
            },
        ) as manifest:
            note("Copying originals", f"{len(plan)} file(s)")
            copied: list[CopiedFile] = []
            for source, target, status, markdown_target in plan:
                if status != "unchanged":
                    _copy(source, target)
                if markdown_target is not None and not (markdown_target.exists() and _digest(markdown_target) == _digest(source)):
                    _copy(source, markdown_target)
                copied.append(CopiedFile(
                    name=target.relative_to(request.originals).as_posix(), original=target, status=status, markdown=markdown_target,
                ))
            pdfs = [target for source, target, _, markdown_target in plan if markdown_target is None]
            convert_result = None
            if pdfs:
                note("Converting PDFs", f"{len(pdfs)} file(s)")
                convert_result = run_convert_pdf(
                    ConvertPdfRequest(
                        input=request.originals, only=pdfs, root=request.originals, output=request.markdown,
                        backend=request.backend, pages_per_call=request.pages_per_call, ocr=request.ocr, trust=request.trust,
                        max_concurrency=request.max_concurrency, config_dir=request.config_dir, cache_dir=request.cache_dir,
                        refresh_cache=request.refresh_cache, no_cache=request.no_cache, keep_stale_cache=request.keep_stale_cache,
                    ),
                    settings, progress,
                )
            note("Generating questions", f"at most {request.max_questions} for the new chunks")
            generate_result = run_generate(
                GenerateRequest(
                    documents=request.markdown, output=request.output / "generated", max_questions=request.max_questions,
                    merge_into=request.questions, incremental=True, incremental_refresh=request.incremental_refresh,
                    max_concurrency=request.max_concurrency,
                    config_dir=request.config_dir, cache_dir=request.cache_dir, refresh_cache=request.refresh_cache,
                    no_cache=request.no_cache, keep_stale_cache=request.keep_stale_cache,
                ),
                settings, progress,
            )
            merged = read_questions(generate_result.questions_jsonl)
            new_rows = [question for question in merged if question.id not in existing_ids]
            review_result = new_jsonl = None
            if new_rows:
                note("Exporting for review", f"{len(new_rows)} new question(s)")
                _, new_jsonl = write_questions(new_rows, request.output / "new")
                review_result = run_review_export(
                    ReviewExportRequest(
                        questions=new_jsonl, output=request.output / "review", hebrew_columns=request.hebrew_columns,
                    ),
                    settings, progress,
                )
            stale = (generate_result.incremental_report or {}).get("marked_needs_reground", [])
            manifest.complete(
                files=[copy.model_dump(mode="json") for copy in copied],
                new_question_count=len(new_rows), new_question_ids=[question.id for question in new_rows],
                stale_marked=stale, outputs=input_inventory([generate_result.questions_jsonl] + ([new_jsonl] if new_jsonl else [])),
            )
        logger.info("command_completed command=add-documents files=%d new_questions=%d", len(copied), len(new_rows))
        return AddDocumentsResult(
            files=copied, convert=convert_result, generate=generate_result, review=review_result,
            new_question_ids=[question.id for question in new_rows], stale_marked=list(stale),
            questions_jsonl=generate_result.questions_jsonl, new_questions_jsonl=new_jsonl,
        )


STAGES = [
    Stage("add-documents", "Add new PDF or Markdown documents to a corpus: copy, convert, generate questions for the new chunks, export them for review",
          AddDocumentsRequest, AddDocumentsResult, run_add_documents, calls_model=True),
]
