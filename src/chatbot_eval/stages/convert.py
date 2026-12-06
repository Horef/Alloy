"""The `convert-pdf` stage: PDFs to Markdown, locally and offline or Gemini-assisted (D91)."""
from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path

from pydantic import BaseModel

from ..artifacts import RunManifest, atomic_write_text, input_inventory
from ..config import Settings
from ..pdf_markdown import convert_path, merge_conversion_reports
from ..progress import ProgressCallback, reporting, track
from .base import CachedRequest, Stage, StageResult
from .common import open_llm

logger = logging.getLogger(__name__)


class ConvertPdfRequest(CachedRequest):
    input: Path  # a PDF file or a folder searched recursively for PDFs
    output: Path = Path("outputs/markdown")  # the input layout is mirrored as .md files
    backend: str | None = None  # "local" or "gemini"; default settings.conversion_backend
    pages_per_call: int | None = None
    ocr: str | None = None  # "auto" or "off"; default settings.conversion_ocr
    trust: str | None = None  # "auto", "model" or "text_layer": who wins a model/text-layer disagreement; default settings.conversion_trust
    max_concurrency: int | None = None
    # The folder the source names and the output layout are relative to (default: --input for a folder, the
    # file's own folder for one file). Convert one file of a corpus into its existing layout by passing the corpus folder.
    root: Path | None = None
    only: list[Path] | None = None  # convert just these PDFs (each inside --input) instead of every PDF under it


class ConversionFailure(BaseModel):
    source: str
    error: str


class ConvertPdfResult(StageResult):
    backend: str
    total: int  # PDFs found
    converted: int
    failed: int
    failures: list[ConversionFailure]  # the PDFs that did not convert, with the reason
    methods: dict[str, int]  # converted pages by method (text, ocr, model, empty)
    pages_needing_ocr: int  # pages with no text layer that no OCR read
    model_kept_despite_disagreement: int = 0  # pages whose model transcription was kept although it disagrees with the text layer (trust)
    local_fallback_pages: int = 0  # pages where the text layer replaced the model's transcription
    report_path: Path
    output: Path
    report_entries: int  # files the merged report lists (this run's and the earlier ones kept)
    missing_sources: list[str]  # report entries whose original PDF no longer exists


def uses_model(backend: str | None, settings: Settings) -> bool:
    """Whether a run with this backend (None: the settings') calls a model."""
    return (backend or settings.conversion_backend) != "local"


def run_convert_pdf(
    request: ConvertPdfRequest, settings: Settings, progress: ProgressCallback | None = None,
) -> ConvertPdfResult:
    with reporting("convert-pdf", progress):
        llm, call_cache = (None, None) if not uses_model(request.backend, settings) else open_llm(request, settings)
        backend = request.backend or settings.conversion_backend
        pages_per_call = settings.conversion_pages_per_call if request.pages_per_call is None else request.pages_per_call
        concurrency = settings.max_concurrency if request.max_concurrency is None else request.max_concurrency
        if pages_per_call < 1 or concurrency < 1:
            raise ValueError("--pages-per-call and --max-concurrency must be positive")
        if not request.input.exists():
            raise ValueError(f"Input not found: {request.input}")
        if request.input.is_dir() and request.output.resolve().is_relative_to(request.input.resolve()):
            raise ValueError("The output folder must be outside --input, or the PDFs and their Markdown would both be read as corpus")
        ocr = request.ocr or settings.conversion_ocr
        trust = request.trust or settings.conversion_trust
        if trust not in ("auto", "model", "text_layer"):
            raise ValueError("--trust must be auto, model or text_layer")
        # Reports live in a hidden folder so the output can be used directly as --documents.
        report_dir = request.output / ".alloy"
        with RunManifest(
            report_dir, command="convert-pdf", settings=settings, inputs=[request.input],
            parameters={
                "backend": backend, "pages_per_call": pages_per_call, "ocr": ocr, "max_concurrency": concurrency,
                "trust": trust, "layer_distrust_threshold": settings.conversion_layer_threshold,
            },
        ) as manifest:
            reports = convert_path(
                request.input, request.output, backend=backend, llm=llm, model=settings.conversion_target,
                pages_per_call=pages_per_call, min_recall=settings.conversion_min_recall,
                min_precision=settings.conversion_min_precision, ocr=ocr,
                ocr_languages=settings.conversion_ocr_languages, max_concurrency=concurrency,
                progress=lambda files: track(files, enabled=True, description="Converting PDFs", total=len(files)),
                root=request.root, only=request.only, trust=trust, layer_threshold=settings.conversion_layer_threshold,
            )
            # One file or a subset converted into an existing folder keeps the report entries of the rest.
            report_path = report_dir / "conversion_report.json"
            earlier = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else []
            root = request.root or (request.input if request.input.is_dir() else request.input.parent)
            merged = merge_conversion_reports(earlier, reports, root)
            atomic_write_text(report_path, json.dumps(merged, ensure_ascii=False, indent=2) + "\n")
            converted = [report for report in reports if "error" not in report]
            manifest.complete(
                converted=len(converted), failed=len(reports) - len(converted), report_entries=len(merged),
                pages_needing_ocr={r["source"]: r["pages_needing_ocr"] for r in converted if r["pages_needing_ocr"]},
                llm_call_cache=call_cache.summary() if call_cache is not None else {"enabled": False},
                outputs=input_inventory([path for path in request.output.rglob("*.md") if ".alloy" not in path.parts]),
            )
        methods: Counter = Counter()
        for report in converted:
            methods.update(report["methods"])
        return ConvertPdfResult(
            backend=backend, total=len(reports), converted=len(converted), failed=len(reports) - len(converted),
            failures=[ConversionFailure(source=str(r.get("source", "")), error=str(r["error"])) for r in reports if "error" in r],
            methods=dict(methods), pages_needing_ocr=sum(len(report["pages_needing_ocr"]) for report in converted),
            model_kept_despite_disagreement=sum(len(report.get("model_kept_despite_disagreement", [])) for report in converted),
            local_fallback_pages=sum(report["methods"].get("local_fallback", 0) for report in converted),
            report_path=report_path, output=request.output, report_entries=len(merged),
            missing_sources=[str(entry["source"]) for entry in merged if entry.get("source_missing")],
        )


STAGES = [
    Stage("convert-pdf", "Convert PDFs to Markdown for the knowledge base (local and offline, or Gemini-assisted)",
          ConvertPdfRequest, ConvertPdfResult, run_convert_pdf, calls_model=True, calls_model_when="backend = gemini"),
]
