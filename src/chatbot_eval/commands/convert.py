"""The `convert-pdf` command: PDFs to Markdown, locally and offline or Gemini-assisted."""
from __future__ import annotations


import json
import logging
from collections import Counter

from ..artifacts import (
    RunManifest, atomic_write_text, input_inventory,
)
from ..config import load_settings
from ..pdf_markdown import convert_path
from ..progress import track

from .common import (
    Command, open_llm, progress_on,
)

logger = logging.getLogger(__name__)


def _is_local(args, settings) -> bool:
    return (args.backend or settings.conversion_backend) == "local"


def _requires_api_key(args) -> bool:
    return not _is_local(args, load_settings(args.config, require_api_key=False))


def _convert(args, settings) -> int:
    progress_enabled = progress_on(args, settings)
    if _is_local(args, settings):
        return _convert_pdf(args, settings, None, progress_enabled)
    llm, call_cache = open_llm(args, settings)
    return _convert_pdf(args, settings, llm, progress_enabled, call_cache)


def _convert_pdf(args, settings, llm, progress_enabled: bool, call_cache=None) -> int:
    backend = args.backend or settings.conversion_backend
    pages_per_call = settings.conversion_pages_per_call if args.pages_per_call is None else args.pages_per_call
    concurrency = settings.max_concurrency if args.max_concurrency is None else args.max_concurrency
    if pages_per_call < 1 or concurrency < 1:
        raise ValueError("--pages-per-call and --max-concurrency must be positive")
    if not args.input.exists():
        raise ValueError(f"Input not found: {args.input}")
    if args.input.is_dir() and args.output.resolve().is_relative_to(args.input.resolve()):
        raise ValueError("The output folder must be outside --input, or the PDFs and their Markdown would both be read as corpus")
    ocr = args.ocr or settings.conversion_ocr
    # Reports live in a hidden folder so the output can be used directly as --documents.
    report_dir = args.output / ".alloy"
    with RunManifest(
        report_dir, command=args.command, settings=settings, inputs=[args.input],
        parameters={"backend": backend, "pages_per_call": pages_per_call, "ocr": ocr, "max_concurrency": concurrency},
    ) as manifest:
        reports = convert_path(
            args.input, args.output, backend=backend, llm=llm, model=settings.conversion_target,
            pages_per_call=pages_per_call, min_recall=settings.conversion_min_recall,
            min_precision=settings.conversion_min_precision, ocr=ocr,
            ocr_languages=settings.conversion_ocr_languages, max_concurrency=concurrency,
            progress=lambda files: track(files, enabled=progress_enabled, description="Converting PDFs", total=len(files)),
        )
        report_path = report_dir / "conversion_report.json"
        atomic_write_text(report_path, json.dumps(reports, ensure_ascii=False, indent=2) + "\n")
        converted = [report for report in reports if "error" not in report]
        manifest.complete(
            converted=len(converted), failed=len(reports) - len(converted),
            pages_needing_ocr={r["source"]: r["pages_needing_ocr"] for r in converted if r["pages_needing_ocr"]},
            llm_call_cache=call_cache.summary() if call_cache is not None else {"enabled": False},
            outputs=input_inventory([path for path in args.output.rglob("*.md") if ".alloy" not in path.parts]),
        )
    methods: Counter = Counter()
    for report in converted:
        methods.update(report["methods"])
    print(
        f"Converted {len(converted)} of {len(reports)} PDFs to Markdown in {args.output} ({backend}); "
        f"pages by method: {dict(methods)}.\nReport: {report_path}"
    )
    needing_ocr = sum(len(report["pages_needing_ocr"]) for report in converted)
    if needing_ocr:
        print(f"{needing_ocr} page(s) had no text layer and need OCR (install Tesseract with Hebrew data, or use --backend gemini).")
    if len(converted) < len(reports):
        print("Some PDFs failed to convert; see the report.")
    return 0


COMMANDS = {
    "convert-pdf": Command(_convert, requires_api_key=_requires_api_key),
}
