"""The `convert-pdf` command: parses arguments into the `stages.convert` request, runs it and prints the result."""
from __future__ import annotations

from ..config import load_settings
from ..stages.convert import ConvertPdfRequest, run_convert_pdf, uses_model

from .common import Command, cli_progress, request_from_args


def _requires_api_key(args) -> bool:
    return uses_model(args.backend, load_settings(args.config, require_api_key=False))


def _convert(args, settings) -> int:
    result = run_convert_pdf(request_from_args(ConvertPdfRequest, args), settings, cli_progress(args, settings))
    print(
        f"Converted {result.converted} of {result.total} PDFs to Markdown in {result.output} ({result.backend}); "
        f"pages by method: {result.methods}.\nReport: {result.report_path} ({result.report_entries} files)"
    )
    if result.missing_sources:
        print(f"{len(result.missing_sources)} file(s) in the report no longer have an original PDF (marked source_missing): {', '.join(result.missing_sources[:5])}")
    if result.pages_needing_ocr:
        print(f"{result.pages_needing_ocr} page(s) had no text layer and need OCR (install Tesseract with Hebrew data, or use --backend gemini).")
    if result.converted < result.total:
        print("Some PDFs failed to convert; see the report.")
    return 0


COMMANDS = {
    "convert-pdf": Command(_convert, requires_api_key=_requires_api_key),
}
