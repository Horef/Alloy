"""The `convert-pdf` and `add-documents` commands: each parses arguments into its stage request, runs it and prints the result."""
from __future__ import annotations

from ..config import load_settings
from ..stages.convert import ConvertPdfRequest, run_convert_pdf, uses_model
from ..stages.documents import AddDocumentsRequest, run_add_documents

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
    if result.model_kept_despite_disagreement or result.local_fallback_pages:
        print(
            f"{result.model_kept_despite_disagreement} page(s) kept the model's transcription although it disagrees with the text layer, "
            f"{result.local_fallback_pages} page(s) fell back to the text layer; see page_details (layer_score, choice, reason) in the report."
        )
    if result.pages_needing_ocr:
        print(f"{result.pages_needing_ocr} page(s) had no text layer and need OCR (install Tesseract with Hebrew data, or use --backend gemini).")
    if result.converted < result.total:
        print("Some PDFs failed to convert; see the report.")
    return 0


def _add_documents(args, settings) -> int:
    result = run_add_documents(request_from_args(AddDocumentsRequest, args), settings, cli_progress(args, settings))
    print(
        f"Added {len(result.files)} file(s) ({', '.join(f'{copy.name}: {copy.status}' for copy in result.files)}); "
        f"{len(result.new_question_ids)} new question(s) in {result.questions_jsonl}."
    )
    if result.convert is not None:
        print(f"Converted {result.convert.converted} of {result.convert.total} PDF(s); pages by method: {result.convert.methods}.")
        for failure in result.convert.failures:
            print(f"  not converted: {failure.source}: {failure.error}")
    if not result.generate.generated:
        print("No new chunks were found, so no questions were generated.")
    if result.stale_marked:
        print(f"{len(result.stale_marked)} earlier question(s) were marked needs_reground (their source text changed).")
    if result.review is not None:
        print(f"Review file for the new questions: {result.review.review_csv}")
    return 0


COMMANDS = {
    "convert-pdf": Command(_convert, requires_api_key=_requires_api_key),
    "add-documents": Command(_add_documents),
}
