# 6. Ingestion and chunking (`documents.py`, `pdf_markdown.py`, `layer_reliability.py`)
Status: current (verified 2026-12-06)

Part of the Alloy design reference; index and invariants in [../ARCHITECTURE.md](../ARCHITECTURE.md). Citations such as [R1] are listed in [references.md](references.md).

Supported inputs are `.txt/.md/.rst`, `.csv` (rows become ` | `-joined lines), `.json/.jsonl`,
`.pdf` (per page, through the local converter of section 6.1, no OCR), and `.docx` (paragraphs and
tables in their XML order, so a table stays next to the text that introduces it). Markdown with
`<!-- page: N -->` markers is split into page sections, so converted PDFs keep page locations.
Hidden files and folders (`.alloy/`, `.git/`, editor settings) are never read as corpus.

Pages or sections that yield no text, and files that yield none at all, are recorded in an
extraction summary that is stored with the chunk cache, logged as a warning on every run, and listed
under `cache.extraction` in the run manifest. A scanned PDF therefore never disappears from the
corpus silently; it shows up as an OCR candidate.

Chunking is **structure-aware, then size-bounded**:

1. Text is split into blocks at blank lines and at headings (a line starting with `#`, or a short
   line ending in `:`).
2. A block longer than `chunk_chars` is cut into overlapping windows.
3. Consecutive blocks are packed into a chunk up to `chunk_chars`; the next chunk starts with as
   many trailing blocks as fit in `chunk_overlap_chars`.

Chunk IDs are `relative/path#chunk-N` with a location such as `page 3, blocks 4-7`, so every citation
in a generated question points to a human-findable place.

*Why these choices:* paragraph and heading boundaries keep a rule and its conditions together; the
overlap protects facts that straddle a boundary; and a short chunk is never dropped, because a
two-line section can hold the only operative rule in a document (a comment in the code says exactly
this). The shipped configs use ~2,000 characters (~500 tokens): small enough that each document
becomes several graph nodes (which `document_wide` questions need) and that a small model can extract
signals reliably, large enough to keep a typical rule intact. Keeping evidence small and focused also
avoids the well-documented drop in model accuracy for facts buried in the middle of long contexts
[R12].

## 6.1 PDF to Markdown (`pdf_markdown.py`)

PDFs are the weakest input format: they store glyphs at positions, not text in reading order.
Markdown is the target because headings, lists, and tables survive as plain text that models read
well, chunking can follow that structure, and per-page markers keep provenance. `convert-pdf`
produces it with two backends that share the output format and the report.

**Local backend.** Built on `pdfplumber` (MIT), which exposes every character with its position,
size, and font.

- *Lines and bidi.* Characters are grouped into lines, split into segments at wide gaps (columns,
  form fields), and spaced by gap width. Extractors order characters left to right on the page, so a
  Hebrew line comes out reversed. Each segment's base direction is decided by whether it has at
  least as many Hebrew words as Latin words. A right-to-left segment is then reversed, and every
  embedded left-to-right run (Latin words, numbers, dates, URLs, `5%`) is reversed back. This is the
  visual-to-logical inverse of the Unicode Bidirectional Algorithm's reordering [R33]. Separate
  numbers are not joined into one run, because the algorithm lays them out right to left.
- *Tables.* Ruled tables (`find_tables`) become Markdown tables. Cell text goes through the same line
  logic, and right-to-left tables are mirrored so their first column comes first. A one-cell frame
  is a boxed paragraph, not a table.
- *Structure.* The most common font size is body text. Larger sizes become `#`, `##`, `###` by
  rank, and short all-bold lines become the next level. Bullet glyphs (including Word's private-use
  bullet) become list items, and consecutive lines join into paragraphs when they are close and
  share direction. Lines in the top or bottom 8% of the page that repeat on at least half the pages
  (digits ignored) are running headers or footers and are dropped, as are page-number lines.
- *Columns.* Full-width lines split a page into bands. A band whose two halves each hold at least
  three lines, two of them wide, is read column by column, right column first on right-to-left
  pages. The width condition keeps label/value forms row by row.
- *No text layer.* A page with almost no text, or whose text is mostly unmapped glyphs (private-use
  code points, `(cid:N)`), is rendered at 300 dpi and OCR'd with Tesseract [R34] when it is
  installed, or reported under `pages_needing_ocr`.

**Gemini backend.** Vision-language models now transcribe complex layouts and scans better than
rule-based extraction, but they can silently drop a paragraph or "fix" a number. The backend
therefore treats the model as a proposal, like every other model call in Alloy:

1. Pages go in small batches (`pages_per_call`, default 4) as native PDF parts (each page is about
   258 tokens), together with the local text layer of the same pages to pin exact spelling.
2. Each returned page is compared with the text layer by word recall (does it contain what the page
   says?) and precision (does it say anything the page does not?). A word also matches its reversal,
   so a reversed text layer does not penalize a correct transcription. Many Hebrew text layers drop
   the spaces between words, so a word of three or more letters also matches inside the other side's
   text with whitespace removed (converter v2, 2026-12-02): on a 20-document corpus the old word-set
   check sent 121 of 357 correctly transcribed pages to the glued local text. The pages that still
   fail at recall 0.8-0.9 mostly omit running headers and footers and text-layer junk (digits fused to
   words), with precision near 1.0. Since converter v4 (D102) the running headers and footers are not held
   against the model: `running_units` finds the lines and table cells that repeat among the first or last
   8 lines of at least 30% (and at least 3) of a document's pages, digits all alike, with no word list, and
   recall is the better of the whole reference and the reference without them (precision always sees all of
   it; a reference with under 15 words left without them is measured whole). On corpus D this moved 79 of
   171 strict fallbacks to verified model pages (171 to 92), none the other way.
3. A page below `min_text_recall` or `min_text_precision` is retried alone, since smaller requests
   omit less, and is otherwise replaced by the local result and flagged `local_fallback`. Pages
   without a text layer are kept but reported as unverified.

**The report of a folder (D96).** `<output>/.alloy/conversion_report.json` has one entry per source. Converting
one file or a subset into an existing folder replaces the entries of those files and keeps the rest; an entry whose
original PDF is gone is marked `source_missing`, never kept as if current. `--root` (`root` in the request) is the
folder the source names and the output layout are relative to, so one file of a corpus lands where the rest are.

**Who wins a disagreement (`conversion.trust`, D100, D101).** The check above treats the text layer as the
reference, but Hebrew layers are often wrong themselves, and then replacing a correct transcription with the
layer is the worse error (on corpus D, converter v2 still left 166 of 1,556 pages on the local text, some with glued words). `conversion.trust`
chooses: `text_layer` is the rule above; `model` always keeps the model's page (still recording recall and
precision, and skipping the retry of a page that is kept anyway); `auto` (default) asks `layer_reliability` first.

`assess_layer` scores the layer from `0` (sound) to `1` (broken) from eight signals, each ramped to `[0, 1]` between a
"harmless" and a "certain" value and weighted; the score is `1 - prod(1 - weight * ramp)`, so one strong signal or
several moderate ones decide, and a signal with too little text is absent, not zero:

| signal | harmless to certain | weight | broken text shows |
|---|---|---|---|
| `reversed_finals`: Hebrew words with a final-form letter (ך ם ן ף ץ) before the last letter | 3% to 15% | 1.0 | words written backwards put the final letter first (about 30% of words) |
| `long_tokens`: Hebrew words of 16 letters or more | 2% to 20% | 0.8 | glued words |
| `digit_reversal`: the layer's digit runs that occur reversed in the model's page | 15% to 50% | 0.8 | numbers written backwards |
| `script_mismatch`: the share of Hebrew among the letters of the model's page minus that of the layer (both need 40 letters) | 30% to 70% | 1.0 | OCR run without the Hebrew language: Latin letter soup |
| `digit_disagreement`: the smaller of the share of the layer's digit runs missing from the model's page and the share of the model's missing from the layer's (4 runs each; only where 70% of the model's Hebrew letters sit in words the layer has too) | 30% to 70% | 0.8 | a font that maps digits to other digits: words right, numbers wrong |
| `unknown_words`: Hebrew letters in words (or prefix stems) no verified model page of the corpus used | 45% to 85% | 0.7 | letter soup; needs 300 distinct words of the corpus first |
| `digit_mixing`: digit-bearing tokens with letters stuck to the digits, or a number before its prefix (`18-ל`) | 10% to 50% | 0.45 | numbers and prefixes in visual order |
| `brackets`: brackets with no partner in reading order (list markers `1)`, `א)` excepted) | 20% to 60% | 0.45 | mirrored brackets |

The two weakest weigh under the bar alone because real documents show them without being broken (a list marker, a
number next to its unit). The bar is `conversion.layer_distrust_threshold` (0.3). The word list is the corpus's own
model output: every page that agreed with its layer adds its words (`KnownWords`, shared by the documents of one
`convert-pdf` run), and a page is scored with its own words left out, so a layer is never vouched for by its own
transcription. Only a page that *disagrees* needs the decision, but every page with a model transcription records
`layer_score`, `signals`, `choice` and `reason` in the report (so the threshold can be tuned on agreeing pages too).
A kept page that disagrees stays `verified: false`, carries a warning and is listed under
`model_kept_despite_disagreement`; a page with no model output falls back as before (`model output missing`).
A layer that is only reversed word by word still *agrees* (a word matches its reversal, above), so the score matters
for layers that are broken in ways the agreement check does not forgive: lost letters, fused digits, flipped numbers.

*Calibrated on corpus D (2026-12-06, offline from the call cache; D101).* The first six signals were set on invented
Hebrew pages broken the ways above (`tests/test_layer_reliability.py`, 60 pages). Replaying corpus D's conversion from its
call cache (no model calls: 1,592 pages, 171 on the local text) and reading pages by hand showed two failures the six did
not measure, and added `script_mismatch` (all 24 OCR fallbacks were Latin soup, because the OCR ran without the Hebrew
language) and `digit_disagreement` (layers of at least six documents had their digits replaced by other digits while the
words were right). With them, 53 of the 171 fallbacks score 0.3 or more (39 without them; 35 score 0.5 or more, 6 without them), and every
page read by hand at 0.5 or more was the model's page being right; the bar moved from 0.5 to 0.3 (D101 has the numbers). What the score still misses: a table layer
that lost single letters, and a model that adds image descriptions to a layer that was fine (both stay on the layer). The synthetic checks: Clean pages: every signal 0 and score 0.00. Words reversed: 25% to 45%
of the words have a final letter inside (score 1.00 on every page). Glued words: 29% to 71% over-long words and a
final letter inside 23% to 59% of the words (1.00). Mirrored brackets alone: half to all brackets unpaired, score at
most 0.45, below the bar. Numbers reversed alone: median 75% of the digit runs (median score 0.83; pages with fewer
than three digit runs do not count the signal). Real corpora will differ: read the report's `layer_score` and `reason`
of the pages that disagreed before relying on `auto`, and move `layer_distrust_threshold` if clean layers are being
distrusted or broken ones trusted.

Calls carry the PDF's SHA-256 in the prompt and the attachment's hash in the call-cache key, so
re-running is free and two documents never share a cached answer.

*Alternatives considered.* Docling [R35] (MIT) is the strongest open-source layout pipeline, but it
needs PyTorch models and has no right-to-left handling of its own. Marker (GPL-3.0, with
model-weight license restrictions) and PyMuPDF4LLM (AGPL-3.0) have licenses that are hard to clear
for internal enterprise use. A rule-based converter that understands Hebrew, combined with a
verified model pass for hard pages, covers this corpus with a light, permissive dependency set.
