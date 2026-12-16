# Work log
Newest first. Each entry: what changed, how it was verified, what's next. Never edit or delete past entries.
Earlier history: `git log` (commit bodies explain each change) and `docs/archive/implementation-progress.md` (the 2026-09-07 implementation).

Earlier months: `docs/worklog/YYYY-MM.md`.

## 2026-12-16 - Corpus D chatbot results judged, Neon prompt and insights roles, Tomi prompt revision

Changed: the platform's results for the corpus D question set (787 user-facing questions, owner's chatbot "Tomi") were joined back onto the silver set by question text (all fields kept, so broad key points, clarification and abstention behaviour and gold sources reach the judge) and judged with the v5 settings. New `gemini.prompt_model` / `insights_model` (D120) run the one-call judgment stages on Neon without moving topic discovery off Hydrogen; the insights summary is now bounded (a set with 94 topics had a per-topic table larger than the whole insights budget, so insights failed before any call). `generate-prompt` revised the owner's prompt on Neon from this run.

| Verification | Result |
|---|---|
| `python -m pytest -q`; `python tools/docmap.py check` | 1013 passed, 4 deselected; 0 errors |
| Live `evaluate-file`, corpus D (run 69c3bac7), all checks, concurrency 6 | 787 rows, 706 judged, 79 chatbot placeholders, 1 judge error (judge returned 3 of 5 claim ids; cached, so a retry repeats it); ~15M Hydrogen; factual success 45.3%, useful 79.7%, misleading hallucination 8.1%, clarification 0/42, abstention 17/80, good retrieval 33%; platform score agrees with Alloy on 49% of rows (platform mean 0.86, Alloy 0.57) |
| Neon insights (same run) | first try: 3 x 120 s request timeouts; with `gemini_request_timeout_seconds = 420`: one 504 then success, 59k tokens, 5 issues |
| Live `generate-prompt` on Neon (run 5b7f8961) | graph of kb_md_v4 extracted first (~221 Hydrogen calls, ~1 h, serial); Neon `high` over ~190k chars failed 3 x with gateway 504 `TARGET_READ_TIMEOUT` at ~180 s; Neon `medium` with `prompt_max_document_chars = 40000`: 2.5 min, 109k tokens, valid without repair |

Findings (owner summary in the corpus outputs folder): the prompt's few-shot example teaches punishment limits that contradict appendix F of the disciplinary order and the bot copies them into unrelated answers; 37 of 38 missed clarifications are the prompt's assume-and-clarify protocol working as written; 35 of 61 `should_have_abstained` answers have no false or unsupported claim (likely silver-set labels on "missing detail" questions whose detail is in another document); the prompt scopes Tomi to disciplinary law while the index holds 77 documents. The Apigee gateway cuts calls at ~180 s, which bounds Neon's thinking level and input size.

Next: owner decisions (ask-first vs answer-first, scope, fallback wording, output template); review of the 80 abstain and 43 clarify items; a re-run with the revised prompt compared with `--compare-with`; a judge flag for abstain rows answered entirely from the KB (suspect label) as a general feature.
