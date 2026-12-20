# Work log
Newest first. Each entry: what changed, how it was verified, what's next. Never edit or delete past entries.
Earlier history: `git log` (commit bodies explain each change) and `docs/archive/implementation-progress.md` (the 2026-09-07 implementation).

Earlier months: `docs/worklog/YYYY-MM.md`.

## 2026-12-20 - Graded only on what a question asks (D126), corpus D set repaired and re-judged; Hydrogen kept (D125)

Changed: the two generation defects the audit found are fixed at the source and repaired in the corpus D set (D126): broad key points must answer the question as written (new `answers_question` and `uncovered_areas` in the broad check), `kept_claim_ids` is required for natural and answer-or-clarify variants, and `reground --question-fit` rebuilds what an existing broad question or variant is graded on without changing its text. The owner kept Hydrogen (D125).

| Verification | Result |
|---|---|
| `python -m pytest -q`; `python tools/docmap.py check` | 1028 passed, 4 deselected; 0 errors |
| Live `reground --question-fit` on the corpus D set (run 46ae9f13, ~17 min) | 232 variants re-graded (207 natural, 25 answer-or-clarify; typically one claim dropped), 31 of 87 broad questions given new key points, 56 broad refits failed the stricter check and kept their points, 300 unchanged; 14 of the audit's 32 label rows changed. A sample of 8 re-graded variants dropped only details their question does not ask |
| Re-judge of the 263 changed evaluated rows (run 4462c934, 0 judge errors), joined report 1847df5e | factual success 45.6% to 52.9% (46 partial to correct; 6 correct to partial, 6 partial to unrelated, 4 partial to hallucination); useful 79.7% to 78.5%; hallucination 8.2% to 8.8%; abstention 24/75 and clarification 0/42 unchanged |

Next: owner review of the pending rows (11 reclassified boundary questions, 263 re-graded rows, `audit-review.csv`); a broad refit for the 56 broad questions the stricter check rejected (their old points stay); owner decisions on the Tomi prompt (v4 from this run).

## 2026-12-20 - Audit of corpus D failures, quote locator (D124), prompt v3, Helium trial

Changed: a second-opinion audit of every failed corpus D row (throwaway script, Hydrogen `high`, passages retrieved by question and by answer) and a tolerant locator for contradicting quotes (D124). Prompt v3 regenerated on Neon from the corrected run, with the audit-flagged rows left out of its evidence. `gemini-helium` tried as a replacement for Hydrogen.

| Verification | Result |
|---|---|
| `python -m pytest -q`; `python tools/docmap.py check` | 1023 passed, 4 deselected; 0 errors |
| Audit of the 415 failed rows of the corpus D run (~8M Hydrogen tokens) | 362 evaluation correct, 51 flagged (32 label, 19 judge), 2 unsure; 49 of 51 deciding quotes verbatim in the KB. Judge: 13 partials contain a contradicted value, 13 "unrelated" are partial. Labels: broad questions whose reference points do not match the question (10 of 87), narrower variants graded on points they do not ask (~7), boundary labels the documents answer (5), references incomplete against the KB (5), references from the 2019 compilation where a 2025 order replaced them (2), one clear question labelled ambiguous. Accepting the audit: correct 269 to 285, hallucination 58 to 70, unrelated 25 to 10 |
| D124 on the run's 8 `quote_not_found` claims (offline probe) | 6 located (2 by blanking tags, 4 near-verbatim); corpus A 0 of 0, corpus B 0 of 1 |
| Live re-judge of the 7 rows with such claims (run 26be9dc1), final joined report d2e56386 | 2 rows now hallucinations with the verify model's `contradicts`; 2 rows changed by fresh sampling |
| Live `generate-prompt` v3 (run 93cc1876, Neon medium) | valid without repair; same direction as v2 (clarify first, whole-corpus scope, no few-shot numbers, conflict rule); 5 owner decisions listed |
| `gemini-helium` probe and judge comparison (run b1e0a8e9, 120 stratified rows) | the id is `gemini-helium` (`gemini-4-helium` has no quota family); all thinking levels answer; its quota counter equals Hydrogen's (shared 30M a day). Same outcome as Hydrogen on 110 of 120, 0 judge errors; on 6 disagreements with an audit verdict Hydrogen matched it 4 times, Helium once. Not switched |

Next: owner decision on Helium (no evidence it judges better; a switch re-keys every cache and contract); fixes for the two generation defects (broad-question reference points, variant kept claims); owner review of `audit-review.csv` in the corpus D final evaluation folder.
