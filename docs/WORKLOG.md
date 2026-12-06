# Work log
Newest first. Each entry: what changed, how it was verified, what's next. Never edit or delete past entries.
Earlier history: `git log` (commit bodies explain each change) and `docs/archive/implementation-progress.md` (the 2026-09-07 implementation).

Earlier months: `docs/worklog/YYYY-MM.md`.

## 2026-12-06 - Corpus D new document, add-documents backend, forced transcription

Changed: corpus D got a 77th source document (owner request): converted with the corpus settings and added with `generate --merge-into --incremental`. Backend round for adding documents, built by a helper on a branch and merged by the lead: the conversion report merges per source (D96); an `add-documents` stage and command chains copy, convert, incremental generate and review export (D97); a file-backed job runner for a web backend (D98); an incremental run refreshes broad questions only for topics with new chunks (D99; before, it asked for every topic's broad questions over the whole corpus); `conversion.trust` (`auto`, `model`, `text_layer`) with a per-page text-layer reliability score (D100, D101) and running headers and footers left out of the agreement check (D102); CONVERTER_VERSION 4.

| Verification | Result |
|---|---|
| `python -m pytest -q`; `python tools/docmap.py check` | 959 passed, 4 deselected; 0 errors |
| Corpus D new document | 36 pages (31 model, 5 local text); incremental run: 38 new chunks, 107 questions stored, 82 user-facing (50 of them broad questions from the D99 bug), 0 existing questions marked stale; ~3M tokens; set now 787 user-facing |
| Layer reliability and header-aware agreement, replayed offline on corpus D (call cache, no model calls) | of 171 pages that had fallen back to the layer, 53 switch to the model at the 0.3 bar (model right in 29 of 32 read; the 3 others lose only a footer); the header-aware check verifies 79 more (10 read, all faithful); pages left on the layer under `auto` 118 to 58. All 24 OCR pages had no Hebrew letters: Tesseract has no Hebrew data on this machine |

Decisions: D96-D102. Next: re-convert corpus D with converter v4 (changes chunk text: then `--incremental` and `reground`) if the owner wants; Hebrew OCR data; personal round 8 live.

## 2026-12-05 - Simplification and service layer, personal round 8, corpus D generation

Changed: a read-only review of the module and three owner-approved simplification phases, built by a helper on a branch and merged by the lead: unknown config keys fail and chunk defaults follow D2 (D79); dead code and always-on flags removed (D80); duplicate helpers merged; domain wording in a `[wording]` table (D81); defaults equal to what every corpus config sets (D87); shared CLI parent parsers and `evaluate-file --column FIELD=HEADER` (D88); `report.py`, `evaluator.py` and `conditions.py` split (D89); rule-merge bars in `[rule_merge]` (D90); a service layer `stages/` with typed requests, JSON results, progress events and a registry (D91-D95). Personal round 8 (D84-D86): no cross-file merge of rules for different populations, profile-check warns about labels that read badly, flags shown as yes/no in built answers. AGENTS.md: corpus lessons become general pipeline features (owner). Owner confirmed corpus A's end-of-service constraints. Corpus D generation started with all checks on.

| Verification | Result |
|---|---|
| `python -m pytest -q`; `python tools/docmap.py check` | 929 passed, 4 deselected; 0 errors |
| Behaviour of the refactors | prompts byte-identical; 16 CLI scenarios with fake models give identical stdout, exit codes and output files except the manifest's implementation hash; paid-extraction fingerprints unchanged; resume signatures and graph/chunk keys re-key once |
| Personal round 8 replay (cached v7 model outputs) | corpus A unchanged (89 rules, 102 questions); corpus B 281 rules, 263 questions (+4 from the undone false merge); label warnings A 8 to 0, B 6 to 0 |
| Corpus D `generate --plan` (2026-12-05) | 2,408 of ~2,590 calls checkpointed by 20:00, about 20.7M Hydrogen tokens, no failed calls; generation calls are not in the call cache, so it resumes from a worktree pinned at the commit that wrote the checkpoint |

Decisions: D79-D81, D84-D95. Next: finish corpus D and `review-export`; personal round 8 live.

## 2026-12-04 - Personal round 7 live

Changed: personal questions round 7 (D74-D78), built by a helper on a branch and merged by the lead: a value two touching bands leave uncovered is no counterexample of either band; a clarification never asks for a field whose absence means "no record"; `date_state` and `date_order` persona constraints (corpus A schema: end-of-service dates coherent with the service type, owner to confirm); same-band duplicates merge inside a file; schema `value_labels` show English enum values in Hebrew, and clearer `user_label`s. Owner decision (2026-12-04): in corpus A, rules for compulsory service do not cover the near service type.

| Verification | Result |
|---|---|
| `python -m pytest -q`; `python tools/docmap.py check` | 890 passed, 4 deselected; 0 errors |
| Live `generate-personal` round 7 (A run 3a40112e, B run 427b6fee; 0.08M tokens: the extraction calls were round 6b's, served from the call cache, since round 7 changed only code after them) | A 89 rules / 102 questions, B 280 / 257; samples 24 OK / 1 weak / 0 wrong in each; the 36-month gap pair now uses 35 and 37; 0 clarifications for "no record" fields; corpus A end-of-service incoherences 7/43/48/12 → 0; no English enum value in question or answer text; 2 correct new merges per corpus and 1 likely false one (corpus B, two populations of one refund) |

Decisions: D74-D78. Next: owner reads the v7 Excel files and confirms the corpus A constraints; fix cross-file merges across populations; live E2 run; corpus D generation.

## 2026-12-04 - Personal rounds 6 and 6b live, E2 judge samples, v5 judge on corpus B

Changed: personal questions round 6 (D59-D66: field descriptions and an "express before giving up" rule prompt, `as_of` date values, `covered_by` near enum values with own-value does-not-apply answers, numeric band merge across files, `any_of` alternatives, `user_label`, `same_as` gives the dependent field an agreeing value, `absent_means = "none"`) and round 6b (D70-D73: the quote check no longer counts a field's derived twin against its label words, reads plural gender forms, units of time and `positive_aliases`; band-edge avoidance compares a persona with the other rule's conditions; an enum alternative needs its label or every value). Backlog E2 (D67-D69): judge samples whose contradicted claims are united by quote span and checked by one verification call replace the second vote (supersedes D20, partly D19). Helpers built each change on a branch; the lead reviewed and merged. Owner decisions (2026-12-04): the family-status mapping of corpus A's `same_as` constraint; rules for career service also cover the two near service types in corpus B (`covered_by`). Git-ignored schemas: descriptions from the cookie database, `covered_by`, `user_label`, `absent_means`, gender and "parent" wordings.

| Verification | Result |
|---|---|
| `python -m pytest -q`; `python tools/docmap.py check` | 862 passed, 4 deselected; 0 errors |
| Live v5 `evaluate-file`, corpus B (run be59b8a4), against v4, all checks on | 448 scored rows, 0 judge errors, 6.42M Hydrogen + 0.78M Neon; outcomes unchanged in aggregate (McNemar p = 1.0 on factual success); E7 confirmed (all 9 v4 rows with a missed point now `partial_too_little`); second vote on 34 rows (5 calls timed out), D19 checked 14 claims (4 overturned); audit agreement 19/22 (v4 19/22) |
| E2 inputs, corpora A + B (732 rows) | Both mechanisms on 6 rows, final outcome = D19 verdict on all; vote ~21.5k Neon tokens per row vs ~4k for D19 |
| Live `generate-personal` round 6 (medium, concurrency 6) | A 67 rules / 83 questions, B 211 / 229; the quote check rejected most new field mappings (cond_not_in_quote A 59, B 159): cause fixed in round 6b |
| Live `generate-personal` round 6b (A run 0cc42386, B run c494a248; 4.3M tokens) | A 91 rules (40 with questions) / 104 questions, sample 24 OK / 1 weak / 0 wrong; B 281 rules (83) / 265 questions, 23 OK / 2 weak / 0 wrong; unexpressed share A 61% → 56%, B 76% → 70% (round 5 → 6b); lone-soldier rules A 17 (9 with questions, all read OK); 0 near-value personas on career-only rules; child-age-2 contradiction gone; one new contradiction at exactly 36 months of seniority (a gap neither band covers) |

Decisions: D59-D73. Next: personal round 7 (gap personas, clarifications for `absent_means` fields, end-of-service personas, same-file band merge, Hebrew enum labels); live E2 run; corpus D generation.
