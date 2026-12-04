# Work log
Newest first. Each entry: what changed, how it was verified, what's next. Never edit or delete past entries.
Earlier history: `git log` (commit bodies explain each change) and `docs/archive/implementation-progress.md` (the 2026-09-07 implementation).

Earlier months: `docs/worklog/YYYY-MM.md`.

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

## 2026-12-02 - Backlog waves 1-3, Gemini 4 models, personal round 3 live, corpus D conversion

Changed: project-foundations scaffolding 5.6.0 → 6.2.2 (docmap package, AGENTS.md, archive, WORKLOG rotation); the whole 2026-11-15 backlog except E2, built by helpers on branches and merged by the lead: wave 1 (I-fp D21; Gemini 4 Hydrogen defaults, per-role thinking levels and Neon verify model D22-D23; personal round 3 D24-D26; evaluation E3/E4/E5/E7/E10 D32-D36; generation F1-F6, A1, A2, I1, I2, I6, I7 D28-D29), wave 2 refactors (S-text, S1, S-cli, S2, S3, S4, S-imp; S-cfg audit only), wave 3 (calibration E1 and statistics E8/E9 D40-D42; persona delivery and personal judging D44; `unsupported_answer` E6 D45; I3 D48, I4, I5, live smoke tests D49, incremental regeneration A3 D50). Lead additions: `conversion.thinking_level`; converter v2 (Hebrew text layers without spaces); generation thinking level `medium` (D51).

| Verification | Result |
|---|---|
| `python -m pytest -q` | 738 passed, 4 live tests deselected |
| `python tools/docmap.py check` | 0 errors |
| Judge pilot, corpus A, 37 golden rows (7 hand-audited), Hydrogen low vs medium | outcomes agree on 36 of 37 and all 7 audited rows; medium +8% tokens, 3x slower → judge `low` |
| `generate-personal` round 3, corpus A, low vs medium | 22 vs 28 rules, 2 vs 5 exclusive, 63 vs 77 questions, 0.41M vs 0.52M tokens; 25-question reads 23/2/0 vs 19/6/0 (OK/weak/wrong) → generation `medium` (D51) |
| `generate-personal` round 3, corpus B, medium | 50 rules (25 exclusive; 27 more cut by `max_rules`), 162 questions (26 does-not-apply), 1.53M tokens; read 21/3/1 (wrong: a couples-only condition no profile field holds) |
| Corpus D `convert-pdf` (76 PDFs, 1,556 pages, Hydrogen low via the gateway) | v1 verifier: 38% of the low-level pages fell back to glued local text; converter v2 re-verified from the call cache (0.4M tokens): 11% fallback; remaining misses are page headers/footers and text-layer junk, so the corpus config uses `min_text_recall = 0.8` |

Not run live: the evaluation changes, calibration, persona delivery, generation fixes, refactors, incremental mode and the live smoke tests (offline fake LLMs only). Helper usage: about 2,860 Copilot AIC across 12 helpers (two Kiro helpers still running).

Personal round 4 (D52-D55, merged the same day) run live at concurrency 6 (about 20 minutes for both corpora; round 3 ran at 1): corpus A 62 questions (0.57M tokens), read 24 OK / 1 weak / 0 wrong; corpus B 179 questions (1.83M tokens), read 19 OK / 6 weak / 0 wrong. No under-age recruits; the couples-only rule gives no question. 71% / 78% of extracted rules name a condition no profile field holds and are skipped; named duplicate pairs are still not merged; band-edge personas conflict on 21 corpus B questions.

Later the same day: personal round 5 (D56 duplicate merge when a closing band corroborates, D57 no persona on a band edge two rules share, D58 `same_as` constraint; derived aliases dropped on the owner's rule that the runtime may lack derived values); corpus schemas extended with cookie-database fields (owner: any cookie field may be used; git-ignored schemas, mapping in each schema's notes: corpus A +10 fields, corpus B +19); recruitment minimum 17 (owner). Live v5 `evaluate-file` on corpus A: 328 rows, 0 judge errors, 3.82M Hydrogen and 95k Neon tokens; all 7 corpus-A audit rows agree; outcome changes on identical answers (noise floor) 3.9%; second vote on 4 rows; D19 checked 4 claims (2 overturned); the E7 count gave 6 `partial_too_much` at exactly three extra claims, 2 of them missing a point, so `derive_scope` now lets a missed point win (7cb3293).

Next: review the round-5 personal sets; v5 on corpus B, then decide E2; corpus D `generate --plan` with all optional checks on.
