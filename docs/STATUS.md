# Status
Updated 2026-12-20. Snapshot only - overwrite each session; history is in `docs/WORKLOG.md` and `git log`.

## Workstreams
| Workstream | Where | State | Next |
|---|---|---|---|
| Personalized questions | `docs/plans/personalized-questions.md` | rounds 6-11 merged (D59-D119 personal parts) and run live; round 11: A 102 questions, B 223 (85 rules with questions) | automated `personal-review` stage and onboarding playbook toward one self-improving command (owner, 2026-12-06); round-11 issues; first live evaluation with `--persona-delivery prompt_prefix` |
| Architecture review backlog | `docs/plans/improvement-backlog.md` | every item built; E2 (judge samples, D67-D69) built from the v5 data of both corpora | a live run with `judge_samples = 2` against the v5 results; S-cfg audit |
| Corpus D question set (77 PDFs, up to 800 questions) | git-ignored corpus folder | 787 user-facing questions on converter v4 Markdown, re-grounded, reviewer files exported (2026-12-06); the owner's chatbot answers judged (run 69c3bac7) and its prompt revised on Neon (run 5b7f8961), 2026-12-16 | owner's domain review (first the 80 abstain and 43 clarify items, many abstain labels look wrong); owner's prompt decisions; re-run with the revised prompt and `--compare-with` |

Done: project-foundations 6.2.2 upgrade (2026-12-02); backlog waves 1-3 (WORKLOG 2026-12-02); live v5 judge on both golden sets (2026-12-02 / 12-04).

## Works (verified)
| Capability | How verified |
|---|---|
| Whole offline suite after personal round 11 | `python -m pytest -q` → 1005 passed, 4 live tests deselected; `python tools/docmap.py check` → 0 errors, 2026-12-04 |
| Personalized questions round 6b (field descriptions and "express before giving up" prompt, `as_of` dates, `covered_by`, cross-file band merge, `any_of`, `user_label`, `same_as` keeps both fields, `absent_means`, quote-check fixes) | Live `generate-personal` 2026-12-04 (medium, concurrency 6, 4.3M tokens): corpus A 91 rules / 104 questions (round 5: 79 / 79), 25-question read 24 OK / 1 weak / 0 wrong; corpus B 281 rules / 265 questions (round 5: 265 / 207), 23 OK / 2 weak / 0 wrong. Lone-soldier rules now give questions (A: 17 rules); seniority stated in years maps to months correctly; no near-value persona, no family-status contradiction, no recruit under 17. Round 7 (D74-D78: gap personas, no clarification for a "no record" field, coherent end-of-service personas, same-file band merges, Hebrew display values), same model outputs re-processed: A 89 rules / 102 questions, B 280 / 257, samples 24 / 1 / 0 each; every v6b issue gone live, one likely false merge (corpus B). Owner Excel files in each corpus's `outputs/personal-v7-20261204/` |
| Live v5 judge on both golden sets (Hydrogen low, Neon verify model, second vote, all checks) | 2026-12-02 / 12-04, 732 scored rows, 0 judge errors, 10.2M Hydrogen + 0.88M Neon: corpus A all 7 audited rows agree; corpus B 19 of 22 audited rows agree (as v4); E7 fix confirmed live (no row with a missed point stays `partial_too_much`); combined factual success 69.0% → 67.8% (McNemar p = 0.40) |
| E2 judge samples (claims of N judge samples united by quote span, one verification call, D67-D69) | Offline tests only, 2026-12-04. Designed from the v5 data: where the D19 check and the second vote both ran (6 rows) the outcome always equalled the D19 verdict; the vote cost ~21.5k Neon tokens per row and 13% of its calls timed out. **Not run live** |
| Gemini 4 models with per-role thinking levels (D22, D51: generation `medium`, judge and conversion `low`); Neon as `verify_model` (D23) | Live: judge pilot and both v5 judge runs; personal generation rounds 3-6b, 2026-12-02 / 12-04 |
| PDF conversion converter v2 | Corpus D (1,556 pages): local fallback 38% → 11%, 2026-12-02 |
| Cache fingerprints from the import closure (D21) | `tests/test_contracts.py`, 2026-12-02 |
| Generation fixes F1-F6, A1-A3, I1-I7 (D28, D29, D48, D50); calibration-export/merge, McNemar and intervals (D40-D42); persona delivery and personal judging (D44) | Offline tests only, 2026-12-02. **Not run live** (except the D41 comparison in the v5 judge runs) |
| Model transports `openai` and `bedrock` (D14) | Offline, 2026-11-01; live smoke tests exist (`pytest -m live`, D49) but were **not run** |

| Corpus D chatbot answers judged (787 rows) and Neon prompt revision | Live 2026-12-16: factual success 45.3%, useful 79.7%, hallucination 8.1%, clarification 0/42, abstention 17/80; Neon insights and `generate-prompt` (D120) ran after a timeout and input-size fix; owner summary in the corpus evaluation folder |
| Abstention labels re-checked (`reground --boundary`, D121) and changed rows re-judged (`--rejudge-changed`, D122) | Live 2026-12-17 on corpus D: 11 of 175 abstention questions reclassified with grounded references; 7 evaluated rows re-judged, 780 reused |
| Abstention with context is a correct abstention (D123) | Live 2026-12-20, abstain rows re-judged and joined: corpus D 17/75 to 24/75, golden A 47/55 to 51/55, golden B 36/54 to 42/54 |
| Audit of corpus D failures; quote locator (D124); Helium trial | 2026-12-20: 51 of 415 failed rows mis-scored (32 label, 19 judge); D124 recovers 6 of 8 dropped contradictions; `gemini-helium` works (shared Hydrogen quota), 92% same outcomes as Hydrogen on 120 rows, not switched |
| Question-fit grading (D126): broad points answer the question, variant claims required, `reground --question-fit` | Live 2026-12-20 on corpus D: 263 rows re-graded and re-judged (factual 45.6% to 52.9%); broad refit from retrieved passages: all 87 broad questions refitted and re-judged (factual 51.3%); owner report folder assembled |
| Service layer: every main stage is `run_<stage>(request)` with a JSON result, progress events and a registry (D91-D95); config defaults match real use (D87); unknown config keys fail (D79) | Offline: 16 CLI scenarios with fake models give identical stdout and outputs before and after; prompts byte-identical, 2026-12-05 |

| Adding documents: `add-documents` stage, merged conversion report, job runner (D96-D98); text-layer reliability and header-aware agreement (D100-D102) | Offline tests; reliability calibrated on corpus D's real disagreeing pages from the call cache: pages left on the text layer 118 → 58, 2026-12-06. `add-documents` itself not run live |

- Apigee gateway: calls are cut at about 180 s (504 `TARGET_READ_TIMEOUT`), so Neon at `high` over a full prompt budget fails; use `medium` and a smaller `prompt_max_document_chars`. `generate-prompt` on a new Markdown folder first extracts its graph serially (~1 h for 1,766 chunks).

## Known limitations (README "Current limitations"; details in `docs/design/limitations.md`)
- Personal questions: 56% (A) / 70% (B) of extracted rules still need a condition no cookie field holds (rank or post, medical profile, activity level, residence distance, procedures) and give no question. A cross-file merge can join rules for different populations (one corpus B case). `absent_means` counterexamples are not yet exercised live (the lone-soldier rules are non-exclusive). Persona delivery to the platform (D17) is still open.
- The judge: silver references and variants still need human review; calibration rests on a 29-row audit (corpus B v5: 3 of 22 audited rows disagree, one from comparing a figure with the wrong corpus's KB).
- Corpus D: 166 of 1,556 pages kept the local text (some with glued words).

## Next actions
0. Owner: review the pending corpus D rows (boundary reclassifications, 263 re-graded rows, `audit-review.csv`). Audit the 143 failed rows changed since the morning audit (~3M tokens). Owner: verify the emergency referral numbers in the corpus D config (D127). Corpus D / Tomi: owner decides ask-first vs answer-first, scope (77 documents or disciplinary law only), fallback wording and output template; fix the few-shot punishment numbers; review abstain and clarify items; re-run and compare.
1. Owner: read the v7 Excel files; confirm corpus A's end-of-service constraints (exempt/deferred have no service dates, a conscript has not reached the end of compulsory service, release not before it, that end at 19 or later). Code: a cross-file merge must not join rules for different populations; label wording.
2. Live run of E2 (`judge_samples = 2`) on both golden sets against the v5 results.
3. Corpus D: `generate --plan` with all optional checks, `--resume` over two days; `review-export`.
4. First live evaluation of personal questions with `--persona-delivery prompt_prefix` and a `none` control.
5. Run the live transport smoke tests once (`pytest -m live`).
6. Owner: open questions in `docs/BRIEF.md`; the `פרטי משתמש` upload column with the platform team (D17); the S-cfg audit.

## Blockers
- Delivering personas through the platform's dataset upload needs a per-row user line (platform team, D17); `prompt_prefix` works meanwhile.
