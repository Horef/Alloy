# Status
Updated 2026-11-15. Snapshot only - overwrite each session; history is in `docs/WORKLOG.md` and `git log`.

## Workstreams
| Workstream | Where | State | Next |
|---|---|---|---|
| Personalized questions (steps 1-4 built; offline-tested only) | `docs/plans/personalized-questions.md` | in progress; round 2 not re-run live; step 5 blocked on the platform upload (D17) | Next actions item 6 |
| Architecture review backlog (2026-11-15) | `docs/plans/improvement-backlog.md` | proposed; nothing decided or built | quick wins F1, E5, E3, E10, I-fp |

Done: see "Works (verified)" below; finished lines move here with a pointer to their folder or write-up.

## Works (verified)
| Capability | How verified |
|---|---|
| Targeted second judge vote on uncertain rows (D20, `evaluation.second_vote`, `--second-vote`; default `harsher`) | `python -m pytest -q` → 486 passed (offline, fake judge: qualifying and non-qualifying rows, harsher/lenient/off, disagreement flag, failed second vote, call cache per vote, old records load, report/CSV/summary counts), 2026-11-09, branch `feat/judge-second-vote`, not merged. **Not run live**: the cost (about 42 of 842 rows) and the effect on noise are estimates from the noise study |
| Judge second pass (D19): a re-check of every contradicted claim against its quoted text plus claim-targeted KB passages | `python -m pytest -q` → 454 passed (offline, fake LLMs); live `evaluate-file` v4 on the two golden sets, 2026-11-09, no judge errors: corpus A 3 claims checked, 3 confirmed; corpus B 11 checked, 9 confirmed, 2 overturned (one row, a hand-confirmed false positive; corpus A ROW00243, first hand-reviewed as a false positive, is a real error: the passage limits single rooms to lone combatants, the answer says lone soldiers); each corpus's `calibration_check.md` (v3 → v4). Not re-run for noise: unchanged rows swap between `correct_answer` and `partial_too_much`, and two hand-audited real hallucinations (corpus B) lost their false claim in the first pass. See WORKLOG |
| Judge calibration (D18): hallucination needs a quoted contradiction; `--documents` evidence; `requires_verification` flag | `python -m pytest -q` → 366 passed (offline); live `evaluate-file` on two golden sets, 2026-11-09: hallucinations 7 → 3 and 22 → 9, 27 of 29 hand-audited rows agree (WORKLOG 2026-11-09). The quote is model output, not machine-checked |
| All CLI workflows (`convert-pdf`, `plan`, `generate`, `review-export`/`review-merge`, `reground`, `revary`, `add-broad`, `evaluate`, `evaluate-file`, `generate-prompt`, `report`) | Offline suite with fake LLMs: `python -m pytest -q` → **342 passed** in 2.2 s, 2026-11-01 (`python` from `AGENTS.local.md`, Python 3.13) |
| Project map and doc checks (`tools/docmap.py`, skill 5.6.0; includes the `calls`, `deps` and `map` code-graph commands) | `python tools/docmap.py check` → 0 errors, 0 warnings, 2026-11-06; every doc in `docs/` has a Status line (verified dates are last-edit dates, not a fresh read) |
| Shareable checkout: machine facts only in the git-ignored `AGENTS.local.md` | `git check-ignore -v AGENTS.local.md` → `*.local.md`; `docmap.py check` finds no home paths in AGENTS.md, shims, READMEs or code headers, 2026-10-23 |
| Import boundaries (only `llm.py` imports the Gemini SDK, only `llm_providers.py` imports `boto3`, nothing imports `cli.py`) | `docmap.py check` (forbid rules), 2026-11-01 |
| Model transports `openai` and `bedrock` (D14) | `python -m pytest -q` → 359 passed, 2026-11-01: a local HTTP server stands in for an OpenAI-compatible endpoint and a fake client for Bedrock. **Not run against a live endpoint or a real boto3 client** |
| Plan sizing by `planning.user_facing_target` (D15) | Offline test, 360 passed, 2026-11-03; live `plan` on corpus C (3,575 chunks): target 700 → 52 topics, 458 canonical, user_facing 700 (content sizing had proposed ~12,000) |
| Run index | `python tools/docmap.py runs` → 16 local runs in the git-ignored `docs/RUNS.md`, 2026-10-23 |
| CI (`.github/workflows/tests.yml`: tests and `docmap.py check` on Python 3.11 and 3.13) | GitHub Actions run for `f7faf4c` green, reported by the owner, 2026-10-23 |
| Team-review round trip (`review-merge` → `reground` of team rows) on corpora A and B | 2026-11-01: corpus A 651 / corpus B 1059 merged; 38 / 51 team rows the KB cannot ground were kept as `missing_detail` abstention questions (owner's choice, 2026-11-01; team answer in reviewer notes). 2026-11-06 audit against the KBs: 40 of the 89 are answerable and were relabelled to answer questions (`questions-final-20261106`), 3 dropped, 46 stay abstentions |
| Theme-mode generation on the pilot corpus A | Live run recorded in `docs/archive/theme-layer-ab-results.md` (2026-09-23) |
| Profile schema for personalized questions, following the platform's keys and user line (`profiles.py`, `profile_schema.example.toml`, `profile-check`; plan step 1, D16, D17) | `tests/test_profiles.py`, offline, 2026-10-27; whole suite 408 passed after rebasing onto main, 2026-11-09 |
| Synthetic personas with pairwise coverage (`personas.py`, `personas`; plan step 2) | `tests/test_personas.py`; `chatbot-eval personas` on the example schema → 30 personas, 139/139 value pairs, 2026-10-27 |
| Personalized question generation (`conditions.py`, `personal_questions.py`, `generate-personal`; plan steps 3-4): rules from chunks, rule-driven personas, verdict decided in code | Offline fake-LLM tests (`tests/test_conditions.py`, `tests/test_personal_questions.py`, `tests/test_personas.py`, incl. a CLI run with cache re-run), 470 passed, 2026-11-09 (round 2 on `fix/personal-round2`, not yet merged: schema aliases, `exclusive` wording and `otherwise` rule, persona constraints, stemmed dedupe, one clarification per non-exclusive rule). Live pilots and full corpus A/corpus B runs (round 1 code) gave 19 of 25 and 27 of 34 reviewed questions OK, 0 wrong; round 2 is **not yet re-run live**. |

## Known limitations (README "Current limitations"; details in `docs/design/limitations.md`)
- Personalized questions: `generate-personal` writes `personal_integration` (and optionally `personal_basic`) silver questions, but only offline-tested; steps 5-6 (adapter persona delivery, judge input, metrics) are not built, so they cannot be evaluated yet. `generate` still rejects personal types. The rule prefilter can miss chunks that never name a profile field. Enum value lists and the birth-date format are provisional (`open_values`). Persona delivery (D17, provisional): the platform's dataset-evaluation upload sends no user line; the proposed platform patch is not in this repository.
- Silver references and variant wording still need human review.
- LLM judge calibrated by a 29-row hand audit (D18, D19), not yet against a double-reviewed sample with kappa. The second pass uses the same model family on the same evidence, so it removes comparison slips, not knowledge-base gaps.
- Corpus PDFs passed to `generate` directly are not OCR'd; scanned pages need `convert-pdf` (Tesseract or Gemini backend) first.
- Question-targeted retrieval is BM25 with optional embedding fusion; evidence the ranking misses can leave a reference incomplete.
- Concurrent evaluation is for stateless endpoints only.
- Exclusion lists are files, not a review database.

## Next actions
See also `docs/plans/improvement-backlog.md` (2026-11-15 architecture review: prioritized fix/simplify/improve/add items; P1 quick wins F1, E5, E3, E10, I-fp).

0. Run one live v5 `evaluate-file` on both golden sets with the D20 second vote (default `harsher`): disagreement rate, cost (expected ~42 of 842 rows, ~0.55M tokens), and whether corpus B ROW00048 / ROW00257 (real errors the first pass sometimes misses) are kept. Corpus B ROW00407 (a real fabrication) is still not caught by any pass.
1. Generate the corpus C set from its 700-user-facing plan (owner runs `generate --plan`); then `review-export` and check whether reviewers still remove document references.
2. Re-verify the design docs against the code at the next milestone (`python tools/docmap.py docs`); `lifecycle_strict` is on, so a missing or stale Status line now fails `check`.
3. Owner: answer the remaining open questions in `docs/BRIEF.md`.
3a. Owner: fix `reground` so a partly unsupported team answer is rewritten from the KB instead of refused (limitations item 8); re-run the chatbot on the 110 `chatbot_error` rows of the 2026-11-06 evaluations; give the KB owners `team_rows_audit.csv`.
4. Try the `openai` and `bedrock` transports against a live endpoint (D14) before relying on them.
5. TBD (owner): next feature priority; whether the generation prompts (soldier persona and examples) should get a neutral variant for other teams.
6. Personalized questions (round-2 live results in the 2026-11-09 WORKLOG entry): force a per-rule `exclusive` decision (corpus A still 0 of 22); add a constraint kind for minimum age per family status / child count; let `predicate_stated` accept Hebrew number words (שנתיים, שש) and stop accepting a bare 0/1 threshold on a label-stem word alone (false accept seen); keep rejecting conditions only implied by section context. Then plan step 5. Owner / platform team: the `פרטי משתמש` upload column (D17) and the real value strings (`profile-check --profile` on one record, locally).

## Blockers
- Personalized questions, step 5 (evaluation): the platform's dataset-evaluation upload must accept a per-row user line (platform team, D17).
