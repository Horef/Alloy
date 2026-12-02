# Status
Updated 2026-12-02. Snapshot only - overwrite each session; history is in `docs/WORKLOG.md` and `git log`.

## Workstreams
| Workstream | Where | State | Next |
|---|---|---|---|
| Personalized questions | `docs/plans/personalized-questions.md` | round 5 merged (D56-D58); corpus schemas extended with cookie-database fields; round-5 live run in progress | review the v5 sets and Excel; owner confirms the approximate field mappings; first live evaluation with `--persona-delivery prompt_prefix` |
| Architecture review backlog | `docs/plans/improvement-backlog.md` | all items built except E2; live v5 judge run done on corpus A | v5 on corpus B, then decide E2 |
| Corpus D question set (76 PDFs, up to 800 questions) | git-ignored corpus folder | converted (converter v2); `plan` running | `generate --plan` on a fresh daily quota |

Done: project-foundations 6.2.2 upgrade (2026-12-02); backlog waves 1-3 (WORKLOG 2026-12-02).

## Works (verified)
| Capability | How verified |
|---|---|
| Whole offline suite after waves 1-3, the refactors, D51 and personal rounds 4-5 | `python -m pytest -q` → 773 passed, 4 live tests deselected; `python tools/docmap.py check` → 0 errors, 2026-12-02 |
| Live v5 judge on corpus A (Hydrogen low, Neon verify model, second vote, all checks) | 2026-12-02, 328 rows, 0 judge errors, 3.82M Hydrogen + 95k Neon tokens: all 7 audited rows agree; noise floor 3.9% on identical answers; second vote on 4 rows (1.4%); E7 then over-counted `partial_too_much` (fixed: a missed point outranks extra claims) |
| Gemini 4 models with per-role thinking levels (D22, D51: generation `medium`, judge and conversion `low`); Neon as `verify_model` for the D19 check and D20 vote (D23) | Offline tests; live: judge pilot on 37 corpus A golden rows (low = medium on 36/37 and all 7 audited rows), personal generation on corpus A at both levels, 2026-12-02. Neon not yet used live |
| Personalized questions rounds 3-4 (D24-D26, D52-D55): required `otherwise`, `min_age`/`date_gap`/`absent_when` persona constraints, Hebrew number words, unexpressed conditions skip a rule, clarifications name the decision | Live `generate-personal` round 4 (medium, concurrency 6), 2026-12-02: corpus A 62 questions, 25-question read 24 OK / 1 weak / 0 wrong; corpus B 179 questions, 19 OK / 6 weak / 0 wrong; no under-age recruits (round 3: 15 and 19 personas). Owner Excel files in each corpus's `outputs/personal-v4-20261202/` |
| PDF conversion converter v2: Hebrew text layers without spaces no longer reject correct transcriptions | Corpus D (1,556 pages): local fallback 38% → 11% after re-verifying from the call cache (0.4M tokens), 2026-12-02 |
| Cache fingerprints from the import closure (D21) | `tests/test_contracts.py` (each stage covers its closure), 2026-12-02 |
| Judge fixes E3, E4, E5, E7, E10 (D32-D36); `unsupported_answer` (D45); calibration-export/merge, McNemar and intervals (D40-D42); persona delivery and personal judging (D44) | Offline tests only, 2026-12-02. **Not run live** |
| Generation fixes F1-F6, A1 reground rewrite, A2, I1, I2, I6, I7 (D28, D29); incremental regeneration (D50); hub-term edges (D48) | Offline tests only, 2026-12-02. **Not run live** |
| Structure: `generator.py` 2,100 → 830 lines, `cli.py` 1,664 → 304 (`commands/`), `hebrew_text.py`, one duplicate index | Behaviour-preserving: prompts and schemas compared after every commit; suite green, 2026-12-02 |
| Model transports `openai` and `bedrock` (D14) | Offline (local HTTP server, fake boto3), 2026-11-01; opt-in live smoke tests exist (`pytest -m live`, D49) but were **not run** |
| Team-review round trip and theme-mode generation | 2026-11-01 / 2026-11-06 and `docs/archive/theme-layer-ab-results.md`; older code, not re-run |

## Known limitations (README "Current limitations"; details in `docs/design/limitations.md`)
- Most of today's evaluation and generation changes are verified offline only (fake LLMs).
- Personal questions: 71% (A) / 78% (B) of extracted rules need a condition no profile field holds (activity level, rank, Arava, lone soldier, ...) and give no question; some named duplicate rules still are not merged; a persona on a band edge shared by two rules gets conflicting answers (21 of 109 corpus B "applies" questions); the two family-status fields of corpus A can contradict. Persona delivery to the platform (D17) is still open.
- Silver references and variant wording still need human review; the judge is calibrated by a 29-row audit, not yet a kappa study (`calibration-export` now exists).
- Corpus D: 166 of 1,556 pages kept the local text (some with glued words).

## Next actions
1. Owner: review the v4 Excel files; decide the schema additions (activity level, rank code, Arava, lone-soldier and fighter flags as aliases or fields) that would turn skipped rules into questions. Code: duplicate merge for the named pairs, avoid band-edge personas, tie the two family-status fields.
2. Corpus D: `generate --plan` (up to 800 user-facing questions) on a fresh daily quota; `review-export`.
3. Live v5 `evaluate-file` on both golden sets (second vote + Neon verify model, unsupported_answer, intervals); compare with v4 using the new McNemar test; then decide E2.
4. First live evaluation of personal questions with `--persona-delivery prompt_prefix` and a `none` control.
5. Run the live transport smoke tests once (`pytest -m live`) with real keys.
6. Owner: open questions in `docs/BRIEF.md`; the `פרטי משתמש` upload column with the platform team (D17); the config-surface audit in the backlog (S-cfg).

## Blockers
- Delivering personas through the platform's dataset upload needs a per-row user line (platform team, D17); `prompt_prefix` works meanwhile.
