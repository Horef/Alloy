# Work log
Newest first. Each entry: what changed, how it was verified, what's next. Never edit or delete past entries.
Earlier history: `git log` (commit bodies explain each change) and `docs/archive/implementation-progress.md` (the 2026-09-07 implementation).

Earlier months: `docs/worklog/YYYY-MM.md`.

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

## 2026-12-20 - Abstention with context counts as correct (D123); abstain rows re-judged in three runs

Changed: on an abstain task, an answer that says the asked detail is not available and adds only supported context is now a correct abstention (D123, owner agreed 2026-12-17): a required judge flag `states_requested_info_missing`, one rule in `classify`, and `abstention_with_context_count` in the summary. Only abstain rows were re-judged (the rule changes nothing on other tasks) and joined with the earlier records of each run through `report`; the joined reports therefore mix two judge versions, with the new one on every abstain row.

| Verification | Result |
|---|---|
| `python -m pytest -q`; `python tools/docmap.py check` | 1022 passed, 4 deselected; 0 errors |
| Corpus D: 86 abstain rows re-judged (run 2c68472a; 24 connection errors retried with `--resume --retry-errors`), joined report e060abcb | abstention success 17/75 to 24/75 (13 with context); 8 rows to correct, 1 back (judge noise); remaining 48: 19 add unsupported specifics, 29 answer without naming a gap (chatbot failures and some labels the D121 check missed, e.g. "כובע צמר" read literally) |
| Golden sets, abstain rows re-judged (runs abd0ee7a, ef127bc7), joined reports 1a4fa66d, ecddc6a3 | corpus A 47/55 to 51/55 (18 with context), corpus B 36/54 to 42/54 (20 with context; one row each way from judge noise) |

Next: a reviewer queue for abstain rows answered fully from the knowledge base without a gap named (likely labels); owner review of the 11 reclassified questions.
