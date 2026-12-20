# Work log
Newest first. Each entry: what changed, how it was verified, what's next. Never edit or delete past entries.
Earlier history: `git log` (commit bodies explain each change) and `docs/archive/implementation-progress.md` (the 2026-09-07 implementation).

Earlier months: `docs/worklog/YYYY-MM.md`.

## 2026-12-20 - Broad refit from retrieved passages, owner prompt decisions and emergency referrals as config (D127)

Changed: the broad-question refit now writes key points from passages retrieved for the question (and for each area it names), not from a map of document titles; `reground --ids` limits a run to given questions. The owner's prompt decisions (scope: all 77 documents; referral: a representative only; audience includes soldiers asking about their own case; keep every file) and emergency referrals became configuration (D127): `wording.prompt_decisions` and `wording.emergency_referrals`, the latter appended by code as a validated block. The corpus D config sets both; the referral numbers come from a web search of idf.il and Kol Zchut and must be verified by the owner.

| Verification | Result |
|---|---|
| `python -m pytest -q`; `python tools/docmap.py check` | 1031 passed, 4 deselected; 0 errors |
| `reground --question-fit` with passage-based broad refit (run fda8d25c) | 67 broad questions refitted, 20 still rejected; variants all unchanged |
| Same with per-area retrieval on the 20 (`--ids`, run f831b6ad) | 9 more refitted; 78 of 87 broad questions now carry points for their own wording, 9 stay for review (5 name an area the documents do not cover, 4 too few supported points) |
| Re-judge of the 76 changed broad rows (run 7bbfb3fd, 0 judge errors), joined report ab3c55e4 | broad success 45/81 to 37/82 (the new references name the concrete rules asked; 11 correct to partial, 7 unrelated to partial); factual success 52.9% to 51.4%, useful 78.5% to 79.1%, hallucination 8.8% to 8.6% |

Next: prompt v5 with the owner decisions and referrals; the owner verifies the referral numbers; then the owner review of all pending rows.

## 2026-12-20 - Graded only on what a question asks (D126), corpus D set repaired and re-judged; Hydrogen kept (D125)

Changed: the two generation defects the audit found are fixed at the source and repaired in the corpus D set (D126): broad key points must answer the question as written (new `answers_question` and `uncovered_areas` in the broad check), `kept_claim_ids` is required for natural and answer-or-clarify variants, and `reground --question-fit` rebuilds what an existing broad question or variant is graded on without changing its text. The owner kept Hydrogen (D125).

| Verification | Result |
|---|---|
| `python -m pytest -q`; `python tools/docmap.py check` | 1028 passed, 4 deselected; 0 errors |
| Live `reground --question-fit` on the corpus D set (run 46ae9f13, ~17 min) | 232 variants re-graded (207 natural, 25 answer-or-clarify; typically one claim dropped), 31 of 87 broad questions given new key points, 56 broad refits failed the stricter check and kept their points, 300 unchanged; 14 of the audit's 32 label rows changed. A sample of 8 re-graded variants dropped only details their question does not ask |
| Re-judge of the 263 changed evaluated rows (run 4462c934, 0 judge errors), joined report 1847df5e | factual success 45.6% to 52.9% (46 partial to correct; 6 correct to partial, 6 partial to unrelated, 4 partial to hallucination); useful 79.7% to 78.5%; hallucination 8.2% to 8.8%; abstention 24/75 and clarification 0/42 unchanged |

Next: owner review of the pending rows (11 reclassified boundary questions, 263 re-graded rows, `audit-review.csv`); a broad refit for the 56 broad questions the stricter check rejected (their old points stay); owner decisions on the Tomi prompt (v4 from this run).
