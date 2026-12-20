# Work log
Newest first. Each entry: what changed, how it was verified, what's next. Never edit or delete past entries.
Earlier history: `git log` (commit bodies explain each change) and `docs/archive/implementation-progress.md` (the 2026-09-07 implementation).

Earlier months: `docs/worklog/YYYY-MM.md`.

## 2026-12-20 - Last broad refits, final owner report for corpus D, prompt v6

Changed: the broad check always sees the chunks a refitted point cites, and a repair keeps an area the documents do not cover as a sentence in the reference answer instead of rejecting a question already asked. The owner's remaining prompt answers (no hidden documents, no document dates in retrieval, citation format free, male default address, greetings give the name and what Tomi can do) went into the corpus D `prompt_decisions`. A final report folder for the corpus owner (Hebrew summary, HTML report, per-question Excel, review list, current and proposed prompt) was assembled in the corpus outputs.

| Verification | Result |
|---|---|
| `python -m pytest -q`; `python tools/docmap.py check` | 1032 passed, 4 deselected; 0 errors |
| `reground --question-fit --ids` on the 11 failing broad questions, re-judge of the 11 changed rows, joined report (one chained run) | 11 of 11 refitted, none needed the uncovered-area sentence; all 87 broad questions now graded on their own wording; 0 judge errors |
| Final corpus D numbers (silver set, not yet domain-reviewed) | factual success 51.3% (303/591, 95% interval 47-55%), useful 79.0%, misleading 8.8%, abstention 24/75 (13 with context), clarification 0/42, good retrieval 36%, 79 platform "no summary" errors; the platform's own score agrees with Alloy on 53% of rows (means 0.86 vs 0.60) |
| Prompt v6 (Neon) | owner decisions applied, referral block intact; four finer open questions (commander vs soldier distress, partial answers in sensitive topics, out-of-role requests, document validity status) |

Not done: a second-opinion audit of the 143 failed rows changed since the morning audit (about 3M tokens; Hydrogen quota left 4.4M). Next: the owner verifies the referral numbers and reviews the set; a rerun with the proposed prompt.

## 2026-12-20 - Broad refit from retrieved passages, owner prompt decisions and emergency referrals as config (D127)

Changed: the broad-question refit now writes key points from passages retrieved for the question (and for each area it names), not from a map of document titles; `reground --ids` limits a run to given questions. The owner's prompt decisions (scope: all 77 documents; referral: a representative only; audience includes soldiers asking about their own case; keep every file) and emergency referrals became configuration (D127): `wording.prompt_decisions` and `wording.emergency_referrals`, the latter appended by code as a validated block. The corpus D config sets both; the referral numbers come from a web search of idf.il and Kol Zchut and must be verified by the owner.

| Verification | Result |
|---|---|
| `python -m pytest -q`; `python tools/docmap.py check` | 1031 passed, 4 deselected; 0 errors |
| `reground --question-fit` with passage-based broad refit (run fda8d25c) | 67 broad questions refitted, 20 still rejected; variants all unchanged |
| Same with per-area retrieval on the 20 (`--ids`, run f831b6ad) | 9 more refitted; 78 of 87 broad questions now carry points for their own wording, 9 stay for review (5 name an area the documents do not cover, 4 too few supported points) |
| Re-judge of the 76 changed broad rows (run 7bbfb3fd, 0 judge errors), joined report ab3c55e4 | broad success 45/81 to 37/82 (the new references name the concrete rules asked; 11 correct to partial, 7 unrelated to partial); factual success 52.9% to 51.4%, useful 78.5% to 79.1%, hallucination 8.8% to 8.6% |

Next: prompt v5 with the owner decisions and referrals; the owner verifies the referral numbers; then the owner review of all pending rows.
