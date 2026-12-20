# Work log
Newest first. Each entry: what changed, how it was verified, what's next. Never edit or delete past entries.
Earlier history: `git log` (commit bodies explain each change) and `docs/archive/implementation-progress.md` (the 2026-09-07 implementation).

Earlier months: `docs/worklog/YYYY-MM.md`.

## 2026-12-20 - Abstention with context counts as correct (D123); abstain rows re-judged in three runs

Changed: on an abstain task, an answer that says the asked detail is not available and adds only supported context is now a correct abstention (D123, owner agreed 2026-12-17): a required judge flag `states_requested_info_missing`, one rule in `classify`, and `abstention_with_context_count` in the summary. Only abstain rows were re-judged (the rule changes nothing on other tasks) and joined with the earlier records of each run through `report`; the joined reports therefore mix two judge versions, with the new one on every abstain row.

| Verification | Result |
|---|---|
| `python -m pytest -q`; `python tools/docmap.py check` | 1022 passed, 4 deselected; 0 errors |
| Corpus D: 86 abstain rows re-judged (run 2c68472a; 24 connection errors retried with `--resume --retry-errors`), joined report e060abcb | abstention success 17/75 to 24/75 (13 with context); 8 rows to correct, 1 back (judge noise); remaining 48: 19 add unsupported specifics, 29 answer without naming a gap (chatbot failures and some labels the D121 check missed, e.g. "כובע צמר" read literally) |
| Golden sets, abstain rows re-judged (runs abd0ee7a, ef127bc7), joined reports 1a4fa66d, ecddc6a3 | corpus A 47/55 to 51/55 (18 with context), corpus B 36/54 to 42/54 (20 with context; one row each way from judge noise) |

Next: a reviewer queue for abstain rows answered fully from the knowledge base without a gap named (likely labels); owner review of the 11 reclassified questions.

## 2026-12-17 - Boundary questions re-checked with a quoted draft, re-judge of changed rows

Changed: the absence check of boundary questions now gets the kind and abstention answer and must answer from whole-corpus evidence with verbatim quotes (D121); `reground --boundary` runs it on a finished set and turns a validated, completeness-checked draft into an answer task. `evaluate` / `evaluate-file --rejudge-changed` judge again only rows whose input changed, and a renamed input file no longer changes a row's fingerprint (D122).

| Verification | Result |
|---|---|
| `python -m pytest -q`; `python tools/docmap.py check` | 1019 passed, 4 deselected; 0 errors |
| Offline retrieval check on the 35 `should_have_abstained` rows with no false or unsupported claim | the check's question-only top 16 held a file the chatbot answered from in 30 of 34: the yes/no verdict, not retrieval, let them through |
| Live `reground --boundary`, corpus D set (run 39bab3de), concurrency 6 | 175 abstention questions: 11 reclassified, 161 still unanswerable, 2 answerable but quotes did not validate, 1 check failed; 4 question/variant pairs split; the 11 new references read correct (one rests on a dated 2017 salary figure) |
| Live `evaluate-file --resume --rejudge-changed` (run 3dc70a75), judge code pinned at 8c762b5 | 780 rows reused, 7 re-judged (3 correct, 1 partial, 1 hallucination, 2 chatbot errors); abstention tasks 80 to 75, abstention success 21.3% to 22.7%; Neon insights failed (gateway 504) |

Findings: most of the 35 suspect abstention rows are not label errors. The documents give related rules but not the specific detail asked (a named list, a per-wreath budget, the approved reasons), the chatbot answers the related part, and the judge's whole-response abstention rule scores that `should_have_abstained` even when the answer says the detail is missing, which is the partial-answer behaviour Alloy's own prompt policy asks for. Any edit to `models.py` changes the judge contract (closure fingerprint), so resuming an older evaluation after such an edit needs the judge code pinned.

Next: owner decision on judging abstain tasks (an answer that states the asked detail is missing and adds only supported context as a correct abstention); review the 11 reclassified questions and the 4 split pairs.
