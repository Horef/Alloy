# Work log
Newest first. Each entry: what changed, how it was verified, what's next. Never edit or delete past entries.
Earlier history: `git log` (commit bodies explain each change) and `docs/archive/implementation-progress.md` (the 2026-09-07 implementation).

Earlier months: `docs/worklog/YYYY-MM.md`.

## 2026-12-06 - Corpus D on converter v4, personal rounds 8-11 live

Changed: corpus D re-converted with converter v4 into a new Markdown folder (59 pages left on the text layer, was 171; Hebrew OCR data installed); 7 questions whose quotes changed were re-grounded (one clarification variant took its parent's grounding by hand: `reground` skips clarify variants); reviewer files exported (787 user-facing questions). Personal questions rounds 9-11, each built by a helper on a branch, merged by the lead and run live: round 9 (D103-D107: one clarification per twin rule pair, Hebrew operator wording from `[wording]`, units and yes/no in basic answers, a check against context the quote does not name, document population as an unexpressed condition), round 10 (D108-D113: a document population is expressed through deciding fields first, restated conditions redrafted, clarifications name the decision only, Hebrew dates, distinct basic fields, does-not-apply answers state the requirement), round 11 (D114-D119: prefix joining, identical question pairs dropped, a schema `[[population]]` every user meets, an unstated predicate accepted from document context or redrafted or moved to unexpressed instead of dropping the rule, `in` for listed values, document wordings for passing dates, partner work status and disabled children).

| Verification | Result |
|---|---|
| `python -m pytest -q`; `python tools/docmap.py check` | 1005 passed, 4 deselected; 0 errors |
| Corpus D re-conversion and re-grounding | 1,533 of 1,592 pages from the model; 7 of 1,364 questions stale, 6 re-grounded, 1 fixed by hand; a recheck finds every quote in the new text |
| Personal round 8 live (cached extraction) | A 89 rules / 102 questions, B 281 / 261; only wording changed; samples 24/1/0 each |
| Personal round 9 live (fresh extraction, 4.4M tokens) | A 94 questions, B 236: the document-population rule was too strict (fields such as the Arava flag decide it) |
| Personal round 10 live (4.5M) | A 101, B 197: the model added population conditions the quote does not state and the whole rule was rejected (B condition_not_in_quote 85 to 134) |
| Personal round 11 live (5.9M) | A 122 rules / 102 questions, B 329 rules / 85 with questions / 223 questions (the most rules with questions so far); condition_not_in_quote B 134 to 37; samples A 22/3/0, B 23/2/0; 29 true duplicate questions removed |

Decisions: D103-D119. Next: an automated `personal-review` stage and onboarding playbook (owner: one command from start to end, a model in the loop, stopping only at questions it cannot answer); round-11 issues (partner fields on single personas, passing-date personas, silent predicate removal on redraft, missing document wordings).
