# 14. Metrics and reporting (`metrics.py`, `report.py`)
Status: current (verified 2026-12-05)

The code is two modules (D89): `metrics.py` computes the summary, the run comparison and the contract comparison
(no HTML, importable by `insights.py`, `prompt_generator.py` and `calibration.py`); `report.py` renders the Hebrew
HTML and writes `evaluation_summary.json` and `evaluation_report.html`. The split changed no output (checked byte for
byte on a synthetic run, with and without comparison).

Part of the Alloy design reference; index and invariants in [../ARCHITECTURE.md](../ARCHITECTURE.md). Citations such as [R1] are listed in [references.md](references.md).

## 14.1 Populations

Every metric states its denominator, because mixing task types is the most common way chatbot
metrics mislead:

| Metric                             | Numerator                                                          | Denominator                         |
| ---------------------------------- | ------------------------------------------------------------------ | ----------------------------------- |
| `factual_answer_success_rate`      | `correct_answer`                                                   | answer tasks                        |
| `useful_answer_rate_on_answerable` | correct, partial, or appropriate clarification                     | answerable questions                |
| `clarification_success_rate`       | `correct_clarification`                                            | clarify tasks                       |
| `abstention_success_rate`          | `correct_abstention` (whole refusal, or the missing detail named around supported context, D123; the latter counted in `abstention_with_context_count`) | abstain tasks                       |
| `misinformation_rate`              | `misleading_hallucination`                                         | evaluable records                   |
| `unsupported_answer_rate`          | `unsupported_answer` (nothing correct, nothing contradicted, unsupported claims; E6) | evaluable records      |
| `factual_risk_rate`                | at least one false or unsupported claim                            | scored records, all task types      |
| `behavior_failure_rate`            | missing clarification, incorrect abstention, should have abstained | evaluable records                   |
| `risky_misinformation_rate`        | legacy composite: hallucination, should have abstained, missing clarification | evaluable records        |
| `good_retrieval_rate`              | all required points retrieved, no contradictory chunk              | answer tasks with retrieval context |
| `infrastructure_error_rate`        | chatbot or judge errors                                            | all records                         |
| `requires_verification_rate`       | at least one value the judge flagged `requires_verification`       | scored records, all task types      |

`risky_misinformation_rate` is kept for comparison with older runs; prefer `misinformation_rate` and
`behavior_failure_rate`. Beyond these rates the summary has the claim counts over scored answer tasks
(`answer_claim_metrics`: required-point coverage, addressed-point accuracy, false, unsupported and
extraneous claims per answer), `retrieval_claim_metrics` (point coverage, relevant and contradictory
chunk rates, over answer tasks with retrieval context), `all_response_claim_violations` (all task
types) and `by_form` (pipeline success per question form).

Infrastructure errors are excluded from every quality denominator. **Missing retrieval context is
missing telemetry, not bad retrieval**: records without context (including `"[]"`, `"{}"`, `null`)
are excluded from retrieval metrics rather than counted as failures.

`requires_verification_*` (the `דורש אימות` card and filter; summary fields count, rate, denominator,
total values and question IDs) is a review aid: the values are shown in each row's details, and the
flag never changes an outcome or any other metric. A row's details also list its false claims with
the contradicting evidence the judge quoted and the second-pass verdict on each (D19). The
second pass is reported as a card ("טענות שגויות שנסתרו בבדיקה שנייה") and summary fields
`false_claim_verification_calls`, `false_claims_checked`, `false_claims_confirmed`,
`false_claims_overturned`, `false_claims_overturned_by_verdict` (`supports`, `unrelated`,
`quote_not_found`) and `false_claims_overturned_question_ids`; they are counts of claims, not a rate
over rows, and the hallucination metrics already use the post-verification outcome.

Judge samples (E2, D67) add `judge_mode` (rows per judging contract, `claim_union` or `second_vote` for records
written by the superseded D20 vote), `judge_sample_rows` (rows that got extra samples), `judge_sample_calls`,
`judge_sample_errors` (failed extra calls), `judge_sample_triggers` (rows per trigger),
`judge_sample_added_hallucination_count` and `_question_ids` (hallucination rows none of whose confirmed claims the
first judge proposed: what the extra samples added to recall), `judged_repeatedly_rows` (these plus superseded D20 vote rows),
`votes_disagree_count` and `votes_disagree_question_ids` (rows with a confirmed claim not every sample proposed,
or a superseded D20 row whose votes differed), shown as a card ("מעברי שופט שלא תאמו", only when some row was judged more than
once). The superseded D20 counts `second_vote_rows`, `second_vote_calls` and `second_vote_errors` stay for old records. A
row's details list, per false claim, the samples that proposed it and the failed samples' errors, and
`evaluation_details.csv` has the columns "הצבעות השופט לא תאמו", "דגימות שופט" (samples in the union), and, for superseded D20
records, "סיווגי ההצבעות" and "טענות שגויות לפי הצבעה". The outcome metrics use the one outcome the union gives,
so the mode that ran would decide the headline alone: `misinformation_band` (D34, D68) gives the misinformation
rate at both ends: `harsher_*` (the headline) counts every confirmed claim any sample proposed and `lenient_*`
only a row with a confirmed claim that every successful sample proposed (`proposed_by` covers
`1..judge_samples`); a row judged once is at its outcome at both ends. superseded D20 rows are read from `vote_outcomes` as
before. `uncertain_rows` counts rows judged more than once and `denominator` the evaluable rows; the card
"טווח אי-ודאות של השופט" shows the range. `review-export` does not export evaluation rows, so it carries no
sample data.

## 14.2 Diagnosing the pipeline

Answer tasks with retrieval telemetry fall into a 2 × 2 matrix: retrieval good or poor × answer good
or poor. "Good retrieval, bad answer" isolates a generation-stage failure, the separation RAGAS and
RAGChecker argue for [R2, R4]. Useful partial answers despite good retrieval are reported separately so
they do not inflate the failure count.

## 14.3 Uncertainty

Topic-level rates come with 95% Wilson score intervals [R29], which, unlike the textbook Wald interval,
behave correctly for small samples and rates near 0 or 1 [R30]. Topics with fewer than ten evaluable
results are flagged as small samples. Planning's precision rule (section 10) is the same idea used in
advance.

Every headline rate also has an entry in `rate_intervals` of `evaluation_summary.json` (numerator, denominator,
rate, `wilson_95`, `cluster_bootstrap_95`), shown on the KPI cards. Rows are not independent: a canonical question and
its phrasings tend to be right or wrong together, so the row-level Wilson interval is too narrow on sets of variants.
`cluster_bootstrap_95` resamples whole clusters (`parent_question_id`, else the question itself) with the
bootstrap [R39, R40], `evaluation.bootstrap_iterations` times from `evaluation.bootstrap_seed`, with the same resamples
for every rate, and takes the 2.5th and 97.5th percentiles. It is `null` when the bootstrap is off or every cluster is a
single row (Wilson is then the right interval). `interval_method` records the cluster and row counts and the largest
cluster. With few clusters (about 20 or fewer) the percentile interval is itself rough; read it as a warning that the
Wilson band is too optimistic, not as an exact bound. The comparison's McNemar p (14.5.1) does not use clusters.

## 14.4 Variants

For each variant whose parent was also judged, the pair is classified as both succeed, parent only,
variant only, or both fail. `robustness_when_parent_succeeds` and `degradation_rate` measure how much
realistic phrasing costs. In `user_facing` sets, the phrasing gap compares anchors with their natural
phrasings. `evaluation.canonical_scoring` decides whether anchors count in headline metrics (`gap`,
the default: no; `include`: yes; `exclude`: not even sent to the chatbot).

## 14.5 Comparing runs

Two runs are compared strictly by default. Questions are matched only when the ID **and every
material field** agree after whitespace and case normalization (review status and notes are ignored).
Aggregate deltas are shown only when both runs contain exactly the same benchmark *and* the same
eligible population for that metric; otherwise both absolute values are shown and the delta is marked
non-comparable. The evaluation contracts of the two runs are compared field by field (names only,
never values). One exception to matching by id: a question whose id has no partner and is a
row-position id (`ROW00042`, the scheme before D33) on either side is paired with the other run's
unmatched question of the same text, and the pair must still agree on every material field;
`matched_by_question_text` counts these pairs.

*Why so strict:* human review routinely adds, edits, and removes questions between runs, and judge
models get upgraded. Without these rules a composition change, or a question that errored in one run
only, appears as chatbot improvement. The earlier review reproduced exactly that: a single failed
answer turning into a judge error produced a favorable 50-point delta with zero real improvements
(finding E3 in [library-review.md](../archive/library-review.md)).

`--soft-compare` relaxes this for directional reads: it computes an approximate delta over questions
that are matched *and* eligible in both runs, marked `≈` with its sample size.

### 14.5.1 Is the change real? (D41)

A delta between two runs can be noise: the chatbot answers differently from one call to the next, and
the judge is a model too. For every metric, on the questions eligible in both runs (the same shared
population as the soft delta), `metrics.<key>.paired` counts the pairs (`both`, `current_only`,
`previous_only`, `neither`) and gives `delta`, `delta_interval_95` and `mcnemar_p`. The test is McNemar's exact
test [R37]: only the questions that changed carry information, and under no change the split between
`current_only` and `previous_only` is a fair coin, so `p` is a two-sided binomial tail (1.0 when nothing
changed). The interval is Newcombe's method 10 [R38]: the two Wilson intervals [R29] combined through the correlation of the
pairs (with the continuity correction), so two runs that mostly agree give a far narrower interval
than treating them as independent samples. `matched_success` is the same block for the pipeline-success
outcomes over all matched, non-error questions (the improved/regressed counts the report already showed).

`noise_floor` takes the matched questions with no error in either run and splits them by whether the
chatbot's answer text is identical after whitespace normalization. On identical answers an outcome
change can only come from the judge (or a changed judge), so its rate with a Wilson interval is the
floor a real change must clear; `success_flipped` counts the changes that moved a row across the
success line. Different-answer rows are reported for comparison.

Limits: variants of one parent question are not independent, so `p` and the intervals are
optimistic when the set is mostly variants (a cluster-aware version is not built); an identical answer
does not prove an identical retrieval context; the test says a change is unlikely to be chance, not that it is
an improvement worth shipping; with many metrics, some `p` values below 0.05 are expected by chance.

## 14.6 Personalization (`persona_report.py`, D44)

`build_summary` adds `personalization` (None when no record has a persona) and the report a `התאמה אישית`
section: accuracy by verdict class and by delivery, the clarify-handling rate, the unneeded-clarification
rate, the wrong-persona rate (outcome `answered_for_wrong_persona`, outside `RISKY` and the
misinformation rate) and, when `--compare-with` holds personal rows, a paired comparison on id, question
and persona. Infrastructure errors are left out of every rate. Counts only; the paired test of 14.5.1 (D41) applies to the comparison metrics.
