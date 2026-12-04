# 23. Judge calibration (`calibration.py`, `stats.py`)
Status: current (verified 2026-12-02)

Part of the Alloy design reference; index and invariants in [../ARCHITECTURE.md](../ARCHITECTURE.md). Citations such as [R1] are listed in [references.md](references.md).

The judge is a model, so every rate in a report inherits its errors. Calibration measures them: two
people classify a sample of judged answers without seeing the judge's verdict, and the judge is scored
against them. Both commands are offline (`calibration-export`, `calibration-merge`; D40) and read an
evaluation run (`evaluation_details.jsonl`); neither calls a model, and `evaluator.py` is untouched.

## 23.1 The sample

`draw_sample` takes the judged rows of a run, minus infrastructure errors (`chatbot_error`,
`judge_error`) and anchors (unless `evaluation.canonical_scoring` is `include`, as in the report), and
assigns each to one stratum, first match wins:

1. `outcome:misleading_hallucination`;
2. `overturned` (a false claim the second pass found supported);
3. `votes_disagree` (a confirmed claim not every judge sample proposed, E2, or the two votes of a superseded D20 record);
4. `requires_verification`;
5. `outcome:<value>` for the rest.

Strata 1-4 are *oversampled*: the sample gives each `oversample_factor` times its proportional share, because
the safety claim rests on rare rows and a proportional sample of 150 would hold a handful of them.
`allocate_sample` gives every stratum `min(size, min_per_stratum)` first, then shares the rest by
`size × boost` with largest-remainder rounding (`apportion.py`) and caps at the stratum size (water-
filling, so a small stratum that hits its cap passes its share on). A sample size above the number of
eligible rows takes every row. The draw is seeded (`--seed`) and independent of the row order in the file.

The reviewer CSV carries the question, expected answer, chatbot answer, readable sources and quotes,
and empty `reviewer_1_outcome`, `reviewer_2_outcome` and `adjudicated_outcome` columns (and notes).
It does **not** carry the judge's outcome, explanation, strata or flags: seeing the verdict anchors the
reviewer. The sidecar `calibration_sampling.json` records, per stratum, population, sampled count and
probability, and per sampled row its stratum. `calibration-merge` rejects ids not in the sample or not
in the run and warns when a sampled row no longer falls in its stratum (the run changed).

## 23.2 The statistics

Reference label of a row: adjudicated, else the label both reviewers gave, else (`single_reviewer`) the
sole reviewer's, else none; two different labels without adjudication are `unresolved` and left out. Targets:
the full outcome taxonomy (without the error outcomes), `hallucination` (`misleading_hallucination`), and
`success` (`report.PIPELINE_SUCCESS`).

- **Cohen's kappa** [R36] (`stats.cohen_kappa`) between the two reviewers (human-human, the ceiling the
  judge can be expected to reach) and between the judge and the reference label. `None` when chance
  agreement is 1. Its interval is the large-sample one, `SE = sqrt(po(1-po) / (n(1-pe)^2))`, approximate for small samples.
- **Confusion matrix**, judge by human, counts and weighted counts.
- **Precision and recall** of the judge for each binary target with Wilson intervals [R29, R30].
- **Weighted view.** Each analysed row has weight `N_h / n_h` (stratum population over labeled rows of
  the stratum in this analysis; recomputed per analysis, so unlabeled rows do not bias the estimate).
  Weighted rates give the population estimate; the report shows it next to the judge's own population
  rate. Strata with no labeled row are named in a warning and left out. Weighted intervals use
  Kish's effective sample size `(Σw)² / Σw²` in the Wilson formula (`stats.weighted_rate`): an
  approximation that is conservative when weights vary, not a design-based variance.

## 23.3 Limits

- A sample of 150-200 gives kappa to about ±0.1; below about 100 the intervals are wide and the report says so by showing them.
- A single reviewer is flagged, not refused: it measures the judge against one opinion, not agreement.
- The sample is of rows, not questions: variants of one parent are not independent, and the calibration intervals do not account for that.
- Weighted intervals ignore the finite-population correction and the stratified design.
- Tested offline on synthetic rows; no live review has been run through it.
