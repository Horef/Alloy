Status: in progress (2026-12-04) - architecture review backlog; every item built (E2 last, D67-D69); open: a live run of E2's judge samples and the S-cfg audit

# Improvement backlog from the 2026-11-15 architecture review

## Objective
A prioritized list of what to fix, simplify, improve and add, so later sessions can pick items
without re-reviewing the code. Each item names its evidence (file:line at commit `076a83e`; lines
drift, so search for the named symbol) and a size: S (under a session), M (one or two), L (more).

How it was made: four read-only reviewers (Claude Fable 5.2 high) by area. Generation finished
(23 items); evaluation stopped partway on quota (10 items; `reporting.md`, README "Judging logic"
and the evaluation tests were not read); infrastructure and personalization were reviewed more
briefly by the lead (Claude Opus 5.5). Items were verified by reading code; none were run, and
items marked *suspected* were not confirmed. F1 (reground echo), E10 (row-position ids) and the
fingerprint, CLI and Hebrew-text findings were spot-checked by the lead.

## Non-goals
- Re-deciding D-entries without new evidence: items that touch one name the decision and say
  whether they refine or supersede it.
- Doing any of this in the review commit: this file is the only change.

## Suggested order
1. **P1 quick wins (S):** F1, E5, E3, E10, I-fp.
2. **P1 measurement (M-L):** E1 calibration workflow and E8 comparison statistics; they decide
   whether E2 (unify second pass and vote) is worth building. Run the pending live v5 first
   (STATUS action 0).
3. **P1 feature:** A1 reground rewrite mode (after F1).
4. **Personalization round 3** (P-items), then plan steps 5-6 of `personalized-questions.md`.
5. **Structural simplification (P2, L)** in this order, each a separate tested commit:
   Hebrew text module (S-text), `generator.py` split (S1), `cli.py` split (S-cli), shared
   duplicate index (S3).
6. The rest by priority.

---

## Generation pipeline (`generator.py`, `planning.py`, `retrieval.py`, `graph*.py`)

### Fix
- **F1 (P1, S). `reground` makes the model re-type the fixed answer, then refuses when it differs.** *(done 6de3278)*
  `REGROUND_PROMPT` (generator.py ~237) asks the model to copy QUESTION and EXPECTED ANSWER back;
  `reground_one` (~1745) refuses with `model_altered_question` / `model_altered_expected_answer` on
  any difference. Long team answers fail on harmless re-typing (limitations item 8). Approach: a
  grounding-only schema (`source_ids`, `supporting_quotes`, `reference_claims`), build the
  candidate in code from the fixed text, then `validate_candidate` as now. Bump `reground_fingerprint`.
- **F2 (P2, S). Broad questions keep the overview answer after key points are dropped** *(done 6439a82)* (~1660-1678):
  the answer still states rejected points. Rebuild from supported points (fallback join exists) or flag.
- **F3 (P2, S). Broad key-point evidence is the corpus-wide top 60, filtered by file afterwards** *(done 6439a82)*
  (~1645): on large corpora the cited file is often outside it and true points are rejected as
  `broad_point_unsupported`. Rank inside the cited files; test with >60 distractor chunks.
- **F4 (P2, S). `generate --topic` with no matching node silently uses the whole corpus** *(done 375b6f3)* (~1153,
  `_nodes_matching_topic` ~584): no IDF, seeds capped at 12. Seed with `ChunkRetriever.rank`, record
  `requested_topic_unmatched` or fail.
- **F5 (P2, S). One embedding failure disables semantic dedup and dense retrieval for the rest of
  the run** *(done 375b6f3)* (~1027-1041, retrieval.py ~224): results depend on thread timing; only a log line. Retry,
  then write `semantic_dedup_disabled` / `dense_retrieval_disabled` to diagnostics and the manifest.
- **F6 (P2, S). A failed topic-labelling call is cached, and labels are matched by position** *(done bc4d17d)*
  (graph_build.py ~308-321, cache.py `load_graph`): one skipped label shifts every later name, and the
  names feed `topics_fingerprint`. Raise an incomplete-extraction signal; add a cluster index to the
  label schema.

### Simplify
- **S1 (P2, L). Split `generator.py` (2,038 lines)** *(done e0013ea; quota allocation went to `quotas.py`, since `planning.py` is imported by `config.py`)* into: `generation_prompts.py` (prompt constants,
  `_audience_rule`, `_retry_feedback`); `evidence.py` (chunk rendering, windows, hints, document map);
  `grounding.py` (`quote_normalized`, `validate_candidate`); `question_sets.py` (stable ids, merge,
  anchors, duplicate checks); quota allocation into `planning.py`; `variations.py`; `broad.py`;
  `reground.py`. `generator.py` keeps `GenerationOptions`, `generate`, window loops and the optional
  checks (~600 lines). Make public what is already imported privately (`_quote_normalized` by
  `conditions.py` and `personal_questions.py`, `_assign_stable_ids` by `cli.py` and
  `personal_questions.py`, `_answerable_in_corpus` by `cli.py`). Move with re-exports first; each new
  module needs its docstring, README row and design file (guarded), and fingerprints must cover the
  new files (see I-fp).
- **S2 (P2, M). The answerable and boundary paths are two copies of one loop** *(done c65b9bb)* (~1175-1193 vs
  ~1412-1438; ~1327-1410 vs ~1440-1493): one window runner and one refill loop taking a prompt and an
  acceptance function.
- **S3 (P2, M). Five duplicate checks with different rules** *(done 19bb70d)* (window, cross-topic, variants, broad,
  merge), each re-tokenizing the whole pool per candidate: one duplicate index (token sets + vectors)
  with the policy stated per caller. Settle DR1 below at the same time.
- **S4 (P3, S-M). Dead options and repeated plumbing:** *(done 9be3597)* `generation.batch_chunks` is read by nothing
  but is in the resume signature; `cluster_evidence_ids(same_file_only, cross_file_only)` and
  `max_shared_entity_pairs` have no caller; largest-remainder allocation is written three times;
  `cli.py` copies ~30 settings into `GenerationOptions` by hand (build it from `Settings`).

### Improve
- **I1 (P2, S). A three-character quote satisfies the grounding contract** *(done 8e1ad8d)* (~953). No D entry. Measure
  quote lengths in existing sets, then add a word minimum and a `quote_too_short` reason.
- **I2 (P2, S, cost *suspected*). Type targets are per topic but enforced per window** *(done 4ea1c11)*: a
  `cross_document` target in a single-file window is rejected until the last round. Offer only the
  types the window can support; check diagnostics counts first.
- **I3 (P3, M). Hub entities make the graph dense** *(done 4153964)* (graph.py ~241, ~578): synthetic test, one entity
  in 40% of 3,500 chunks gave 1.2M edges. Down-weight entities above a document-frequency share;
  cache adjacency.
- **I4 (P3, S). Vectors are Python lists** *(done f8b2efe)* (retrieval.py ~202): normalize once, `array('f')`, dot product.
- **I5 (P2, M). Test gaps:** *(done 26a1e5d)* embedder failing mid-run, `duplicate_variation`, unmatched `--topic`,
  broad grounding beyond 60 chunks, label count mismatch.
- **I6 (P3, S, *suspected*). `continue_on_call_failure` has no circuit breaker** *(done 4ea1c11)* (~1015): a persistent
  failure (quota, auth) burns every round and the run ends nearly empty. Abort after N consecutive
  identical errors.
- **I7 (P3, S). Planner edge cases** *(done 49212f4)* (planning.py ~161-257): a target above content size scales past
  the content ceiling; `_estimated_calls` omits broad calls.

### Add
- **A1 (P1, M). `reground` rewrite mode** *(done 6de3278)* (STATUS 3a, limitations 8): after F1, when grounding fails,
  run `verify_candidate_completeness` (~1495) on the team answer against question-targeted evidence;
  write the corrected answer as pending with reason `reference_rewritten` and the team answer in the
  notes; refuse only when nothing is supported.
- **A2 (P2, S). Deterministic checks for team-review prompt rules** *(done 012c816)* (`generation.md` 11.4): reject
  answers that refer to "the document" and count the reason (STATUS action 1 asks about it).
- **A3 (P2, L). Incremental regeneration** *(done f92e998)* (BRIEF): mark questions whose source chunks changed as
  `needs_reground`, generate only for windows with new chunks. Topic relabelling (limitation 4) is the
  hard part.

### Doc drift
- **DR1.** *(done)* `generation.md` says variants are deduplicated only against variants; the lexical check also
  runs against canonical and excluded questions (~1871). Decide which is intended.
- **DR2 (fixed with I-fp).** `generation.md` said the resume signature covers the implementation; it is
  `graph_build_fingerprint()` only. See I-fp.
- **DR3.** *(done)* ARCHITECTURE says questions are accepted only on verbatim quotes; broad questions carry none.
  `generation.md` 11.2 omits the whole-corpus fallback (F4). Its Status date predates its content.

---

## Evaluation, judging, reporting

- **E1 (P1, L). ADD a calibration workflow: stratified double review, kappa, weighted estimates.**
  BRIEF's success criterion needs it; nothing in `src/` supports it. The 29-row audit sampled only
  judge-called hallucinations, so it measured precision, not recall (a real fabrication, corpus B
  ROW00407, is caught by no pass). `calibration-export`: sample stratified by outcome, with
  `votes_disagree`, `requires_verification` and overturned rows as strata, judge verdict hidden, two
  reviewer columns. `calibration-merge`: human-human and judge-human Cohen's kappa (binary
  hallucination, binary success, full taxonomy), confusion matrix, precision/recall with Wilson
  intervals, weighted by inverse sampling probability. Oversample the 1-3% hallucination stratum;
  150-200 rows gives roughly ±0.1 on kappa.
- **E2 (P1, M) - done on `e2-claim-union` (D67-D69; not run live). Second pass (D19) and second vote (D20) pull in opposite directions; unify at claim
  level.** D19 removes contradictions (precision), D20 `harsher` ORs two noisy votes (recall); a row
  can cost 4 calls and the result depends on a severity table (evaluator.py ~613-633). Proposal: N
  judge samples propose contradicted claims, code takes the union (dedupe by located quote span), one
  verification call checks the union, `classify` runs once. Would supersede D20; decide after the
  live v5 run with E3 in place.
- **E3 (P1, S) - done on `fix/evaluation-backlog` (D34). The discarded vote is lost.** `_second_vote` keeps one vote's scores and only the
  other's outcome (~628). Store both votes' false-claim details; `build_summary` reports the
  misinformation rate under both `harsher` and `lenient` as a judge-uncertainty band, so the mode
  stops being baked into records.
- **E4 (P2, S) - done on `fix/evaluation-backlog` (D35; number trigger unmeasured live). Under `harsher`, a second vote on a row already judged hallucination cannot change it**
  (`needs_second_vote` ~270), while the failure D20 targets (vote 1 drops the false claim entirely) is
  never selected. Skip those rows or keep only the flag; add a trigger independent of judge output
  (e.g. numbers in the answer that are absent from the evidence; *suspected* value, measure on v5).
- **E5 (P1, S) - done on `fix/evaluation-backlog` (D32). FIX: an overturned contradiction leaves the reference claim marked incorrect.**
  `_verify_false_claims` removes the false claim (~593) but never revisits `claim_assessments`; the
  prompt tells the judge to mark a contradicted point "addressed but incorrect" (~156), so a row whose
  only fault was a wrong contradiction ends `partial_too_little` / `unrelated_answer`. Have the judge
  name the `claim_id`; on `supports`, mark it correct before `classify`. Add a test for this shape.
- **E6 (P2, M) - done (D45, offline; not run live). `unrelated_answer` is a catch-all.** After D18 it holds off-topic replies,
  deflections and fabrications with nothing quotable (~369); it is outside `RISKY` and the
  misinformation rate, so an invented answer is invisible in the safety headline; the Hebrew label and
  the misinformation card (report.py ~955) promise more than the rule counts. Split off
  `unsupported_answer` with its own KPI; reword the card. Refines D18 (new D entry). Done as D45: the
  outcome, its rate and card, and the `unrelated_answer` label; the misinformation card text stayed (it is correct for hallucination).
- **E7 (P2, S) - done on `fix/evaluation-backlog` (D36; threshold 3 unmeasured live). `correct_answer` vs `partial_too_much` rests on one holistic label** (`answer_scope`,
  ~363): the noise study saw unchanged rows swap. Derive `too_much` in code from
  `answer_extraneous_claims`, or make the headline scope-insensitive.
- **E8 (P1, M). ADD significance to comparisons.** `build_comparison` (report.py ~541) reports raw
  deltas only. Exact McNemar on discordant pairs, an interval per paired delta, and a free noise floor:
  the outcome-change rate on rows whose answer text is identical in both runs.
- **E9 (P2, S). Intervals missing on headlines and too narrow where present**: only
  `factual_answer_success` and per-topic rates have Wilson intervals; variants share a parent, so rows
  are clustered. Intervals on every headline rate; cluster bootstrap over `parent_question_id`.
- **E10 (P1, S) - done on `fix/evaluation-backlog` (D33). FIX: premade question ids are row positions.** `question_id = f"ROW{index:05d}"`
  (results_io.py ~235) is set before `index` is replaced by `source_row`, and the external id goes only
  to notes. Comparing two exports with a row added or reordered mismatches every later row. Use the
  id column when present and unique, else a hash of the normalized question.
- **Not reviewed (quota):** `docs/design/reporting.md`, README "Judging logic"/outputs, the evaluation
  tests, `adapters.py` beyond the evaluate path. Next review should start there.

---

## Infrastructure and process

- **I-fp (P1, S) - done on `fix/fingerprint-closure`. Cache fingerprints list their modules by hand and miss callees.**
  `code_fingerprint(...)` calls name files explicitly: `reground_fingerprint` covers only
  `generator.py` though reground ranks with `retrieval.py`; `judge_contract_fingerprint` covers
  evaluator, retrieval, graph but not `documents.py`, which retrieval imports; `insights` and `topics`
  cover only themselves. This is the AGENTS.md "also update the fingerprint of every module the stage
  calls" rule enforced by memory, and S1 will break it silently. Derive the file set from the import
  closure (the same graph `docmap.py deps` computes) and add a test that each fingerprint covers its
  closure.
- **S-cli (P2, M). `main()` in `cli.py` is ~790 lines** (from ~841) *(done 6adae58)* of `if args.command == ...` blocks,
  with per-command helpers above it. One module per command group (`commands/generate.py`,
  `evaluate.py`, `review.py`, `personal.py`, `convert.py`) with `run(args, settings)`, a dispatch
  table built from the subparsers, and shared setup (`_call_cache`, `_embedder`, `_workflow_cache`) in
  one place. Keep `nothing imports cli.py`.
- **S-text (P2, M). Hebrew text handling is spread over at least five modules:** *(done 0e321a9)* `retrieval.prefix_stems`,
  `dedup_tokens`, `token_similarity`; `conditions._stem`, `_HEBREW_WORD`, `_NUMBER_TOKEN`;
  `generator._tokens`, `_normalized`, `_quote_normalized`; `graph.normalize_entity`;
  `results_io._normalize`. One `hebrew_text.py` (normalize, tokenize, prefix stems, number words,
  quote normalization) with its own tests; also the place for P2 below.
- **S-imp (P3, S). Private cross-module imports and a function-level cycle** *(done 282369b; the cycle had already gone with S-text)*: see S1 for the private
  imports; `docmap.py deps` reports `documents <-> graph <-> pdf_markdown` through function-level
  imports. Move the shared piece (likely the chunk/heading model) down a layer.
- **S-cfg (P3, S). Config surface:** *(audited c4c590f; no removals, the owner decides)* 105 keys in `config.example.toml` across 8 sections. Audit which
  are read only to be copied (S4) or never changed from default in any run manifest, and drop or
  hide them; every removal needs the guarded README table update.
  **Audit (2026-12-02, no removals; the owner decides).** `Settings` has 112 fields (after S4 removed
  `batch_chunks`). Method: `dataclasses.fields(Settings)`, a word search for each name in every
  `src/` module except `config.py`, and `load_settings(config.example.toml)` compared with each default.
  - *Read where:* every field is read outside `config.py`, so none is dead after S4. Eleven are read
    only inside `config.py` properties (`generation_model`, the seven `planning_*`, and the three
    `*_thinking_level`, through `generation_target`, `judge_target`, `verify_target` and
    `planning_parameters`).
  - *Non-default in a tracked example:* never. 51 fields have no default (every config must set them;
    the example sets them) and the other 61 equal their default in `config.example.toml`, the only tracked
    config (`profile_schema.example.toml` is a different file). Run manifests and real configs are
    git-ignored, so "never changed in any run" cannot be checked from the repository; the owner would have to
    scan their own run manifests.
  - *Read by one command only (candidates to hide behind a section or to fix as constants; not
    done):*

    | Group | Keys | Read in |
    |---|---|---|
    | Judge and chatbot limits | `chatbot_max_retries`, `chatbot_retry_base_seconds`, `chatbot_pacing_seconds`, `chatbot_max_response_bytes`, `chatbot_require_json_content_type`, `judge_max_answer_chars`, `judge_max_context_chars`, `judge_max_evidence_chars`, `judge_kb_passages`, `judge_verify_false_claims`, `judge_verify_evidence_chars`, `judge_claim_passages`, `second_vote_numbers`, `insights_max_prompt_chars` | `commands/evaluate.py` |
    | Prompt size caps | `prompt_max_document_chars`, `prompt_max_evaluation_chars`, `prompt_max_auxiliary_chars`, `prompt_instruction_profile`, `prompt_answer_policy` | `commands/generate.py` |
    | Graph and topics | `graph_extraction_batch_chunks`, `min_cluster_edge_weight`, `topic_mode`, `extract_themes`, `max_theme_vocabulary`, `cache_directory`, `embedding_dimensions` | `commands/common.py` |
    | Conversion | the seven `conversion_*` keys | `commands/convert.py` |
    | Personalization | the seven `personalization_*` keys | `commands/personal.py` |
    | Generation internals | `min_topic_questions`, `max_topic_share`, `completeness_evidence_limit`, `broad_questions` | `generator.py` |
    | Transport | `openai_auth_header`, `openai_structured_output`, `bedrock_max_tokens`, `gemini_request_timeout_seconds` | `llm_providers.py` |

- **I-live (P2, S). ADD opt-in live smoke tests** *(done 738983a)* (`pytest -m live`, skipped by default) for the
  `gemini`, `openai` and `bedrock` transports (STATUS action 4): one tiny structured call each,
  checking schema output, retries and quota logging.
- **I-proc (P3, S). Process overhead check.** AGENTS.md's "also update" table is long; each manual row
  that a guard could enforce (fingerprint coverage after I-fp, plan Status lines, FACTS) should become
  a test and leave the table. Re-measure after the splits whether the per-module design-file rule
  still pays for itself or should become one file per component.

---

## Personalized questions

- **P1-round3 (P1, M). Round-2 issues still open** (STATUS action 6, WORKLOG 2026-11-09):
  - `exclusive` is decided by the model and was false for all 22 rules on corpus A, so no
    "does not apply" questions there. Force a per-rule decision with a required `otherwise` field
    (empty only with an explicit reason) and count rules with neither.
  - Personas can be age-incoherent: add a constraint kind for minimum age per family status /
    child count.
  - `predicate_stated` (conditions.py ~316) accepts a bare 0/1 threshold on a label-stem word alone
    (false accept: `numberOfChildren >= 1` from a paragraph that only mentions a child) and rejects
    Hebrew number words. Require the threshold's number or number word near the field term.
  - Keep rejecting conditions only implied by section context.
- **P2 (P2, S). Number words and gender stems belong in `hebrew_text.py`** (S-text) *(moved 0e321a9; the gender-stem defect itself is not fixed)*: a shared
  masculine/feminine stem currently defeats aliases for gender quotes.
- **P3 (P2, S). Personal modules import generator privates** (`_quote_normalized`,
  `_assign_stable_ids`): resolved by S1's public names *(done e0013ea)*.
- **P-design (done, D44). Plan steps 5-6.** Built offline with fake LLMs, not run live: the adapter
  strategies `user_line`, `prompt_prefix` and `none` (the strategy is required for a set with personal
  questions and recorded on each result), the judge's persona note with the code-decided verdict, the
  outcome `answered_for_wrong_persona`, and `persona_report.py` (accuracy by verdict class and delivery,
  clarify handling, unneeded clarification, a paired comparison with the `none` run, counts only).
  Still open: E8's significance test on the paired difference, and a live pilot (design item 5, metamorphic
  pairs, is not built).

---

## Verification (for each item when built)
`python -m pytest -q` and `python tools/docmap.py check` green; a new test per FIX item reproducing
the failure first; live runs only where an item says so, recorded in WORKLOG with a run id.

## Risks
- Splits (S1, S-cli, S-text) touch fingerprints: without I-fp first, caches may silently serve stale
  results or be invalidated wholesale. Do I-fp before them.
- E2 and E6 change outcome definitions: old evaluation records must still load and reports must say
  which judge contract produced them.
