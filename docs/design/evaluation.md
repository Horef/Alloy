# 13. Evaluation (`adapters.py`, `results_io.py`, `question_ids.py`, `evaluator.py`, `judge_prompts.py`)
Status: current (verified 2026-12-04)

Part of the Alloy design reference; index and invariants in [../ARCHITECTURE.md](../ARCHITECTURE.md). Citations such as [R1] are listed in [references.md](references.md).

## 13.1 Getting answers

- **Live** (`evaluate`): `HttpChatbotAdapter` POSTs `{question_field: question}` and reads the answer
  and retrieved context from dotted response paths. Transient failures (408, 429, 5xx, timeouts,
  connection errors) are retried with backoff that honors `Retry-After`; authentication errors and
  malformed responses are not. Responses must be JSON, under a size limit, with a non-blank string
  answer. A known "summary could not be generated" placeholder is classified as an infrastructure
  error, not an answer. Concurrency defaults to 1 because many chatbots are session-sensitive.
- **Personal questions** (`persona_id` set) are asked by the same adapter with a `--persona-delivery`
  strategy (`user_line`, `prompt_prefix` or `none`); see section 22.5 (D44).
- **Saved** (`evaluate-file`): `.xlsx`, `.csv`, or `.jsonl`, with columns found by alias (English or
  Hebrew) or explicit `--column FIELD=HEADER` options (`results_io.ResultColumns.from_mappings`). Two columns matching one field is an error rather than a
  silent choice. Stored errors, empty answers, gateway fault payloads, and throttling messages become
  `chatbot_error`. The retrieved-context column is kept strictly separate from gold reference
  evidence.
- **Question ids of saved answers (D33).** The id column is the question id when its value is unique
  in the file; otherwise (no column, an empty cell, a repeated value) the id is `Q-` plus 12 hex digits
  of a hash of the normalized question text (`question_ids.question_hash_id`: case, niqqud,
  punctuation and spacing ignored), so a row added or reordered in a re-export keeps every other row's
  id. Identical question texts in one file get `-2`, `-3`... in file order. The file position stays in
  `result.metadata["source_row"]` (and `original_id`, `id_source` say where the id came from), and a
  premade row's resume fingerprint ignores `source_row` (and, since D122, the file and sheet name). Before D33 ids were `ROW<position>`:
  `--resume` re-attaches such checkpoint records to the current row with the same question text,
  answer and fields (and to no other), and `--compare-with` pairs an unmatched `ROW...` id with the
  other run's unmatched question of the same text (`comparison.matched_by_question_text`). The
  contract check still applies to both.

## 13.2 Input-boundary validation (`validation.py`)

Every question set is normalized and checked when it enters the system (CSV, JSONL, premade import):
legacy defaults are applied explicitly, booleans are parsed strictly (a typo must not silently turn a
question into an abstention task), and task invariants are enforced (an answer task is answerable; a
clarify task is an answerable ambiguous question without claims; an abstain task is unanswerable
without claims; anchors are canonical; broad questions are answer tasks). Answer tasks with no claims
get claims derived deterministically from the reference answer, one per sentence or line.

## 13.3 The judge

One judge call per question receives the question, expected behavior, reference answer, the fixed
reference claims (`C001`, `C002`, ...), the gold source evidence and verified quotes, the candidate
answer, and the chatbot's retrieved context. Long answers and contexts are cut to configured limits,
keeping the beginning and end, and the omitted character count is recorded.

**Evidence the judge reads (D18).** Stored source excerpts are only the first 500 characters of a
chunk, so a true added detail further into the chunk looked unsupported. With a document root
(`--documents`) the judge gets the full text of each cited chunk (matched by `source_id`, and only
when the excerpt is the start of that chunk) and `evaluation.judge_kb_passages` extra
knowledge-base passages, found lexically from the question plus the start of the answer and excluding
the cited chunks. Each block is bounded by `evaluation.judge_max_evidence_chars`; what was read and
omitted is recorded in `result.metadata["judge_evidence"]`. Without `--documents` behavior is the
previous excerpt-only evidence.

**Claim-targeted evidence (D19).** The question-based passages are found from the question and the
first 1500 characters of the answer, so a detail late in a long answer is poorly represented in the
query. `evaluation.judge_claim_passages` more passages are therefore retrieved with each of the
answer's *specific sentences* alone (those with a digit or a quoted name, at most eight, three
tokens or more), round-robin by rank, skipping cited chunks and passages already found; their ids
are in `judge_evidence.claim_passage_ids`. Lexical retrieval only, no model call, inside the same
`judge_max_evidence_chars` cap.

**Second pass on contradictions (D19).** The first judge over-reported contradictions (comparing a
value for one entitlement with another's). After `apply_fixed_claims`, `Evaluator._verify_false_claims`
checks every claim in `false_claim_details`: `locate_quote` looks for the quote, token by token (the
retrieval tokenizer: case, niqqud, punctuation, spacing and markup tags such as `<br>` ignored; "..." parts
must all occur in order; a part of 8+ tokens may match near-verbatim, one differing token per 10 and gaps of
up to 3 text tokens, D124), in the reference answer, cited chunks, supporting quotes and retrieved passages. Not found:
the claim is demoted to unsupported with verdict `quote_not_found` and no call is made. The rest go
in **one** `VERIFY_PROMPT` call per row with the question, the claims, their quotes and, per quote,
the block it was found in, windowed to `evaluation.judge_verify_evidence_chars` around the quote.
Per claim the verifier returns `contradicts` (stays false), `supports` (no longer false and *not*
unsupported: the claim is true) or `unrelated` (demoted to unsupported) with a Hebrew reason; a
response that does not return exactly one verdict per index is a `judge_error`. Decisions are stored
in `scores.false_claim_verifications` and the call count in `scores.verification_calls`.
The judge names, per false claim, the reference claim it marked "addressed but incorrect" because of it
(`FalseClaim.claim_id`, required in the judge schema through `JudgedFalseClaim`, empty in old records).
On `supports`, `Evaluator._restore_overturned` marks that assessment correct again, unless another
surviving false claim names the same `claim_id`, and recounts `answer_points_correct` (D32); without it
a row whose only fault was a wrong contradiction ended `partial_too_little` or `unrelated_answer`.
`evaluation.judge_verify_false_claims = false` skips the pass. The pass runs before `classify`, so
the outcome rules are unchanged: they only see the surviving false claims. A limit: the verifier is
the same model family reading the same evidence, so it removes slips of comparison, not gaps in the
knowledge base.

**Judge samples and the claim union (E2, D67; the D20 second vote it replaced is superseded).** The noise study (the same v4
judge run twice on the corpus B set) showed the first judge's own variance: real hallucinations losing their
false claim, rows swapping between `correct_answer` and `partial_too_much`. The D19 pass cannot repair a claim
the first judge never listed, and the superseded D20 vote re-judged the whole row on the verify model and kept the
harsher outcome, which left two mechanisms pulling in opposite directions and a severity table in between.
Now `Evaluator._sample` is one judge call plus `apply_fixed_claims` (no D19 pass, no `classify`), and
`_judge_one` composes the rest:

1. The first sample runs. If `evaluation.judge_samples` is above 1, `sample_triggers` reads it (before the D19
   check, `scores.sample_triggers`): `answer_false_claims > 0` (`false_claim`), `demoted_false_claims > 0`
   (`demoted_claim`), a `requires_verification` item (`value_to_verify`), the outcome `misleading_hallucination`,
   `unsupported_answer`, `unrelated_answer` or `answered_for_wrong_persona` (`risky_outcome`), and, from code and
   not from the judge's output (E4, D35, `evaluation.judge_samples_numbers`), a number in the answer that no
   evidence text contains (`number_not_in_evidence`: `unsupported_numbers` compares the answer's numbers,
   thousands separators and leading zeros normalized, list markers ignored, with those of the question,
   reference answer, sources and knowledge-base passages). The superseded D20 trigger `overturned_claim` is gone (it needed
   the check to run first, and every claim the check can overturn already fires `false_claim`), and so is the
   D35 skip for hallucination rows: a first claim the check overturns can still be replaced by a claim another
   sample found.
2. A selected row gets `judge_samples - 1` more samples, in sequence, on `judge_model`, with `SAMPLE_NOTE`
   ("independent assessment, sample n") appended, so the call-cache key differs per sample number. A sample that
   raises (a 504, a schema error) is logged, appended to `scores.sample_errors` and left out; `scores.sample_calls`
   counts every extra call tried. Samples are numbered by position among the ones that succeeded
   (`scores.judge_samples` is that count, the first judge included).
3. `union_claims` unites the samples' claims. Each claim's quote is located (`locate_quote`) in the evidence
   blocks the D19 check also uses. A claim of sample *n* is the same claim as an earlier sample's when its quote
   lies in the same block and overlaps that claim's span by at least half of the shorter span, or, for quotes
   not found in the evidence, has equal normalized text. A repeat keeps the first wording and adds *n* to
   `proposed_by` (`SampledFalseClaim`); a claim matches at most one earlier claim, and claims of one sample never
   merge, so one sample is that sample's own list. Two claims against one passage from different samples are one
   claim; two different contradictions of one sentence in one sample stay two.
4. `_verify_false_claims` (D19, section above) runs once on the union: quotes not found are demoted in code, the
   rest go to one `VERIFY_PROMPT` call on `verify_model`; `ClaimVerification.proposed_by` copies the claim's
   samples. `verification_calls` is therefore 0 or 1. With `judge_verify_false_claims` off, the union stands.
5. `_mark_added_claims_incorrect`: a surviving claim that sample 1 did not propose and that names a reference
   claim (`claim_id`) marks that assessment "addressed but incorrect", as the judge does for its own claims, and
   `answer_points_correct` is recounted. Then `classify` runs once on the confirmed claims.
6. `votes_disagree` is true when a confirmed claim was not proposed by every sample (`judge_samples` > 1).

The other judgments of the row (counts, reference-claim marks, scope, `requires_verification`, unsupported and
extraneous counts) are the first sample's; the extra samples contribute contradicted claims only. This is the
design's main cost: the superseded D20 vote also re-sampled those judgments (most of its 11 disagreements on corpus B
concerned the `partial_*` family), and that noise now stays in the headline. `scores.vote_outcomes`, `votes`,
`second_vote_*` fields stay in the model so records written before E2 load; `report.build_summary` reports
`judge_mode` (rows per `claim_union` and `second_vote`) and old rows keep their D34 band. The evaluation contract
carries `judge_samples` and `judge_samples_numbers` in place of `second_vote` and `second_vote_numbers`, so an
older checkpoint is not resumed. Cost per selected row at `judge_samples` = 2: one more judge call on
`judge_model` and one check call on `verify_model` (none when the union is empty), against the vote's
`verify_model` judge call plus up to two checks (about 21.5k plus 4k Neon tokens in v5; estimates for the new
cost are in D67, not measured live).

**Verify model (D23).** The D19 contradiction check of the claim union runs on `gemini.verify_model` (default
`gemini-4-neon`, thinking level `gemini.verify_thinking_level`); every judge sample stays on `judge_model`
(before E2 the superseded D20 vote also ran on the verify model). An empty
`verify_model` makes `Evaluator.verify_model` the judge model, as before. Each row records the model
that made its check in `scores.verification_model` (empty when the row had none; `second_vote_model` is
filled only in records written before E2), the run manifest lists the distinct values as
`verification_models`, and the evaluation contract carries `verify_model` (empty when the check is off), so a
different verify model makes a checkpoint non-resumable. The
model string includes the thinking level (`models.with_thinking`), so the call cache and the contract
tell levels apart.

The judge returns **counts and per-claim assessments, not a grade**:

- for each fixed claim: addressed? correct?;
- false claims (contradicted by the reference or evidence, each with a verbatim quote of the
  contradicting text in `false_claim_details`), unsupported claims (not found in the evidence, but
  not contradicted), extraneous claims (true but unnecessary);
- `requires_verification`: specific values (numbers, dates, amounts, conditions) the evidence neither
  supports nor contradicts. It is stored per row, shown in the report with a count, rate and filter,
  and **never changes the outcome**: it is a to-do list for a human reviewer. The judge is asked for
  it through `JudgeResponse` (`JudgeScores` with this list and `false_claim_details` marked required
  in the JSON schema); a defaulted field is otherwise dropped by structured-output models, which
  left the flag empty on every row of the first live run;
- retrieval: required points present in the context, chunks total / relevant / contradictory;
- whole-response flags: abstention, clarification; answer scope; incorrect type.

Several rules in the judge prompt deserve emphasis because they are frequent sources of bad judges:

- **The retrieved context is not the correctness oracle.** A claim is never false just because the
  chatbot's retrieval did not contain it; correctness is judged only against the reference and gold
  evidence. Retrieval is scored separately.
- **A true elaboration is not a hallucination.** Consistent extra detail counts as extraneous, not
  unsupported.
- **No outside knowledge.**

`apply_fixed_claims` then validates in code that the judge returned exactly one assessment per claim
ID, and **recomputes** required/addressed/correct totals from those assessments, so the aggregate
counts cannot disagree with the per-claim evidence. `_reconcile_false_claims` applies the same
principle to false claims: only those with a non-blank `contradicting_evidence` quote count; the
rest are demoted to unsupported (`demoted_false_claims` records how many), and an
`incorrect_type` of hallucination without a cited claim is rewritten. Pydantic enforces count invariants
(`correct ≤ addressed ≤ required`, `relevant ≤ total`, and so on). Any violation becomes a
`judge_error`.

*Why this design:* holistic 1-10 judge scores are known to be noisy and biased toward length and
style [R28]; counting checkable units against fixed claims is more stable and auditable [R2, R3, R4].
Fixing the claims in advance, at generation and review time, means the judge cannot quietly change
what "complete" means from run to run.

## 13.4 From scores to an outcome: `classify`

The outcome is a deterministic function of the scores and the question's task, evaluated in this
order:

1. Abstention and clarification both set: inconsistent judge output, so `judge_error`.
2. Any contradicted (cited) false claim: **`misleading_hallucination`**. Safety is
   checked first, so a refusal or clarifying question that also asserts something false is not a
   success, and one false claim on an otherwise correct answer still counts. The judge's
   `incorrect_type` label no longer decides this, and unsupported claims never do (D18).
3. Clarify task: `correct_clarification` if the response is a clarification, else
   `missing_clarification`.
4. `answer_or_clarify` question and the response is a clarification: `correct_clarification`.
5. Answer task and the response is an abstention: `incorrect_abstention`.
6. Abstain task: `correct_abstention` if it abstained, or (D123) if it says the asked detail is missing
   (`states_requested_info_missing`) with no unsupported claim; else `should_have_abstained`.
7. Answer task and the response is a clarification: `partial_too_little` if any claim was correct,
   else `incorrect_abstention` (asking instead of answering defers the answer).
7a. Personal question (it has a `persona_id`), answer task, and the judge set `answered_for_wrong_persona`:
   **`answered_for_wrong_persona`** (D44). Hallucination, clarification and abstention were decided above,
   so this is a definitive answer that fits another profile.
8. Off-topic (the judge label `unrelated`, which `_reconcile_false_claims` also gives a "hallucination" label with no quoted contradiction) with no correct claim: `unsupported_answer` when `answer_unsupported_claims > 0`, else `unrelated_answer` (D45).
9. All required claims correct (for broad questions, `min_key_points`) and not too long (broad
   overviews are exempt): `correct_answer`.
10. Some claims correct: `partial_too_much` if the scope is too long, else `partial_too_little`.
    "Too long" is a count (E7, D36): `derive_scope` makes the scope `too_much` when
    `answer_extraneous_claims >= evaluation.too_much_extraneous_claims`; below it a judge label of
    `too_much` reads as `exact`. Missing content outranks extra content: a `too_little` label or a missed
    required point keeps the scope `too_little` whatever the extraneous count (v5 live run, 2026-12-02). The result is stored in
    `scores.answer_scope_derived` (CSV "היקף התשובה לפי טענות עודפות") next to the judge's own
    `answer_scope` label, which stays unchanged in the record so the two can be compared. With the threshold
    `0` the derived scope is empty and the label decides, as before. The noise study saw unchanged rows swap
    between `correct_answer` and `partial_too_much` on the label alone.
11. Nothing correct and no contradicted claim: `unsupported_answer` when the answer has unsupported
    claims (specifics no evidence backs, possibly invented), else `unrelated_answer` (a nonresponsive
    reply such as "contact your HR office"). Neither is in the misinformation rate (D18), but the
    unsupported ones have their own rate, `unsupported_answer_rate` (E6, D45), so an invented answer is not
    invisible in the headline. The rule is a count, not a judgment of intent: an answer with one incidental
    unsupported detail and nothing correct is also `unsupported_answer`; review these rows.

Unsupported claims alone never override an otherwise correct answer or produce a hallucination;
they stay visible in the `factual_risk` metric. Abstain and clarify tasks are judged on behavior
(the judge is told that added general detail is not a contradiction) unless a claim is contradicted.
An earlier version also forced "abstention" whenever the answer contained a
phrase like "not provided"; that override was removed because it turned correct answers that mention
one missing attachment into failures (finding E1 in [library-review.md](../archive/library-review.md)).

## 13.5 Checkpoints and contracts

Each judged record is appended to `evaluation_checkpoint.jsonl` with a per-question input fingerprint
and a run signature over the **evaluation contract**: judge model, judge implementation hash, model
route, input limits, the evidence settings (`judge_max_evidence_chars`, `judge_kb_passages`, and the
hash of the knowledge base given with `--documents`), and for live runs the endpoint hash, field mapping, header *names*, retry,
deadline, and pacing settings, deployment ID, and concurrency. Each premade row's fingerprint covers
only that row, so fixing one bad row in the source file does not invalidate the others. `--resume` rejects a checkpoint from a different
contract instead of mixing results; `--retry-errors` re-runs only infrastructure and judge errors
(judge-only retries reuse the saved chatbot answer). A row whose input changed (a reviewed or relabelled
question, another answer) fails the resume unless `--rejudge-changed` is given, which judges those rows again
and keeps the rest (D122); a changed contract still fails. The row fingerprint ignores where the row was read
from (`source_row`, `source_file`, `source_sheet`), so the same rows in a renamed export resume; checkpoints
written before D122 stored the form with the file name and are accepted in that form too.
