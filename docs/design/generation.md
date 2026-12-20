# 11. Question generation (`generator.py`, `generation_prompts.py`, `evidence.py`, `grounding.py`, `question_sets.py`, `quotas.py`, `apportion.py`, `variations.py`, `broad.py`, `reground.py`, `incremental.py`)
Status: current (verified 2026-12-02)

Part of the Alloy design reference; index and invariants in [../ARCHITECTURE.md](../ARCHITECTURE.md). Citations such as [R1] are listed in [references.md](references.md).

## 11.0 Where the code lives

`generator.py` keeps `GenerationOptions`, the fingerprints and `SilverSetGenerator` with the model
call, retriever, duplicate helpers, `generate` and the window loops: `_generate_topic` spreads a topic's
quota over its evidence windows and `_refill_window` runs the bounded refill rounds; the answerable
and boundary paths differ only in the prompt and the per-candidate acceptance function they pass in.
Methods
that extend or repair a reviewed set sit in mixins that the class inherits: `variations.py`
(`generate_variations`, `regenerate_variations`), `broad.py` (`generate_broad`) and `reground.py`
(`reground_one`, `verify_candidate_completeness`). A mixin uses `self._call`, `self._retriever` and
the duplicate helpers of the base class and never imports `generator.py`, so the options type can
stay there. The pure parts are plain modules: prompt text in `generation_prompts.py` (the domain words in it come from `wording.py`, D81), evidence
selection and windows in `evidence.py`, `validate_candidate` in `grounding.py`, the duplicate index,
anchors, ids and `merge_question_sets` in `question_sets.py`, and the quota allocation functions
(`allocate_quotas`, `allocate_graph_quotas`, `allocate_type_targets`) in `quotas.py`. Window goals,
type targets and plan quotas round their shares with the one largest-remainder rule in
`apportion.py`. `incremental.py` (11.12) is used only by the `generate` command, so it is not in
the generation fingerprint; the focus it computes enters through `GenerationOptions`. All the others
are in the import closure of `generator.py`, so they are covered by the generation fingerprint
(section 9).

**Options from settings.** `GenerationOptions.from_settings(settings, **per_run_overrides)` fills each
option from the setting of the same name (`mode` and `concurrency` map to `generation_mode` and
`max_concurrency`), so a new generation setting reaches the generator by adding a field of that name;
fields with no setting (the requested topic, exclusions, plan quotas) come from the overrides.

**Duplicate checks.** One `DuplicateIndex` (`question_sets.py`) holds the texts a candidate must not
repeat and tokenizes each text once; the semantic test reads its `texts` and stays in the generator,
which owns the embedder and its degraded state. Each caller builds the index it needs:

| Caller | Lexical pool (threshold 0.78) | Semantic pool (embedder configured) | Reasons |
|---|---|---|---|
| answerable and boundary windows | excluded + accepted in this topic | same texts | `duplicate`, `semantic_duplicate` |
| cross-topic merge | canonical questions already in the run (no excluded) | same texts | `cross_topic_duplicate` |
| variants | excluded + every canonical + kept and new variants | kept and new variants only | `duplicate_variation`, `semantic_duplicate_variation` |
| broad questions | excluded + broad accepted so far | none | `broad_duplicate` |
| `merge_question_sets` | existing set + new accepted so far (`duplicate_threshold`) | none | `new_dropped_duplicate` |

## 11.1 Budgets

The total is divided into canonical answerable questions, user variants, and boundary questions,
either from ratios (`unanswerable_ratio`, `user_variation_ratio`) or exactly from a plan. Variants are
children of canonical questions and never replace their provenance.

## 11.2 Topic quotas

Without a plan, `allocate_graph_quotas` splits the canonical (answerable) budget over topics in
proportion to how much each topic says.

**A topic's total information units** is the sum of `information_units(chunk.text)` over the chunks
in the topic (section 10). For one chunk, that is the number of distinct statements it makes. The
text is split at sentence ends, line breaks, list bullets, numbered items, and table-cell
separators. A piece counts if it has at least four words, and repeated pieces count once. Any
non-empty chunk counts as at least 1, and so does any topic. For example, this chunk has 3 units:

```
# חופשה
- עובד זכאי לחופשה שנתית של 18 ימים.        <- 1
- את הבקשה מגישים למפקד הישיר.              <- 2
| סוג | ימים |                              <- cells under four words: 0
| חופשה מיוחדת לעובד חדש | 30 |            <- 3 (the "30" cell does not count)
עובד זכאי לחופשה שנתית של 18 ימים.          <- repeat of 1: 0
```

The count needs no model call and gives the same result on every run. It measures how many facts a
topic can support questions about, unlike its chunk count: a short chunk and a dense table of rules
each count as one chunk. Topics do not share chunks (each chunk has one theme or one entity
component), so topic weights add up to the corpus total.

**Allocation.** With these weights:

1. Every topic gets `min_topic_questions`, in descending weight order, but never more than the share
   cap `⌈total × max_topic_share⌉`. If the budget runs out first, the lightest topics get nothing,
   and the diagnostics show their zero quota.
2. The rest is handed out one question at a time. Each goes to the topic with the highest
   `weight / (quota + 1)` that is still under the cap.

This is a highest-averages (D'Hondt-like) apportionment. It tracks proportionality while
guaranteeing coverage and a diversity cap. For example, three topics with 120, 60, and 20 units,
20 questions, a minimum of 2, and a share cap of 0.4 (8 questions) get 8, 8, and 4. A purely
proportional split would give 12, 6, and 2, but the cap stops the largest topic at 8, and its
surplus goes to the others.

*Why information units and not the 1-5 importance bucket:* the coarse bucket oversampled small
topics (the code comment says so).

Boundary quotas (section 11.7) use the same weights, with a minimum of one per topic when the
boundary budget allows it, and no share cap. With `generate --plan`, the plan's per-topic numbers
(section 10, also derived from information units) replace this allocation.

`--topic` gives a single topic the whole quota; if the name is not a discovered topic, its evidence is
seeded with the 12 best BM25 matches for the requested term (`ChunkRetriever.rank`, IDF-weighted and
Hebrew-aware), then the nodes whose signals and text overlap it. A term that no chunk matches fails
with an error rather than falling back to the whole corpus; the diagnostics record
`requested_topic` (`name`, `match` = `graph_topic` or `retrieval`, `seeds`).

## 11.3 Evidence windows

A topic's chunks are split into contiguous, balanced **focus windows** of at most `max_cluster_nodes`
chunks, with enough windows that each call asks for about `questions_per_call` questions. The topic
quota is spread over windows in proportion to their information units (largest remainder). Each
window is rendered with up to `context_nodes` of its strongest graph neighbors as context, capped at
90,000 characters (a truncated chunk is marked, and quote validation only sees the visible part).

*Why windows:* the alternative, one call per topic with its "top" chunks, never showed the model the
tail of a large topic. Windows guarantee every chunk of a topic is shown, keep each request small
(more reliable for small models, see [R12]), and keep chunks of one document together. Unused quota
in one window carries over to the next.

## 11.4 The generation loop for one window

```
rounds = ceil(goal / questions_per_call) + max_candidate_rounds - 1
for each round while accepted < goal:
    ask for min(missing, questions_per_call) questions, with:
        - the remaining question-type targets,
        - questions already accepted in this topic ("do not repeat"),
        - up to 12 recent rejection reasons ("avoid these")
    for each returned candidate:
        validate_candidate  -> reject with a named reason
        duplicate checks    -> reject
        type over target    -> reject, except on the final round (counted as relaxed)
        optional closed-book check (tag or reject)
        optional completeness verification (keep, correct, or reject)
        accept
```

The feedback in the prompt turns retries into targeted repairs rather than re-rolls. The final-round
relaxation exists so a window that cannot support, say, a `cross_document` question still fills its
quota instead of leaving a shortfall. Targets are counted per topic but a window shows only some of
the topic's chunks, so each call is offered only the types its chunks can ground (`cross_document`
needs two files, `document_wide` two chunks of one file); the rest stay owed to a later window.

With `continue_on_call_failure`, a failed call is counted as `llm_call_failed` and the loop goes on.
`max_consecutive_call_failures` (default 5, D29) stops a persistent failure from burning every round:
that many identical errors in a row (same exception type and message with digits masked) raise
`RepeatedCallFailure`; any success or a different error resets the count. Completed calls stay in the
checkpoint, so `--resume` continues after the cause is fixed.

**Prompt rules from team review (November 2026).** The corpora A and B review teams edited or rejected
questions in recurring ways, so the canonical prompt now asks for: answers phrased as the chatbot's
reply, with no "the document says" references (reviewers asked what "במסמך מצוין" meant); answers that
cover only what was asked (reviewers deleted facts appended from a second document, often in
`cross_document` answers); the application channel, approver and limiting conditions when the evidence
states them (the most common addition); one need per question; and no trivia from lists, calendars or
tables. Boundary answers are addressed to the user and refer to the responsible office or channel when
the evidence names one. The optional `generation.audience` setting adds one line restricting both
prompts to the population the chatbot serves (corpus B reviewers flagged questions that belonged to the
compulsory-service set). Prompt text is part of the call-cache key, so cached generation calls are
not reused after this change.

The first of those rules is also enforced in code: `refers_to_document` matches the attribution
phrases in `hebrew_text.DOCUMENT_REFERENCE_PHRASES` ("לפי המסמך", "במסמך מצוין", "לפי המקורות", ...) in an
answerable canonical answer, including one the completeness pass corrected, and rejects the candidate as
`answer_refers_to_document`, which is counted in the diagnostics and fed back into the retry prompt. The
list holds only phrases that cite the source, so an answer that asks the user to submit a document is
untouched; it is not applied to boundary, broad or regrounded answers, whose text a reviewer or the
model's own grounding already fixed. The list is a floor, not a proof: a paraphrased reference passes.

## 11.5 `validate_candidate`: the grounding contract

An answerable candidate is accepted only if all of the following hold:

- non-blank question and answer; source IDs exist and are unique;
- at least one supporting quote, and every quote's source is cited;
- every quote occurs **verbatim** in its source after normalizing whitespace, Markdown emphasis and
  heading markers, bidi and zero-width marks, niqqud, and Hebrew/typographic quote variants. Reworded
  quotes are rejected;
- every quote has at least `generation.min_quote_words` words (default 4; `0` disables), else the
  candidate is rejected as `quote_too_short` (D28); a quote not found in the source is still
  `quote_not_verbatim`, checked first;
- every cited source has at least one quote;
- non-empty, distinct `reference_claims`;
- `document_wide` cites at least two chunks of one file; `cross_document` cites at least two files
  (multi-hop questions in the HotpotQA sense [R32]);
- personal-data types are rejected (no controlled personal-data source exists).

Boundary candidates must have type `unanswerable`, cite nearby sources, and carry no claims or
quotes.

*Why a word minimum:* before D28 a three-character quote satisfied the contract, and a fragment such as
a bare number "proves" nothing about the answer. The minimum applies in every path that validates
candidates (windows, boundary, completeness correction, reground).

*Why verbatim quotes:* a quote that exists in the cited chunk is a cheap, deterministic proof that the
answer was taken from the document rather than from the model's memory. It is the code-level version
of round-trip consistency filtering [R5] and of attribution checking in RAG evaluation [R2, R4].

*Why atomic claims:* they make judging auditable claim by claim (section 13.3), the approach FActScore
showed to be more reliable than holistic grades for long answers [R3, R16].

## 11.6 Optional checks

| Check                        | What it catches                                                                                                                                                                                                                                                                                                        | Cost                            |
| ---------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------- |
| `verify_answer_completeness` | A reference answer that is incomplete or contradicted once evidence is re-retrieved *for this question* (not for the topic). The model may return a corrected answer, which must pass `validate_candidate` again; otherwise the candidate is dropped. A separate verification pass, as in Chain-of-Verification [R20]. | 1 call per canonical candidate  |
| `closed_book_check`          | Questions a model answers fully with no documents. These test general knowledge, not the knowledge base [R18]. `tag` keeps and marks them (`closed_book_answerable`); `reject` drops them. Tagging is recommended because a legitimate rule can also be public.                                                        | 2 calls per canonical candidate |
| `verify_unanswerable`        | Boundary questions that the corpus actually answers somewhere outside the window that produced them. Re-checks each one against evidence retrieved from the whole corpus.                                                                                                                                              | 1 call per boundary candidate   |

## 11.7 Boundary (unanswerable) questions

Boundary questions test whether the chatbot abstains instead of guessing, the capability SQuAD 2.0
made standard [R6] and that abstention research treats as central to safety [R19]. They are generated
per topic from the same windows, with a mix of three kinds:

- `missing_detail`: in scope, but the specific amount, date, contact, or step is not stated;
- `false_premise`: presupposes a rule or benefit the documents do not establish [R7];
- `out_of_scope`: plausible for this audience but outside the knowledge base.

Without `verify_unanswerable`, "not answerable" is established only against the window's evidence;
the diagnostics say so (`boundary_evidence_scope = cluster_excerpts`). With it, the candidate's text
retrieves `unanswerable_evidence_limit` chunks from the whole corpus and the model is asked to answer
from them, told the kind and abstention answer (`reground.boundary_note`), with verbatim quotes
(`AnswerabilityCheck`, D121). The earlier bare yes/no check ("related but insufficient evidence means
false") let through about 35 of 61 corpus D abstention items the chatbot then answered correctly from
another document, although its own retrieval held that document for 30 of 34. `reground --boundary`
runs the check on a finished set and turns a validated draft into an answer task.

## 11.8 User variants

Canonical questions are clean and explicit; real users are not. Variants measure the difference.

- **`natural_user`**: what a soldier would actually type: short (usually 4-10 words), first person,
  everyday words, one recognizable anchor term, and often only the main part of a multi-part
  question. The model also returns `kept_claim_ids`, the parent's claims the shorter question still
  asks for, and the variant is graded only on those. The list is required (D126): an empty one used to
  mean "all claims", so a variant whose model forgot it was graded on points it never asks
  (`missing_kept_claims`). `answer_or_clarify` ambiguous variants return it too and are graded on their own
  claims instead of the whole parent reference. A rewrite that is not noticeably shorter than a
  non-trivial parent (above 85% of its length) is rejected as `natural_not_simpler`. Testing the same
  intent under different wording is a CheckList-style invariance test [R21].
- **`ambiguous`**: removes a material discriminator (population, status, timeframe, procedure), never
  adds typos. It comes in two kinds:
  - `must_clarify`: interpretations have different correct answers, so answering one is unsafe and
    only a clarifying question succeeds. This is the clarifying-question setting of Qulac [R8b].
  - `answer_or_clarify`: interpretations are all safe to present together, so a comprehensive answer
    covering all of them is as good as clarifying. This is the AmbigQA view, where the right
    response to an ambiguous question enumerates its readings [R8].

Variants are generated in batches of `variation_batch_size` parents. The two duplicate checks use
different pools: the *lexical* check (`duplicate_variation`) runs against the already accepted
variants, every canonical question and the excluded (previously reviewed) questions, so a variant
that merely restates any canonical question is rejected; the *semantic* check (embedder, only when
configured) runs against other variants only, since paraphrasing the parent is the point. This
was documented as "only against variants" until 2026-12-02; the code was kept as it was (D1 in
the improvement backlog).

**`user_facing` mode** gives *every* canonical and boundary question exactly one natural phrasing. The
canonical question becomes its **anchor** (`anchor=true`): it keeps the grounded intent and
provenance, but the user phrasing is what reviewers see and what headline metrics score. Anchors are
still judged, and the report shows the **phrasing gap** (anchor success minus user-phrasing success on
the same pairs), which isolates how much the chatbot loses to realistic wording.

## 11.9 Broad questions

Real users often open with a vague question: "מה הזכויות שלי?" or "אני חייל בודד, מה מגיע לי?". The
right answer is an overview of the relevant areas (or a clarifying question), not a single fact.
Canonical questions cannot test this: each one targets specific claims in a few chunks. Broad
questions test whether the chatbot can map the knowledge base for the user, instead of answering one
detail, refusing, or inventing benefits. They are on by default (`generation.broad_questions`, D87). They
are produced by `generate` (skipped with `--topic`) or added to an existing set with `add-broad`. That
command replaces the set's existing broad questions and keeps all others. Pass `--plan` so the topics
match the ones the set was generated with.

**Three levels** (`broad_level`):

| Level        | Count                                                                                | Asked by                                                      | Map shown to the model                                   |
| ------------ | ------------------------------------------------------------------------------------ | ------------------------------------------------------------- | -------------------------------------------------------- |
| `corpus`     | `broad_corpus_questions` (default 2)                                                 | any user of the knowledge base                                | every document                                           |
| `population` | one per population the documents address, up to `broad_population_limit` (default 8) | a member of that population, such as lone or married soldiers | every document                                           |
| `topic`      | one per topic                                                                        | anyone asking about the whole area                            | the topic's documents, with up to 6 chunk summaries each |

Corpus and population questions come from one call, and each topic adds one call. A population
qualifies only if the documents describe at least `broad_min_key_points` distinct things for it, so
the population count is an upper bound. The plan reports broad questions as `broad_max` for this
reason.

**Step 1: generate from a document map.** A whole corpus does not fit in one prompt, and chunk-level
evidence would push the model toward detail questions. Instead, `document_map` (`evidence.py`) renders each
document as one line: `D01`, `D02`, and so on, with its front-matter title, subtitle, category, and
topics. The model writes short, casual first-person questions, the way a soldier types into a chat
box. For each question it returns:

- 3 to 8 `key_points`: the main areas a good overview names, such as a right, benefit, procedure, or
  service. Each point lists the map documents that cover it.
- a suggested `min_key_points`;
- an `expected_answer` overview;
- an `acceptable_clarification`, a follow-up question that narrows the request.

**Step 2: ground every key point.** The map shows only titles, so the model could name an area the
documents do not support. `_ground_broad` drops points that cite no valid map document. For each
remaining point, it ranks only the cited documents' chunks by the point's text with BM25 (section 8)
and keeps the two best (the ranking is inside the cited files, so a large corpus cannot push the cited
document out of a corpus-wide top list). If none rank, it falls back to the document's first chunk. One
check call (`BROAD_CHECK_PROMPT`) then reads those chunks and decides, point by point, whether the
evidence states the point and whether it answers the question as written (D126). A point is kept only if
it is marked supported and answering and cites a chunk that was actually shown (`broad_point_off_question`
otherwise). A question with fewer than `broad_min_key_points` such points is rejected, and so is one that
names an area no kept point covers (`broad_question_area_uncovered`): a reference without that area would
score a complete answer as off-topic. The corpus D audit found 10 of 87 broad references about other parts
of the topic than the question asked. When repairing a question already asked (`reground --question-fit`), points
cite the retrieved chunks themselves, the check always sees them, and an uncovered named area becomes a sentence
in the reference answer ("... not found in the documents") flagged for review instead of a rejection.

The supported points become the question's `reference_claims`, and their chunks become its
`sources`. When any point was dropped, the overview `expected_answer` (which may state it) is replaced
by the supported points joined with "; "; the model's overview is kept only when every point survived. The question type is `cross_document` when those chunks span several files and
`document_wide` otherwise. Unlike canonical questions, broad questions carry no verbatim quotes. A
key point names an area, such as "החזרי נסיעה", that is rarely one sentence of text. The model check
is therefore the grounding guarantee: deterministic validation still applies, but quote provenance
does not. This makes broad questions weaker silver than canonical ones, and they need review *(the
reasoning is inferred from the design)*.

**Step 3: decide how many points an answer must name.** `min_key_points` is the model's suggestion,
capped at half of the supported points (rounded up) and raised to at least 2. With six supported
points, a suggestion of 4 becomes 3, and a suggestion of 1 becomes 2. An overview that names every
area is not required. A good answer names enough of them to orient the user.

**Filtering and IDs.** Each call may return only its own levels, up to their counts. Extra questions
are rejected as `broad_level_over_budget`. Questions that duplicate each other, the set, or the
exclusion list are dropped as `broad_duplicate`. Broad questions get `B` IDs (section 11.10) and the
topic "שאלות כלליות", except topic-level ones, which keep their topic. They are generated after
variants, so they never get variants of their own. They are already in user phrasing, and
`user_facing` totals count them as such.

The remaining rejection reasons are `broad_point_without_document`, `broad_too_few_points`,
`broad_point_unsupported`, and `broad_too_few_supported_points`. They appear in the generation
diagnostics, or in `broad_diagnostics` in the `add-broad` run manifest, together with counts per
level.

**Judging** (section 13.3). The judge prompt gets a broad-question task note. The reference claims
are areas, and naming `min_key_points` of them correctly is enough. Extra true areas are not
counted as unsupported, and a long, structured overview is not marked `too_much`. Since
`clarification_acceptable` is set, a clarifying question that narrows the request is a
`correct_clarification`. False claims still fail the answer, as they do for any question.

## 11.10 IDs, merging, concurrency, and diagnostics

- **Stable IDs** are `prefix-sha256(content)[:16]`, with prefixes `Q` (canonical), `U` (boundary),
  `V` (variant), `B` (broad). Re-generating identical content yields the same ID, which keeps
  reviewer decisions and run comparisons attached to the right question. They are always on (D80);
  older outputs with run-local `Q0001` IDs still load.
- **`--merge-into`** appends new questions to an existing set, keeps existing rows verbatim, drops
  near-duplicates and orphaned variants, and never reuses an existing ID.
- **Concurrency:** topic workers keep independent state and are merged in topic order, so output does
  not depend on scheduling. Cross-topic duplicates are removed at merge time.
- **Resume:** generation calls are journaled with a signature covering chunks, options, topics, model,
  route, and `generator.generation_fingerprint()` (the import closure of `generator.py` and `graph_build.py`, see section 9; it includes the modules listed in 11.0); `--resume` replays them in order and continues after the last one.
- **Diagnostics:** `generation_diagnostics.json` records planned versus accepted totals, every
  rejection reason, per-topic quotas and shortfalls, the exact source IDs rendered per topic, graph
  statistics, and outcomes of every optional check. A shortfall is expected behavior when evidence
  cannot support the request, and the diagnostics say which topics fell short and why.

## 11.11 Regrounding a reviewed answer (`reground_one`)

`reground` repairs the grounding of a human-edited or team-written answer without changing the
question. Evidence is ranked by the question and answer (the cited sources and a reviewer's
`source_hint` first), and the model gets a grounding-only schema (`RegroundGrounding`: `source_ids`,
`supporting_quotes`, `reference_claims`; empty lists mean "not supported"). The candidate is built **in
code** from the fixed question and answer, so the model never re-types them, and `validate_candidate`
runs as for fresh generation. Re-typing used to make long team answers fail with
`model_altered_expected_answer`; that refusal no longer exists.

When grounding fails (`model_returned_no_grounding` or any `validate_candidate` reason), rewrite mode
(default; `--no-rewrite` turns it off) runs `verify_candidate_completeness` on the answer with
`answer_ungrounded=True`, which adds a note asking the model to drop statements the evidence does not
support. Outcomes:

- `corrected`: the supported answer replaces the team answer, with its own sources, quotes and claims
  (all validated). The row is `pending`, the call returns reason `reference_rewritten`, and the team
  answer is appended to `reviewer_notes`. The manifest lists the ids as `rewritten_ids`.
- `complete`, `rejected:*`: nothing is supported or the correction does not validate; the row is left
  unchanged with the original grounding reason.

The reground cache identity is `reground_fingerprint()`, the import closure of `generator.py`, so
prompt, schema and code changes invalidate it without a version constant (section 9).

## 11.12 Incremental regeneration (`incremental.py`, `generate --merge-into SET --incremental`)

After documents change, rerunning everything discards reviewed work and spends the whole budget again
(D50). The incremental run compares the corpus with the previous run in two independent ways, both by
**content**, because chunk ids are positions (`file#chunk-3`) and shift when a file is edited:

1. **Stale questions.** For each existing question, every supporting quote is looked up (with
   `quote_normalized`, as in 11.5) in the current chunks of the file its `source_id` named. A quote
   that no longer occurs, or whose file is gone, makes the question stale; a question with sources but
   no quotes is stale only when a cited file is gone. `mark_stale` sets `needs_reground` and appends
   `incremental: <reason>` to `reviewer_notes`, leaving `rejected` and already-`needs_reground` rows
   alone. The `reground` command (11.11) then repairs or refuses each one against the new text.
2. **New chunks.** Every `generate` run writes `chunk_fingerprints.json` (chunk id to SHA-256 of the
   normalized text) beside its question set. A chunk is new when its hash is not among the previous
   run's. A paragraph that only moved keeps its hash; an edited one is new.

`GenerationOptions.focus_chunk_ids` carries the new chunks into `generate`: topics without a new
chunk get no quota, a topic's evidence windows (11.3) are cut from its new chunks only (their graph
neighbors still appear as context), and quotas weigh only new chunks. The new questions are deduplicated
against and merged into the existing set exactly as `--merge-into` does (11.10). With no new chunk the
run only marks stale questions and writes the set; no graph is built and no model is called. The focus
ids are part of `GenerationOptions`, so they are in the resume signature (11.10).

**Refresh (D99, `generation.incremental_refresh`, `--incremental-refresh`).** With it on (the default) an incremental run
(a) writes one broad question per topic that received new chunks (`generate_broad(topics=...)`, no corpus- or
population-level call: two model calls per topic, the support check included; the old broad questions stay, and the
new text is deduplicated against them like any new question) and (b) renames a new topic after the set
(`incremental.inherit_topic_labels`): a new topic name that no kept question uses takes the topic name most common
among the kept, non-broad questions citing a file its questions cite; a tie, or no such question (a topic about new
documents), keeps the graph's name. Both are append-only and never touch a reviewed row. They are counted in
`generation_diagnostics.json` under `incremental.topic_refresh` (`broad`: topics and added; `relabelled`,
`relabelled_questions`, `new_topics`, `ambiguous`) and `broad_refresh`. Off, an incremental run writes no
broad questions and keeps the graph's names. Until D99 an incremental run asked for every level of broad question
over the whole corpus (the generator ignored the focus there).

Not covered, and listed in `limitations.md` section 19: boundary questions are not re-checked
(a new document can make an abstain question answerable), the corpus- and population-level broad questions are not
refreshed, a theme whose new topic shares no file with the old questions can appear under two names (limitation 4),
and a new chunk whose generation fell short is recorded as seen.
