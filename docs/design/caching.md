# 9. Caching, identity, and invalidation (`cache.py`, `contracts.py`)
Status: current (verified 2026-12-02)

Part of the Alloy design reference; index and invariants in [../ARCHITECTURE.md](../ARCHITECTURE.md).

## 9.1 What is cached, and by what key

| Kind                                            | Granularity      | Key includes                                                                                                                                                                                                      |
| ----------------------------------------------- | ---------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `chunks`                                        | corpus           | Every supported file's relative path and SHA-256, chunk size and overlap, code fingerprint of the import closure of `documents.py` and `pdf_markdown.py` (PDFs are read through the converter), cache schema.                           |
| `node_signals`                                  | **per document** | That document's chunk IDs and text, signals fingerprint (the extraction prompt with `wording.entity_hint` written in + schema + truncation bound, D81), model, model route, batch size, theme signature (tagging pass), hash of the document's base signals (tagging pass). |
| `theme_vocabulary`                              | corpus           | All chunk IDs and text, vocabulary fingerprint, model, route, ceiling. Empty vocabularies (the failure fallback) are not cached.                                                                                  |
| `graph`                                         | corpus           | Chunks, every chunk's signals, edge and clustering parameters (including `max_hub_share`), topic mode, model, route, code fingerprint of the import closure of `graph_build.py` and `graph.py`.                                                                       |
| `question_topics`, `insights`, `prompt_package` | per workflow     | Their inputs, model, route, and the code fingerprint of the implementing module's import closure.                                                                                                                                       |
| `profile_rules`                                 | **per chunk**    | The chunk's ID and text, profile-schema fingerprint, rule-prompt hash (which includes the schema's condition fields), model, model route, transport. Raw candidates are cached; validation reruns on every read (the population of D116 is part of the schema fingerprint and of the prompt; the redraft call of D117 is cached by its rendered prompt in the seeded call cache, not under this key). The prompt hash covers the `otherwise`, `otherwise_reason`, `exclusive`, `unexpressed_conditions` (D54) and quote instructions, so changing them invalidates cached rules (D24); the personal-question draft call is cached by its rendered prompt and schema (`clarify_decision`, D55, its wording D110; the exclusive side's requirement sentence, D113; the copy check of D110 runs after the call; the "does not apply" instruction of D61 is in the prompt, and the persona-specific reason is built after the call), so changing either re-drafts every rule (a redraft for absent context, D106, is the same prompt plus a note and is cached by that text; the basic question of a yes/no flag has its own prompt, D105; the operator words, `unit` and the twin-rule skip of D103 to D105 are built after the call and need no key); the quote check, the `otherwise` implies exclusive rule and the duplicate merge (D52, D56, D62, D77, D84: including the second pass, the table and same-file paths and the different-population guard) run on read and need no key. Schema aliases, field `description`s, `user_label`s (D64), `absent_means` (D66), `covered_by` and constraints are part of the schema fingerprint (`positive_aliases`, D71, is not: only the quote check reads it, so editing it re-extracts nothing; nor is `value_labels`, D78, which only names enum values in question text and the drafting prompt's condition line, so a labelled enum's drafts are redrafted but no rule is re-extracted) (and the prompt lists the aliases and descriptions; the "express before you give up" instruction, the document-population instruction of `unexpressed_conditions` (D107, D108; the file-name context of the quote check, D108, runs on read), the `as_of` value and the `any_of` alternatives, D59, D60 and D63, are in the prompt hash and the candidate schema; the duplicate merge of numeric bands across files, D62, runs on read), so editing them invalidates cached rules and persona-dependent question calls; `personas.PERSONA_VERSION` (4 since the date constraints and repeated passes of D76; 3 since the `min_age` constraint) is part of the persona identity. Failed calls are not cached. |
| `llm_calls`                                     | per call         | Model (with its thinking level: the string is `gemini-4-hydrogen#thinking=low`, see `models.with_thinking`, so a changed level or a different verify model never reuses a call), schema, prompt, required fields; file name carries route, seed, call contract. The judge prompt carries the evidence and knowledge-base passages, so changing `--documents` or the evidence settings never reuses a judge call. The second-pass contradiction check (D19) is its own `llm_calls` entry: its prompt carries the question, claims, quotes and the quoted passage, so a changed claim, evidence or verify prompt never reuses it. The evaluation contract adds `verify_false_claims`, `verify_evidence_chars` and `claim_passages`, and `judge_implementation` hashes the import closure of `evaluator.py` (it includes `graph.py`, whose tokenizer the quote matcher uses, and `retrieval.py` with `documents.py`). The targeted second vote (superseded D20) is a further judge call whose prompt ends with a vote-index note, so its `llm_calls` key never equals the first vote's and a re-run replays both; the contract also carries `second_vote`, `second_vote_numbers` (D35) and `too_much_extraneous_claims` (D36). |
| `embeddings`                                    | per text         | Text hash; file name carries model, dimensions, route.                                                                                                                                                            |

The model route (`contracts.cache_identity`) is transport, endpoint hash, structured-call contract
version, and seed.

**Thinking levels and the verify model (D22, D23).** Every cache key and fingerprint in this file that
names a "model" receives the model string the CLI passes, and for the generation and judge roles that
string is `settings.generation_target` / `settings.judge_target`: the model id plus
`#thinking=<level>` when a level is set. So the per-chunk, per-document, graph, topic, insight and
prompt-package keys, the generation checkpoint signature and the `llm_calls` key all change with the
level, without a separate field. The evaluation contract carries `judge_model` the same way, plus
`verify_model` (the model for the D19 check of the claim union; empty when it is off), `judge_samples` and `judge_samples_numbers` (E2, D67).
Transports strip the marker before the request (`models.split_thinking`).

## 9.2 Why the keys look like this

- **Content hashes, not timestamps.** File modification times are not trusted; only content and
  settings determine reuse.
- **Fingerprint prompts and schemas, not whole modules,** for the expensive stage (signal extraction).
  Editing a log line in `llm.py` must not force re-extracting every document. An earlier version
  hashed whole modules and did exactly that; commit `0c23fd0` narrowed it.
- **Code fingerprints ignore comments and docstrings.** Where deterministic code shapes the output
  (chunking, graph building, judging, insights, prompt packages), keys use
  `contracts.closure_fingerprint(<entry modules>)`: a hash of the syntax tree, without docstrings or
  positions, of every module in the static import closure of the entry modules. Behavior and prompt
  text change the key; comments, docstrings, and formatting do not. The syntax tree format belongs
  to the Python minor version, so these entries are not shared across Python versions.
- **The file set comes from the imports, not from a hand-written list.** `contracts.import_closure`
  parses each module with `ast` (function-level imports included), follows package-internal imports
  transitively and returns the files in sorted order, so a callee added later is covered
  automatically. It does not enter `contracts.NON_RESULT_MODULES`, which cannot change what a stage
  computes: `llm.py` and `llm_providers.py` (the call mechanics are versioned by
  `STRUCTURED_CALL_CONTRACT`), `config.py` (setting values are in every key), `progress.py`,
  `logging_utils.py`, `artifacts.py` (display and file writing), `adapters.py` (the judged answer is
  in the judge's prompt), `contracts.py` itself and `cli.py` (nothing imports it). Adding a module
  to that set is a decision: it stops edits there from invalidating caches. `tests/test_contracts.py`
  checks that every stage fingerprint covers exactly the closure of its entry modules and that no
  module hashes files by name outside `contracts.py`.
- **Adopting the closure invalidated existing caches once** (reground, judge, insights, topics,
  graph, chunks, prompt packages and generation resume signatures all changed value): accepted,
  because the old lists were incomplete. A wider closure also means an edit to any module a stage
  imports (for example `models.py`) re-keys that stage; that is intended.
- **The 2026-12 refactors changed generation resume signatures once** (new modules in the closure of
  `generator.py`, and the removed dead option `generation.batch_chunks`, which was part of the
  hashed options). A generation checkpoint written before then does not resume; the setting is
  no longer accepted in `config.toml` (an unknown key fails the load, D79).
- **Per-document signals make rebuilds incremental.** Adding or editing one document re-extracts
  only that document. The graph itself is cheap to rebuild from cached signals (deterministic edges
  plus one labeling call). A graph whose labeling failed or came back partial is returned for the
  run but not stored (`IncompleteGraph`, event `incomplete_not_cached`), like partial node signals.
- **Theme tagging is keyed on the base signals,** so a re-extracted document is re-tagged.

## 9.3 Pruning

Content-addressed entries are never overwritten, so changed inputs leave orphans. After each command
the cache is swept: for every kind the command *used*, entries whose keys were not looked up in this
run are deleted. Kinds the command never touched are left alone, because the run cannot know their
live set. `--keep-stale-cache` disables the sweep. The call and embedding stores are append-only JSONL
files and are not pruned.

## 9.4 Safety rules

The cache directory must be outside `--documents` (otherwise cache JSON would be read as corpus input),
and it contains extracted document text, so it must be protected like the corpus. Corrupt or
schema-mismatched entries are logged and recomputed.
