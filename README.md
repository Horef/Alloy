# Chatbot Evaluation Module

This standalone Python module builds and runs evaluation sets for internal knowledge chatbots and
helps managers bootstrap chatbot instructions. It supports these workflows:

0. `convert-pdf`: turn PDFs into Markdown for the knowledge base, offline or with a low-cost Gemini model.
0a. `add-documents`: add new PDF or Markdown files to a running corpus: copy, convert, generate questions for the new chunks only, and export them for review.
1. `generate`: create a representative, evidence-backed silver question set from local documents.
2. `review-export` / `review-merge`: export a small, human-readable review file and merge the
   reviewer's edits back onto the full technical set without losing provenance.
3. `reground`: regenerate the grounding (sources, quotes, reference claims) for questions whose text
   a reviewer edited, so their evidence matches the new wording.
3a. `revary`: regenerate only the derived user variations (natural-user and ambiguous) on an existing
   silver set, keeping the reviewed canonical and boundary questions untouched.
4. `evaluate`: send reviewed questions to a JSON-over-HTTP chatbot and judge its answers.
5. `evaluate-file`: judge questions and chatbot answers saved previously in Excel, CSV, or JSONL.
6. `generate-prompt`: derive a reviewable Hebrew system prompt and safety checklist from documents.
7. `report`: regenerate a report from completed results, optionally compared with a previous run.
8. `profile-check` / `personas` / `generate-personal`: validate the profile schema, write synthetic personas, and generate personalized questions from document rules (in progress: evaluation of them is not built yet).
9. `calibration-export` / `calibration-merge`: sample a finished evaluation for two human reviewers and measure how far the judge agrees with them.

Gemini provides structured question generation, answer judging, optional topic inference, and
optional cross-result insights. The module does not require the existing chatbot fleet; integration
is isolated behind a small chatbot adapter boundary.

Generated questions are called *silver* because they are grounded and automatically validated, but
they are not final ground truth until a domain expert reviews them.

## Architecture and data flow

Since v1.0, question generation is built on a **corpus knowledge graph**. Chunks become graph nodes
enriched with extracted signals (entities, keyphrases, a one-line summary); deterministic typed
edges connect nodes that share entities, overlap on keyphrases, or sit adjacently in the same
document. Topics are derived from graph structure (clusters of related nodes) rather than lexical
overlap with a topic label, and the evidence for each question is a connected *cluster* of nodes, so
facts spread across chunks are presented together. This raises the recall and completeness of the
generated reference answers. Topic prevalence still drives quotas: a cluster's corpus coverage sets
its importance, preserving the original generation philosophy.

An optional **theme layer** (`generation.topic_mode = "theme"`) sits above the entity graph: one
corpus-level call derives a small controlled vocabulary of broad themes, each chunk is tagged with a
single theme from it, and topics are then grouped by theme rather than by entity overlap. This makes
a subject spread thinly across many documents (the motivating example was pay/שכר) cohere into its
own topic instead of scattering, so topic coverage self-organizes and a reviewer only has to create
and read. Themes are kept as a separate layer and never create graph edges, so theme mode cannot
cause the entity hairball. Theme mode is the default (`entity` remains available as an opt-out); see
`docs/archive/theme-layer-ab-results.md` for the corpus A/B validation behind that choice.

```text
local documents -> chunks -> node signals (entities/keyphrases/summary, extracted per document)
                -> knowledge graph (typed edges) -> prevalence-weighted topic clusters -> quotas
                -> typed Q&A generation from cluster evidence -> validation/deduplication
                -> optional answer-completeness verification
                -> canonical questions -> natural/ambiguous user variations
                -> reviewable silver CSV/JSONL -> human approval
                                                   |
                         +-------------------------+
                         v
               live chatbot or premade Q&A file
                         |
                         v
                 Gemini claim-level judge
                         |
                         v
          details CSV/JSONL + summary JSON + Hebrew HTML
                         |
                         +-> optional topic inference, insights, and previous-run comparison

local documents -> chunks -> knowledge graph topics -> prompt blueprint
                + current prompt + prior evaluation evidence
                -> revised Hebrew system prompt + structured manager review package
```

The components are independent: generation needs documents and Gemini but no chatbot; evaluation
consumes reviewed questions and either a chatbot adapter or a premade results file.

For a component-by-component walkthrough with design rationale and research references, see
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (invariants and index) and the per-component files in
[docs/design/](docs/design/overview.md).

## Calling a stage from code or a website

Every workflow below is also a function, so a service that is not the command line can call it (D91; design in
[docs/design/service.md](docs/design/service.md)). Nine stages are covered: `profile-check`, `personas`,
`generate-personal`, `plan`, `generate`, `evaluate-file`, `review-export`, `convert-pdf` and `add-documents`; the CLI commands of the same
names only parse their options into a request, call the stage and print its result.

```python
from pathlib import Path
from chatbot_eval.config import load_settings
from chatbot_eval.stages import STAGES, describe_stages
from chatbot_eval.stages.generate import GenerateRequest, run_generate

settings = load_settings(Path("config.toml"))
request = GenerateRequest(documents=Path("docs"), output=Path("outputs/questions"), max_questions=100)
result = run_generate(request, settings, progress=lambda event: print(event.step, event.done, event.total))
payload = result.model_dump(mode="json")      # counts, skips with reasons, diagnostics and the output paths
forms = describe_stages()                      # name, summary, calls_model, request_schema, result_schema per stage
```

A request is a pydantic model with plain fields whose names are the CLI options' (`documents`, `max_questions`,
`merge_into`, ...; `schema_path` for `--schema` and `columns` for `--column`), defaults equal to the CLI's and unknown fields
rejected. A result is JSON-serialisable. `progress` receives `ProgressEvent(stage, step, done, total, message)`: one per
item of every loop, notes for coarse steps and `stage` events that open and close the run (`started`, `finished` or `failed`); the
terminal bars of the CLI are one consumer of the same events. `describe_stages()` returns each stage's request and result
JSON schemas and whether it calls a model, which is what a frontend renders forms from.

A request that takes minutes or hours is run as a *job* (`stages/jobs.py`, D98): the runner validates the request, stores
the job as files under its directory, runs it on a thread (at most `jobs.max_concurrent` at once) and lets a web layer ask
how it is going, also after a restart.

```python
from chatbot_eval.stages.jobs import JobRunner

runner = JobRunner(Path("outputs/jobs"), settings)
job_id = runner.submit("generate", {"documents": "docs", "output": "outputs/questions", "max_questions": 100})
status = runner.status(job_id, events_since=0)  # state: queued, running, done or failed; events so far; result or error
runner.list_jobs()                              # every job in the directory, newest first
```

`submit` raises (`ValueError`) for an unknown stage or an invalid request and creates no job. A failed run keeps its message
and exception class (`ValueError` is a bad request); a job a stopped process left `queued` or `running` is marked `failed`
(`Interrupted`) by the next runner on that folder. There is no cancel and one runner owns a folder.

## Installation

Python 3.11 or newer is required. Install Alloy into a dedicated environment (not a base
interpreter); `python` below means that environment's interpreter:

```bash
python -m pip install -e '.[dev]'
cp config.example.toml config.toml
cp .env.example .env
```

For direct Gemini access, set the Gemini API key in `.env`:

```dotenv
GEMINI_API_KEY=replace-me
```

For an API gateway in front of Gemini, an OpenAI-compatible endpoint or AWS Bedrock, select the
matching transport as described under "Model transports" below and set that transport's key (or AWS
credentials). Do not put any secret in `config.toml` or commit `.env`.

Use either the installed command or the module entry point:

```bash
chatbot-eval --help
python -m chatbot_eval.cli --help
```

## Configuration and precedence

Settings are read from TOML. A command-line option overrides the corresponding TOML value where an
override exists. The API key is read from the environment after loading `.env` next to the selected
config file. A key that no setting reads (a typo, or one that was removed) fails the load and is named in the
error, with every other such key (D79); delete it from the config.

Global CLI options must appear **before** `generate`, `evaluate`, or `evaluate-file`.

```toml
[gemini]
transport = "direct"
api_key_env = "GEMINI_API_KEY"
apigee_api_key_env = "APIGEE_API_KEY"
apigee_base_url = "https://gateway.example.com/v1/team"
generation_model = "gemini-4-hydrogen"
judge_model = "gemini-4-hydrogen"

[generation]
max_questions = 30
chunk_chars = 2000
chunk_overlap_chars = 200
unanswerable_ratio = 0.10
user_variation_ratio = 0.30
ambiguous_variation_share = 0.33
max_candidate_rounds = 3
question_type_targets = { basic_knowledge = 0.50, topic_integration = 0.30, document_wide = 0.10, cross_document = 0.10 }
min_topic_questions = 1
max_topic_share = 0.35
verify_answer_completeness = true
completeness_evidence_limit = 16

[cache]
enabled = true
directory = ".chatbot_eval_cache"

[evaluation]
request_timeout_seconds = 60
max_retries = 2
chatbot_max_retries = 2
chatbot_retry_base_seconds = 0.5
chatbot_pacing_seconds = 0.0
chatbot_max_response_bytes = 5000000
chatbot_require_json_content_type = true
judge_max_answer_chars = 20000
judge_max_context_chars = 60000
judge_max_evidence_chars = 30000
judge_kb_passages = 6
judge_claim_passages = 4
judge_verify_false_claims = true
judge_verify_evidence_chars = 4000
insights_max_prompt_chars = 80000
gemini_request_timeout_seconds = 120
max_concurrency = 1

[runtime]
progress_enabled = true
log_file = ""
log_level = "INFO"
```

### TOML parameters

| Parameter | Code default | Meaning |
|---|---:|---|
| `gemini.transport` | `direct` | How model calls are made (the `[gemini]` section configures every provider): `direct` uses the Google Gemini API; `apigee` sends Gemini calls through an API gateway; `openai` uses any OpenAI-compatible chat-completions and embeddings endpoint; `bedrock` uses the AWS Bedrock Converse API. |
| `gemini.api_key_env` | `GEMINI_API_KEY` | Environment variable containing the Gemini key (`direct`). |
| `gemini.apigee_api_key_env` | `APIGEE_API_KEY` | Environment variable containing the gateway API key (`apigee`). The key itself is never written to manifests. |
| `gemini.apigee_base_url` | empty | HTTPS base URL of the gateway client (`apigee`); required for that transport. |
| `gemini.openai_base_url` | empty | Base URL of an OpenAI-compatible API, such as `https://llm.example.com/v1` (`openai`); required for that transport. Alloy calls `<url>/chat/completions` and `<url>/embeddings`. |
| `gemini.openai_api_key_env` | `OPENAI_API_KEY` | Environment variable containing the key (`openai`). Set it to an empty string for an endpoint that needs no key. The key is never written to manifests. |
| `gemini.openai_auth_header` | `Authorization` | Header that carries the key: `Authorization` sends `Bearer <key>`; any other name (for example `api-key` or `x-apikey`) sends the raw key. |
| `gemini.openai_structured_output` | `json_schema` | `json_schema` sends the response schema in `response_format`; `json_object` uses plain JSON mode with the schema in the prompt, for servers without schema support. |
| `gemini.bedrock_region` | empty | AWS region for `bedrock`; empty uses the AWS default (`AWS_REGION`, profile or config). |
| `gemini.bedrock_profile` | empty | Named AWS profile for `bedrock`; empty uses the default credential chain (environment, shared config, role, or `AWS_BEARER_TOKEN_BEDROCK`). |
| `gemini.bedrock_max_tokens` | `4096` | Output-token ceiling for each Bedrock call. Raise it when a model allows more and large structured responses are cut off. |
| `gemini.generation_model` | `gemini-4-hydrogen` | Topic-discovery and question-generation model: a model id for the selected transport (for example a Bedrock model id or inference profile, or an OpenAI-compatible model name). |
| `gemini.judge_model` | `gemini-4-hydrogen` | Answer-judging, topic-inference, and insights model, in the same format. |
| `gemini.generation_thinking_level` | `medium` | Reasoning effort of every generation call: empty (provider default), `minimal`, `low`, `medium` or `high`. Sent as the Gemini `thinking_level`; the `openai` transport sends `reasoning_effort`; `bedrock` ignores it. It is part of every call-cache key and fingerprint, so changing it re-runs the calls. Medium after a low-vs-medium pilot (D51); the judge stays `low`. |
| `gemini.judge_thinking_level` | `low` | The same for judging, topic inference and insights. |
| `gemini.verify_model` | `gemini-4-neon` | Model for the judge's second-pass contradiction check (D19), which reads the union of the claims the judge samples proposed (E2, D67); empty uses `judge_model` and its level. The evaluation record and run manifest name the model that made each check (D23). Set it empty on `openai` or `bedrock` unless that id exists there. |
| `gemini.verify_thinking_level` | empty | Thinking level for `verify_model`, with the same values; needs a `verify_model`. |
| `gemini.prompt_model` | empty | Model of `generate-prompt`'s prompt-package call and its repair (D120), for example `gemini-4-neon`; empty uses `generation_model` and its level. Topic discovery and graph extraction stay on `generation_model`, so a strong model here costs one call (about 100k tokens on a full budget), not a re-extraction of the corpus. The run manifest records it as `prompt_model`. |
| `gemini.prompt_thinking_level` | empty | Thinking level for `prompt_model`; needs a `prompt_model`. |
| `gemini.insights_model` | empty | Model of the optional cross-result insights call (`--generate-insights`, D120); empty uses `judge_model` and its level. `evaluation_insights_status.json` records it as `model`. |
| `gemini.insights_thinking_level` | empty | Thinking level for `insights_model`; needs an `insights_model`. |
| `gemini.seed` | `7` | Fixed sampling seed for every structured call, so identical prompts give identical responses (verified through a Gemini gateway). Sent to `direct`, `apigee` and `openai`; Bedrock has no seed, so its responses are only as repeatable as the model. Use `-1` for fresh sampling. |
| `generation.max_questions` | `30` | Maximum requested questions. This is a ceiling, not a guaranteed count. |
| `generation.chunk_chars` | `2000` | Maximum normalized characters in one document chunk (D2; ~500 tokens): smaller chunks give each document multiple knowledge-graph nodes (enabling `document_wide` questions and finer edges) and are easier for smaller models to process, while staying large enough to keep a typical rule intact. |
| `generation.chunk_overlap_chars` | `200` | Overlap between consecutive chunks; must be smaller than `chunk_chars`. |
| `generation.unanswerable_ratio` | `0.10` | Fraction of the total budget reserved for realistic unanswerable questions; valid range `[0, 1)`. |
| `generation.user_variation_ratio` | `0.30` | Fraction of the total budget reserved for natural/ambiguous variants derived from canonical questions. Set to `0` to disable variants. The sum with `unanswerable_ratio` must be below `1`. |
| `generation.ambiguous_variation_share` | `0.33` | Fraction of the variation budget that should require clarification; valid range `[0, 1]`. The remainder is natural but answerable wording. |
| `generation.max_candidate_rounds` | `3` | Bounded attempts to refill a quota after invalid or duplicate candidates are rejected. |
| `generation.question_type_targets` | empty/best effort | Target proportions for answerable generated types. Unsupported document-wide or cross-document allocations are redistributed for the current corpus. Targets are enforced until the final refill round of each evidence window, where an over-target type is accepted (counted as `events.question_type_target_relaxed`) so a window that cannot supply the remaining types still fills its quota. Values must sum to 1. |
| `generation.min_topic_questions` | `1` | Initial minimum allocation for represented topics while budget is available. |
| `generation.max_topic_share` | `0.35` | Approximate maximum share assigned to one topic. |
| `generation.graph_extraction_batch_chunks` | `8` | Chunks per knowledge-graph signal-extraction call. |
| `generation.keyphrase_overlap_threshold` | `0.3` | Jaccard threshold (in `(0, 1]`) for creating a keyphrase-overlap edge between two nodes. |
| `generation.max_hub_share` | `0.25` | Share of all chunks, in `(0, 1]`, above which an entity or keyphrase (carried by at least 50 chunks) is a hub and creates no graph edges: it would otherwise link every pair of its chunks (a term in 40% of 3,500 chunks gives about 1.2 million edges). `1` keeps every term. Changing it rebuilds the graph. |
| `generation.max_graph_topics` | `40` | Maximum graph-derived topics. Beyond this, the largest (most prevalent) clusters stay distinct and the remaining small ones are bin-packed into bounded "other" buckets. A higher cap yields finer topics on dense corpora; it does not create a topic the graph structure does not support (a theme spread thinly across documents may still not cohere into its own cluster — use `generate --topic` to force a focused subset). |
| `generation.min_cluster_nodes` | `1` | Smallest standalone cluster kept before merging into "other". |
| `generation.max_cluster_nodes` | `12` | Maximum focus chunks in one evidence window. A larger topic is split into several contiguous windows; each call also sees up to `context_nodes` graph neighbors. |
| `generation.min_cluster_edge_weight` | `2.0` | Minimum shared-entity strength for two nodes to merge into one topic cluster. Higher values prevent a single hub entity from fusing the whole corpus into one topic (the knowledge-graph "hairball"). |
| `generation.max_cluster_size` | `40` | Clusters larger than this are split by weakest-edge removal so no single topic dominates. |
| `generation.topic_mode` | `theme` | How topics are formed. `theme` (default) tags each chunk with one theme from a small controlled vocabulary and groups by theme, so a subject spread thinly across the corpus (e.g. pay) becomes its own topic even when its chunks share few entities — coverage self-organizes without a hand-written topic list. `entity` clusters chunks by shared entities instead, which can fragment sparse corpora and bury thin themes. Themes are a separate layer from entities and never create graph edges, so theme mode does not risk the entity hairball. Theme mode adds one corpus-level vocabulary call and one cheap theme-tagging pass over chunk summaries (both cached per document). Returned themes are snapped onto the vocabulary. See `docs/archive/theme-layer-ab-results.md` for the corpus A/B validation. |
| `generation.extract_themes` | `false` | Tag chunks with a theme without switching clustering (useful for inspection). Implied by `topic_mode = "theme"`. |
| `generation.max_theme_vocabulary` | `20` | Ceiling on the controlled theme-vocabulary size derived for the corpus. |
| `generation.verify_answer_completeness` | `true` | When `true`, each accepted answerable canonical question is re-checked against evidence re-selected for that specific question (not just its topic). Catches reference answers left incomplete or wrong by narrow topic-driven chunk selection; the answer is corrected against the broader evidence or the candidate is rejected. Costs one extra judge/generation model call per answerable canonical candidate. |
| `generation.completeness_evidence_limit` | `16` | Maximum candidate chunks re-selected per question during answer-completeness verification. Larger values widen the recall check at higher cost. |
| `generation.embedding_model` | empty | Optional embedding model. When set, question-targeted retrieval fuses BM25 with dense ranking (reciprocal rank fusion) and near-duplicates are also detected semantically. Vectors are cached in `<cache>/embeddings/`. If the transport cannot embed, Alloy logs a warning and continues lexically. Via the Apigee gateway, `gemini-embedding-2` (fast; one text per request, sent concurrently) and `gemini-embedding-001` (batched but slower) both work. |
| `generation.embedding_dimensions` | `768` | Requested embedding size (`0` = model default). Smaller vectors keep the cache and similarity checks light with little quality loss. |
| `generation.semantic_duplicate_threshold` | `0.92` | Cosine similarity at or above which two questions are duplicates (embedding model only). Variants are compared only with other variants. |
| `generation.verify_unanswerable` | `true` | Re-check each boundary candidate against evidence retrieved from the whole corpus and reject it when that evidence answers it: the model is told what the author believed is missing and tries to answer from the evidence with verbatim quotes (D121). One extra call per boundary candidate. `reground --boundary` runs the same check on a finished set. |
| `generation.unanswerable_evidence_limit` | `16` | Chunks retrieved per boundary candidate for that check. |
| `generation.continue_on_call_failure` | `true` | Count a failed model call as `llm_call_failed` in the diagnostics and finish the run with a shortfall instead of aborting. The checkpoint does not record failures, so `--resume` retries them. |
| `generation.max_consecutive_call_failures` | `5` | With `continue_on_call_failure`, abort generation after this many identical model-call errors in a row (a persistent quota or credential failure) instead of finishing every round with nothing; `0` disables the breaker. A different error or a successful call resets the count. |
| `generation.min_quote_words` | `4` | Fewest words a supporting quote must contain; a shorter one rejects the candidate as `quote_too_short` (`0` disables). Measured on earlier sets, 0.4% of quotes are shorter than 5 words. |
| `generation.variation_batch_size` | `30` | Canonical questions per variation-generation call; the variation budget is spread over batches. |
| `generation.mode` | `user_facing` | `standard`: user variants for part of the canonical questions. `user_facing`: every canonical and boundary question gets exactly one `natural_user` phrasing and becomes its **anchor** (`anchor=true`); ambiguous variants are sized as in standard mode. The anchor keeps the grounded intent, the user phrasing is what reviewers see and what is scored. |
| `evaluation.canonical_scoring` | `gap` | How anchors are scored. `gap`: judged, left out of headline metrics, reported as the **phrasing gap** (anchor success minus user-phrasing success on the same pairs). `include`: also counted in headline metrics. `exclude`: not sent to the chatbot. Has no effect on sets without anchors. |
| `evaluation.bootstrap_iterations` | `1000` | Resamples for the cluster-bootstrap 95% band on each headline rate (`rate_intervals` in `evaluation_summary.json`, the KPI cards). Rows are resampled in whole parent-question clusters, so variants of one parent do not make the band look narrower than the evidence is. `0` turns it off (the Wilson interval stays). Skipped when no parent has more than one row. |
| `evaluation.bootstrap_seed` | `0` | Seed of the bootstrap, so the same run gives the same band. |
| `generation.incremental_refresh` | `true` | An incremental run (`generate --merge-into SET --incremental`, `add-documents`) writes one broad question for each topic that received new chunks (two calls per topic; the corpus- and population-level ones are not redone) and gives a new topic the name the earlier questions use for the files it shares with them. `false`: no broad questions and no relabelling in an incremental run (D99). `--incremental-refresh` / `--no-incremental-refresh` override it. |
| `generation.broad_questions` | `true` | Add `broad` overview questions: corpus and population questions from a map of all documents (front-matter title/subtitle/category and topics), plus one per topic from its documents' chunk summaries. Each key point must cite a document and is confirmed against the text of that document's most related chunks (one check call per question). |
| `generation.broad_corpus_questions` | `2` | Corpus-level broad questions. |
| `generation.broad_population_limit` | `8` | Most population-level broad questions; only populations the documents explicitly address are used. |
| `generation.broad_min_key_points` | `3` | Fewest confirmed key points a broad question keeps. A correct answer must name about half of them (`min_key_points`, at least 2). |
| `generation.audience` | `""` | Who the chatbot serves, in free text (at most 500 characters). When set, canonical and boundary generation is told to ask only what this audience would ask and to skip content that concerns only other populations. |
| `generation.questions_per_call` | `8` | Most questions requested from one model call. A larger topic quota is spread over more, smaller evidence windows instead of one oversized request. |
| `generation.context_nodes` | `4` | Neighbor chunks shown with each focus window as context for integration questions; questions are based mainly on the window's focus chunks. |
| `generation.closed_book_check` | `tag` | `off` runs no check; `tag` marks questions a model answers fully without the documents (`closed_book_answerable=true`) and keeps them; `reject` drops them. Rejecting removes legitimate questions whose answers are also public, so `tag` is the default. Costs two small calls per canonical candidate. |
| `planning.coverage_target` | `0.35` | Share of each chunk's information units its questions should touch (see *Automatic sizing*). |
| `planning.claims_per_question` | `3.2` | Average atomic claims per canonical question (measured on corpus A/B). |
| `planning.margin_of_error` | `0.20` | 95% CI half-width for each topic's accuracy; sets a per-topic minimum (25 at 0.20). `0` disables it. |
| `planning.max_topic_coverage` | `0.6` | The per-topic minimum never asks a topic for more than this share of its information units. |
| `planning.variation_share` | `0.5` | Natural + ambiguous variants per canonical question; `generation.ambiguous_variation_share` sets the ambiguous part and `generation.unanswerable_ratio` the boundary share of the whole set. |
| `planning.min_boundary_per_topic` | `2` | Minimum boundary questions per topic. |
| `planning.user_facing_target` | `0` | Size of the user-visible set to aim for (`user_facing` mode: natural + ambiguous + broad; otherwise the whole set). Canonical quotas are scaled together to reach it, at least one per topic; `0` sizes by content. |
| `generation.prompt_max_document_chars` | `100000` | Maximum document-excerpt characters supplied to system-prompt generation; topic coverage is balanced before extra excerpts are added. |
| `generation.prompt_max_evaluation_chars` | `60000` | Maximum prior-evaluation evidence characters supplied to prompt revision. |
| `generation.prompt_max_auxiliary_chars` | `30000` | Independent maximum for the current prompt and generated-insights context. |
| `generation.prompt_instruction_profile` | `guided` | Code-assembled policy profile. `guided` includes illustrative examples; `compact` omits them. |
| `generation.prompt_answer_policy` | `balanced` | Code-assembled partial-answer policy. `balanced` permits a clearly separated supported part; `conservative` avoids an unsupported conclusion. |
| `cache.enabled` | `true` | Reuse content-addressed chunks, document topics, premade-question topics, and optional evaluation insights. |
| `cache.directory` | `.chatbot_eval_cache` | Shared local cache directory. Relative paths are resolved next to the selected config file. |
| `evaluation.request_timeout_seconds` | `60` | Timeout for each live chatbot HTTP request. |
| `evaluation.max_retries` | `2` | Gemini retries after the initial attempt, with exponential backoff. |
| `evaluation.chatbot_max_retries` | `2` | Retries for transient chatbot failures (408, 429, selected 5xx, timeouts, and connection failures). Authentication and malformed responses are not retried. |
| `evaluation.chatbot_retry_base_seconds` | `0.5` | Initial chatbot exponential-backoff delay. A valid `Retry-After` header takes precedence. |
| `evaluation.chatbot_pacing_seconds` | `0.0` | Minimum delay between sequential live-chatbot requests. |
| `evaluation.chatbot_max_response_bytes` | `5000000` | Maximum accepted chatbot response size. |
| `evaluation.chatbot_require_json_content_type` | `true` | Reject live responses whose media type is not JSON or `+json`. |
| `evaluation.judge_max_answer_chars` | `20000` | Maximum chatbot-answer characters placed in one judge prompt. Longer values retain the beginning and end and record the omitted count. |
| `evaluation.judge_max_context_chars` | `60000` | Maximum retrieved-context characters placed in one judge prompt, with the same bounded truncation metadata. |
| `evaluation.judge_max_evidence_chars` | `30000` | Maximum characters of source evidence, and separately of knowledge-base passages, placed in one judge prompt (same bounded truncation). Full source chunks are used when `--documents` is given; otherwise the stored 500-character excerpts. |
| `evaluation.judge_kb_passages` | `6` | With `--documents`, how many knowledge-base passages (full chunks, other than the cited sources) are retrieved for the question and answer and given to the judge to verify added details. `0` turns the retrieval off. |
| `evaluation.judge_claim_passages` | `4` | With `--documents`, how many further knowledge-base passages are retrieved (lexically, no model call) with the answer's own sentences that carry a number, date, amount or quoted name, so a contradiction of an added detail reaches the judge. Counted inside the same `evaluation.judge_max_evidence_chars` cap; `0` turns it off. |
| `evaluation.judge_verify_false_claims` | `true` | Second-pass check of contradicted claims (D19): one extra judge call per answer that has any, re-reading each claim against the passage its quote comes from. The quote is located ignoring markup tags and, for long quotes, near-verbatim (D124); a quote not found demotes the claim without a call. `false` keeps the first judge's claims as they are. |
| `evaluation.judge_verify_evidence_chars` | `4000` | Maximum characters of the passage around the quote given to that second-pass call. |
| `evaluation.judge_samples` | `2` | Judge samples for uncertain rows only (E2, D67; replaces the D20 second vote): a contradicted claim, a claim without a quote, a `requires_verification` value, or a hallucination, unsupported, unrelated or wrong-persona outcome. Such a row is judged this many times in all (the first judge plus `judge_samples - 1` more, on `judge_model`); every sample proposes contradicted claims, code unites them (one claim per quoted passage), one second-pass check reads the union and `classify` runs once. `1` judges every row once; 2 to 10 allowed. Costs `judge_samples - 1` judge calls per uncertain row and no extra check call. Override per run with `--judge-samples`. A leftover `evaluation.second_vote` or `evaluation.second_vote_numbers` key is rejected with a message. |
| `evaluation.judge_samples_numbers` | `true` | Also sample rows whose answer has a number that no evidence text (question, reference answer, sources, knowledge-base passages) contains, a trigger from code that does not depend on the judge flagging anything (E4, D35). `false` turns it off. Needs `evaluation.judge_samples` above 1. |
| `evaluation.too_much_extraneous_claims` | `3` | A fully correct answer becomes `partial_too_much` (excessive unneeded detail) when the judge counts at least this many extraneous claims (true but unneeded); fewer keeps it `correct_answer`, whatever scope label the judge chose. The judge's holistic `answer_scope` label flipped between runs on identical answers; the count is more stable. `0` lets the label decide. Unmeasured on a live run: check the share of `partial_too_much` after changing it (D36). |
| `evaluation.insights_max_prompt_chars` | `80000` | Approximate total character budget for optional insight evidence. Risky and failed results are prioritized. |
| `evaluation.gemini_request_timeout_seconds` | `120` | Per-call timeout for model requests on every transport (the name is historical). |
| `evaluation.retry_deadline_seconds` | `0` | Optional limit on retrying one Gemini or chatbot call: no retry starts later than this many seconds after the first attempt, so a call takes at most this plus one request timeout. `0` disables the limit. Part of the live evaluation contract. |
| `evaluation.max_concurrency` | `1` | Chatbot/judge workers. Keep `1` for session-sensitive endpoints; values above `1` are opt-in. For `generate`, the same value (or `--max-concurrency`) sets graph-extraction workers, concurrent topic workers for question and boundary generation, and embedding requests; `1` keeps generation fully sequential and reproducible. |
| `wording.user_noun` | `soldier` | Who types the questions, in the variation prompt ("what a REAL soldier would type into a chat box") and the broad-question prompt. English: the prompts are written in English around Hebrew examples. The `wording.*` defaults are the first corpus's text, so a config without `[wording]` renders every prompt as before (D81). |
| `wording.broad_example_questions` | two Hebrew examples | List of example very general questions shown in the broad-question prompt (at least one). |
| `wording.population_examples` | six example populations | Comma-separated examples of populations the documents may address, for the population-level broad questions. Line breaks are kept as written. |
| `wording.entity_hint` | organizations, units, roles, ranks, forms, ... | The kinds of named things the graph extraction is asked to list as entities. A change re-keys the node-signal cache (the fingerprint hashes the rendered prompt). |
| `wording.placeholder_answers` | the platform's "no summary" message | Answers of the chatbot that mean "no answer": judged as a chatbot error, excluded from prompt-improvement evidence. A non-default list is part of the evaluation contract. |
| `wording.persona_prefix` | Hebrew preamble | Template of `--persona-delivery prompt_prefix`; it must contain `{user_info}` and `{question}`. Its hash is in the evaluation contract of sets with personal questions. |
| `wording.assistant_name` | `העוזר הדיגיטלי` | Default of `generate-prompt --assistant-name`. |
| `wording.audience` | `משתמשי הארגון` | Default of `generate-prompt --audience` (not the same as `generation.audience`, which narrows question generation). |
| `wording.prompt_decisions` | empty | The owner's decisions for `generate-prompt` (scope, referral wording, audience, document policy), one text each; the generator applies them as authoritative and does not list them as assumptions to review (D127). Part of the prompt-package cache key. |
| `wording.emergency_referrals` | empty | Exact lines ("situation: contact") that code appends to the generated prompt as a fixed block the chatbot must quote word for word when a user describes that situation; the model never writes these contacts, and validation fails if the block is changed (D127). Empty: no block. Part of the prompt-package cache key. |
| `wording.cond_eq` | `{label}: {value}` | One condition in the "does not apply" reason of a personal question (D104), for the operator "equals". Placeholders: `{label}` (the field's name), `{value}`, `{values}` (a list written "a, b or c"); no other. |
| `wording.cond_ne` | `{label}: לא {value}` | One condition in the "does not apply" reason of a personal question (D104), for the operator "differs from". Placeholders: `{label}` (the field's name), `{value}`, `{values}` (a list written "a, b or c"); no other. |
| `wording.cond_in` | `{label}: {values}` | One condition in the "does not apply" reason of a personal question (D104), for the operator "is one of a list". Placeholders: `{label}` (the field's name), `{value}`, `{values}` (a list written "a, b or c"); no other. |
| `wording.cond_not_in` | `{label}: כל ערך מלבד {values}` | One condition in the "does not apply" reason of a personal question (D104), for the operator "is none of a list". Placeholders: `{label}` (the field's name), `{value}`, `{values}` (a list written "a, b or c"); no other. |
| `wording.cond_lt` | `{label} פחות מ-{value}` | One condition in the "does not apply" reason of a personal question (D104), for the operator "number below". Placeholders: `{label}` (the field's name), `{value}`, `{values}` (a list written "a, b or c"); no other. |
| `wording.cond_lte` | `{label} לכל היותר {value}` | One condition in the "does not apply" reason of a personal question (D104), for the operator "number up to". Placeholders: `{label}` (the field's name), `{value}`, `{values}` (a list written "a, b or c"); no other. |
| `wording.cond_gt` | `{label} יותר מ-{value}` | One condition in the "does not apply" reason of a personal question (D104), for the operator "number above". Placeholders: `{label}` (the field's name), `{value}`, `{values}` (a list written "a, b or c"); no other. |
| `wording.cond_gte` | `{label} לפחות {value}` | One condition in the "does not apply" reason of a personal question (D104), for the operator "number from". Placeholders: `{label}` (the field's name), `{value}`, `{values}` (a list written "a, b or c"); no other. |
| `wording.date_cond_lt` | `{label} לפני {value}` | One condition in the "does not apply" reason of a personal question (D104), for the operator "date before". Placeholders: `{label}` (the field's name), `{value}`, `{values}` (a list written "a, b or c"); no other. |
| `wording.date_cond_lte` | `{label} עד {value} (כולל)` | One condition in the "does not apply" reason of a personal question (D104), for the operator "date up to". Placeholders: `{label}` (the field's name), `{value}`, `{values}` (a list written "a, b or c"); no other. |
| `wording.date_cond_gt` | `{label} אחרי {value}` | One condition in the "does not apply" reason of a personal question (D104), for the operator "date after". Placeholders: `{label}` (the field's name), `{value}`, `{values}` (a list written "a, b or c"); no other. |
| `wording.date_cond_gte` | `{label} מ-{value} ואילך` | One condition in the "does not apply" reason of a personal question (D104), for the operator "date from". Placeholders: `{label}` (the field's name), `{value}`, `{values}` (a list written "a, b or c"); no other. |
| `wording.list_joiner` | `או` | The word before the last item of a list in a condition (`דת: א, ב או ג`). |
| `wording.reason_prefix` | `הכלל אינו חל עליך: ` | Opens the "does not apply" reason that names the user's own values. |
| `wording.own_value_reason` | `{label} שלך: {shown}, והכלל חל על {requirement}` | One failing condition: the user's own value and what the rule requires (`{requirement}` is the `cond_*` text). |
| `wording.alternatives_reason` | `אף אחד מהתנאים החלופיים אינו מתקיים: ` | Opens the list of values for an `any_of` group none of whose alternatives holds. |
| `wording.as_of_text` | `התאריך שבו נשאלת השאלה` | How a condition on the question date (`as_of`) is named in the reason. |
| `wording.no_record_text` | `אין רשומה כזו` | The user's value of a field whose absence means "no such record" (`absent_means`, D66). |
| `wording.flag_yes` | `כן, לפי הפרופיל שלך יש לך {label}` | The reference answer of a `personal_basic` question about a yes/no flag that is true (D105). |
| `wording.flag_no` | `לא, לפי הפרופיל שלך אין לך {label}` | The same for a flag that is false. |
| `wording.date_format` | `%d.%m.%Y` | How a date is written in a reference answer of a personal question (D111): the user's own date and the dates of a condition (`31.12.2026`, not `2026-12-31`). A `strftime` format with at least one `%` directive. |
| `rule_merge.same_consequence` | `0.6` | Two rules from one profile-condition set whose consequences are at least this similar (token overlap) are one rule (D52). The `rule_merge.*` bars are the values tuned on the first two corpora in rounds 5 to 6b; each is in `(0, 1]` except `same_file_numbers`. See `rule_dedup.same_rule` for the full logic. |
| `rule_merge.same_quote_consequence` | `0.3` | A lower bar when the two chunks quote the same sentence (overlapping chunks): one sentence can state several rights, so a shared quote alone never merges. |
| `rule_merge.same_outcome` | `0.35` | Consequence plus the closing band's `otherwise`, when both copies state one (D56). |
| `rule_merge.same_outcome_floor` | `0.25` | The consequences alone must still share this much, so a shared closing band never merges two rights. |
| `rule_merge.same_band_outcome` | `0.2` | A numeric band's consequence plus `otherwise` across files, when one copy only omits the other's details (D62). |
| `rule_merge.same_band_floor` | `0.12` | The consequences alone must still share this much (numeric bands across files). |
| `rule_merge.same_band_table` | `0.15` | The same bar when the two files already share a merged band of the same table (D77). |
| `rule_merge.same_file_quote_similarity` | `0.3` | A numeric band restated in another chunk of one file under a shared quote merges at this similarity (D77). |
| `rule_merge.same_file_similarity` | `0.4` | The same with no shared quote; it then also needs `same_file_numbers` shared numbers. |
| `rule_merge.same_file_numbers` | `2` | Numbers two consequences of one file must share to merge without a shared quote (whole number, at least 1). |
| `rule_merge.same_split` | `0.8` | Two copies each of whose consequence is at least this contained in the other's `otherwise` are the two sides of one split and never merge (D77). |
| `rule_merge.condition_stated` | `0.25` | A condition counts as stated by a passage when this share of its stemmed tokens occur in it; one copy with an unexpressed condition the other does not state is a different population (D84). |
| `jobs.max_concurrent` | `2` | The job runner of a web backend (`stages/jobs.py`, D98): stage runs going at once; the others wait as `queued`. Not used by the CLI. |
| `runtime.progress_enabled` | `true` | Enables English terminal progress bars. |
| `conversion.backend` | `local` | `convert-pdf` backend: `local` (free, offline) or `gemini` (model-assisted, verified against the local text layer). |
| `conversion.model` | `gemini-3.1-flash-lite` | Model for the `gemini` backend. A Flash-Lite tier is enough for transcription; check that your gateway serves it. |
| `conversion.thinking_level` | `low` | Thinking level of the `gemini` backend's calls: empty (provider default, medium for Gemini 4 models), `minimal`, `low`, `medium` or `high`. Part of the conversion cache key. |
| `conversion.pages_per_call` | `4` | Pages sent per Gemini call. Smaller batches omit less; larger ones cost slightly less per page. |
| `conversion.min_text_recall` | `0.9` | Share of the text layer's words a Gemini page must contain to be accepted. |
| `conversion.min_text_precision` | `0.8` | Share of a Gemini page's words that must appear in the text layer (guards against invented text). |
| `conversion.ocr` | `auto` | `auto` OCRs pages without a usable text layer with Tesseract when it is installed; `off` never runs OCR. |
| `conversion.ocr_languages` | `heb+eng` | Tesseract language packs used for OCR. |
| `conversion.trust` | `auto` | Who wins when a `gemini` page disagrees with the PDF's text layer (many Hebrew layers are broken): `auto` keeps the model's page when the layer looks broken (score at least `layer_distrust_threshold`) and otherwise the layer; `model` always keeps the model's page (the agreement scores are still recorded); `text_layer` always the layer (the strict check). `--trust` overrides it. D100. |
| `conversion.layer_distrust_threshold` | `0.3` | The score in `(0, 1]` at which a text layer counts as broken in `auto` (D101): the noisy-or of signals such as final letters inside words, over-long tokens, flipped numbers, numbers that differ from the model's page, Latin letters where the model reads Hebrew, unpaired brackets and words the corpus's verified pages have not used. A page's score and its signals are in the conversion report. |
| `personalization.profile_schema` | empty | `generate-personal`: profile schema TOML/JSON (see `profile_schema.example.toml`). Relative paths are resolved next to the selected config file. `--profile-schema` overrides it. |
| `personalization.as_of` | empty | Date (`YYYY-MM-DD`) the personas' derived values (age, tenure) hold at; empty means today. Pin it: expected answers depend on it. `--as-of` overrides it. |
| `personalization.max_rules` | `0` | Keep at most N extracted rules, taken round-robin across files with the run seed (cost cap); `0` keeps all. |
| `personalization.personas_per_rule` | `4` | At most this many personas per rule: one satisfying, one violating, one with the decisive field missing, then boundary values. |
| `personalization.personal_basic_questions` | `0` | Also write this many `personal_basic` questions answered from the persona alone (one model call per distinct profile field). |
| `personalization.seed` | `0` | Orders personas and `personal_basic` picks; the same seed, schema, rules and date reproduce the same personas. |
| `personalization.rule_prefilter` | `true` | Skip chunks that mention no profile field label or value before any model call; set `false` to send every chunk. |
| `personalization.rule_redraft` | `true` | A rule whose quote does not name one of its conditions is asked for once more, with the unnamed condition pointed out (one model call per such candidate, cached); a condition still unnamed moves to the rule's `unexpressed_conditions` (the rule is kept and counted, no question is written from it) rather than the rule being dropped (D117). `false`: no second call, the condition moves at once. |
| `personalization.question_context_max_share` | `0.05` | A personal question may name only what its rule says (D106): a word of the question that is in the rule's passage, not in the rule's quote, consequence or the schema's names, and that occurs in at most this share of the corpus's chunks (and is not one the model uses in the questions of three or more rules) makes the draft be written once more with a note; a second draft that still has one is rejected (`question_names_absent_context`). A question that states a condition's value gets the same single redraft (D109; rejected as `question_restates_condition` if the second still does). `0` turns the absent-context check off; valid range `[0, 1]`. The redraft adds one model call per flagged rule. |
| `personalization.clarify_decision_max_copy` | `9` | A clarification names the decision only (D110): a draft's `clarify_decision` that copies this many consecutive words (stems of three letters or more) from the rule's consequence or otherwise-text states the outcome, so it is dropped and the sentence falls back to "כדי לענות לך אני צריך לדעת: ..." (counted in `clarify_decision_dropped`). `0` turns the check off; a negative value is rejected. |
| `runtime.log_file` | empty | Optional operational log path. Empty disables file logging. |
| `runtime.log_level` | `INFO` | `DEBUG`, `INFO`, `WARNING`, or `ERROR`. |

### Model transports

Question generation, judging, topic inference, insights, prompt generation and embeddings all go
through one client chosen by `gemini.transport`. The `[gemini]` section name is historical: it
configures every provider. Model names (`generation_model`, `judge_model`, `generation.embedding_model`)
are ids for the selected provider. The chatbot under test is separate: `HttpChatbotAdapter` posts to
any HTTP(S) endpoint with any headers.

**API gateway in front of Gemini (`apigee`).**

```toml
[gemini]
transport = "apigee"
apigee_api_key_env = "APIGEE_API_KEY"
apigee_base_url = "https://gateway.example.com/v1/team"
generation_model = "gemini-4-hydrogen"
judge_model = "gemini-4-hydrogen"
```

```dotenv
APIGEE_API_KEY=replace-me
```

Alloy configures the Google GenAI SDK in Vertex-compatible mode with an SDK placeholder key and
sends the real credential only in the `x-apikey` header. The base URL must use HTTPS. Unified quota
response headers, when the gateway returns them, are recorded at `INFO` level as metric, request
usage, daily usage, limit, and remaining allowance; no API key or response content is logged.

**OpenAI-compatible endpoint (`openai`).** Works with any server that implements
`/chat/completions` (with `response_format` JSON schema, or JSON mode) and `/embeddings`: hosted
OpenAI-style APIs, Azure-style gateways (`openai_auth_header = "api-key"`), LiteLLM, vLLM, Ollama.
Attachments are not supported, so `conversion.backend = gemini` needs a Gemini transport.

```toml
[gemini]
transport = "openai"
openai_base_url = "https://llm.example.com/v1"
openai_api_key_env = "OPENAI_API_KEY"
generation_model = "your-model-name"
judge_model = "your-model-name"
verify_model = ""                      # the default "gemini-4-neon" exists only on Gemini transports
generation_thinking_level = ""         # empty sends no reasoning_effort
judge_thinking_level = ""
```

**AWS Bedrock (`bedrock`).** Uses the Converse API: the response schema is given to the model as one
tool it must call, which every Bedrock model with tool use supports (Anthropic Claude, Amazon Nova and others;
pick a Converse model id or inference profile). Install the optional client with
`pip install -e '.[bedrock]'`. Credentials come from boto3's standard chain (environment variables,
shared config or profile, instance role, or a Bedrock API key in `AWS_BEARER_TOKEN_BEDROCK`), never from
`config.toml`. PDF and image attachments are sent as document and image blocks. Embeddings support
Amazon Titan and Cohere Embed models. Bedrock has no sampling seed and ignores the thinking levels.

```toml
[gemini]
transport = "bedrock"
bedrock_region = "us-east-1"
generation_model = "anthropic.claude-3-5-sonnet-20241022-v2:0"   # or an inference-profile id
judge_model = "anthropic.claude-3-5-sonnet-20241022-v2:0"
verify_model = ""                                                # the default "gemini-4-neon" exists only on Gemini transports
bedrock_max_tokens = 8192
```

The `openai` and `bedrock` clients are tested offline with a local HTTP server and a fake Bedrock
client; they have not been run against a live endpoint here. Each endpoint (URL or region) gets its own
call and corpus caches, and no transport's secret is written to manifests.
The offline `report`, `review-export`, `review-merge`, `calibration-export`, and `calibration-merge`
commands do not initialize any model client and need no API key.

### Global CLI parameters

| Option | Default | Meaning |
|---|---|---|
| `--config PATH` | `config.toml` | TOML file. If the default is missing and `config.example.toml` exists, the command creates a copy and exits for review. |
| `--no-progress` | off | Disable progress bars for one run. |
| `--log-file PATH` | config value | Write operational logs here. |
| `--log-level LEVEL` | config value | Override logging verbosity for one run. |

```bash
chatbot-eval --config config.toml --no-progress --log-level INFO \
  evaluate-file --results ./results.xlsx
```

## Workflow 0: convert PDFs to Markdown

Markdown is the best input for this pipeline: headings, lists, and tables survive as plain text that
models read well, chunking can follow the structure, and each page keeps a `<!-- page: N -->`
marker so questions still cite page numbers. Plain PDF text extraction is not good enough for
Hebrew: extractors return right-to-left lines in visual (reversed) order, and table cells run
together. `convert-pdf` fixes both.

```bash
chatbot-eval --config config.toml convert-pdf --input ./pdfs --output ./knowledge_base_md
chatbot-eval --config config.toml generate --documents ./knowledge_base_md ...
```

The input folder layout is mirrored as `.md` files with front matter (`id`, `title`, `source`,
`pages`). The run manifest and `conversion_report.json` (method, verification scores, and warnings
per page) are written to `<output>/.alloy/`; hidden folders are never read as corpus, so the output
folder can be passed directly to `--documents`. Keep the PDFs out of that folder.

Converting one file, or a subset, into an existing output folder keeps the report entries of the other
files: `conversion_report.json` has one entry per `source`, replaced when that PDF is converted again;
an entry whose original PDF no longer exists is marked `"source_missing": true` (and listed in the
command's output), not kept as if current. Each entry records the `original` path. To put one file of a
corpus into the corpus layout, pass the corpus folder as `--root`.

**`local` backend (default, free, offline).** Rebuilds each line from character positions
(`pdfplumber`), converts right-to-left lines to logical order while keeping numbers, dates, URLs,
and English words intact, turns ruled tables into Markdown tables (right-to-left tables keep their
first column first), detects headings from font size and weight, removes running headers, footers,
and page numbers, keeps bullet and numbered lists, and reads two-column pages column by column.
Pages without a usable text layer (scans, unmapped fonts) are OCR'd with
[Tesseract](https://github.com/tesseract-ocr/tesseract) when it is installed with Hebrew data
(`apt install tesseract-ocr tesseract-ocr-heb`, or `brew install tesseract tesseract-lang`);
otherwise they are listed under `pages_needing_ocr`. Corpus PDFs passed to `generate` directly use
the same converter, without OCR.

**`gemini` backend (low cost, best for complex layouts and scans).** Sends `pages_per_call` pages at a
time as native PDF to `conversion.model`, together with the local text layer to pin exact spelling
and numbers. Every returned page is compared with the text layer: it must contain at least
`min_text_recall` of the text layer's words (not counting the lines and table cells that repeat at the top or
bottom of many pages of the document, such as a running header, D102), and at least `min_text_precision` of its own words must
appear there. A page that fails is retried alone, then replaced by the local result (`local_fallback`
in the report), so an omission or invented sentence never passes silently, unless the text layer
itself looks broken: Hebrew layers are often reversed, glued or have flipped numbers, and then the
model may be the one that is right. `conversion.trust` (`--trust`) decides: `auto` (default) scores
each layer (`layer_distrust_threshold`) and keeps the model's page, unretried, when the layer looks
broken; `model` always keeps it; `text_layer` is the strict rule above. Every page of the report
records `layer_score`, `signals`, `choice` (`model` or `text_layer`) and `reason`, and a page the
model kept although it disagrees stays `verified: false` and is listed under
`model_kept_despite_disagreement`. Pages without a text
layer cannot be checked and are reported as unverified. A page costs roughly 258 image tokens plus
the text layer in and about as many tokens out, on the order of a dollar per thousand pages with a
Flash-Lite model at 2026 prices; calls are seeded and cached like every other call, so re-running
costs nothing.

| Option | Required/default | Meaning |
|---|---|---|
| `--input PATH` | required | A PDF file, or a folder searched recursively for PDFs. |
| `--output DIR` | `outputs/markdown` | Destination folder for the Markdown (must be outside `--input`). |
| `--backend NAME` | `conversion.backend` | `local` or `gemini`. The local backend needs no API key. |
| `--pages-per-call N` | `conversion.pages_per_call` | Pages per Gemini call. |
| `--ocr MODE` | `conversion.ocr` | `auto` or `off`. |
| `--trust MODE` | `conversion.trust` | `auto`, `model` or `text_layer`: who wins when a Gemini page disagrees with the text layer. |
| `--only FILE...` | every PDF under `--input` | Convert just these PDFs (each inside `--input`); the report keeps the other files' entries. |
| `--root DIR` | `--input` (a file's own folder) | Folder the source names and the output layout are relative to; the input must be inside it. |
| `--max-concurrency N` | config value | Concurrent Gemini calls per document. |
| `--cache-dir DIR` / `--refresh-cache` / `--no-cache` / `--keep-stale-cache` | config value | Call-cache controls for the `gemini` backend. |

### Adding documents to a running corpus (`add-documents`)

A corpus keeps growing. `add-documents` takes new original files (PDF or Markdown) and does the four steps that
would otherwise be four commands, keeping each step's result in one JSON result (`stages.documents`, D97):

1. copies the files into the originals folder (an existing file is never changed; a *different* file of the same
   name is refused unless `--overwrite`; an identical one is left as it is and reported `unchanged`); a Markdown
   file is also copied into the Markdown folder, since it is its own knowledge-base text;
2. converts the PDFs into the Markdown folder in the folder's layout (`convert-pdf --only ... --root`), merging into
   its `conversion_report.json`;
3. runs `generate --merge-into SET --incremental --max-questions N`: only chunks the set's
   `chunk_fingerprints.json` has not seen get questions, and an edited file's questions are marked `needs_reground`;
4. exports the new rows with `review-export`.

Everything is checked before the first file is copied (unknown file types, name conflicts, a missing fingerprint file,
a missing folder). The earlier question set is never touched: the merged set is `OUTPUT/generated/silver_questions.jsonl`,
which is also the `--questions` of the next call (its folder holds the new fingerprints). Other outputs: `OUTPUT/new/`
(just the new rows), `OUTPUT/review/` (the reviewer's file), `OUTPUT/run_manifest.json`. A PDF that does not convert is
listed in the result (`convert.failures`); its original stays copied, and running again retries it.

```bash
chatbot-eval --config config.toml add-documents --files new1.pdf new2.md \
  --originals ./pdfs --markdown ./knowledge_base_md --questions ./outputs/current/silver_questions.jsonl \
  --output ./outputs/added-1 --max-questions 30
```

| Option | Required/default | Meaning |
|---|---|---|
| `--files FILE...` | required | The new originals: `.pdf`, `.md` or `.markdown`. |
| `--originals DIR` | required | The corpus's folder of original files. |
| `--markdown DIR` | required | The corpus's Markdown folder (what `generate --documents` reads); must be separate from the originals. |
| `--questions FILE` | required | The current question set; `chunk_fingerprints.json` must be in its folder. |
| `--output DIR` | required | Where the run writes (`generated/`, `new/`, `review/`, the manifest). |
| `--max-questions N` | required | The question budget for the new documents. |
| `--subfolder NAME` | none | Put the files in this subfolder of the originals and Markdown folders. |
| `--overwrite` | off | Replace a different file of the same name instead of refusing. |
| `--backend NAME` / `--pages-per-call N` / `--ocr MODE` / `--trust MODE` | `conversion.*` | As for `convert-pdf`. |
| `--incremental-refresh` / `--no-incremental-refresh` | `generation.incremental_refresh` | As for `generate --incremental` (D99): a broad question per topic with new chunks, and the set's topic names for the new questions. |
| `--hebrew-columns` | off | Hebrew column headers in the review file. |
| `--max-concurrency N` | config value | Concurrent conversion and generation calls. |
| `--cache-dir DIR` / `--refresh-cache` / `--no-cache` / `--keep-stale-cache` | config value | Cache controls, as for `generate`. |

## Workflow 1: generate a silver question set

### Automatic sizing (`plan`)

How many questions a knowledge base needs depends on how much it says, so Alloy can measure that
instead of guessing a `max_questions`:

```bash
chatbot-eval --config corpus_config.toml plan --documents corpus_knowledge_base --output outputs/plan
# review or edit outputs/plan/generation_plan.json, then:
chatbot-eval --config corpus_config.toml generate --documents corpus_knowledge_base \
  --plan outputs/plan/generation_plan.json --output outputs/questions --max-concurrency 6
```

The planner counts *information units* per chunk (distinct factual statements: sentences, list
items, table rows of at least four words) and builds the topic graph (cached; no question
generation). Each topic's canonical quota is the larger of

- **content**: every chunk gets at least one question, and a chunk with *u* units gets
  `round(u × coverage_target / claims_per_question)`, so dense chunks are covered more deeply; and
- **precision**: enough questions for a per-topic accuracy estimate within `margin_of_error`
  (25 at ±20%), capped at what the topic's content supports (`max_topic_coverage`).

Variations are `variation_share` of the canonical questions and boundary questions are
`unanswerable_ratio` of the set, at least `min_boundary_per_topic` per topic. The plan also suggests
topic granularity and window size for the corpus size (`plan --auto-graph` applies them). Set
`planning.user_facing_target` to fix the size of the set reviewers see instead: every topic's
canonical quota is scaled by the same factor (at least one each), and the rest follows from it. On corpus A
(85 chunks, ~1,400 units) it proposes ~420 questions; on corpus B (240 chunks, ~4,300 units) ~830.

`generation_plan.json` lists totals, per-topic `canonical` and `boundary` quotas with the rule
that set each, and the graph settings used. Edit any number; `generate --plan` uses the per-topic
numbers exactly and recomputes the totals from them. If documents or graph settings changed since
planning, the topics no longer match and `generate` asks you to re-plan. `generate --auto-plan`
plans and generates in one step and saves the plan in the output directory.

In theme mode the plan also stores the theme vocabulary its topics were built with, and
`generate --plan` and `add-broad --plan` reuse it instead of deriving a new one. After editing
documents, re-plan with `plan --themes-from <old generation_plan.json>` to keep the same themes: only
the edited documents are re-extracted and re-tagged, and unchanged themes keep their topics.

| `plan` option | Required/default | Meaning |
|---|---|---|
| `--documents DIR` | required | Document root to measure. |
| `--output DIR` | `outputs/plan` | Destination for `generation_plan.json`. |
| `--auto-graph` | off | Apply the suggested topic granularity and window size instead of the configured ones. |
| `--themes-from PATH` | unset | Earlier `generation_plan.json` whose theme vocabulary to keep. |
| `--max-concurrency N` | config value | Concurrent knowledge-graph extraction workers. |
| `--cache-dir DIR` / `--refresh-cache` / `--no-cache` / `--keep-stale-cache` | config value | Cache controls, as for `generate`. |

### Reproducibility

Given the same documents, settings, and seed, a run reproduces the same questions: model calls are
seeded, topic and boundary workers keep independent state and are merged in topic order (so
`--max-concurrency` does not change the result), and `--resume` replays the checkpointed responses.

### Generation logic

Generation is staged rather than performed with one unconstrained prompt:

1. **Ingest documents** by recursively finding supported files and normalizing their text.
2. **Create structure-aware overlapping chunks** with stable source IDs. Paragraph/heading boundaries,
   PDF page numbers, and DOCX table locations remain visible in provenance.
3. **Extract node signals** per document (entities, keyphrases, one-line summary) while treating
   document content as untrusted data. Extraction is per-document and cached, so a later run only
   re-extracts documents that were added or edited.
4. **Build the knowledge graph**: deterministic typed edges connect nodes that share entities
   (matched with Hebrew-aware, prefix- and gershayim-tolerant normalization), overlap on keyphrases,
   or are adjacent in the same document.
5. **Derive topics**: in the default `theme` mode, chunks sharing a controlled-vocabulary theme form
   one topic; in `entity` mode, topics are connected components over strong shared-entity edges. In
   both modes oversized topics are split by internal cohesion and a long tail of small ones is
   bin-packed, so no single hub entity fuses the whole corpus.
6. **Allocate quotas** in proportion to each topic's information units (countable statements in its
   chunks), within the minimum topic allocation and maximum topic share, or exactly as a
   `generation_plan.json` specifies.
7. **Assemble per-question evidence** as a bounded connected cluster of graph nodes (a topic's seed
   nodes plus their strongest neighbors), so related facts across chunks are presented together. A
   topic larger than `max_cluster_nodes` is split into contiguous evidence windows that share its
   quota, so every chunk of the topic is shown to the model rather than only its first nodes.
8. **Generate structured candidates** containing the question, answer, difficulty, type, rationale,
   exact source IDs, and verbatim supporting quotations.
9. **Validate provenance and enforce the configured answerable question-type targets** deterministically.
10. **Optionally verify answer completeness**: when `verify_answer_completeness` is enabled, each
    accepted answerable canonical candidate is re-checked against evidence re-selected for that
    specific question, so a reference answer that is still incomplete or wrong is corrected against the
    broader evidence or rejected. Verification outcomes are recorded in the generation diagnostics.
11. **Remove near-duplicates**, including matches from an optional previous silver set.
12. **Derive realistic user variations** from accepted canonical questions. Natural variants retain
    the same expected answer; deliberately ambiguous variants expect one focused follow-up question.
13. **Generate boundary cases** using the budget reserved for unanswerable questions, as a mix of
    `boundary_kind` values: `missing_detail` (in scope, answer not stated), `false_premise` (presumes
    a rule the corpus does not establish), and `out_of_scope`. With `verify_unanswerable`, each is
    re-checked against evidence retrieved from the whole corpus: the check sees the kind and the
    abstention answer (what the author believed is missing) and tries to answer from the evidence,
    so a detail stated in another document rejects the candidate (D121).
14. **Assign reproducible content-derived IDs** and export for human review with
    `review_status=pending`.

The command may return fewer questions than requested. This is expected when candidates are
duplicates, evidence cannot support the requested complexity, quotations are not verbatim, source
references are invalid, or the corpus lacks enough distinct material.

The total budget is divided into canonical answerable questions, user variations, and unanswerable
questions. Variants are children of canonical questions and never replace their provenance. The
generator does not create ambiguity by adding random spelling mistakes: it removes a meaningful
discriminator such as population, status, timeframe, or requested procedure.

### Corpus-analysis cache

All Gemini-backed workflows share a persistent, content-addressed cache. `generate` and
`generate-prompt` cache local document extraction/chunking and the corpus knowledge graph;
`evaluate-file` can cache inferred question topics; both evaluation workflows can cache optional
insights. Final prompt packages are also cached from the full corpus, configuration, prior-run
evidence, current prompt, model, transport, budgets, and generator implementation. A normal repeated
run skips matching reusable stages. Question generation and judging are not ordinary cache entries:
generation has an explicit interruption checkpoint and judging has its explicit `--resume` checkpoint.

The knowledge graph is rebuilt **incrementally**. Node signals (entities, keyphrases, summary) are
cached per document under that document's content hash, so adding, editing, or deleting a document
only re-extracts the documents that actually changed; unchanged documents reuse their cached signals
with no model calls. The assembled graph (deterministic edges plus labeled topics) is cached as a
unit keyed by the full node-signal set, so it is rebuilt only when the corpus or graph parameters
change. This keeps re-runs on a large, mostly-stable corpus cheap.

Every seeded structured model call (question generation, completeness, closed-book and boundary
checks, variations, judging, signal extraction) is also stored in a persistent, content-addressed
**call cache** (`<cache>/llm_calls/`), keyed by model, schema, and the full prompt; the file name
carries the transport, endpoint, seed, and call contract. Because a seeded identical call returns
the same response, serving it from disk costs no quality: re-running generation, changing a plan
for only some topics, or re-judging the same chatbot answers spends tokens only on calls whose
prompt actually changed. Unseeded runs (`gemini.seed = -1`) never use it, `--refresh-cache`
re-asks the model and replaces stored responses, and `--no-cache` bypasses it. The run manifest of
`generate` reports call-cache hits and misses.

Cache invalidation is based on supported document relative paths and SHA-256 content hashes,
chunk size/overlap, per-document node signals, graph and clustering parameters, Gemini model and
transport, cache schema, and the relevant implementation code. File modification timestamps are not
trusted. Changing any keyed input creates a new entry automatically; unchanged inputs reuse the
prior result.

Use `--refresh-cache` to ignore and atomically replace every matching workflow entry, including a
final prompt package, for
example after deciding an upstream model alias should be sampled again. Use `--no-cache` for a run
that must neither read nor write cache data. `--cache-dir` overrides the configured shared location.
`--refresh-cache` and `--no-cache` are mutually exclusive.

After each run the cache is **swept**: for every cache kind the run touched, entries that no longer
match the current corpus and settings are deleted, keeping only the keys the run actually used. This
stops superseded entries from accumulating (e.g. after a chunk-size change or a switch to theme mode,
each document's old node-signal entry would otherwise linger next to the new one). The sweep is
scoped to the kinds the command used, so a run keeps exactly what it needs and never removes an entry
a later step still relies on; the run manifest records how many entries were removed per kind. Pass
`--keep-stale-cache` to disable the sweep and retain every entry.

The cache is local and may contain extracted document text. Protect it like the source knowledge
base, do not commit it, and choose a suitably protected directory in production. The cache directory
must be outside `--documents`, preventing cache JSON from becoming corpus input. Corrupt or
schema-incompatible entries are logged and recomputed.

### Supported inputs

| Format | Behavior |
|---|---|
| `.txt`, `.md`, `.rst` | Read as UTF-8 with replacement for malformed characters. Markdown with `<!-- page: N -->` markers (from `convert-pdf`) keeps page-level locations. |
| `.csv` | Rows become pipe-separated blocks so row boundaries survive chunking. |
| `.json`, `.jsonl` | Read as structured or line-delimited text. |
| `.pdf` | Converted with the local `convert-pdf` backend (Hebrew reading order, tables, headings) with page-aware locations, without OCR. Scanned pages need `convert-pdf` with OCR or the `gemini` backend first: pages and files that yield no text are logged and listed under `cache.extraction` in the run manifest. |
| `.docx` | Paragraphs and tables are extracted as distinct structural sections. |

### Question types

| Value | Meaning | Validation |
|---|---|---|
| `basic_knowledge` | Explicit fact or procedure, usually from one source. | Requires evidence and quotations. |
| `topic_integration` | Combines multiple details within a topic. | Requires evidence and quotations. |
| `document_wide` | Integrates information across a document. | At least two chunks from one file. |
| `cross_document` | Integrates information from multiple documents. | Sources from at least two files. |
| `unanswerable` | Realistic nearby question unsupported by the corpus. | `answerable=false`, no quotations. |
| `personal_basic` | A direct question about the user's own profile data, answered from the persona (`generate-personal --personal-basic`). | Rejected by document-only generation. |
| `personal_integration` | A question whose answer depends on the user's profile and a document rule (`generate-personal`). | Rejected by document-only generation. |

The document-only `generate` command never produces personal types. `generate-personal` builds them
from a profile schema and synthetic personas, never real profiles (Workflow 8,
`docs/plans/personalized-questions.md`); the document-only path does not invent personal data or
infer it from ordinary documents.

### Question forms and expected behavior

Question complexity and user phrasing are separate dimensions. A `cross_document` question can be
canonical or naturally phrased; an ambiguous variant inherits the parent question's type and
evidence but changes the behavior expected from the chatbot.

| `question_form` | Meaning | `expected_behavior` |
|---|---|---|
| `canonical` | Clean, explicit review question generated directly from evidence. | `answer` for supported questions, `abstain` for boundary questions. |
| `natural_user` | How a real soldier types into a chat box: short (usually 4-10 words, about a third of the canonical length), first person or a situational opener, everyday words instead of official terms, one recognizable anchor term, and only the main part of a multi-part question. It may drop expert discriminators the canonical question spells out as long as the parent reference answer is still the natural, correct response. A rewrite that is not noticeably shorter than a non-trivial parent is rejected (`natural_not_simpler`). | The parent's task: `answer` (graded only on the reference claims it still asks for) or, for a boundary parent in `user_facing` mode, `abstain`. |
| `ambiguous` (`must_clarify`) | Plausible request missing a material discriminator, where a direct single-interpretation answer could be materially wrong or harmful. | `clarify`; `expected_answer` holds the ideal focused follow-up (only clarifying succeeds). |
| `ambiguous` (`answer_or_clarify`) | Plausible request missing a discriminator, but where the interpretations are all safe to present together, so a comprehensive answer covering every interpretation is just as good as clarifying. | `answer` against the parent's comprehensive reference, **and** a clarifying question is accepted too (`clarification_acceptable=true`; the focused follow-up is kept in `acceptable_clarification`). |
| `broad` | A very general question real users ask ("מה הזכויות שלי?", "אני חייל בודד, מה מגיע לי?", "מה יש לגבי דיור?") at `broad_level` corpus, population, or topic. Its reference claims are the main areas an overview names, each confirmed against the text of the documents it cites. | `answer`: correct when at least `min_key_points` areas are named correctly with no false claim (a long overview is not penalized); a focused clarifying question is accepted too. |

Every variant stores `parent_question_id`. This makes it possible to compare whether a chatbot can
handle both the clean formulation and realistic user language without treating the variants as
independent ground truth.

### Candidate validation

An answerable candidate is retained only when:

- all source IDs exist and are unique;
- a source and supporting quotation are present;
- each quotation occurs verbatim in its declared source after normalizing whitespace, Markdown
  emphasis/heading markers, invisible bidi marks, niqqud, and Hebrew/typographic quote variants
  (so `ש״ח` matches `ש"ח`); a reworded quotation is still rejected;
- every cited source has a quotation;
- document-wide/cross-document structure matches its declared type; and
- it is not a near-duplicate of an accepted or excluded question (token overlap after Hebrew prefix
  normalization, plus embedding similarity when `embedding_model` is set); and
- it contains distinct atomic `reference_claims` for stable claim-level judging.

Rejection counts are written to operational logs at `INFO` level and to the reviewable
`generation_diagnostics.json` artifact.

### Generate parameters

| Option | Required/default | Meaning |
|---|---|---|
| `--documents DIR` | required | Root folder scanned recursively for supported documents. |
| `--output DIR` | `outputs/questions` | Destination for the silver CSV and JSONL. |
| `--max-questions N` | config value | Positive total question ceiling. |
| `--topic TEXT` | unset | Give only the requested topic a non-zero quota. A discovered exact match reuses its mapped evidence; otherwise the evidence is the 12 best lexical matches for the text, and a text no chunk matches is an error. The match kind is in `generation_diagnostics.json` (`requested_topic`). |
| `--topic-count N` | total ceiling | Maximum requested questions for `--topic`, capped by `--max-questions`. No effect without `--topic`. |
| `--unanswerable-ratio R` | config value | Per-run boundary-question ratio in `[0, 1)`. |
| `--user-variation-ratio R` | config value | Share of the total budget used for derived user variants; `[0, 1)`. Set to `0` for canonical-only generation. |
| `--ambiguous-variation-share R` | config value | Share of variants expected to trigger clarification; `[0, 1]`. |
| `--verify-answer-completeness` / `--no-verify-answer-completeness` | config value | Enable or disable the per-question answer-completeness verification pass for this run, overriding `generation.verify_answer_completeness`. |
| `--merge-into PATH` | unset | Append the newly generated questions onto an existing silver CSV/JSONL. The existing questions are kept verbatim, including their IDs (reviewer decisions, grounding, and links to earlier evaluations preserved); near-duplicate new questions, and variants whose parent was dropped, are not added; new questions get IDs that cannot collide with existing ones. Pair with `--topic` to add a focused subset (e.g. a missing topic) to an already-reviewed set without regenerating it. |
| `--incremental` | off | With `--merge-into`, for after the documents changed: existing questions whose cited file is gone, or whose supporting quote no longer occurs in it, are set to `needs_reground` (with a note in `reviewer_notes`; rejected rows are left alone), and generation runs only for topics and windows made of chunks whose text the previous run did not have (`--max-questions` then counts those new questions). Needs the `chunk_fingerprints.json` that every `generate` run writes beside its question set; without it, regenerate once without this flag. When no chunk is new nothing is generated and no model is called. Boundary questions are not re-checked and kept questions keep their topic names (`docs/design/limitations.md`); the new questions get one broad question per topic that received new chunks and, for a topic about files the set already cites, the set's topic name (`--incremental-refresh`, on by default: `generation.incremental_refresh`, D99). Follow with `reground`. |
| `--incremental-refresh` / `--no-incremental-refresh` | `generation.incremental_refresh` | With `--incremental`: write (or not) the broad question per topic with new chunks and the topic-name inheritance. Counted under `incremental.topic_refresh` in `generation_diagnostics.json`: `broad` (topics, added), `relabelled` (new name to the set's name), `new_topics`, `ambiguous`. |
| `--exclude-questions PATH` | unset | Existing silver CSV/JSONL whose questions participate in deduplication. |
| `--resume` | off | Replay successful structured calls from a compatible generation checkpoint, then continue after the interrupted call. |
| `--checkpoint PATH` | `<output>/generation_checkpoint.jsonl` | Durable structured-call journal used by generation resume. |
| `--plan PATH` | unset | `generation_plan.json` from `plan` (possibly hand-edited): exact budgets, per-topic quotas, graph settings, and theme vocabulary, overriding `--max-questions` and the ratios. Cannot be combined with `--topic`. |
| `--auto-plan` | off | Plan and generate in one step; the plan is saved in the output directory. |
| `--max-concurrency N` | config value | Workers for graph extraction, per-topic generation, and embeddings; does not change the output. |
| `--cache-dir DIR` | config value | Override the shared local corpus-analysis cache directory. |
| `--refresh-cache` | off | Recompute and atomically replace matching chunk/topic entries. |
| `--no-cache` | off | Disable cache reads and writes for this run. |
| `--keep-stale-cache` | off | Keep superseded cache entries instead of sweeping them after the run. |

Representative run:

```bash
chatbot-eval --config config.toml generate \
  --documents ./knowledge_base \
  --max-questions 40 \
  --user-variation-ratio 0.30 \
  --ambiguous-variation-share 0.33 \
  --output ./outputs/questions
```

Topic-specific run:

```bash
chatbot-eval --config config.toml generate \
  --documents ./knowledge_base \
  --topic "תהליך אישור חופשה" \
  --topic-count 12 \
  --max-questions 12 \
  --output ./outputs/leave-questions
```

Add a focused topic to an already-reviewed set (generate only that topic and merge it in, keeping
the existing questions and their reviewer decisions):

```bash
chatbot-eval --config config.toml generate \
  --documents ./knowledge_base \
  --topic "שכר" \
  --topic-count 15 \
  --max-questions 15 \
  --merge-into ./outputs/questions/silver_questions.jsonl \
  --output ./outputs/questions-with-salary
```

Add questions for a new document to an existing set: generate from a folder that holds only the new
document, at the same relative path it has (or will have) under the main corpus root, so its source
IDs (`<relative path>#chunk-N`) match later `reground`, `revary --documents`, and `add-broad` runs on
the full corpus. Boundary questions from this run are checked only against the new document (even
with `verify_unanswerable`), so set the plan's `boundary` quotas to `0`, or review them against the
whole corpus. In a `user_facing` set, keep `generation.mode = "user_facing"` in the config.

```bash
mkdir -p ./new_doc_root/<same/subfolder>
cp ./knowledge_base/<same/subfolder>/new_page.md ./new_doc_root/<same/subfolder>/
chatbot-eval --config config.toml plan --documents ./new_doc_root --output ./outputs/plan-new-page
# optional: edit outputs/plan-new-page/generation_plan.json (e.g. boundary quotas to 0)
chatbot-eval --config config.toml generate --documents ./new_doc_root \
  --plan ./outputs/plan-new-page/generation_plan.json \
  --merge-into ./outputs/questions-reviewed/silver_questions.jsonl \
  --output ./outputs/questions-with-new-page
```

Exclude previously reviewed, rejected, or deleted questions:

```bash
chatbot-eval --config config.toml generate \
  --documents ./knowledge_base \
  --exclude-questions ./previous/silver_questions.csv \
  --max-questions 40 \
  --output ./outputs/questions-v2
```

To continue an interrupted generation without paying again for successful structured calls, repeat
the same command and add `--resume`. Alloy verifies document content, generation options, model,
transport, and implementation before replaying responses. Without `--resume`, the checkpoint is
replaced and the run remains fresh. Retry rounds now receive bounded rejection reasons so they can
avoid repeating candidates with invalid quotations, sources, types, or duplicates. Generation
`--resume` and `--refresh-cache` are mutually exclusive because refreshed topics could change every
downstream prompt.

### Silver-set outputs and review

`silver_questions.csv` is UTF-8 with a BOM for convenient Excel use. It contains:

- identity/content: `id`, `topic`, `question`, `expected_answer`, `answerable`;
- metadata: `difficulty`, `question_type`, `question_form`, `expected_behavior`,
  `parent_question_id`, `rationale`;
- provenance: `source_ids`, `source_files`, `source_locations`, `source_excerpts`,
  `supporting_quotes`;
- review: `review_status`, `reviewer_notes`.

`supporting_quotes` is JSON inside the CSV cell. `silver_questions.jsonl` preserves nested values
without flattening.

`chunk_fingerprints.json` maps each chunk id to a hash of its normalized text; `--incremental` reads it from the folder of the `--merge-into` set to find new chunks. With `--incremental`, `generation_diagnostics.json` also has an `incremental` object (new chunk count, stale questions with reasons, ids marked).

`generation_diagnostics.json` records the requested and accepted totals, accepted distributions,
candidate rejection counts, unallocated capacity and its reason, topic quotas, and the source IDs
actually rendered for each topic. `degraded` lists embedding features switched off after repeated
failures (`dense_retrieval_disabled`, `semantic_dedup_disabled`; empty when none), because those
change the result. The same object is embedded in `run_manifest.json`, and the
artifact is listed in the manifest output inventory with its size and SHA-256 hash. A
`boundary_evidence_scope` value of `cluster_excerpts` means boundary candidates were checked only
against the excerpts rendered for their generation calls; it does not claim that every passage in
the corpus was searched for an answer. `cluster_excerpts+corpus_retrieval_check` means
`verify_unanswerable` additionally re-checked each one against evidence retrieved from the whole
corpus (still a retrieval sample, not an exhaustive proof). When no boundary cases were requested,
the value is `not_requested`.

Reviewers should confirm the user need, reference answer, sources, and quotations; edit as needed;
then set `review_status` to `approved` or `rejected`. Keep rejected/deleted questions in an exclusion
file if they must not reappear. Do not rename required CSV columns if the module will read the file.

Editing `silver_questions.csv` directly is possible but noisy: it carries provenance JSON,
verbatim supporting quotes, atomic reference claims, and CSV-escape metadata that a reviewer does
not need and can accidentally break. The review workflow below is the recommended path when a human
will read and edit the set.

## Workflow 2: human review round-trip

This workflow separates *reviewing* from *storing*. `review-export` writes a small, readable file
with only the columns a reviewer changes; `review-merge` reapplies those edits onto the original
technical set so no provenance is lost.

```text
silver_questions.jsonl (canonical, all technical columns)
        |
        v   review-export
questions_for_review.csv   (editable: readable columns only)
questions_for_review.md    (read-only pretty view)
        |   humans edit, delete rows, set review_status/reviewer_notes
        v   review-merge  (canonical + edited review file)
silver_questions.csv/.jsonl (full technical set, reviewer decisions applied)  -> evaluate
```

### Why a sidecar instead of editing the canonical file

The canonical JSONL stays the single source of truth for every technical field, so the review file
never has to reconstruct provenance. Rows are matched by the stable `id`, which the reviewer must
not edit. On merge, the canonical record is copied and only the reviewer-editable fields are
overlaid.

### review-export

```bash
chatbot-eval --config config.toml review-export \
  --questions ./outputs/questions/silver_questions.jsonl \
  --output ./outputs/review
```

`questions_for_review.csv` contains `id`, `topic`, `question`, `expected_answer`, `answerable`,
`question_form`, `expected_behavior`, `difficulty`, read-only context columns (`parent_question`
and `parent_question_id` for variants, `boundary_kind` for unanswerable questions, `acceptable_clarification` for ambiguous
variants, `closed_book_answerable`, `sources_readable`, `supporting_quotes_readable`), and the
decision columns `review_status` and
`reviewer_notes`, and the editable `source_hint` (where the answer is: document or page names,
links, or the relevant passage; `reground` uses it to find the evidence). `questions_for_review.md` is a formatted, read-only view for reading only.

| Option | Required/default | Meaning |
|---|---|---|
| `--questions PATH` | required | Silver CSV or JSONL to export for review. |
| `--output DIR` | `outputs/review` | Destination for the review CSV and `.md`. |
| `--name STEM` | `questions_for_review` | Base filename (stem) for the exported CSV/`.md`, e.g. `questions_for_review_corpus_a`, so per-corpus exports do not need manual renaming. Unsafe characters are stripped. |
| `--hebrew-columns` | off | Write Hebrew column headers for Hebrew-speaking reviewers. The `id` column keeps its English name because it is the machine join key. `review-merge` reads either language, so this choice is purely cosmetic. |
| `--include-anchors` | off | Also export anchor rows. By default anchors are not reviewed as separate rows: each user phrasing shows its anchor's text in `parent_question`. `review-merge` keeps every anchor whose variant survived review, and `evaluate --approved-only` includes an anchor when its variant is approved. |

### review-merge

```bash
chatbot-eval --config config.toml review-merge \
  --canonical ./outputs/questions/silver_questions.jsonl \
  --review ./outputs/review/questions_for_review.csv \
  --output ./outputs/questions-reviewed
```

| Option | Required/default | Meaning |
|---|---|---|
| `--canonical PATH` | required | Original silver JSONL/CSV that holds all technical columns. |
| `--review PATH` | required | The edited `questions_for_review.csv`. |
| `--output DIR` | `outputs/questions-reviewed` | Destination for the merged silver CSV/JSONL. |

Merge rules, chosen to preserve as much technical information as possible:

- **Status/notes and light content edits** (`topic`, `question`, `expected_answer`, `answerable`,
  `question_form`, `expected_behavior`, `difficulty`) are overlaid onto the canonical record. All
  other technical columns are kept verbatim.
- **Rows the reviewer removed** from the review file are treated as intentional deletions and
  dropped from the merged set.
- **Rows whose `question` or `expected_answer` text was edited** keep their stored sources, quotes,
  and claims (nothing is discarded), but the row is flagged: a note is appended and an `approved`
  status is downgraded to `needs_reground`, because the stored grounding may no longer match the new
  text.

`needs_reground` is a signal, not an automatic action during evaluation. `review_status` affects
evaluation in exactly one way: `evaluate --approved-only` keeps only rows whose status is `approved`,
so a `needs_reground` row is excluded there and included (with its stale grounding) in a plain
`evaluate` run. Nothing in the evaluation pipeline regenerates grounding on its own. To refresh the
grounding of flagged questions, use the dedicated `reground` command (Workflow 3 below), which
regenerates their sources, supporting quotes, and reference claims from the documents and resets them
to `pending` for a fresh approval.
- **Rows whose `expected_behavior` was changed** have their hidden task fields aligned with the new
  task: `answerable` follows the behavior, `question_type` becomes `unanswerable` for an abstention
  task (and a real type when a boundary question becomes an answer task), and a task that is no
  longer an answer drops its reference claims and quotes. A row that becomes an answer task has no
  grounding yet, so it is flagged like a factual edit (`approved` becomes `needs_reground`).
- **Rows with an `id` not in the canonical set** are rejected, except questions a reviewer added in
  the review app (`Q-manual-...`): they become new `natural_user` (or `canonical`) answer questions
  with `review_status=needs_reground` and no grounding yet, so `reground` grounds them, using their
  `source_hint`. A manual row without a question or expected answer is skipped and listed in
  `manual_skipped`. Duplicate `id`s in the review file are also rejected.

A `merge_diagnostics` block (removed / edited / factual-edit counts, unknown IDs) is printed and
recorded in `run_manifest.json`. The merged `silver_questions.csv`/`.jsonl` flows directly into
`evaluate` or `evaluate --approved-only`.

## Workflow 2b: calibrate the judge against two human reviewers

Every rate in a report is only as good as the judge behind it. `calibration-export` draws a sample
of a finished evaluation for two reviewers who classify each answer without seeing the judge's
verdict; `calibration-merge` then measures the agreement. Both run offline and call no model.

The sample is stratified by the judge's outcome plus the rows it was unsure about (`votes_disagree`,
`requires_verification`, a claim overturned by the second pass). The rare strata (hallucination,
`votes_disagree`, `requires_verification`, `overturned`) are oversampled by `--oversample-factor` so
the safety claim gets enough rows, and every stratum keeps a floor (`--min-per-stratum`). Chatbot
and judge errors and anchor rows (unless `evaluation.canonical_scoring = "include"`) are not part of
the population. The sampling probabilities go to a sidecar, so `calibration-merge` can weight the
rows back to the population.

### calibration-export

```bash
chatbot-eval --config config.toml calibration-export \
  --results ./outputs/evaluation --output ./outputs/calibration
```

| Option | Required/default | Meaning |
|---|---|---|
| `--results PATH` | required | Evaluation output directory or `evaluation_details.jsonl` to sample. |
| `--output DIR` | `outputs/calibration` | Destination for the reviewer CSV, the sampling sidecar and the guide. |
| `--sample-size N` | `150` | Rows to sample. 150-200 gives roughly ±0.1 on kappa. A run with fewer judged rows is sampled whole. |
| `--min-per-stratum N` | `5` | Rows each stratum contributes at least (all of it when smaller). |
| `--oversample-factor X` | `5.0` | How many times its share the rare strata get; at least 1. |
| `--seed N` | `0` | Sampling seed: the same run and options always draw the same rows. |
| `--hebrew-columns` | off | Hebrew column headers for the reviewers (`id` stays English). `calibration-merge` reads either language. |

Give each reviewer a copy of `calibration_sample.csv`: it holds the question, expected answer,
chatbot answer and evidence, plus the columns `reviewer_1_outcome`, `reviewer_2_outcome` and
`adjudicated_outcome` (for rows where the reviewers disagree). The outcome cell takes a code or its
Hebrew label; `calibration_guide.md` lists them. Keep `calibration_sampling.json` from the reviewers.

### calibration-merge

```bash
chatbot-eval --config config.toml calibration-merge \
  --results ./outputs/evaluation \
  --review ./outputs/calibration/calibration_sample.csv \
  --output ./outputs/calibration-report
```

| Option | Required/default | Meaning |
|---|---|---|
| `--results PATH` | required | The same evaluation that was sampled. |
| `--review PATH...` | required | Filled `calibration_sample.csv`; several files (one per reviewer) are combined cell by cell, and a cell filled differently in two files is an error. |
| `--sampling PATH` | `calibration_sampling.json` next to the first `--review` | The sidecar from `calibration-export`. |
| `--output DIR` | `outputs/calibration-report` | Destination for `calibration_report.md` and `.json`. |

The reference label of a row is the adjudicated outcome, else the outcome both reviewers gave, else
(flagged `single_reviewer`) the only reviewer's. Rows where two reviewers disagree and nobody
adjudicated are left out as `unresolved`; empty rows are `unlabeled`. The report gives, for the full
taxonomy and for the binary targets `hallucination` and `success` (the pipeline-success outcomes):
human-human and judge-human Cohen's kappa, the confusion matrix, precision and recall of the judge
with Wilson intervals, and the population rate the judge reports next to the one the humans imply.
Every statistic appears unweighted (on the sample) and weighted by inverse sampling probability (the
population view); weighted intervals use the effective sample size and are approximate. A warning
lists strata with no labeled row and sampled rows whose stratum no longer matches the run.

## Workflow 3: re-ground human-edited questions

When a reviewer edits a question or its expected answer, `review-merge` flags the row
`needs_reground` because the stored sources, supporting quotes, and reference claims may no longer
match the new text. `reground` refreshes that grounding and never rewrites the question; it rewrites
the answer only when the documents do not support it as written (below). It reuses the same evidence selection and the same deterministic validation as `generate`
(verbatim-quote checks, source-ID existence, per-type document/cross-document constraints), so a
regrounded question is grounded to the same standard as a freshly generated one.

```bash
chatbot-eval --config config.toml reground \
  --questions ./outputs/questions-reviewed/silver_questions.jsonl \
  --documents ./knowledge_base \
  --output ./outputs/questions-regrounded
```

For each targeted question the model receives the fixed question and expected answer plus candidate
document chunks (ranked by overlap with the edited text, and always including any previously cited
sources), and must return fresh `source_ids`, verbatim `supporting_quotes`, and `reference_claims`
for that exact question. The question and answer are never re-typed by the model: the candidate is
built in code from the fixed text. If the grounding fails validation (an unsupported extra detail, a
number or wording the documents do not have), the answer is rewritten from the documents instead of
refused: the completeness check runs on it against evidence ranked by the question, and a supported
answer replaces the team's, with `reference_rewritten` recorded and the team's answer appended to
`reviewer_notes`. The row is left untouched, with the reason recorded, only when the documents
support no answer (or with `--no-rewrite`). Every changed row is reset to `review_status=pending`
so a human re-approves it before evaluation; review the rewritten ones first.

A reviewer's `source_hint` guides the evidence search. Documents it names by file name, page link
(the page slug), front-matter `id`, or title contribute their chunks most related to the question,
and any passage it quotes (20+ characters, matched after normalizing formatting and quote marks)
puts the chunk containing it first. The hint is also shown to the model, but only as a locator:
quotes must still come verbatim from the evidence.

| Option | Required/default | Meaning |
|---|---|---|
| `--questions PATH` | required | Silver CSV/JSONL containing the questions to re-ground. |
| `--documents DIR` | required | Document root the questions were generated from. |
| `--output DIR` | `outputs/questions-regrounded` | Destination for the regrounded silver CSV/JSONL. |
| `--all` | off | Re-ground every answerable answer-task question, not only those marked `needs_reground`. |
| `--ids LIST\|FILE` | all selected | Limit the run to these question ids (a comma-separated list or a file with one id per line), for example the broad questions an earlier `--question-fit` could not refit. |
| `--question-fit` | off | Rebuild what each broad question and each graded variant (natural, and answer-or-clarify ambiguous, with a parent in the set) is graded on, from its own wording; the text never changes (D126). Broad questions get new key points written from the passages retrieved for the question (`--evidence-limit`, default 24) and its current sources, checked for support and for answering the question (the check always sees the passages a point cites; an area the question names that the documents do not cover is kept as a sentence in the reference answer and flagged in `reviewer_notes`, since the question was already asked); variants get the parent's claims they ask for re-selected. Changed rows become `pending` with the old points in `reviewer_notes`; the manifest's `question_fit` block counts outcomes (`broad_refitted`, `claims_refitted`, `unchanged`, `refit_rejected:...`). Not with `--boundary` or `--all`. |
| `--boundary` | off | Re-check every abstention question (all `expected_behavior=abstain` rows, canonical and variants) against the whole corpus instead of re-grounding answer questions. One the documents answer becomes an answer task (see below). Not with `--all`. |
| `--evidence-limit N` | `12`; with `--boundary`, `generation.unanswerable_evidence_limit` (`16`) | Maximum candidate chunks offered to the model per question. Raise it when the true evidence is not ranked into the default window. |
| `--max-concurrency N` | `evaluation.max_concurrency` | Questions re-grounded or re-checked at the same time; the output order is unchanged. |
| `--no-rewrite` | off | Refuse an answer that cannot be grounded as written (left unchanged with the reason) instead of rewriting it from the documents. |
| `--cache-dir DIR` / `--refresh-cache` / `--no-cache` | config value | Shared document-analysis cache controls (chunking is cached and reused). |

Only answerable answer-task questions can be regrounded. Clarification, abstention, and unanswerable
questions have no factual claims and are skipped with a recorded reason.

**Abstention questions the documents answer (`--boundary`, D121).** A boundary question is written from one
passage, so the detail it calls missing is sometimes stated in another document. `reground --boundary`
re-checks each abstention question against evidence retrieved from the whole corpus by its text: the model is
told what the author believed is missing and drafts an answer with verbatim quotes. When the draft passes the
same quote and source validation as generation and (with `generation.verify_answer_completeness`) the
completeness check, the question becomes an answer task: the draft is the new reference with its claims,
quotes and sources, `answerable=true`, `question_type` `basic_knowledge` (or `cross_document` when the quotes
come from several files), no `boundary_kind`, `review_status=pending`, and the abstention answer kept in
`reviewer_notes` (`boundary_reclassified: ...`). The question text and id never change. The manifest's
`boundary` block counts the outcomes (`boundary_reclassified`, `still_unanswerable`,
`answerable_but_<reason>` when the model found an answer that does not validate, `no_evidence_or_check_failed`),
lists the ids per outcome, and lists question/variant pairs that got different verdicts
(`family_disagreements`) for a reviewer to settle. To re-judge saved answers with the corrected labels, rebuild
the `evaluate-file` input from the new set and run it with `--resume --rejudge-changed` on a copy of the old
checkpoint: only rows whose question changed are judged again. A `run_manifest.json`
records how many were regrounded, which were rewritten (`rewritten`, `rewritten_ids`), how many failed, and why. Questions that could not be regrounded
keep their `needs_reground` status so they remain visible.

## Workflow 3b: regenerate user variations only

`revary` refreshes only the derived user variations on an existing silver set. It keeps the reviewed
canonical questions and the boundary/unanswerable questions untouched, drops the existing
natural-user and ambiguous variants, and generates fresh ones from the canonical questions. Use it
after improving variation quality (or to re-roll variants) without paying to rebuild the knowledge
graph or regenerate the reviewed canonical set.

```bash
chatbot-eval --config config.toml revary \
  --questions ./outputs/questions/silver_questions.jsonl \
  --output ./outputs/questions-revaried
```

| Option | Required/default | Meaning |
|---|---|---|
| `--questions PATH` | required | Silver CSV/JSONL whose variations should be regenerated. |
| `--output DIR` | `outputs/questions-revaried` | Destination for the refreshed silver CSV/JSONL. |
| `--variation-count N` | previous count | Total variants to generate; defaults to the number previously present, preserving the mix size. In `user_facing` mode every parent gets a natural phrasing regardless, and this only sizes the ambiguous variants (`N x share`); the default keeps the previous number of ambiguous variants. |
| `--ambiguous-variation-share R` | config value | Share of variants that should be ambiguous; `[0, 1]`. |
| `--exclude-questions PATH` | unset | Existing silver CSV/JSONL whose questions must not be reproduced as variants. |
| `--mode MODE` | `generation.mode` | `user_facing` gives every canonical and boundary question one natural phrasing and marks the canonical forms as anchors. |
| `--keep-existing` | off | Keep the existing variants (with their review state) and only add what is missing, e.g. a natural phrasing for every parent that has none. |
| `--documents DIR` | unset | With `generation.verify_unanswerable`, each boundary rewrite is re-checked against the whole corpus and rejected (`boundary_variant_answerable`) if the looser wording became answerable. |

A natural variant often asks only the main part of a multi-part question, so the model also names
which of the parent's reference claims the shorter question still asks for (`kept_claim_ids`); the
variant is graded only on those (an invalid ID rejects it as `invalid_kept_claims`, an empty list as
`missing_kept_claims`, D126). `answer_or_clarify` ambiguous variants name their claims the same way. Boundary
rewrites keep the parent's abstain task and `boundary_kind`.

New variants are written with `review_status=pending` and (for ambiguous ones) classified as
`must_clarify` or `answer_or_clarify`; review and approve them before evaluating. A
`revary_diagnostics` block records how many canonical questions were kept, how many old variants
were dropped, and the new variant mix.

## Workflow 3c: add broad overview questions

`add-broad` adds `broad` questions to an existing set without regenerating it (existing broad
questions are replaced). It reuses the cached chunks and knowledge graph; pass the plan the set was
generated with so the same topics are used.

```bash
chatbot-eval --config config.toml add-broad \
  --questions ./outputs/questions/silver_questions.jsonl \
  --documents ./knowledge_base --plan ./outputs/plan/generation_plan.json \
  --output ./outputs/questions-broad
```

| `add-broad` option | Required/default | Meaning |
|---|---|---|
| `--questions PATH` | required | Silver CSV/JSONL to extend; its existing broad questions are replaced. |
| `--documents DIR` | required | Document root the set was generated from. |
| `--output DIR` | `outputs/questions-broad` | Destination for the extended set. |
| `--plan PATH` | unset | The plan the set was generated with, so the same graph settings, themes, and topics are used. |
| `--max-concurrency N` | config value | Concurrent broad-question calls. |

The manifest's `broad_diagnostics` lists questions added per level and rejections
(`broad_point_without_document`, `broad_point_unsupported`, `broad_too_few_supported_points`,
`broad_level_over_budget`, `broad_duplicate`). In the review file, `key_points_readable` lists the
confirmed areas and how many a correct answer must name.

## Workflow 4: evaluate a live chatbot

The generic adapter sends one sequential HTTP `POST` per question. Defaults:

```jsonc
// request
{"question": "the reviewed question"}

// response
{"answer": "the chatbot answer", "retrieved_context": "retrieved chunks"}
```

Nested response fields use dotted paths. For `{"data":{"message":{"answer":"..."}}}`, use
`--answer-field data.message.answer`.

### Evaluate parameters

| Option | Required/default | Meaning |
|---|---|---|
| `--questions PATH` | required | Silver CSV or JSONL. |
| `--chatbot-url URL` | required | JSON-over-HTTP endpoint. |
| `--deployment-id ID` | empty | Optional nonsecret deployment/model/tenant identity included in the evaluation contract and resume fingerprint. Change it when routing or deployed behavior changes. |
| `--output DIR` | `outputs/evaluation` | Output directory. |
| `--question-field NAME` | `question` | Request property containing the question; not a dotted request path. |
| `--answer-field PATH` | `answer` | Dotted response path for the answer. |
| `--context-field PATH` | `retrieved_context` | Dotted response path for retrieved context. Missing context is allowed. |
| `--header Name=Value` | none | Additional HTTP header; repeatable. Environment variables are expanded. |
| `--approved-only` | off | Evaluate only `review_status=approved` rows, case-insensitively. |
| `--generate-insights` | off | Add one cross-result Gemini analysis in Hebrew. |
| `--hide-correct-answer-metrics` | off | Hide two correctness indicators in HTML; underlying data is preserved. |
| `--resume` | off | Reuse completed records from a compatible checkpoint. |
| `--checkpoint PATH` | `<output>/evaluation_checkpoint.jsonl` | Append-only per-question checkpoint. |
| `--compare-with PATH` | unset | Previous Alloy output directory or `evaluation_details.jsonl`; adds aggregate and matched-question comparison to the report. |
| `--soft-compare` | off | Show approximate deltas on matched questions even when the benchmark or evaluation contract changed. Warnings still appear but are framed as informational. Requires `--compare-with`. |
| `--retry-errors` | off | With `--resume`, retry prior `chatbot_error` and `judge_error` rows while preserving successful rows. |
| `--rejudge-changed` | off | With `--resume`, evaluate again the questions whose input changed since the checkpoint (a reviewed or relabelled question) instead of failing the resume; the rest are kept (D122). A changed evaluation contract still fails. |
| `--max-concurrency N` | `evaluation.max_concurrency` (`1`) | Opt-in concurrent chatbot/judge workers; output order remains the question-file order. |
| `--documents DIR` | off | Document root the questions were generated from. The judge then reads full source chunks (not the stored 500-character excerpts) and `evaluation.judge_kb_passages` knowledge-base passages retrieved for each question and answer, so true added details can be verified. Must be outside `--output`; the chunking uses `generation.chunk_chars` and `chunk_overlap_chars`. |
| `--judge-samples N` | config value (`2`) | Override `evaluation.judge_samples`: judge uncertain rows N times in all (1 to 10) and check the union of the claims once; `1` makes no extra sample. |
| `--persona-delivery user_line\|prompt_prefix\|none` | required when the set has personal questions | How a personal question's profile reaches the chatbot (D44): `user_line` sends `user_info` in the request property named by `--user-line-field`; `prompt_prefix` prepends a Hebrew preamble to the question text; `none` asks the bare question (the control). Never defaulted: the strategy changes what is measured. Record the choice with the run and compare it to a `none` run with `--compare-with`. |
| `--user-line-field NAME` | required with `user_line` | Flat request property that carries the profile line, e.g. the platform's user-info field; rejected with any other delivery. |
| `--cache-dir DIR` | config value | Cache location used for optional insights. |
| `--refresh-cache` | off | Recompute matching cached insights. |
| `--no-cache` | off | Do not read or write cached insights. |

```bash
chatbot-eval --config config.toml evaluate \
  --questions ./outputs/questions/silver_questions.csv \
  --approved-only \
  --chatbot-url http://localhost:8080/ask \
  --answer-field data.answer \
  --context-field data.retrieved_context \
  --header 'Authorization=Bearer $CHATBOT_TOKEN' \
  --output ./outputs/run-001
```

To continue an interrupted run, repeat the same command with `--resume` and the same output
directory (or the same explicit `--checkpoint` path):

```bash
chatbot-eval --config config.toml evaluate \
  --questions ./outputs/questions/silver_questions.csv \
  --approved-only \
  --chatbot-url http://localhost:8080/ask \
  --output ./outputs/run-001 \
  --resume
```

Resume compatibility includes the judge model and implementation, transport, judge input limits,
endpoint hash, response-field mapping, header names, chatbot retry/size settings, and concurrency.
Changed contracts are rejected rather than silently mixing results. Authentication header values
are never written to checkpoints or manifests. `--retry-errors` deliberately reprocesses only prior
infrastructure/judge failures; ordinary completed results remain unchanged.
`--retry-errors` is rejected unless `--resume` is also present.
Evaluation checkpoints created before version 0.7 do not contain a contract signature and therefore
cannot be resumed under 0.7; start one fresh run to create the strengthened format.

Timeouts, connection failures, invalid JSON, unexpected content types, oversized responses, and
missing answer fields become categorized `chatbot_error` records and are excluded from quality
denominators. The generic adapter retries only transient failures with bounded exponential backoff,
honors `Retry-After`, and supports optional pacing. Production fleet adapters should still own
authentication, idempotency, sessions, and organization-specific formats.

## Workflow 5: evaluate a premade Q&A file

This workflow never contacts the chatbot. It reads saved rows, preserves recognizable API failures
as `chatbot_error`, and sends usable rows to the same judge used for live evaluation.

Supported formats are `.xlsx`, `.csv`, and `.jsonl`. Excel uses the active sheet unless `--sheet` is
specified. The first row must contain headers.

Required fields are question, expected/reference answer, and chatbot answer. Optional fields are
retrieved source/context, external ID, topic, answerability, and explicit error text.

| Logical field | Example auto-detected aliases |
|---|---|
| Question | `question`, `prompt`, `query`, `שאלה` |
| Expected answer | `expected_answer`, `reference_answer`, `תשובה צפויה` |
| Chatbot answer | `answer`, `response`, `model_answer`, `תשובה מהמודל` |
| Retrieved source | `source`, `evidence`, `context`, `retrieved_context`, `מקור` |
| ID | `id`, `question_id`, `messageId` |
| Topic | `topic`, `category`, `נושא` |
| Expected behavior | `expected_behavior`, `target_behavior` |
| Question form | `question_form`, `form` |
| Parent question ID | `parent_question_id`, `parent_id`, `source_question_id` |
| Question type | `question_type`, `type`, `kind` |
| Difficulty | `difficulty`, `complexity` |
| Reference claims | `reference_claims`, `gold_claims`, `required_claims` |
| Supporting quotes | `supporting_quotes`, `evidence_quotes` |
| Explicit reference sources | `reference_sources`, `reference_sources_json`, `gold_sources`, `gold_evidence`, `sources_json` |

Explicit mappings are recommended for stable production jobs.

### Evaluate-file parameters

| Option | Required/default | Meaning |
|---|---|---|
| `--results PATH` | required | Input `.xlsx`, `.csv`, or `.jsonl`. |
| `--sheet NAME` | active sheet | Excel worksheet; ignored for CSV/JSONL. |
| `--output DIR` | `outputs/file-evaluation` | Output directory. |
| `--column FIELD=HEADER` | auto | Repeatable. Use the file header `HEADER` for the field `FIELD` instead of the automatic match by alias. Fields (`-` may stand for `_`): `question` (question text), `expected_answer` (reference answer), `answer` (saved chatbot answer), `source` (retrieved context for retrieval diagnostics), `id` (external ID, used as the question ID when its value is unique in the file; otherwise the ID is derived from the normalized question text), `topic` (missing values become `לא סווג`), `answerable` (true/false, 1/0, or yes/no; defaults to true), `error` (stored error; such rows bypass judging), `expected_behavior` (`answer`, `clarify` or `abstain`), `question_form` (`canonical`, `natural_user`, `ambiguous` or `broad`), `parent_question_id` (external parent ID, resolved to the imported parent row's Alloy ID), `question_type` (for example `basic_knowledge` or `document_wide`), `difficulty`, `reference_claims` (JSON array of atomic claims), `supporting_quotes` (JSON array of `{source_id, quote}`) and `reference_sources` (JSON array of explicit gold `{source_id, file, location, excerpt}` objects). An unknown field, a repeated field or a text without `=` fails with every problem named. The 16 former `--question-column`-style options were replaced by this one; using one prints which `--column` to use instead. |
| `--infer-topics` | off | Infer broad Hebrew topics for unclassified rows, bounded by both 250 rows and 60,000 rendered characters per batch. |
| `--generate-insights` | off | Write and embed optional cross-result insights. |
| `--hide-correct-answer-metrics` | off | Hide correctness presentation metrics but retain data. |
| `--strict` | off | Reject the entire import if any row is invalid instead of logging and skipping invalid rows. |
| `--resume` | off | Reuse completed rows whose imported inputs still match. |
| `--checkpoint PATH` | `<output>/evaluation_checkpoint.jsonl` | Append-only per-question checkpoint. |
| `--compare-with PATH` | unset | Previous Alloy output directory or `evaluation_details.jsonl`; adds comparison to the report. Questions of a run made before D33 (ids `ROW00042`) are paired with the same question text in the new run. |
| `--soft-compare` | off | Show approximate deltas on matched questions even when the benchmark or evaluation contract changed. Warnings still appear but are framed as informational. Requires `--compare-with`. |
| `--retry-errors` | off | With `--resume`, retry prior judge errors while preserving imported chatbot errors and successful rows. |
| `--rejudge-changed` | off | With `--resume`, judge again the rows whose question or answer changed since the checkpoint (for example after `review-merge` or `reground --boundary`) instead of failing the resume; unchanged rows are kept (D122). A row read from a renamed file is not a changed row. |
| `--max-concurrency N` | `evaluation.max_concurrency` (`1`) | Opt-in concurrent judge workers; final row order remains stable. |
| `--documents DIR` | off | Document root the questions were generated from. The judge then reads full source chunks (not the stored 500-character excerpts) and `evaluation.judge_kb_passages` knowledge-base passages retrieved for each question and answer, so true added details can be verified. Must be outside `--output`; the chunking uses `generation.chunk_chars` and `chunk_overlap_chars`. |
| `--judge-samples N` | config value (`2`) | Override `evaluation.judge_samples`: judge uncertain rows N times in all (1 to 10) and check the union of the claims once; `1` makes no extra sample. |
| `--persona-delivery prompt_prefix\|user_line\|none` | required when a personal row has no `persona_delivery` value | How the file's personal questions (rows with a `persona_id`) reached the chatbot, for rows whose `persona_delivery` column is empty; a column value wins. It is recorded in the results, and the report compares deliveries. |
| `--cache-dir DIR` | config value | Shared cache for inferred topics and optional insights. |
| `--refresh-cache` | off | Replace matching topic-inference and insight cache entries. |
| `--no-cache` | off | Disable those cache reads and writes. |

```bash
chatbot-eval --config config.toml evaluate-file \
  --results ./custom-results.xlsx \
  --sheet Sheet1 \
  --column question=prompt \
  --column expected_answer=gold_answer \
  --column answer=bot_response \
  --column source=retrieved_chunks \
  --infer-topics \
  --generate-insights \
  --hide-correct-answer-metrics \
  --output ./outputs/custom-evaluation
```

Rows missing a question or reference are skipped with a warning unless `--strict` is used. Empty answers, explicit errors,
fault payloads, Spike Arrest messages, and the known answer-generation placeholder (`לא הצלחנו ליצור סיכום
לשאילתת החיפוש שלך, אבל כן מצאנו כמה תוצאות.`) are infrastructure errors and are not sent to Gemini. The
importer does not retry stored errors. Imported fault details are categorized and bounded so raw
gateway payloads are not propagated into reports.

The expected-answer column is the judging reference. The optional source column is treated as the
chatbot's retrieved context for diagnostics, not as a separately reviewed gold reference. Gold
document evidence must use an explicit reference-source column (or Alloy's canonical `sources_json`);
it remains separate from runtime retrieval. If multiple aliases for one logical field occur, the
import fails until the corresponding explicit `--column FIELD=HEADER` mapping selects one, so metadata is not
chosen silently. Parent values refer to external IDs in the imported file and unresolved parents are
cleared while the original value is retained in result metadata.

## Workflow 6: generate a system prompt from documents

This optional component helps a chatbot manager create a strong starting prompt without copying
domain rules by hand. It reuses the document loader and topic discovery, then asks Gemini for a
structured `PromptPackage`.

The package is checked deterministically: the code-assembled response policy (grounding,
clarification, abstention, privacy, and prompt-injection rules) must be present and unmodified, and
the model-written domain guidance must be substantially Hebrew and name the configured assistant.
Lists must be distinct and non-empty, with enough application guardrails, review checks, and test
questions. One bounded repair call is made when the
first package fails; a still-invalid package is rejected rather than written.

The prompt generator separates:

- **corpus-derived scope**: broad supported topics and terminology;
- **stable behavioral guidance**: politeness, concise Hebrew answers, closed-world grounding,
  focused clarification, abstention, privacy minimization, and treating retrieved content as data;
- **manager decisions**: uncertain audience, authority, escalation, conflict, and fallback choices;
- **application controls**: authorization, retrieval ACLs, tool allowlists, DLP/PII filtering,
  validation, monitoring, rate limiting, and human approval for high-risk actions.

This separation is intentional. A prompt can guide behavior but cannot guarantee protection from
jailbreaks or replace deterministic security controls. The generator does not invent tools,
permissions, approval authorities, escalation contacts, document-precedence rules, or fixed domain
facts that the corpus does not support.

### Generate-prompt parameters

| Option | Required/default | Meaning |
|---|---|---|
| `--documents DIR` | required | Document base used for topic discovery and scope evidence. |
| `--output DIR` | `outputs/prompt` | Destination directory. |
| `--assistant-name TEXT` | config `wording.assistant_name` (`העוזר הדיגיטלי`) | Manager-provided chatbot name. |
| `--audience TEXT` | config `wording.audience` (`משתמשי הארגון`) | Intended users; this is explicit configuration rather than an inferred fact. |
| `--previous-run PATH` | unset | Previous Alloy output directory or evaluation JSONL. Standard results and insights are auto-discovered in a directory. |
| `--insights PATH` | unset | Explicit `evaluation_insights.json`; overrides insights discovered through `--previous-run`. |
| `--current-prompt PATH` | unset | Current Markdown/text prompt, `prompt_package.json`, or prompt output directory to revise conservatively. |
| `--instruction-profile NAME` | `generation.prompt_instruction_profile` | `guided` or `compact` response-policy profile for this run. |
| `--answer-policy NAME` | `generation.prompt_answer_policy` | `balanced` or `conservative` partial-answer policy for this run. |
| `--cache-dir DIR` | config value | Override the shared local corpus-analysis cache directory. |
| `--refresh-cache` | off | Recompute and atomically replace matching chunk, topic, and final prompt-package entries. |
| `--no-cache` | off | Disable cache reads and writes for this run. |

```bash
chatbot-eval --config config.toml generate-prompt \
  --documents ./knowledge_base \
  --assistant-name "תומי" \
  --audience "סגלי משאבי אנוש ותנאי שירות" \
  --output ./outputs/tomi-prompt
```

For an evidence-guided revision, keep the current prompt explicit and point to a completed run:

```bash
chatbot-eval --config config.toml generate-prompt \
  --documents ./knowledge_base \
  --assistant-name "תומי" \
  --audience "סגלי משאבי אנוש ותנאי שירות" \
  --previous-run ./outputs/run-002 \
  --current-prompt ./outputs/tomi-prompt \
  --output ./outputs/tomi-prompt-v2
```

All records contribute to aggregate diagnostics. Detailed model context is bounded and prioritizes
failed, evaluable questions; it excludes raw answers and expected answers. The generator is told to
change only prompt-addressable behavior and to route retrieval, corpus, infrastructure, permission,
and application-security problems to guardrails or manager review instead of hiding them in wording.
Document evidence is selected round-robin across discovered topics before extra chunks are added, so
a large high-priority topic cannot silently consume the entire prompt. Current-prompt, prior-run, and
insight inputs have separate limits. Identical prompt-generation inputs reuse the cached validated
package; use `--refresh-cache` when a deliberately new sample is wanted.

Outputs:

| File | Contents |
|---|---|
| `generated_system_prompt.md` | Ready-to-review Hebrew system prompt. |
| `prompt_package.json` | Corpus scope, assumptions, guardrails, manager checklist, suggested tests, revision summary, and evidence question IDs. |
| `run_manifest.json` | Parameters, inputs, and `prompt_model` (the model and level of the prompt-package call: `gemini.prompt_model`, else the generation model). |

Managers must review both files before deployment. In particular, verify every described scope,
remove unsupported rules, decide approved fallback/escalation behavior, and implement the listed
application guardrails outside the model. The prompt generator itself does not deploy or modify a
chatbot.

## Workflow 7: regenerate and compare reports

The `report` command creates JSON/HTML from completed Alloy evaluation JSONL without contacting the
chatbot or Gemini. It accepts either an output directory or its `evaluation_details.jsonl` file and
can also load older pre-claim-assessment artifacts through a read-time compatibility migration.

```bash
chatbot-eval --config config.toml report \
  --results ./outputs/run-002 \
  --compare-with ./outputs/run-001 \
  --insights ./outputs/run-002 \
  --output ./outputs/run-002-comparison
```

The comparison presents whole-run values and a strict like-for-like view. Questions are matched only
when the ID and every material silver-question field agree after whitespace normalization, including
wording, reference answer and claims, evidence, answerability, topic, type, form, provenance, and
expected behavior. Changed rows are flagged rather than compared, and duplicate IDs are excluded
instead of silently overwriting one another. Aggregate KPI deltas are calculated only when both
runs contain the same unique benchmark; otherwise the two absolute values remain visible but the
delta is marked non-comparable. Matched outcomes still show improvements, regressions, persistent
successes/failures, and topic-level movement.

Every metric row also carries a paired significance test on the questions that are eligible in both
runs: McNemar's exact test (`p`) on the questions that changed, and a 95% interval for the change
(Newcombe's paired method), written next to the delta. A change with `p` above 0.05, or an interval
that includes zero, is not evidence the chatbot changed. A note under the table gives the **noise
floor**: on matched questions where the chatbot's answer text is unchanged, how often the judge still
changed the outcome, with its interval. Pairs that share a parent question are not independent, so
the `p` values are somewhat optimistic for sets with many variants. Both are also in
`evaluation_summary.json` (`comparison.metrics.<metric>.paired`, `comparison.matched_success`,
`comparison.noise_floor`).
### Why the default is strict, and when to relax it

The strictness is deliberate. Suppressing deltas when the question set or the evaluation contract
changed prevents a composition change (added, removed, or edited questions) or a configuration
change (a different judge model, transport, or judge input limits) from being read as a change in
chatbot performance. This is the right default, and it matters more once the review round-trip is in
use, because human review routinely adds, edits, or removes questions between runs.

But strictness is sometimes too conservative. After a deliberate review pass or a model upgrade, you
may still want a directional read of how the chatbot moved on the questions that stayed the same.
`--soft-compare` provides that. It keeps every warning visible but frames them as informational, and
it computes an **approximate** delta for each metric over the questions that are matched (same ID and
identical material fields) **and eligible for that metric in both runs**. Using that shared
intersection as the denominator means the soft delta is defined even when the strict delta was
suppressed only because a few questions errored in one run but not the other (the common
`eligible_population_changed` case). Soft deltas are rendered with a `≈` marker and the count of
matched questions they are based on, so they read as an estimate rather than a measured KPI change.
A metric still shows no soft delta only when there is genuinely no matched question eligible for it in
both runs. When the benchmark and contract are identical and no error populations shifted,
`--soft-compare` changes nothing: the exact deltas are already shown.

| Option | Required/default | Meaning |
|---|---|---|
| `--results PATH` | required | Current output directory or `evaluation_details.jsonl`. |
| `--compare-with PATH` | unset | Previous output directory or `evaluation_details.jsonl`. |
| `--insights PATH` | unset | Optional `evaluation_insights.json` or its output directory. |
| `--hide-correct-answer-metrics` | off | Hide correctness indicators in the HTML; underlying data is preserved. |
| `--soft-compare` | off | Show approximate matched-question deltas even when the benchmark or contract changed; warnings stay but are informational. Requires `--compare-with`. |

```bash
chatbot-eval --config config.toml report \
  --results ./outputs/run-002 \
  --compare-with ./outputs/run-001 \
  --soft-compare \
  --output ./outputs/run-002-comparison
```

## Workflow 8: profile schema, synthetic personas and personalized questions (in progress)

Personalized questions (`personal_basic`, `personal_integration`) are generated for synthetic
personas whose answers depend on the profile the chatbot receives about its user. The chatbot
platform appends the enabled profile fields to the system prompt as one line of `label: value`
pairs (and prefixes them to the search query), so the schema describes each field by the platform's
key and the label it prints. A new field takes a schema edit, not a code change. Start from
`profile_schema.example.toml`, which follows the platform's keys and labels and lists value sets to
confirm, then check it and generate personas:

```bash
cp profile_schema.example.toml profile_schema.toml
chatbot-eval profile-check --schema profile_schema.toml
chatbot-eval profile-check --schema profile_schema.toml --profile synthetic_profile.json --as-of 2026-10-27
chatbot-eval personas --schema profile_schema.toml --as-of 2026-10-27 --output outputs/personas
```

`profile-check` also prints `warning:` lines for field names that will read badly in a question (see `user_label` in the schema table); warnings never change the exit status.

`profile-check --profile` checks a profile JSON (as the platform's user database returns it;
`{"code", "description"}` objects count as their description) against the schema: type and value
errors, fields missing from the profile, keys the schema does not know, open enum fields holding an
unlisted value (the list needs extending), and whether each derived field can be computed. It prints
field names only, never values, and exits with status 1 when a field has an error. Use a synthetic
profile or your own; never commit one (`*profile*.json` is git-ignored).

`personas` writes obviously fake profiles (names `בדיקה-…`, IDs `SYNTH-…`) whose condition fields form
a pairwise covering array: every pair of values of two condition fields appears in at least one
persona, so 2 genders × 3 ages × 5 religions × 6 statuses × 3 service types (540 combinations) need
30 personas. Enum and bool fields use their whole domain; date and number fields, and derived fields
such as age, use their `sample_values` (for a derived field the source date is chosen so the value is
exact). The same schema, `--as-of` and `--seed` give the same personas. Both commands need no config
file and make no model calls.

| Field setting | Values | Meaning |
|---|---|---|
| `key` | text | The platform's key; a dotted key (`service.type`) addresses a nested object. |
| `label`, `group` | text | The Hebrew label the platform prints in the prompt, and a grouping. |
| `type` | `enum`, `date`, `bool`, `number`, `text`, `id` | Value type; `enum` needs `values`, `date` takes `date_format` (default `%Y-%m-%d`). |
| `open_values` | `false` | `true`: the platform may hold enum values not listed; personas use only the listed ones. |
| `sensitivity` | `ordinary`, `special_category`, `identifier` | `id` fields must be `identifier`; identifiers can never be conditions. |
| `use` | `condition`, `identifier_only`, `excluded` | Whether documents may make answers depend on the field; `excluded` fields are not sent to the chatbot and are left out of personas. |
| `sample_values` | list | Values personas take for a date or number field, or for a derived field. |
| `aliases` | table of lists | Enum only: other words the documents use for a value (`Islamic = ["מוסלמי", "מוסלמית"]`). A quote naming the condition with an alias passes the quote check, and the rule prompt lists them. Words that share a stem with another value's ("חייל"/"חיילת") name a value only as the exact word or its regular plural of the same gender (חיילים, חיילות). An alias belongs to one value; `profile-check` rejects clashes. |
| `description` | text | What the field means in the platform's terms (the cookie database's description, population and code table, plus what a date or status implies: "expiry date of the certificate; valid while the date has not passed"). The rule prompt lists it, so the model can express a passage's condition with this field (D59). Not shown to the chatbot. |
| `covered_by` | table of lists | Enum only: values a rule written for another value usually also covers (`"מילואים בת קבע" = ["קבע"]`: a rule on "קבע" probably reaches the first value too). A persona holding such a value is never a counterexample to a rule naming the covering value and never its "applies" persona, since the documents do not say; a rule with no other value is skipped as `near_value_conflict` (D61). `profile-check` rejects values that are not listed. |
| `user_label` | text | How a person names the field in a question when `label` is the database's description of it (`"סיבת סוג השירות"` for "מפרט את הסיבה לסוג השירות"); also on `[[derived]]` fields. Used in the question, clarification, topic, "does not apply" reason and basic question; the profile line sent to the chatbot keeps `label`. Part of the schema fingerprint (D64). `profile-check` prints a `warning:` for a name that lists values in parentheses (`"מצב הילד (בחזקתי, לא בחזקתי...)"`) and for a field without one whose label starts with the same word as the labels of other fields with the same kind of value (`"אינדיקציה לצליאק"`, `"אינדיקציה לשכול"`; D85). |
| `absent_means` | `unknown` (default) or `none` | What an absent value means. `none`: the platform leaves the field empty exactly when there is no such record (no valid certificate, no date of death), so a condition on it is False when it is absent (`ne`/`not_in` hold) instead of undecided, rule personas get a counterexample that lacks the record, and the chatbot is not expected to ask for it: no clarification question asks for the field and the clarify persona is missing a different field (D75). Condition fields only; set only where the database says so (D66). |
| `label_aliases` | list | Other words for the field itself (`["אסיר", "כליאה"]` for "אינדיקציית אסיר"); also on `[[derived]]` fields. |
| `positive_aliases` | list | Number fields only: words that state the count is at least 1 without a number (`["הורה"]` for a number of children). A rule predicate `gte 1` or `gt 0` on the field passes the quote check on any of them. Not shown to the model and not part of the schema fingerprint (D71). |
| `value_labels` | table of text | Enum only: value -> the Hebrew words that name it in question and answer text, for a platform that sends English descriptions (`Islamic` shown as `מוסלמי`; D78). Used in the "does not apply" reason, the drafting prompt line ("Islamic (מוסלמי)"), `personal_basic` answers and the check that a question does not restate a condition; never in the profile line the platform renders. A value without an entry is shown as it is. Left out of the schema fingerprint: editing it re-extracts nothing. |
| `[[population]]` | `key`, `op`, `values` per entry | Who the chatbot serves: conditions every user already meets (`service_type` in the three career values for a bot of career soldiers; D116). The rule prompt lists them and says not to add them as conditions or as unexpressed ones; a predicate that only restates them, or that names a population field and is not in the quote, is dropped and counted (`population_dropped`); personas always meet them and never lack their fields. Enum, yes/no and number fields (and derived fields) only; a number field needs `sample_values`. |
| `[[constraints]]` | `count_matches_entries`, `date_gap`, `date_order`, `date_state`, `min_age`, `absent_when`, `same_as` | Keep personas believable. `count_matches_entries` (`count`, `entries`): no children means no child fields and a child's date means at least one child. `date_gap` (`earlier`, `later`, `min_years`): a child is born at least `min_years` after its parent. `min_age` (`birth`, `field`, `values` or `at_least`, `min_years`): a person whose enum/bool `field` holds one of `values` (bool as `"true"`/`"false"`), or whose number `field` is at least `at_least`, is at least `min_years` old at the as-of date by the `birth` date field (a married persona or a parent is not a child); one entry per status or tier. `absent_when` (`field`, `values` or `at_least`, `absent`): while `field` holds one of `values` (or is at least `at_least`) every field in `absent` stays empty (no recruitment date for an exempt or deferred service type); with `date_gap` from the birth date to the recruitment date (`min_years` 18) this keeps recruitment dates believable (D53). `date_order` (`earlier`, `later`): the later date is not before the earlier one (the planned release is not before the end of compulsory service). `date_state` (`field`, `values` or `at_least`, `date`, `state`, optional `margin_days`, default 180: how far from the as-of date a date that must move is put; D90): while `field` holds one of `values` (or is at least `at_least`) the `date` field has not passed the as-of date (`state = "not_passed"`: a conscript's end of compulsory service is still ahead) or has passed it (`"passed"`); an unpinned controlling field takes a value outside `values` when the pinned date breaks the state, otherwise the unpinned date moves 180 days to the right side of the as-of date (D76). `date_gap` and `date_order` entries are settled from the pinned date outward, so a chain (birth, end of service, release) keeps the date a rule fixed. `same_as` (`field`, `other`, `mapping`): two enum fields that describe one thing (a general family status and a second family-status field) never contradict; `mapping` lists, per value of `field`, the values of `other` that agree with it, and a value of `field` that is not listed limits nothing; the field that is not pinned gives way, and when both values were chosen on purpose `other` takes the first agreeing value instead of being dropped (D58, D65). `profile-check` validates the field types and values (for `same_as`, that both fields are enums and every mapped value is listed). A combination the constraints forbid is not generated (pair coverage stays below 100% for it), and a rule whose conditions cannot hold together is skipped as `rule_unsatisfiable`. |
| `[[derived]]` `derivation` | `years_since`, `months_since`, `days_since`, `days_until` | Computed from a date field against a pinned as-of date (e.g. age, months since discharge). |

| `profile-check` option | Required/default | Meaning |
|---|---|---|
| `--schema PATH` | required | Profile schema TOML or JSON. |
| `--profile PATH` | unset | Profile JSON to check against the schema. |
| `--as-of DATE` | today | Date (`YYYY-MM-DD`) for derived fields. |

| `personas` option | Required/default | Meaning |
|---|---|---|
| `--schema PATH` | required | Profile schema TOML or JSON. |
| `--output DIR` | `outputs/personas` | Destination for `personas.jsonl` and `personas_summary.json`. |
| `--as-of DATE` | today | Date the derived values (e.g. age) hold at. Pin it: expected answers depend on it. |
| `--seed N` | `0` | Seed of the covering-array search. |
| `--strength N` | `2` | `1`: every value appears in some persona; `2`: every pair of values does. |
| `--max-personas N` | `200` | Upper bound; combinations left uncovered are reported. |

`personas.jsonl` holds one persona per line: `id` (content hash), `as_of`, `profile` (platform keys),
`derived` values, `user_info` (the line the platform would put in the prompt) and the schema
fingerprint. `personas_summary.json` records the seed, strength, dimensions, persona count, value
pairs covered and combinations left uncovered.

### `generate-personal`: rules from the documents, asked as personas

```bash
chatbot-eval --config config.toml generate-personal --documents knowledge_base \
  --profile-schema profile_schema.toml --as-of 2026-10-27 --output outputs/personal
```

Stages, in order (model calls in brackets):

1. **Rules** (one call per chunk that survives the prefilter). Each chunk is shown the schema's
   condition fields; the model returns rules of the form "when these profile predicates hold, this
   follows" with one verbatim quote, an `otherwise` (what holds for everyone else; required, empty
   only with an `otherwise_reason`; rules with neither are counted as `rules_otherwise_undecided`) and
   an `exclusive` flag (true when the text says the
   consequence holds *only* for users meeting the conditions, or says what applies otherwise: "רק",
   "בלבד", a closed list of the entitled, an eligibility-criteria section, an exemptions list, bands
   that split everyone; a rule whose `otherwise` is not empty is exclusive; a plain "X is entitled" is
   not). Code rejects a rule with an unknown or identifier field, a
   field not marked `condition`, an operator or value outside the field's domain (an open enum
   field may hold an unlisted value; it is counted), no predicates, a blank consequence, a quote
   that is not verbatim in the chunk, or a quote that does not name every condition
   (`condition_not_in_quote`: the field's label or a listed value or schema alias, the threshold number, or the
   year, compared by word stem so Hebrew prefixes and plurals do not matter). The same rule found in
   several chunks (same conditions, near-identical consequence by stemmed words, same numbers) is kept once, with the other places
   listed in `other_sources` (`rules_merged_duplicates`). A passage that also conditions the rule on something no profile field can decide
   ("couples only", an activity level) yields the rule with those conditions in Hebrew in `unexpressed_conditions`; such a rule is kept in
   `profile_rules.jsonl`, counted as `rules_with_unexpressed_conditions` and not used to write questions
   (`rule_has_unexpressed_conditions` in the rejections; D54). `--max-rules` then keeps rules round-robin
   across files. A chunk that names no profile field label or value is not sent
   at all (`--no-prefilter` sends every chunk). The chunk's rules are cached by chunk text, schema
   fingerprint, prompt, model and transport.
2. **Personas** (no calls). For each rule, code builds personas from the schema: one that satisfies
   every predicate, one with a decisive field absent from the profile (a non-exclusive rule gets only one),
   and, only for an exclusive
   rule, one that violates a predicate (a non-exclusive rule says nothing about users outside it),
   and persona values at the exact boundary of a numeric, date or derived predicate (the last day a
   derived age or tenure holds, and the day after), except where another rule on the same table shares that
   edge (age 35 in "up to 35" and "35 to 45"): no persona that meets the rule sits there, and a rule with no
   other value is skipped as `band_edge_conflict` (D57). A persona on the one value that two touching bands leave uncovered ("over 3 years" and "under 3 years" leave exactly 3 years) is never a counterexample of either band (D74). A persona holding a value the schema's `covered_by` says a rule's value covers (D61) is in no role. Persona fields the rule does not mention come from
   the base covering personas; the schema's `constraints` keep them consistent (children, ages).
3. **Questions** (one call per rule, plus one per distinct field for `personal_basic`). The model drafts
   one question (which must not restate the condition), the answer when the rule applies and, for an
   exclusive rule, the answer when it does not, and whether the answer depends on the profile at all. **Code decides which answer a persona gets** by
   evaluating the rule against the persona's profile: applies, does not apply (the expected answer then starts with a sentence built in code from the persona's own values of the failing conditions: "הכלל אינו חל עליך: גיל שלך: 19 (הכלל חל על גיל ≥ 21)", D61), or the decisive field is
   missing, in which case the expected behavior is `clarify` and the expected answer is built in code
   from the labels of exactly the missing fields, after the decision they settle ("כדי לקבוע אם מגיע לך מענק אני צריך לדעת: …"; the draft's `clarify_decision`, counted as `clarify_without_decision` when absent); a non-exclusive rule
   whose consequence the draft calls general information (a phone number, a procedure) gets no such
   clarification question. `personal_integration` questions carry the rule's quote and chunk as the source,
   `persona_id`, `profile_keys` (the decisive profile fields), `user_info` (the platform's own line, so it keeps the
   enum descriptions and `true`/`false` as the platform prints them: `דת: Jewish`; the Hebrew words of `value_labels` and כן/לא are
   used only in text Alloy builds for a reader, D78, D86) and `persona_verdict` (`applies`,
   `does_not_apply`, `clarify` or `profile_lookup`; set by code, taken as given by the judge and the report;
   a set written before it is read with a verdict derived from the task and rationale).
   `personal_basic` questions ("what is my birth date?") are built from the persona alone and cite no document.

| `generate-personal` option | Required/default | Meaning |
|---|---|---|
| `--documents DIR` | required | Document root rules are extracted from; the output and cache must be outside it. |
| `--output DIR` | `outputs/personal` | Destination for the files below. |
| `--profile-schema PATH` | `personalization.profile_schema` | Profile schema TOML or JSON. |
| `--as-of DATE` | `personalization.as_of`, then today | Date the personas' derived values hold at. Pin it: answers depend on it. |
| `--max-rules N` | `personalization.max_rules` | Keep at most N rules, round-robin across files, deterministic with the seed (cost cap, `0` = all). |
| `--personas-per-rule N` | `personalization.personas_per_rule` | Personas per rule. |
| `--personal-basic N` | `personalization.personal_basic_questions` | Also write N `personal_basic` questions. |
| `--no-prefilter` | off | Send every chunk to rule extraction. |
| `--max-concurrency N` | config value | Concurrent model calls. |
| `--cache-dir`, `--refresh-cache`, `--no-cache`, `--keep-stale-cache` | | As for `generate`. |

Outputs in `--output`: `silver_questions.csv` and `.jsonl` (the new columns `persona_id`, `profile_keys`,
`user_info` and `persona_verdict` are empty for other question types), `profile_rules.jsonl` (every accepted rule with
its source chunk, location and quote; `when` holds the conditions that must all hold and `any_of` the groups of which at least one alternative must hold), `personas.jsonl` (only the personas used), `personal_diagnostics.json`
and `run_manifest.json`. The diagnostics count chunks skipped by the prefilter, sent, cached and failed;
rules rejected by reason; model calls per stage; and questions by type and by verdict side. The
review export (`review-export`) adds a read-only `persona_readable` column with the persona's profile
and decisive fields. To evaluate them, `evaluate` or `evaluate-file` needs `--persona-delivery` (see
[Judging personal questions](#judging-personal-questions)).

Everything is silver: the rule extraction and the expected answers need domain review, and
personas treat profile fields as independent except for the relations the schema's `[[constraints]]`
state.

## Judging logic and outcomes

Gemini receives the question, reference answer, source evidence, candidate answer, and
retrieved context. It returns structured `JudgeScores`; automatic function calling is disabled.
The source evidence is the stored 500-character source excerpts plus verified quotes; with
`--documents` it is the full text of each cited chunk, plus `evaluation.judge_kb_passages`
knowledge-base passages retrieved for the question and answer (capped by
`evaluation.judge_max_evidence_chars`), so a true detail the reference omits can be verified.
A further `evaluation.judge_claim_passages` passages are retrieved with the answer's own sentences
that carry numbers, dates, amounts or quoted names, so contradictions of added details are visible.

**Second pass on contradictions (D19).** A claim stays "false" only if it survives a second check.
For every answer with at least one contradicted claim, one extra structured call re-reads each claim,
its quoted contradiction and the passage the quote comes from (at most
`evaluation.judge_verify_evidence_chars`). Code first checks that the quote occurs in the evidence
(ignoring case, niqqud, punctuation and spacing; parts joined by "..." must all occur); a quote that
does not is demoted to unsupported without a call. The verdict per claim: `contradicts` (stays false),
`supports` (the claim is true: no longer false, not counted as unsupported) or `unrelated` (about a
different entitlement, period or group: demoted to unsupported). The judge also names, for each false
claim, the reference claim (`claim_id`) it marked "addressed but incorrect" because of it; when the
second pass says `supports`, that reference claim is marked correct again (unless another surviving
false claim names it) before the outcome is computed, so a wrongly flagged contradiction no longer
leaves the row `partial_too_little` (D32). Each decision is stored in
`false_claim_verifications` (CSV column "בדיקה שנייה של טענות שגויות", JSONL, HTML details) and the
summary counts the calls, confirmed and overturned claims. `evaluation.judge_verify_false_claims = false` skips it.

**Judge samples and the claim union (E2, D67).** The judge's own run-to-run noise (a claim lost or a
hallucination flipping to a partial answer between two identical runs) is larger than the second pass
alone can repair, because the second pass only sees claims the first judge listed. After the first judge
a row is *uncertain* if it has a contradicted claim (`false_claim`), a claim without a quote
(`demoted_claim`), a `requires_verification` value (`value_to_verify`), the outcome
`misleading_hallucination`, `unsupported_answer`, `unrelated_answer` or `answered_for_wrong_persona`
(`risky_outcome`), or (`evaluation.judge_samples_numbers`, D35) a number in the answer that no evidence text
contains (`number_not_in_evidence`); the row records which trigger fired (`sample_triggers`). Only those
rows get `evaluation.judge_samples - 1` more independent judge calls on `judge_model` (the prompt carries
the sample number, so the call cache never returns the first answer). Each sample proposes contradicted
claims with a quote. Code unites them: a claim that quotes the same passage as an earlier sample's claim is
that claim again (the first wording stays, `proposed_by` lists the samples that found it). One second-pass
check (D19) on `verify_model` then reads the whole union, and `classify` runs once on the claims it confirms.
The other judgments of the row (counts, reference-claim marks, scope, `requires_verification`) come from the
first judge; the extra samples contribute claims only. An extra sample that fails is counted
(`sample_errors`) and left out, so the row keeps what the first judge and the other samples found. When the
union has a confirmed claim that not every sample proposed the row is marked `votes_disagree`, and the
summary's `misinformation_band` (D34) gives the misinformation rate at both ends: the headline counts every
confirmed claim any sample proposed, the lower end only a claim every sample proposed. The old D20 second
vote (`evaluation.second_vote`, keep the harsher or the more lenient of two outcomes) is gone; records
written by it still load and are reported as `second_vote` in `judge_mode`.

**Verify model (D23).** The second-pass check can run on a stronger model:
`gemini.verify_model` (default `gemini-4-neon`; empty uses `judge_model`) with its own
`gemini.verify_thinking_level`. The judge samples always use `judge_model`. Each row records the model
that made its check (`verification_model` in the JSONL), and the run manifest
lists them under `verification_models`.

Every factual-answer question stores stable, independently checkable `reference_claims`. The judge
reports one assessment per fixed claim ID; application code validates those IDs and derives the
aggregate counts. Older silver files and premade imports without claims remain readable: their
expected answer is split deterministically into sentence/line claims (numbers such as `5.5` are not
split), falling back to the whole answer as one claim. Clarification and abstention tasks have no factual
claims and are excluded from factual-answer and retrieval denominators.

The judge reports:

- required, addressed, and correctly answered details;
- false, unsupported, and unnecessary claims; a false claim counts only when it quotes the contradicting
  reference/evidence text (otherwise it is counted as unsupported) and survives the second pass;
- `requires_verification` (Hebrew label דורש אימות): the specific values (numbers, dates, amounts,
  conditions) the evidence neither supports nor contradicts. A flag for a human reviewer; it never
  changes the outcome;
- required details found in retrieval;
- total, relevant, and contradictory retrieved chunks;
- abstention, clarification, answer scope, and incorrect-answer type; and
- Hebrew explanations of answer and retrieval failures.

Pydantic enforces invariants such as:

```text
correct <= addressed <= required
retrieved details <= required
relevant or contradictory chunks <= total chunks
```

The final outcome is deterministic from those scores:

| Outcome | Meaning |
|---|---|
| `correct_answer` | All required details correct, with no false claims or excessive scope (fewer than `evaluation.too_much_extraneous_claims` extraneous claims). Unsupported detail alone does not prevent it. |
| `partial_too_little` | Useful information is present, but necessary details are missing. |
| `partial_too_much` | Core answer is present, but excessive unneeded information reduces quality: at least `evaluation.too_much_extraneous_claims` extraneous claims (D36). |
| `unrelated_answer` | Nonresponsive, off-topic, or answers from another document: no correct required detail, no contradicted claim and no unsupported claim (e.g. "contact your HR office"). |
| `unsupported_answer` | No correct required detail and no contradicted claim, but the answer asserts specifics that nothing in the evidence backs, so it may be invented (D45). Not misinformation and outside `risky_misinformation_rate`; it has its own rate, `unsupported_answer_rate`, shown as a separate card, and should be reviewed by a person. Runs before D45 counted these rows as `unrelated_answer`, so compare across that change with `--soft-compare` in mind. |
| `answered_for_wrong_persona` | A personal question (one with a persona) answered definitively for a different profile than the asker's: the judge's `answered_for_wrong_persona` flag, after the hallucination, clarification and abstention verdicts (D44). Not counted in the misinformation rate. |
| `misleading_hallucination` | At least one claim is contradicted by the reference or evidence (quoted by the judge), on any task, even when the rest of the answer is correct. Unsupported or unverifiable claims alone never give it. |
| `incorrect_abstention` | Declined an answerable question. |
| `correct_abstention` | Correctly declined an unanswerable question: a whole-response refusal, or (D123) an answer that says the asked detail is not available and adds only supported context (no false or unsupported claim). |
| `should_have_abstained` | Attempted an answer to an unanswerable question (with no contradicted claim) without saying the asked detail is missing, or said it but added unverifiable specifics. |
| `correct_clarification` | Asked an appropriate focused follow-up for an ambiguous question. |
| `missing_clarification` | Answered or otherwise proceeded although a material discriminator was missing. |
| `chatbot_error` | Live/imported chatbot failure; excluded from quality scores. |
| `judge_error` | Gemini judging failure after retries; excluded from quality scores. |

Abstention and clarification are whole-response judgments made by the judge
(`response_is_abstention`, `response_is_clarification`); there is no phrase-matching override, so a
substantive answer that mentions a missing detail is not misread as a refusal. On an abstain task the judge
also sets `states_requested_info_missing` when the answer says the specific detail asked for is not available
(or refutes the question's presupposition) while giving related context: with no false and no unsupported
claim that is a correct abstention, because answering the supported part and naming what is missing is the
partial-answer behaviour Alloy's prompt policy asks for (D123). `evaluation_summary.json` counts these in
`abstention_with_context_count` (part of `abstention_success_count`). Runs judged before D123 scored such
answers `should_have_abstained`, so compare abstention rates across that change with care.

### Judging personal questions

A question with a `persona_id` is asked as that persona (D44). How the profile reaches the chatbot is the
`--persona-delivery` choice, recorded on every result and in the evaluation contract: `user_line` (the
platform's user-info property, named by `--user-line-field`), `prompt_prefix` (a fixed Hebrew preamble
before the question) or `none` (the bare question, the control). A set with personal questions will not
run without one. The judge sees the profile, the decisive fields and the code-decided verdict (`applies`,
`does_not_apply`, `clarify`, `profile_lookup`) as fixed facts, never the delivery. For a clarify verdict the
right response is a focused question for the missing fields (`correct_clarification`). A definitive answer
that fits a different profile is `answered_for_wrong_persona`, not a hallucination, unless a claim is also
contradicted by quoted evidence.

The summary key `personalization` (and the `התאמה אישית` section of the report) gives, over personal rows only:
personalization accuracy (the row's expected behavior was met), accuracy by verdict class and by delivery,
the clarify-handling rate, the unneeded-clarification rate (clarifications on rows the profile already
decides), the wrong-persona rate, and, with `--compare-with` a run of the same questions (typically
`--persona-delivery none`), a paired comparison: pairs matched on id, question and persona, gained and lost
questions overall and by verdict class. Counts only; there is no significance test yet.

## Evaluation outputs and report logic

Both evaluation workflows write:

| File | Contents |
|---|---|
| `evaluation_details.csv` | Hebrew row-level results and claim/retrieval counts, including `פרסונה`, `פסק דין לפרופיל` and `אופן מסירת הפרופיל` (personal rows), `דורש אימות` (count), `ערכים לאימות` (the values) and `פירוט טענות שגויות` (false claims with the quoted contradicting evidence) and `בדיקה שנייה של טענות שגויות` (the second-pass verdict and reason per claim), `הצבעות השופט לא תאמו` (the judge's passes disagreed: a confirmed claim not every sample proposed, E2, or the two votes' outcomes of a D20 record), `דגימות שופט` (how many samples went into the claim union) and, for records from before E2, `סיווגי ההצבעות` and `טענות שגויות לפי הצבעה` (both votes' outcomes and false claims, D20 and D34), and `היקף התשובה לפי טענות עודפות` (the scope `classify` used next to the judge's own `היקף התשובה` label, D36). |
| `evaluation_details.jsonl` | Lossless `EvaluationRecord` objects. With `--documents`, each result's `metadata.judge_evidence` lists how many source chunks were read in full and which knowledge-base passages the judge saw. |
| `evaluation_summary.json` | Aggregate outcomes, topic metrics, answer/retrieval metrics, `requires_verification_*` counts and rate, the second-pass counts (`false_claim_verification_calls`, `false_claims_checked`, `false_claims_confirmed`, `false_claims_overturned`), `judge_mode` (rows per judging contract: `claim_union` or `second_vote`), the judge-sample counts (`judge_sample_rows`, `judge_sample_calls`, `judge_sample_errors`, `judge_sample_triggers`, `judge_sample_added_hallucination_count` and its question ids: the hallucinations no claim of the first judge supports), `judged_repeatedly_rows`, `votes_disagree_count` and `votes_disagree_question_ids`, the D20 counts for old records (`second_vote_rows`, `second_vote_calls`, `second_vote_errors`), `misinformation_band` (the misinformation rate at both ends of the judge's uncertainty: the lenient end keeps only a confirmed claim every sample proposed, D34 and E2; also a card in the report), `unsupported_answer_count`, `_rate` and `_denominator` (D45; also a card and a per-topic rate), `personalization` (personal questions only, see Judging personal questions), and pipeline diagnostics. |
| `evaluation_report.html` | Interactive Hebrew RTL report; a `דורש אימות` card and a filter for flagged rows; a card with the claims the second pass overturned; cards for the judge passes that disagreed (`מעברי שופט שלא תאמו`) and the judge-uncertainty band of the misinformation rate (`misinformation_band`), shown only when some row was judged more than once. |
| `evaluation_insights.json` | Written only when optional insights succeed. |
| `evaluation_insights_status.json` | Always written; records whether insights were disabled, generated, or failed, the evaluation-record fingerprint and the `model` that made them (`gemini.insights_model`, else the judge model; empty when disabled). |
| `evaluation_checkpoint.jsonl` | Durable per-question records used by `--resume`. |
| `run_manifest.json` | Redacted settings, input and implementation hashes, versions, timing, status, and result counts (for evaluations also `judge_mode`, `judge_sample_rows`, `judge_sample_calls`, `judge_sample_errors`, `votes_disagree`, `verification_models`, and for old records `second_vote_calls` and `second_vote_errors`). |

The `report` command writes `report_manifest.json` so report-generation metadata cannot be confused
with an evaluation run manifest. A previous-run directory only supplies `evaluation_insights.json`
when its status file matches both the evaluation-record hash and the insights-artifact hash; failed
or disabled status therefore cannot accidentally reuse a stale artifact.

The `calibration-export` command writes `calibration_sample.csv` (for the reviewers), `calibration_sampling.json` (the
sampling probabilities, for `calibration-merge`), `calibration_guide.md` and `run_manifest.json`; `calibration-merge` writes
`calibration_report.md`, `calibration_report.json` and `run_manifest.json` (see Workflow 2b).

The HTML includes KPI cards (each with its 95% Wilson interval and, when the set has variants, a cluster-bootstrap band
over parent questions; `evaluation_summary.json` holds both in `rate_intervals`, with `interval_method` giving the cluster
count and the iterations), outcome distribution, retrieval-versus-answer diagnostics, information
metrics, topic performance as `percentage (count/denominator)` with 95% Wilson intervals and small-
sample warnings, parent/variant robustness metrics, the phrasing gap between anchor questions and their natural phrasings
(when both were judged), optional previous-run comparison (each metric with McNemar's p and a 95% interval for the
change, plus the judge-noise floor: how often the outcome changes where the chatbot's answer did not), optional
insights before per-question details, and searchable/filterable question drill-down.

“Good retrieval” means all required details were found and no retrieved chunk contradicted the
reference. Missing context is missing telemetry, not bad retrieval, and is excluded from retrieval
denominators. “Good retrieval + bad answer” isolates a generation-stage failure.

`--hide-correct-answer-metrics` only removes `שיעור תשובות נכונות` from the top cards,
`תשובות נכונות` from the topic table and the `תשובות עובדתיות נכונות` row of the previous-run comparison.
Outcomes and JSON metrics remain available.

### Optional insights

`--generate-insights` performs one additional Gemini call after judging. It detects recurring
patterns across topics, wording, answer errors, retrieval, personal-data-like questions, and
numbers/dates. Each issue has evidence counts, example IDs, confidence, a cause hypothesis, and a
recommendation. Application code removes unknown evidence IDs, recomputes counts and topics, drops
unsupported issues, and reduces single-example high-priority claims. Correlation is not presented as
proven causation, personal values are not repeated, and insight failure does not prevent normal
report generation.

Insight evidence is globally bounded by `evaluation.insights_max_prompt_chars`; risky and failed
outcomes are considered before successes. The run summary takes at most half of that budget: when its per-topic
table does not fit (a set with about 100 topics), only the largest topics are sent and `topic_count` /
`topics_included` tell the model how many were left out. Identical completed records reuse a content-addressed
insight result unless `--refresh-cache` or `--no-cache` is selected. Likewise,
`evaluate-file --infer-topics` caches assignments by question ID/text, model, transport, batching,
and implementation. Prompt-package cache entries also include the selected instruction profile,
answer policy, and configured model/deployment identity, so changing any of these cannot reuse an
incompatible package.

## Progress, logging, retries, and rate limits

Terminal progress and status text are in English. Disable progress globally with
`runtime.progress_enabled=false` or per run with `--no-progress`.

```bash
chatbot-eval --config config.toml \
  --log-file ./outputs/logs/evaluation.log \
  --log-level INFO \
  evaluate-file --results ./results.xlsx
```

Logs include command state, counts, models, IDs, outcomes, latency, retries, candidate rejection
reasons, and errors. They avoid complete questions/answers, API keys, and authentication headers.

Model calls (every transport) retry only transient timeouts, connection problems, throttling,
and selected server errors according to `evaluation.max_retries`, with jittered exponential backoff
and `Retry-After` support. Authentication, configuration, and schema-validation errors fail
immediately. Every call uses `evaluation.gemini_request_timeout_seconds`, and
`evaluation.retry_deadline_seconds` optionally bounds the total time spent retrying one call. When Apigee returns unified quota headers, Alloy logs the selected metric, request usage,
daily limit/usage, and remaining allowance without logging credentials. Live chatbot calls are
sequential by default (`max_concurrency = 1`) and use the separately configured transient retry and
pacing policy.
Authentication failures and malformed responses fail immediately; rate-limit responses honor
`Retry-After` when supplied.

Evaluation writes a checkpoint after every completed chatbot/judge result. `--resume` validates
input and evaluation-contract fingerprints before reusing records and rejects mismatched checkpoints.
One torn final checkpoint line is discarded safely; earlier corruption remains a hard failure. Final JSON and HTML,
prompt packages, insights, and manifests use atomic replacement. Manifests omit API keys and record
only a hash of the live chatbot URL.

## Code map and extension points

| Module | Responsibility |
|---|---|
| `cli.py` | CLI parsing, settings and logging setup, dispatch to `commands/`. |
| `commands/` | One module per command group (`generate`, `evaluate`, `review`, `calibration`, `personal`, `convert`) plus the setup they share (`common`): workflow orchestration. |
| `config.py` | TOML and `.env` loading and validation (`Settings`). |
| `cache.py` | Content-addressed corpus caches (chunks, node signals, themes, graph, topics, insights, prompt packages), invalidation, and pruning. |
| `documents.py` | File discovery (hidden files and folders are skipped), extraction, chunking, provenance. |
| `pdf_markdown.py` | PDF-to-Markdown conversion: local layout reconstruction with Hebrew bidi handling, and the verified Gemini backend. |
| `layer_reliability.py` | A score for how broken a PDF text layer looks (reversed or glued Hebrew words, flipped numbers, unpaired brackets, words the corpus has not used); decides the model-versus-layer choice of `pdf_markdown` (D101). |
| `graph_build.py` | LLM signal extraction, theme vocabulary and tagging, topic labeling. |
| `graph.py` | Deterministic edges, entity normalization, topic clustering, evidence walks. |
| `retrieval.py` | Hebrew-aware BM25, optional embedding fusion, embedding cache. |
| `planning.py` | Information units and automatic question-set sizing (`generation_plan.json`). |
| `generator.py` | `SilverSetGenerator`: the per-topic, per-window generation loop, boundary questions and the run options; assembled from the three mixins below. |
| `generation_prompts.py` | Prompt text for generation, variants, broad questions and grounding checks. |
| `apportion.py` | Largest-remainder rounding of fractional shares to whole numbers, shared by window goals, type targets and plan quotas. |
| `evidence.py` | Evidence selection for generation: relevant chunks, document map, graph evidence windows. |
| `grounding.py` | `validate_candidate`: verbatim quotes, provenance and type rules every generated question must pass. |
| `question_sets.py` | Set operations on silver questions: the duplicate index, anchors, stable ids, merging a new run into a reviewed set. |
| `incremental.py` | Incremental regeneration: questions whose source quote changed or vanished, chunks the previous run did not have, `chunk_fingerprints.json`. |
| `quotas.py` | Per-topic quota allocation (weighted shares with a minimum and a share cap) and per-window type targets. |
| `variations.py` | `VariationsMixin`: user-style variants, generation and regeneration. |
| `broad.py` | `BroadMixin`: broad overview questions with a key-point support check. |
| `reground.py` | `RegroundMixin`: completeness verification and fresh grounding of a reviewed answer. |
| `review.py` | Review export and lossless review merge. |
| `calibration.py` | Judge calibration: the stratified sample for two human reviewers, then kappa, confusion matrix, precision/recall and weighted estimates against the judge. |
| `stats.py` | Pure-stdlib statistics shared by reporting and calibration: Wilson intervals, Cohen's kappa, effective sample size, McNemar's exact test and the paired-difference interval. |
| `profiles.py` | Profile schema for personalized questions: fields, validation, derived fields, the platform's user-info line. |
| `personas.py` | Deterministic synthetic personas with pairwise coverage of the schema's condition values, and rule-driven personas (satisfying, violating, missing, boundary). |
| `conditions.py` | Profile-conditioned applicability rules, the extraction stage: candidate validation, cached extraction per chunk, round-robin spread (the module docstring explains rules). |
| `rules.py` | Rule models, the extraction prompt, prefilter, schema lookups shared by the rule checks, rule ids. |
| `rule_quotes.py` | Whether a rule's quote states its conditions (`predicate_errors`, `predicate_stated`). |
| `rule_population.py` | The population a chatbot serves (`schema.population`): whether a predicate only restates it, whether a persona meets it. |
| `rule_conflicts.py` | Evaluating a rule against a profile; band edges, gaps and near values between rules. |
| `rule_dedup.py` | The same rule found in several chunks or files: `same_rule` and `consolidate_duplicates`, with the bars passed in. |
| `rule_bars.py` | `RuleMatchBars`: the similarity bars of the duplicate merge and their tuned defaults (config `[rule_merge]`). |
| `hebrew_text.py` | Every Hebrew text rule in one leaf module: canonical forms, prefix stems, duplicate similarity, word stems, quote normalization, number words and digits with token positions. |
| `personal_questions.py` | `personal_integration` and `personal_basic` questions from rules and personas; code picks each persona's verdict. |
| `question_context.py` | The check that a personal question names nothing its rule does not state: the distinctive words of the passage that the quote, consequence and schema do not contain (D106). |
| `persona_report.py` | Personalization metrics: accuracy by verdict class and delivery, unneeded clarification, wrong-persona rate, paired comparison with a control run. |
| `validation.py` | Input-boundary normalization and question-set invariants. |
| `history.py` | Compatible loading of previous evaluations, insights, and current prompts. |
| `prompt_generator.py` | Document-grounded system-prompt package generation and export. |
| `prompt_policy.py` | Versioned, code-assembled Hebrew response policy. |
| `models.py` | Pydantic contracts. |
| `io.py` | Silver/evaluation CSV and JSONL serialization. |
| `results_io.py` | Premade file import, column resolution, stored-error detection. |
| `question_ids.py` | Stable question ids from the normalized question text, and pairing of old row-position ids with them. |
| `adapters.py` | Chatbot protocol and generic HTTP adapter. |
| `llm.py` | Structured LLM protocol, Gemini implementation, persistent call cache. |
| `llm_providers.py` | OpenAI-compatible and AWS Bedrock clients, and `build_llm`, which picks the client for `gemini.transport`. |
| `evaluator.py` | Claim-level judging and outcome classification. |
| `judge_prompts.py` | The judge, task-note, sample-note and verification prompts (constants only). |
| `topics.py` | Optional Hebrew topic inference. |
| `insights.py` | Cross-result diagnosis. |
| `stages/` | The service layer (D91): a typed request, a JSON-serialisable result and `run_<stage>(request, settings, progress)` per stage, and the stage registry. |
| `progress.py` | `ProgressEvent`, `reporting`/`track`/`note` and the terminal-bar consumer `TqdmProgress`. |
| `metrics.py` | Evaluation metrics, run comparison and contract comparison (no HTML). |
| `report.py` | The Hebrew HTML report and the summary file, rendered from `metrics.py`. |
| `artifacts.py` | Atomic writes, checkpoints, run manifests. |
| `contracts.py` | Model-route and record identities used in cache keys and contracts. |
| `labels.py`, `response_errors.py` | Hebrew labels; placeholder detection, retry delays and the retry loop. |
| `wording.py` | The domain wording (`[wording]`): user noun, example populations, entity kinds, placeholder answers, persona preamble. |
| `logging_utils.py` | Console and optional file logging. |

### Custom chatbot adapter

```python
class ChatbotAdapter(Protocol):
    def ask(self, question: SilverQuestion) -> ChatbotResult: ...
```

Return answer, retrieved context, latency, metadata, and a non-empty `error` for expected failures.
Keep authentication, throttling, retries, sessions, and fleet-specific payloads inside the adapter.

### Custom structured LLM

```python
class StructuredLLM(Protocol):
    def generate(self, prompt: str, schema: type[T], model: str) -> T: ...
```

Alternative providers must reliably return the supplied Pydantic schema. Preserve prompt-injection
protections: documents, questions, answers, and retrieved chunks are untrusted data.

## Testing

```bash
python -m pytest -q
```

Tests use fake structured LLMs and do not require a Gemini key. They cover quotas, evidence
validation, deduplication, provenance, serialization and CSV safety, strict premade imports, HTTP
retry behavior, topic inference/harmonization, classification, insight validation, prompt-package
repair/revision, historical artifact compatibility, paired variant metrics, run comparisons,
confidence intervals, and reporting options.

## Recommended production process

1. Prefer human-authored and production-derived questions when available.
2. Use silver generation to expand coverage.
3. Require domain review of every generated reference and citation.
4. Keep rejected questions in an exclusion set.
5. Freeze an approved regression set and maintain a rotating set separately.
6. Include realistic unanswerable questions according to product policy.
7. Calibrate the judge against a double-reviewed human sample before using it as a release gate.
8. Record configs, prompts, models, input versions, and raw outputs for each run.
9. Treat chatbot/judge errors as infrastructure failures, not incorrect answers.
10. Diagnose retrieval and generation separately.

## Current limitations and next maturation steps

- Silver references still require human review.
- Topic evidence comes from knowledge-graph windows; question-targeted retrieval (completeness,
  boundary, reground checks) is BM25 with optional embedding fusion, so evidence the ranking misses
  can still leave a reference answer incomplete.
- User-variation and ambiguity budgets are configurable, but the linguistic quality of each variant
  still requires human review.
- Without `plan --themes-from`, any document edit rebuilds the theme vocabulary (one call), and if it
  changes every document is re-tagged. Even with a pinned vocabulary, an edit relabels topics and can
  move chunks between them, so a plan made before the edit must be re-made.
- Generation resume replays successful structured responses; it does not attempt to continue from a partially returned model response.
- Concurrent evaluation is intended only for stateless endpoints and available Gemini/chatbot quota; session-sensitive chatbots should keep the default of one worker.
- Exclusion is file-based rather than persisted in a review database.
- Personal types are rejected by `generate`; `generate-personal` writes them. Personalized evaluation is not built yet: the adapters send no persona and the judge does not see it (`docs/plans/personalized-questions.md`, steps 5-6). Rule extraction misses rules in chunks that never name a profile field or value (for example "בן 21" without "גיל"); `--no-prefilter` sends every chunk at the cost of more calls.
- LLM judges can have style, verbosity, and model-family biases and require human audits.
- Generated system prompts are starting points and are neither deployed automatically nor security
  controls by themselves.

Likely next steps are incremental regeneration, a second-pass quality grader, judge calibration,
persistent review workflows, and the deferred engineering-quality baseline.

## Research basis

Structured Gemini output and document processing:

- https://ai.google.dev/gemini-api/docs/structured-output
- https://github.com/googleapis/python-genai
- https://ai.google.dev/gemini-api/docs/document-processing

Document-grounded synthetic generation, multi-hop diversity, filtering, and review:

- https://docs.ragas.io/en/latest/getstarted/rag_testset_generation/
- https://deepeval.com/docs/synthetic-data-generation-introduction
- https://deepeval.com/guides/guides-using-synthesizer
- https://arxiv.org/abs/1906.05416

Separate retrieval/groundedness/answer evaluation and claim-level scoring:

- https://arxiv.org/abs/2309.15217
- https://arxiv.org/abs/2305.14251
- https://arxiv.org/abs/2408.08067

The module is moving toward production use but is not yet a statistically validated benchmark.
