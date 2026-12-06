# 24. The service layer (`stages/`, `progress.py`)
Status: current (verified 2026-12-05)

Part of the Alloy design reference; index and invariants in [../ARCHITECTURE.md](../ARCHITECTURE.md). Decision: D91.

Alloy was a command-line tool: every workflow was a function of an `argparse` namespace that printed its summary and
returned an exit code. A user or domain-admin website cannot call that. The service layer gives each stage the shape a
website needs, without changing what any stage does.

## 24.1 A stage is a function of a request

```python
from chatbot_eval.stages.generate import GenerateRequest, run_generate
result = run_generate(GenerateRequest(documents=Path("docs"), output=Path("out")), settings, progress=on_event)
result.model_dump(mode="json")   # what to store or return
```

- **Request**: a pydantic model with plain fields (paths, numbers, texts, lists, dicts), `extra="forbid"`, defaults equal
  to the CLI's. `CachedRequest` adds the four cache options; `config_dir` is where a relative `cache.directory` of the
  settings is resolved (the CLI passes the config file's folder).
- **Settings**: the loaded `config.Settings` (the website loads or builds it); `None` only for the offline schema stages
  (`profile-check`, `personas`), which need no configuration.
- **Result**: a pydantic model, JSON-serialisable: what was produced (counts, output paths), what was skipped and why
  (`imported.errors` of `evaluate-file`, `failures` of `convert-pdf`, the rejection counts in `diagnostics`), and anything the
  CLI used to print (`plan` of `plan`, the merge and incremental reports of `generate`).
- **Errors** keep the messages the CLI had (`--max-questions must be positive`): a `ValueError` for a bad request, any other
  exception for a failed run. A stage never prints and never exits.
- **Outputs and manifest** are written by the stage, identically whoever calls it; the manifest's `command` is the stage name.

Covered (D91): `profile-check`, `personas`, `generate-personal`, `plan`, `generate`, `evaluate-file`, `review-export`,
`convert-pdf` (`stages/personal.py`, `generate.py`, `evaluate.py`, `review.py`, `convert.py`), and `add-documents` (D97, `documents.py`: section 24.6). The other commands
(`evaluate`, `report`, `generate-prompt`, `revary`, `reground`, `add-broad`, `review-merge`, the calibration pair) keep their
logic in `commands/` and use the shared setup in `stages/common.py`; they move the same way, one at a time.

## 24.2 The registry

`stages.STAGES` maps a stage's name (the CLI command's) to a `Stage`: summary, request and result models, the `run`
function, `calls_model` (a run can call a model and so needs a key), `calls_model_when` ("backend = gemini" for
`convert-pdf`) and `needs_settings`. `stages.describe_stages()` returns every stage as JSON with
`request_schema` and `result_schema` (pydantic JSON schema), which is what a frontend renders forms and result views from.
Adding a field to a request changes the form without a frontend change.

## 24.3 Progress

`progress.ProgressEvent(stage, step, done, total, message)` is the one progress vocabulary. A stage runs inside
`progress.reporting(stage, callback)`; the loops in the library (`progress.track`) emit an event per item to the callback
(`started`, each item, `finished`), `progress.note(step, message)` reports a coarse step with no loop (building the
graph, writing the report), and the run itself opens and closes with a `stage` event (`started`, then `finished` or
`failed`). The terminal bars are one consumer, `progress.TqdmProgress`, which the CLI passes unless progress is off in
the config or by `--no-progress`; a website passes its own callback (a queue, a websocket). `track` outside a stage run
draws its own bar as it always did. A loop that passes `enabled=False` reports to nobody.

## 24.4 What did not change

The prompts, the caches' keys, the outputs and manifests, and every CLI option, help text and printed line (a run of
each covered command on synthetic inputs with a fake model, before and after, differs only in the manifest's
`implementation_sha256`: the code identity changed with the move). One difference of order: `generate --auto-plan`
prints the plan after generation instead of before, because the printing moved to the command, which has the result.

## 24.5 For the next stages

Move a command into a stage by giving it a request whose fields are its options, moving its body (replacing `args.x` by
`request.x`, `print` by result fields, `progress_enabled` by `True`), wrapping it in `reporting`, and making the command
call it. `tests/test_stages.py` fails when a CLI option has no request field, so a new option cannot be forgotten.

## 24.6 Adding documents to a corpus (`stages/documents.py`, D97)

`run_add_documents` is the one call a website makes when an admin adds a file: copy, convert, generate, export.
It is written as a composition and adds no logic of the stages it calls: `run_convert_pdf` (with `only` and `root`
so one file lands in the corpus layout and merges into the folder's report, D96), `run_generate` (`merge_into` the
current set, `incremental`, the request's `max_questions`) and `run_review_export` on a file of just the new rows.
The nested stages report their own progress events (`convert-pdf`, `generate`, `review-export` as the event's
stage); the stage adds a coarse event per step (`Copying originals`, `Converting PDFs`, `Generating questions`,
`Exporting for review`).

- *Validate first, write second.* Every file, name conflict, folder and the fingerprint file are checked before the
  first copy, so a refused request leaves the corpus as it was. After that the steps are not transactional: copied
  originals stay when a conversion fails (reported in `convert.failures`) and running again is idempotent (an
  identical original is `unchanged`; generation finds no new chunks).
- *Existing files are never modified.* A different file of the same name is refused; with `overwrite` it is replaced
  (status `replaced`), and generation then marks the questions that cited changed text `needs_reground`.
- *The earlier set is a read-only input.* The merged set is written under `output/generated/`; its folder holds the
  `chunk_fingerprints.json` the next call reads, so calls chain.
- *Result.* `files` (name, status), `convert`, `generate` (the full generate result), `review`, `new_question_ids`
  (ids the merged set has and the earlier one had not), `stale_marked`, and the paths of the merged and the new-rows set.

## 24.7 Jobs (`stages/jobs.py`, D98)

A website cannot hold a request open for a run of hours, and a stage function blocks. `JobRunner(directory, settings)`
is the library a web layer calls to run any registered stage in the background; it has no HTTP, no framework and no
queue service.

- `submit(stage, request)` validates the request (a dict of its fields, or the request model) against the stage's
  request model, writes `<directory>/<id>/job.json` (state `queued`) and returns the id. An unknown stage or an invalid
  request raises `ValueError` and creates nothing.
- A `ThreadPoolExecutor` of `jobs.max_concurrent` workers runs `stage.run(request, settings, on_event)`; `on_event` appends
  each `ProgressEvent` to `<id>/events.jsonl`, so progress is a log a page reads from an offset
  (`status(id, events_since=n)`), never a rewrite of one growing JSON. The job moves `queued` to `running` to `done` (the
  result's JSON in `job.json`) or `failed` (message and exception class; `ValueError` is a bad request that passed
  validation but not the stage's own checks).
- State is files only (`job.json` is replaced atomically), so `list_jobs()` after a restart shows every earlier job. A job
  left `queued` or `running` is marked `failed` with `error_type = "Interrupted"` when the next runner opens the folder:
  the work died with the process. One runner per folder.
- *Thread, not subprocess.* The stages hold no global state beyond a per-thread progress context (D93), and the model
  clients are per run. The costs: no cancellation and a crash of the interpreter takes the jobs with it. A deployment
  that needs either can run `chatbot-eval` per job (the stages' outputs and manifests do not depend on the caller)
  and keep this file layout.
