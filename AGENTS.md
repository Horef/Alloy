# Agent instructions for Alloy

Alloy (`chatbot_eval`) generates evidence-grounded Hebrew evaluation sets from a document corpus
and judges internal chatbots against them. It is **not** a source of ground truth: silver questions
need domain review. Goal, non-goals and open questions: `docs/BRIEF.md`. User manual (workflows,
settings, outputs): [README.md](README.md). Scaffolding: the project-foundations skill (version in
`tools/docmap.py`, `DOCMAP_VERSION`).

## Start of every session
1. `git pull --rebase` and `git status`; do not discard or overwrite changes you did not make.
2. Read `AGENTS.local.md` (git-ignored): this machine's interpreter, limits and quirks. If it is
   missing, create it from `AGENTS.local.example.md` with `python tools/docmap.py local` and the user's answers.
3. Read `docs/STATUS.md` and skim the latest entry in `docs/WORKLOG.md`. Everything else (briefs,
   reviews, plans, notes) only when the work touches it.
4. Before changing a default or design choice, find the decision with `python tools/docmap.py find <topic>`
   and read it with `python tools/docmap.py get D<n>`. Never read `docs/DECISIONS.md` or the archived
   work-log months whole: they only grow.

## Finding your way
1. `docs/MAP.md` (generated): every folder and module with a one-line summary.
2. The folder's `README.md`: purpose, folder rules and a generated table of files and importers.
   **Before editing `src/chatbot_eval/` or `tests/`, read the "Rules here" section of its README.**
3. The module docstring; `python tools/docmap.py show <path>` lists its symbols and importers.
4. Before changing a function or class: `python tools/docmap.py where <Name>`; run the tests it lists.
   `calls <Name>` shows its callers and callees, `deps <folder>` module imports and cycles,
   `map --budget 2000` the repo's most-used symbols.
5. Design and rationale: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (invariants, index) and the
   component's file in `docs/design/`.

## Environment and commands
- `python` means the interpreter named by `python` in `AGENTS.local.md` (Python 3.11 or newer with
  `pip install -e '.[dev]'`; in a fresh checkout `python -m venv .venv` then
  `.venv/bin/pip install -e '.[dev]'`); never a base conda interpreter.
- Tests: `python -m pytest -q` (offline, fake LLMs, ~6 s). Docs: `python tools/docmap.py check`.
  CI runs both on Python 3.11 and 3.13. Local runs stay within `memory_budget` (`AGENTS.local.md`).
- Tests in tiers (`references/testing.md` in the project-foundations skill): while working, the tests the
  change reaches: `python -m pytest $(python tools/docmap.py tests-for --base main --paths)`; before
  committing, the default run (slow tests skipped; none yet); before merging, everything (`-m ''`).
  A test that is slow by nature gets `@pytest.mark.slow` in the same commit. Live smoke tests (paid
  calls, one per transport; env vars in `tests/test_live_transports.py`) run only with `pytest -m live`.
- PDF conversion uses `pdfplumber` (a core dependency); OCR shells out to the optional `tesseract` binary.

## Git workflow (mandatory in every session)
- The repository is under git with remote `origin` = `git@github.com:Horef/Alloy.git`, branch `main`.
- Commit after each logical, tested change, as a Conventional Commit (`fix(generation): …`, `feat(retrieval): …`, `docs: …`, `test: …`, `chore: …`) with a short body explaining why.
- Before committing: `python tools/docmap.py update`; then the full test suite and `python tools/docmap.py check` green, and `git diff --check` clean.
- After committing, push: `git push origin main`. Over SSH the key may prompt for its passphrase; run
  the push unpiped so the prompt is visible and let the user type it. Never ask for, echo, or store
  the passphrase. If the user is unavailable, leave the commits local and say so.
- Never force-push, rewrite published history, amend pushed commits, or push the local
  `backup/*` branches (they contain purged internal files). Ask the user first for anything destructive.
- A separate worktree (`git worktree add ../<repo>_<topic> -b <branch>`) is for parallel work only.
  Removing it is part of the merge: right after merging, run `python tools/docmap.py worktrees --remove`
  (removes clean merged worktrees and their branches). `docmap.py check` warns about a merged worktree
  and fails once it has sat idle a day.
- Helpers on a branch: reserve a numbered script prefix with `python tools/docmap.py next <dir>` and
  report it. Never edit `docs/STATUS.md` or `docs/WORKLOG.md` on a branch; put your entry in your
  report and the lead writes STATUS/WORKLOG at merge. If a merge conflicts in generated files, run
  `python tools/docmap.py merge-fix`.

## Data safety

This project handles internal documents. Never commit or push corpora, outputs, or caches:
`corpora/`, `knowledge_base/`, `outputs/`, `.chatbot_eval_cache/`, `.env`, `config.toml`,
`*.pdf`, `*.xlsx`, `*.docx`, `*profile*.json`. They are in `.gitignore` (this machine's own corpus
folders are in `.git/info/exclude`); check `git status` before every commit and
never use `git add -f` for them. Never paste corpus text into commit messages, docs, docstrings or
tests. Tracked files name `AGENTS.local.md` keys, never their values: no absolute paths, user or
host names (`docmap.py check` flags home paths and the local file's paths).

## Conventions

- **Design for what will vary next.** Before building something that will keep being used (a screen, a config schema, a file format, a function's signature, a report layout), ask what it will have to hold next: new parameters, conditions, item kinds, tests. Make it handle them from the data (iterate over fields, name values from their keys) rather than from a hand-written list of today's cases; where a special case stays, anything it does not list must still show or fail loudly, never vanish.
- **Every corpus lesson becomes a general pipeline feature.** A fix found while polishing one corpus (personal questions, judging, generation) goes into the module as a schema key, setting or stage that works for any domain, never as corpus-specific code or a hand step; stages keep plain inputs and JSON outputs and report what they skipped, so a future admin-facing site can call and display them.
- **One id, one meaning.** A bare id such as `H1` or `A3` must mean one thing across the repo. Project-wide families (D decisions, R results) are numbered once; ids local to one folder (a plan's steps, a ledger's rows, a question's hypotheses) carry that folder's short tag when cited from outside it (`NB-H1`, not `H1`). `docmap.py check` warns when a file cites an id bare that is defined in several places; `docmap.py ids` lists the families and where each is defined.
- **General code takes its numbers from outside.** Task-scale values (thresholds, bars, sizes chosen for one task) are required arguments with no default, set in config next to the decision behind them; only the method's own constants stay in code.
- **Surprising result: check the claims first.** Docstrings and comments are claims: before theorising, check the few on the critical path in a short run, and leave the check behind as a test or an early assert.
- Import boundaries are enforced by `docmap.py check` (`[[tool.docmap.forbid]]` in `pyproject.toml`, listed in `docs/MAP.md`).

## When you change X, also update Y

Agents have repeatedly changed code without updating the files that describe it. Check your diff
against this table before committing, and update docs in the same commit as the change. Rows marked
*guarded* fail `tests/test_docs_consistency.py` or `docmap.py check` when forgotten.

| Change | Also update |
|---|---|
| Add or rename a setting | `Settings` and `validate`, `config.example.toml`, README parameter table (*guarded*) |
| Add a CLI command or option | README table for that command; a stage command also its request field (*guarded*) |
| Add a module | Its docstring, README code map and a `docs/design/` file (*guarded*) |
| Add a folder with code | Its `README.md` purpose paragraph, first sentence standalone (*guarded*) |
| Add, move, rename or delete files | `python tools/docmap.py update` (*guarded*) |
| Change a component's behavior or design | Its file in `docs/design/`; `limitations.md` (section 19) if a limitation appears or disappears; `docs/ARCHITECTURE.md` if an invariant changes |
| Change outcomes, judging, or metrics | README "Judging logic" and outputs sections; `docs/design/evaluation.md` and `reporting.md` (sections 13 and 14) |
| Change a prompt, schema, or deterministic stage | The matching cache key or fingerprint (`docs/design/caching.md`, section 9), including every module the stage calls |
| Change PDF conversion output | Bump `pdf_markdown.CONVERTER_VERSION` (written into converted files) |
| Add an output file or manifest field | README outputs section for that workflow |
| Add or change an import boundary | `docs/ARCHITECTURE.md` and `[[tool.docmap.forbid]]` in `pyproject.toml` |
| Add a relative link in a doc | Make sure it resolves, with exact case: macOS ignores case, CI does not (*guarded*) |
| Finish a unit of work | `docs/STATUS.md` (overwrite) and a new entry at the top of `docs/WORKLOG.md` with commands and results (`python tools/docmap.py worklog "TITLE" body.md --status` inserts it dated and sets STATUS's date) |
| Run a command whose results you report | `python tools/docmap.py runs` (updates the git-ignored local `docs/RUNS.md`); cite the run id in `docs/WORKLOG.md` |
| Learn a fact about this machine (path, interpreter, limit, quirk) | `AGENTS.local.md` only; if every machine needs that key, add it to `AGENTS.local.example.md` |
| Change a default or choose between alternatives | The next D entry in `docs/DECISIONS.md`; to reverse one, add an entry that supersedes it; an attempt that failed goes in the **Tried** line of the decision it served |
| Switch a model, platform or key library | `python tools/docmap.py depends WORDS` lists the decisions that depend on it: re-check each |
| Start a new line of work (a feature, an investigation, a write-up; multi-session work) | A plan in `docs/plans/<slug>.md` whose first line is `Status: ...` and a row in STATUS's Workstreams table; results, decisions and runs still go to RESULTS, DECISIONS and RUNS |
| Finish a line of work | Its plan's Status becomes `historical (done <today>; ...)` and the plan moves to `docs/archive/`; its STATUS row leaves the Workstreams table for the "Done" line |
| Write or substantially revise a doc in `docs/` | Its Status line: `current (verified <today>)`, `proposal (<today>)`, `superseded by <id>` or `historical`; a decided proposal is superseded by its D entry |
| Change a default or key number listed in `[tool.docmap.facts]` | Its source (`config.example.toml`); `docmap.py update` regenerates `docs/FACTS.md`; docs cite FACTS.md rather than copying the value |
| Supersede a decision | Fully: the old entry's status (heading `status:` field or `Status:` line) says `superseded by D<n>`; partly: keep it accepted and add `partly superseded by D<n>: <which part>`. Fix the live docs that `check` then lists |
| Find that this scaffolding itself (a template rule, the docs layout, a `docmap.py` check or command) misleads you, is missing something or costs too much | Nothing here: send it to the skill that installed it, `python3 "$(cat ~/.config/strange-loop/genome)/plugins/strange-loop/skills/strange-loop/scripts/loop.py" note project-foundations <kind> "<what happened, what would have helped>" --context Alloy` (if that fails and the person takes part in improving their skills, an `Observations for project-foundations` block in your reply) |
| Reach a milestone (a result merged, a phase closed) | A docs audit: `python tools/docmap.py docs`; re-read the oldest or affected docs against code, DECISIONS and RESULTS, fix them and re-date their Status lines; then `python tools/docmap.py archive` (dry run) and `archive --apply` move retired docs to `docs/archive/` (rewrites links and exact paths: run the tests; decide the bare names it lists) |

- When `check` warns about old WORKLOG months, run `python tools/docmap.py rotate` on the default branch (`rotate --keep N` also moves older entries).
- `docs/archive/` holds dated records. Do not rewrite them; record the current state in `docs/design/`. Never describe planned or partial work as done; say how it was verified (offline tests use fake LLMs and do not prove live Gemini behavior).

## Keeping these instructions accurate
These instructions load into every session, so a wrong or missing line costs every future session.
- When a session reveals a gap (a step you had to discover, a file you nearly missed, an instruction that turned out wrong), fix this file or the folder README in the same change and say so in the commit body.
- Prefer a guard (a test in `tests/test_docs_consistency.py`, a `[tool.docmap]` rule) to another sentence; `docmap.py check` warns above 120 lines. Keep entries short and checkable; folder rules go in that folder's README, project knowledge in `docs/`.
