"""Project map, code lookups and doc-health checks for agents and humans (stdlib only, Python >= 3.11).

Installed by the project-foundations skill (source: its scripts/docmap.py; see DOCMAP_VERSION). Commands (run from the repository root):
  python tools/docmap.py update        regenerate docs/MAP.md, the generated block in every folder
                                       README.md, and the indexes in DECISIONS.md / RESULTS.md
  python tools/docmap.py check [--base REF]
                                       CI gate: exit 1 if anything generated is stale or docs are broken; --base REF adds
                                       info-only hints about Python files changed since REF (docstring drift, new constants)
  python tools/docmap.py where NAME    where a class/function is defined, who imports it, where it is used
  python tools/docmap.py show PATH     a file's docstring, public symbols with signatures, importers
  python tools/docmap.py uses PATH     what a module imports from the repo and what imports it
  python tools/docmap.py calls NAME [--depth N]
                                       what a function/method/class calls in the repo and who calls it (file:line);
                                       NAME: func, Class.method, module.func or path.py:func; unresolved calls by name only
  python tools/docmap.py deps [PATH] [--mermaid]
                                       which modules under PATH import which; import cycles flagged
  python tools/docmap.py map [PATH] [--budget TOKENS]
                                       ranked repo map: the most-referenced symbols with signatures, within the budget
                                       (default 2000 tokens). calls/deps/map read Python only.
  python tools/docmap.py field NAME [PATH] [--writes|--reads] [--limit N]
                                       every write and read of an attribute or dict key NAME (dotted: training.lr) in the
                                       Python code, with the enclosing function, plus where JSON/TOML configs define it;
                                       alias: key. obj.name() is a method call, counted apart (see calls)
  python tools/docmap.py why TARGET [--limit N]
                                       why a function, Class.method, file or PATH:START-END exists: the commits that touched
                                       those lines (git log -L), the D/R ids they cite with titles, ledger entries naming it
  python tools/docmap.py tests-for [PATH...] [--base REF] [--paths]
                                       the test files that import PATH, directly or through other modules; --base REF:
                                       the Python files changed since REF (merge base, working tree) as PATHs;
                                       --paths: only the test paths on one line, for `pytest $(... --paths)`
  python tools/docmap.py pack QUERY... [--files PATH...] [--budget TOKENS]
                                       one budgeted orientation brief for a topic: files, signatures, field flow, live
                                       decisions/results/facts, tests, recent commits; never over the budget
  python tools/docmap.py get ID...     print only these entries: D12 (DECISIONS), R5 (RESULTS), or a WORKLOG date
  python tools/docmap.py find WORDS    doc entries (decisions, results, worklog, docs) containing all the words;
                                       live docs first, retired docs, kept records and the archive last
  python tools/docmap.py depends [WORDS]  live decisions with a **Depends on:** line (matching the words): what to re-check after a model, platform or library switch
  python tools/docmap.py stats         what an agent reads: token estimates of the files it reads whole
  python tools/docmap.py rotate [--keep N]
                                       move WORKLOG entries from earlier months to docs/worklog/YYYY-MM.md;
                                       --keep N: keep only the newest N entries, whatever their month
  python tools/docmap.py worklog TITLE BODY_FILE|- [--status] [--no-rotate]
                                       add a dated entry at the top of WORKLOG.md; on the default branch of the
                                       main worktree it rotates earlier months and, above worklog_max_tokens, the
                                       oldest entries (elsewhere, or with --no-rotate, it prints the rotate command);
                                       --status also sets STATUS.md's 'Updated' date to today
  python tools/docmap.py runs          add local run manifests to the run index (docs/RUNS.md; needs [tool.docmap.runs])
  python tools/docmap.py local         print what can be detected about this machine, for AGENTS.local.md
  python tools/docmap.py worktrees [--remove]
                                       linked worktrees whose branch is merged; --remove removes the clean ones
                                       and deletes their branches (git branch -d). check: warning, error once idle
                                       longer than worktree_stale_days
  python tools/docmap.py docs [--all]  the audit queue: live (current, proposal) docs with their Status line, oldest
                                       verification first, then counts of retired docs and kept records; --all: every doc
  python tools/docmap.py next DIR      next free numeric prefix in DIR (keeps zero-padding; scans local branches and worktrees)
  python tools/docmap.py merge-fix     resolve conflicts in generated files, regenerate them and git-add; list other conflicts
  python tools/docmap.py merge-driver --install
                                       add merge=docmap to .gitattributes and set per-clone git config merge.docmap.driver
  python tools/docmap.py archive [--apply] [--no-rewrite-paths] [--dir PATH] [--legacy GLOB]
                                       retired docs (historical, superseded) in live folders and where they would go in
                                       archive_dir (dry run); --apply moves them with git mv, rewrites relative links and
                                       exact path mentions in live text files (code too; --no-rewrite-paths: links only;
                                       data and config files, archive_no_rewrite, are listed, never rewritten)
                                       and lists the bare names left to decide; --dir moves a whole folder;
                                       --legacy also takes files matching GLOB that have no Status line
  python tools/docmap.py ids [FAMILY]  every id family (A1, L2, NB-H1) with where it is defined and the files that cite
                                       an id defined in several folders without saying which; those first.
                                       FAMILY: only that family, with every bare citation as file:line
Configuration: optional [tool.docmap] table in pyproject.toml, or docmap.toml (same keys, top level).
"""
from __future__ import annotations

import sys

from .archive import cmd_archive
from .check import cmd_check
from .code_cmds import cmd_calls, cmd_deps, cmd_field, cmd_map, cmd_show, cmd_tests_for, cmd_uses, cmd_where
from .ctx import self_cmd
from .docs import cmd_depends, cmd_find, cmd_get, cmd_local, cmd_runs, cmd_stats
from .git_ops import cmd_merge_driver, cmd_merge_fix, cmd_next, cmd_rotate, cmd_update, cmd_why, cmd_worklog, cmd_worktrees
from .ids import cmd_ids
from .lifecycle import cmd_docs
from .pack import cmd_pack


COMMANDS = {"pack": cmd_pack, "field": cmd_field, "why": cmd_why, "key": cmd_field, "tests-for": cmd_tests_for, "update": cmd_update, "check": cmd_check, "where": cmd_where, "show": cmd_show, "uses": cmd_uses, "rotate": cmd_rotate, "runs": cmd_runs,
            "calls": cmd_calls, "deps": cmd_deps, "map": cmd_map,
            "get": cmd_get, "find": cmd_find, "depends": cmd_depends, "stats": cmd_stats, "worklog": cmd_worklog,
            "local": cmd_local, "docs": cmd_docs, "ids": cmd_ids, "worktrees": cmd_worktrees, "archive": cmd_archive,
            "next": cmd_next, "merge-fix": cmd_merge_fix, "merge-driver": cmd_merge_driver}


def main() -> None:
    import gc
    gc.disable()  # a short run that keeps every parsed tree: the cyclic collector only costs time (about 2x on parsing)
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS or (sys.argv[1] in {"where", "show", "uses", "calls", "get", "find", "worklog", "field", "key", "tests-for", "why", "pack"} and len(sys.argv) < 3):
        sys.exit(__doc__.replace("python tools/docmap.py", f"python {self_cmd()}"))
    COMMANDS[sys.argv[1]](sys.argv[2:])
