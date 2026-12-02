"""The `check` command: the CI gate over generated files, doc health, code headers and portability."""
from __future__ import annotations

import os
import re
import sys
from collections import defaultdict
from pathlib import Path

from . import ctx
from .ctx import (
    CODE_EXT, DOCMAP_VERSION, HOME_PATH, LAUNCHER, MONTHS, git_out, git_run, mask_markdown, matches, self_cmd,
    tracked_files, under,
)
from .docs import code_dirs, generated, read_whole_costs
from .git_ops import conflicted, merged_worktrees, numbered_prefix, old_worklog_entries
from .hints import diff_hints
from .ids import id_warnings, typed_id_warnings
from .lang_py import file_summary
from .lifecycle import (
    lifecycle_findings, max_retired_age, result_run_warnings, results_provenance_warnings, retired_docs,
    workflow_card_warnings,
)


HEADER_FORMS = "# // -- % ; /* /**"


def newer_docmap() -> str | None:
    """The skill's DOCMAP_VERSION when the person's clone of the skills (strange-loop genome) has a newer one."""
    try:
        genome = Path((Path.home() / ".config" / "strange-loop" / "genome").read_text(encoding="utf-8").strip()).expanduser()
        src = genome / "plugins" / "project-foundations" / "skills" / "project-foundations" / "scripts" / "docmap.py"
        if src.resolve() == LAUNCHER or os.environ.get("CI"):
            return None
        m = re.search(r'^DOCMAP_VERSION = "([\d.]+)"', src.read_text(encoding="utf-8"), re.M)
        key = lambda v: tuple(int(x) for x in v.split("."))
        return m.group(1) if m and key(m.group(1)) > key(DOCMAP_VERSION) else None
    except (OSError, ValueError):
        return None


def _status_works_missing(ln: str, files_set: set[str], basenames: set[str], mods: dict, pkg_tops: set[str]) -> list[str]:
    """Return missing path/module names cited inside backticks on a STATUS ## Works line."""
    missing = []
    non_mod_ext = CODE_EXT | {".md", ".txt", ".json", ".toml", ".yaml", ".yml", ".csv",
                              ".png", ".svg", ".pdf", ".sh", ".html", ".css", ".lock", ".cfg", ".ini", ".in"}
    for span in re.findall(r"`([^`\n]+)`", ln):
        for raw in span.split():
            tok = raw.strip(",:;()[]'\"")
            if not tok or tok.startswith(("-", "/", "~", "http:", "https:")) or any(c in tok for c in "*<>{}$="):
                continue
            if "/" in tok:
                if Path(tok).suffix in CODE_EXT and tok not in files_set and not (ctx.ROOT / tok).exists():
                    missing.append(tok)
            elif Path(tok).suffix in CODE_EXT:
                if tok not in basenames and tok not in files_set and not (ctx.ROOT / tok).exists():
                    missing.append(tok)
            elif re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+", tok):
                if Path(tok).suffix.lower() in non_mod_ext:
                    continue
                top = tok.split(".")[0]
                if top in pkg_tops and tok not in mods:
                    rel = tok.replace(".", "/")
                    if not (ctx.ROOT / f"{rel}.py").exists() and not (ctx.ROOT / rel).is_dir() and not (ctx.ROOT / "src" / f"{rel}.py").exists():
                        missing.append(tok)
    return missing


def table_cells(row: str) -> list[str]:
    """Cells of a Markdown table row, split on unescaped pipes: a `|` after an even number of backslashes (GitHub splits
    inside code spans too)."""
    cells, cur, slashes = [], [], 0
    for ch in row.strip():
        if ch == "|" and slashes % 2 == 0:
            cells.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
        slashes = slashes + 1 if ch == "\\" else 0
    cells.append("".join(cur))
    if cells and not cells[0].strip():
        cells = cells[1:]       # leading pipe
    if len(cells) > 1 and not cells[-1].strip():
        cells = cells[:-1]      # trailing pipe
    return [c.strip() for c in cells]


def iso_dates(text: str) -> list:
    """The valid YYYY-MM-DD dates in text, as datetime.date."""
    import datetime
    out = []
    for m in re.findall(r"(?<!\d)(\d{4}-\d{2}-\d{2})(?!\d)", text):
        try:
            out.append(datetime.date.fromisoformat(m))
        except ValueError:
            pass
    return out


MONTH_RE = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"


def row_dates(text: str, today) -> list:
    """Dates in a STATUS cell: ISO, '29 Oct' / '29 October 2026', or 'Oct 29' / 'Oct 29, 2026' (no year: the latest such
    date not after today; 29 Feb then falls in the latest leap year). Lowercase 'may' is the verb, not the month."""
    import calendar, datetime
    out = iso_dates(text)
    day_first = r"(?<!\d)(?P<d>\d{1,2})\s+(?P<m>" + MONTH_RE[1:-1] + r")\b\.?(?:,?\s+(?P<y>\d{4}))?"
    month_first = r"\b(?P<m>" + MONTH_RE[1:-1] + r")\b\.?\s+(?P<d>\d{1,2})(?:st|nd|rd|th)?\b(?!:)(?:,?\s+(?P<y>\d{4}))?"
    for pat in (day_first, month_first):
        for m in re.finditer(pat, text, re.I):
            if m.group("m") == "may":
                continue
            mon = next(i for name, i in MONTHS.items() if name.startswith(m.group("m").lower()[:3]))
            day, year = int(m.group("d")), int(m.group("y")) if m.group("y") else None
            if year is None:
                year = today.year if (mon, day) <= (today.month, today.day) else today.year - 1
                while mon == 2 and day == 29 and not calendar.isleap(year):
                    year -= 1
            try:
                out.append(datetime.date(year, mon, day))
            except ValueError:
                continue
    return out


def cmd_check(args):
    base = args[args.index("--base") + 1] if "--base" in args[:-1] else None
    cmd = self_cmd()
    files = tracked_files()
    gen, mods = generated(files)
    errors, warnings = [], []   # warnings: (rank, text), printed by consequence: 0 version drift, 1 reading budgets,
    warn = lambda rank, msg: warnings.append((rank, msg))   # 2 merged worktrees, 3 lifecycle and STATUS, 4 ids
    for f in conflicted(files):
        errors.append(f"{f}: unresolved merge conflict (`update` resolves those inside generated content)")
    for path, text in gen.items():
        p = ctx.ROOT / path
        if not p.exists() or p.read_text(encoding="utf-8") != text:
            errors.append(f"{path}: generated content is stale; run `python {cmd} update`")
    for d in code_dirs(files):
        readme = ctx.ROOT / d / "README.md"
        if not readme.exists() or "TODO(docmap)" in readme.read_text(encoding="utf-8"):
            errors.append(f"{d}/README.md: missing or has no description (TODO(docmap))")
    for m in mods.values():
        if m.tree is None:
            errors.append(f"{m.path}: does not parse")
        elif not m.summary and not matches(m.path, ctx.CFG["docstring_exempt"]):
            errors.append(f"{m.path}: no module docstring (first line = what the file is for)")
    for f in files:  # other code files: want a header comment
        if Path(f).suffix in CODE_EXT - {".py"} and not file_summary(f, {}) and not matches(f, ctx.CFG["docstring_exempt"]) \
                and not under(f, ctx.CFG["archive_dir"]):
            errors.append(f"{f}: no header comment (the file's first line must be a comment: {HEADER_FORMS})")
    md_files = [f for f in files if f.endswith(".md")]
    for f in md_files:  # relative links
        text = (ctx.ROOT / f).read_text(encoding="utf-8", errors="replace")
        if matches(f, ctx.CFG["link_exempt"]) or under(f, ctx.CFG["archive_dir"]):
            continue
        text = mask_markdown(text, blocks=False, fences=True, inline=True)  # generated tables' links are checked too
        for target in re.findall(r"\]\(([^)\s]+)\)", text):
            if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:|^#|^<", target):
                continue
            t = target.split("#")[0]
            if t and not exists_exact(ctx.ROOT / Path(f).parent / t):
                errors.append(f"{f}: broken link -> {target}" + (" (letter case differs)" if (ctx.ROOT / Path(f).parent / t).exists() else ""))
    for ix in ctx.CFG["indexes"]:  # cited ids exist
        if "ids" not in ix or not (ctx.ROOT / ix["file"]).exists():
            continue
        defined = {m.group(1) for ln in (ctx.ROOT / ix["file"]).read_text(encoding="utf-8").splitlines()
                   if (m := re.match(ix["pattern"], ln))}
        for f in dict.fromkeys(md_files + ["AGENTS.md"]):  # AGENTS.md is usually in md_files already
            if (ctx.ROOT / f).exists() and not matches(f, ctx.CFG["id_missing_exempt"]):
                text = (ctx.ROOT / f).read_text(encoding="utf-8", errors="replace")
                # ids inside code (e.g. a `D01` label) or URLs (e.g. aclanthology.org/D19-3044) are not citations
                text = re.sub(r"https?://\S+", "", mask_markdown(text, blocks=False, fences=True, inline=True))
                for ref in set(re.findall(ix["ids"], text)):
                    if ref not in defined:
                        warn(4, f"{f}: cites {ref}, which is not in {ix['file']}")
    for w in id_warnings(files):  # one id, one meaning: bare citations of an id defined in several folders
        warn(4, w)
    if ctx.CFG["number_prefix_check"]:
        by_dir_num: dict[tuple[str, int], list[str]] = defaultdict(list)
        for f in files:
            if under(f, ctx.CFG["archive_dir"]):
                continue
            d = Path(f).parent.as_posix()
            if matches(d, ctx.CFG["number_prefix_exempt"]) or matches(f, ctx.CFG["number_prefix_exempt"]):
                continue
            if parsed := numbered_prefix(Path(f).name):
                by_dir_num[(d, parsed[0])].append(Path(f).name)
        for (d, num), names in sorted(by_dir_num.items()):
            if len({Path(n).stem for n in names}) > 1:
                listed = ", ".join(names[:-1]) + f" and {names[-1]}" if len(names) > 2 else f"{names[0]} and {names[1]}"
                warn(4, f"{d}: {listed} share the number {num} (rename one, or set number_prefix_exempt / number_prefix_check = false)")
    for w in typed_id_warnings(files) + result_run_warnings():  # O26: typed ids resolve + result run refs
        warn(4, w)
    for w in results_provenance_warnings() + workflow_card_warnings(files):  # O25 provenance + O40 workflow cards
        warn(3, w)
    status = ctx.ROOT / ctx.CFG["status"]
    if status.exists():  # STATUS keeps one short line per workstream and names live code in Works
        import datetime
        today = datetime.date.today()
        files_set = set(files)
        basenames = {Path(f).name for f in files}
        pkg_tops = {m.split(".")[0] for m in mods} | {f.split("/")[0] for f in files if "/" in f}
        section = ""
        table, old_works = None, []   # table: {line, cells, header, section, bad}

        def close_table():
            if table and table["bad"]:
                warn(3, f"{ctx.CFG['status']}:{table['line']}: table under '{table['section']}' has rows whose cell count differs from its "
                        f"header's {table['cells']} (lines {', '.join(map(str, table['bad']))}); a stray `|` splits a cell (escape it as \\|)")
        for n, ln in enumerate(mask_markdown(status.read_text(encoding="utf-8"), fences=True).splitlines(), 1):  # blocks and code are blank lines
            s = ln.strip()
            if not s.startswith("|"):
                close_table()
                table = None
            if s.startswith("#"):
                section = s.lstrip("#").strip().lower()
                continue
            separator = bool(re.fullmatch(r"[\s:|-]+", s))
            data_row = False
            if s.startswith("|"):
                cells = table_cells(s)
                if table is None:
                    table = {"line": n, "cells": len(cells), "header": [c.lower() for c in cells], "section": section, "bad": []}
                else:
                    data_row = not separator
                    if len(cells) != table["cells"]:
                        table["bad"].append(n)
                if data_row and section.startswith("in flight"):   # [compute] an In-flight row past its expected end
                    col = next((k for k, h in enumerate(table["header"]) if re.search(r"\bend\b", h)), len(table["header"]) - 1)
                    cell = cells[col] if col < len(cells) else ""
                    ends = [d for d in iso_dates(cell) if d < today]
                    if ends:
                        warn(3, f"{ctx.CFG['status']}:{n}: In-flight '{cells[0][:60]}' was expected to end {ends[0]}; run its health check, "
                                "report successes and failures, then update or remove the row")
            if section.startswith("works") and not separator and (data_row or not s.startswith("|")) and s:
                cells_text = " ".join(table_cells(s)[1:]) if s.startswith("|") else s   # verification cells only
                ds = row_dates(re.sub(r"(`+)(?!`).*?(?<!`)\1(?!`)", "", cells_text), today)
                if ds and (today - max(ds)).days > ctx.CFG["verify_max_days"]:
                    old_works.append(n)
            if section.startswith("works") and not separator:
                for tok in _status_works_missing(ln, files_set, basenames, mods, pkg_tops):
                    warn(3, f"{ctx.CFG['status']}:{n}: Works names `{tok}`, which does not exist in the repo")
            if s.startswith("|"):
                if section != "workstreams" or re.fullmatch(r"[\s:|-]+", s):
                    continue  # other tables (Works, verification commands) may hold long cells
                w = " ".join(c.strip() for c in s.strip("|").split("|")).split()
            else:
                w = re.sub(r"^\s*(?:[-*+]|\d+\.)\s+", "", ln).split()
            if len(w) > ctx.CFG["status_line_max_words"]:
                warn(3, f"{ctx.CFG['status']}:{n}: a line of {len(w)} words (status_line_max_words = {ctx.CFG['status_line_max_words']}); "
                        "keep one short line per workstream and move the detail to the workstream's own folder or plan")
        close_table()
        if old_works:
            warn(3, f"{ctx.CFG['status']}: {len(old_works)} Works row(s) last verified more than verify_max_days = {ctx.CFG['verify_max_days']} days "
                    f"ago (lines {', '.join(map(str, old_works))}); re-run their checks and re-date them (a newer 'Updated' date does not verify them)")
    for rule in ctx.CFG["forbid"]:  # import boundaries
        for m in mods.values():
            if not (m.name == rule["source"] or m.name.startswith(rule["source"] + ".")):
                continue
            if any(m.name == e or m.name.startswith(e + ".") for e in rule.get("except", [])):
                continue
            for target, _name, line, top in m.imports:
                if top and any(target == b or target.startswith(b + ".") for b in rule["imports"]):
                    errors.append(f"{m.path}:{line}: imports {target} ({rule.get('reason', 'forbidden by [tool.docmap].forbid')})")
    if newer := newer_docmap():
        warn(0, f"tools/docmap.py is {DOCMAP_VERSION}; the project-foundations skill has {newer}: "
                        "follow its Upgrade procedure (step 6b) to bring this project up to date")
    if ctx.UNKNOWN_KEYS:
        warn(0, f"unknown config key(s) {', '.join(ctx.UNKNOWN_KEYS)} (a typo? or a key from a newer docmap); known keys: DEFAULTS in docmap.py "
                "or references/docmap-config.md")
    local, example = ctx.ROOT / ctx.CFG["local"], ctx.ROOT / ctx.CFG["local_example"]
    if local.exists() and (r := git_run("check-ignore", "-q", ctx.CFG["local"])) and r.returncode == 1:
        errors.append(f"{ctx.CFG['local']}: holds machine facts but is not git-ignored (add `*.local.md` to .gitignore)")
    if example.exists() and not os.environ.get("CI"):
        if not local.exists():
            warn(3, f"{ctx.CFG['local']} is missing; create it from {ctx.CFG['local_example']} (`python {cmd} local`)")
        elif missing := local_keys(example) - local_keys(local):
            warn(3, f"{ctx.CFG['local']} lacks {', '.join(sorted(missing))} (see {ctx.CFG['local_example']})")
    by_path, leaks = {m.path: m for m in mods.values()}, local_paths()
    for f in files:  # tracked files name AGENTS.local.md keys, never this machine's paths
        if matches(f, ctx.CFG["portable_exempt"]):
            continue
        if matches(f, ctx.CFG["portable"]):
            text = (ctx.ROOT / f).read_text(encoding="utf-8", errors="replace")
        elif Path(f).suffix in CODE_EXT:
            text = by_path[f].doc if f in by_path else file_summary(f, {})
        else:
            continue
        text = re.sub(r"https?://\S+", "", text)
        for hit in sorted(set(HOME_PATH.findall(text)) | {p for p in leaks if p in text}):
            if hit not in ctx.CFG["portable_allow"]:
                errors.append(f"{f}: machine-specific path {hit}; refer to the {ctx.CFG['local']} key instead")
    problems, notes = lifecycle_findings(files)
    for x in problems:
        errors.append(x) if ctx.CFG["lifecycle_strict"] else warn(3, x)
    for x in notes:
        warn(3, x)
    if retired := retired_docs(files):  # one line, not one per file; strict: an error once the grace period is over
        msg = f"{len(retired)} retired docs in live folders: `python {cmd} archive` lists them and where they would go"
        age = max_retired_age(retired, ctx.CFG["archive_grace_days"]) if ctx.CFG["lifecycle_strict"] else 0
        if age > ctx.CFG["archive_grace_days"]:
            errors.append(f"{msg}; the oldest was retired {age} days ago (archive_grace_days = {ctx.CFG['archive_grace_days']})")
        else:
            warn(3, msg)
    costs = read_whole_costs()
    for path, tokens, hint in costs:
        if tokens > ctx.CFG["read_max_tokens"]:
            warn(1, f"{path}: about {tokens} tokens, and agents read it whole every time "
                            f"(read_max_tokens = {ctx.CFG['read_max_tokens']}, per file); {hint}")
    total = sum(n for _, n, _ in costs)
    if total > ctx.CFG["read_total_max_tokens"]:
        warn(1, f"files agents read whole at session start total about {total} tokens "
                        f"(read_total_max_tokens = {ctx.CFG['read_total_max_tokens']}, all files together); "
                        f"see `python {cmd} stats` for the biggest, and shrink them "
                        f"(`rotate --keep N` for the WORKLOG)")
    agents = ctx.ROOT / "AGENTS.md"
    if agents.exists() and len(agents.read_text(encoding="utf-8").splitlines()) > ctx.CFG["agents_max_lines"]:
        warn(1, f"AGENTS.md is over {ctx.CFG['agents_max_lines']} lines; move detail into folder READMEs or docs/")
    if (ctx.ROOT / ctx.CFG["worklog"]).exists() and old_worklog_entries():
        warn(1, f"{ctx.CFG['worklog']} has entries from earlier months; run `python {cmd} rotate`")
    try:
        if git_out("rev-parse", "--is-shallow-repository").strip() == "false":
            last = git_out("log", "-1", "--format=%H", "--", ctx.CFG["status"]).strip()
            if last:
                n = int(git_out("rev-list", "--count", f"{last}..HEAD").strip() or 0)
                if n > ctx.CFG["status_max_commits"]:
                    warn(3, f"{ctx.CFG['status']} last changed {n} commits ago; is the snapshot current?")
    except ValueError:
        pass
    for path, br, base, idle in merged_worktrees():  # O28: warnings alone let 21 merged worktrees pile up for days
        msg = (f"worktree {path} is on branch {br}, which is merged into {base}; remove it with `git worktree remove {path}`, "
               f"or every clean merged one with `python {cmd} worktrees --remove`")
        if idle > ctx.CFG["worktree_stale_days"]:
            errors.append(f"{msg}; idle {idle:.0f} day(s), over worktree_stale_days = {ctx.CFG['worktree_stale_days']}")
        else:
            warn(2, msg)
    for line in diff_hints(base) if base else []:   # info only: not counted, never changes the exit code
        print(line)
    for _rank, w in sorted(warnings, key=lambda x: x[0]):
        print(f"warning: {w}")
    for e in errors:
        print(f"error: {e}")
    print(f"docmap check: {len(errors)} error(s), {len(warnings)} warning(s)")
    sys.exit(1 if errors else 0)


def local_keys(p: Path) -> set[str]:
    return {m.group(1) for ln in p.read_text(encoding="utf-8").splitlines() if (m := re.match(r"^\s*[-*]\s*([A-Za-z][\w-]*)\s*:", ln))}


def local_paths() -> set[str]:
    """Absolute paths named in AGENTS.local.md (they must not appear in tracked files)."""
    p = ctx.ROOT / ctx.CFG["local"]
    text = p.read_text(encoding="utf-8") if p.exists() else ""
    return set(re.findall(r"(?<![\w~.:/])(/[^\s`'\",;)]{6,}|[A-Za-z]:\\[^\s`'\",;)]{4,})", text))


def exists_exact(p: Path) -> bool:
    """Path exists with exactly this letter case (macOS and Windows file systems ignore case; Linux CI does not)."""
    p = Path(os.path.normpath(p))
    if not p.exists():
        return False
    cur = Path(p.anchor)
    for part in p.parts[1:]:
        try:
            if part not in os.listdir(cur):
                return False
        except OSError:
            return True
        cur = cur / part
    return True
