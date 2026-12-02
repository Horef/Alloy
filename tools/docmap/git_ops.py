"""Git-facing commands: update, merge-fix, merge-driver, worklog, rotate, worktrees, next, why."""
from __future__ import annotations

import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

from . import ctx
from .archive import relink
from .ctx import BEGIN, MONTHS, git_out, git_run, limit_opt, parse_flags, self_cmd, strip_block, tokens, tracked_files
from .docs import doc_entries, generated
from .lang_py import Graph, analyse, find_defs
from .lifecycle import superseded_ids


# ---------------------------------------------------------------- commands
CONFLICT_RE = re.compile(r"^<{7} [^\n]*\n(.*?)(?:^\|{7}[^\n]*\n.*?)?^={7}\n(.*?)^>{7} [^\n]*\n", re.M | re.S)


def conflicted(files) -> list[str]:
    """Tracked text files that still hold git merge-conflict markers."""
    out = []
    for f in files:
        if not f.endswith((".md", ".py", ".toml", ".txt", ".json", ".yml", ".yaml")):
            continue
        try:
            text = (ctx.ROOT / f).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if "<<<<<<< " in text and CONFLICT_RE.search(text):
            out.append(f)
    return out


def heal_generated_conflicts(files) -> tuple[list[str], list[str]]:
    """After merging branches that each ran `update`: resolve conflicts that lie only inside generated content
    (whole generated files such as docs/MAP.md, or the docmap blocks of other files) by taking one side, so the
    regeneration that follows rewrites them. Conflicts in hand-written text are left for a person.
    Returns (healed, left)."""
    whole = {ctx.CFG["map"], ctx.CFG["facts_out"]}
    if isinstance(ctx.CFG.get("runs"), dict) and ctx.CFG["runs"].get("out"):
        whole.add(ctx.CFG["runs"]["out"])
    healed, left = [], []
    for f in conflicted(files):
        text = (ctx.ROOT / f).read_text(encoding="utf-8")
        ours = CONFLICT_RE.sub(lambda m: m.group(1), text)
        theirs = CONFLICT_RE.sub(lambda m: m.group(2), text)
        if f in whole or (BEGIN in ours and strip_block(ours) == strip_block(theirs)):
            (ctx.ROOT / f).write_text(ours, encoding="utf-8")
            healed.append(f)
        else:
            left.append(f)
    return healed, left


def _regenerate() -> set[str]:
    written = set()
    for _ in range(3):  # new READMEs feed their parents' tables, so repeat until nothing changes
        files = tracked_files()
        changed = False
        for path, text in generated(files)[0].items():
            p = ctx.ROOT / path
            if not p.exists() or p.read_text(encoding="utf-8") != text:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(text, encoding="utf-8")
                written.add(path)
                changed = True
        if not changed:
            break
    return written


def cmd_update(_args):
    healed, left = heal_generated_conflicts(tracked_files())
    written = _regenerate()
    for path in sorted(written):
        print(f"updated {path}")
    print(f"{len(written)} file(s) updated")
    if healed:
        print("resolved merge conflicts in generated content (now regenerated; `git add` them): " + ", ".join(healed))
    if left:
        print("merge conflicts in hand-written text, left for you to resolve: " + ", ".join(left))


def cmd_merge_fix(_args):
    """Resolve conflicts in generated files by taking one side, regenerating, and staging them; leave other conflicts."""
    healed, left = heal_generated_conflicts(tracked_files())
    written = _regenerate()
    unmerged = set(git_out("diff", "--name-only", "--diff-filter=U").splitlines())
    to_add = sorted(set(healed) | (written & unmerged))
    if to_add:
        subprocess.run(["git", "add", "--", *to_add], cwd=ctx.ROOT, check=False)
        print("resolved, regenerated and staged: " + ", ".join(to_add))
    else:
        print("no generated-file conflicts to resolve")
    if left:
        print("merge conflicts in hand-written text, left untouched: " + ", ".join(left))


def cmd_merge_driver(args):
    """Install (.gitattributes + per-clone git config) or report the optional git merge driver for generated files."""
    targets = [ctx.CFG["map"], ctx.CFG["facts_out"]]
    if isinstance(ctx.CFG.get("runs"), dict) and ctx.CFG["runs"].get("out"):
        targets.append(ctx.CFG["runs"]["out"])
    attrs_path = ctx.ROOT / ".gitattributes"
    if "--install" not in args:
        drv = git_out("config", "--get", "merge.docmap.driver").strip()
        print(f"merge.docmap.driver: {drv or '(not set; per-clone)'}")
        print(f".gitattributes: {'present' if attrs_path.exists() else 'missing'}; pass --install to configure")
        return
    existing = attrs_path.read_text(encoding="utf-8").splitlines() if attrs_path.exists() else []
    added = []
    for t in targets:
        line = f"{t} merge=docmap"
        if line not in existing:
            existing.append(line)
            added.append(line)
    if added or not attrs_path.exists():
        attrs_path.write_text("\n".join(existing).rstrip() + "\n", encoding="utf-8")
    subprocess.run(["git", "config", "merge.docmap.driver", "true"], cwd=ctx.ROOT, check=True)
    print(f".gitattributes: added {len(added)} line(s); set per-clone git config merge.docmap.driver = true")
    print(f"run `python {self_cmd()} update` after merges to regenerate")


def merged_worktrees() -> list[tuple[str, str, str, float]]:
    """Linked worktrees whose branch is already merged into the main worktree's branch: (path, branch, base, idle days).
    Agents add worktrees for parallel work and forget them once the branch is merged (owner, 2026-11-09; again O28).
    Idle days: since the branch last moved (newest reflog entry, else its tip commit)."""
    try:
        out = subprocess.run(["git", "worktree", "list", "--porcelain"], capture_output=True, text=True, cwd=ctx.ROOT)
    except OSError:
        return []
    if out.returncode != 0:
        return []
    trees = [dict(ln.split(" ", 1) if " " in ln else (ln, "") for ln in block.splitlines())
             for block in out.stdout.strip().split("\n\n") if block.strip()]
    if len(trees) < 2 or not trees[0].get("branch"):
        return []
    base = trees[0]["branch"].removeprefix("refs/heads/")
    found = []
    for t in trees[1:]:
        br = t.get("branch", "").removeprefix("refs/heads/")
        if not br or "locked" in t or "prunable" in t or br == base:
            continue
        if subprocess.run(["git", "merge-base", "--is-ancestor", br, base], capture_output=True, cwd=ctx.ROOT).returncode != 0:
            continue
        # O21: skip freshly created worktrees with no commits on their branch (tip still sits at its fork point).
        reflog = subprocess.run(["git", "reflog", "show", "--format=%gs", br], capture_output=True, text=True, cwd=ctx.ROOT)
        entries = [ln.strip() for ln in reflog.stdout.splitlines() if ln.strip()]
        if len(entries) == 1 and entries[0].startswith("branch: Created from"):
            continue
        if not entries:
            b_sha = subprocess.run(["git", "rev-parse", br], capture_output=True, text=True, cwd=ctx.ROOT).stdout.strip()
            m_sha = subprocess.run(["git", "rev-parse", base], capture_output=True, text=True, cwd=ctx.ROOT).stdout.strip()
            if b_sha and b_sha == m_sha:
                continue
        moved = subprocess.run(["git", "reflog", "show", "-1", "--date=unix", "--format=%gd", f"refs/heads/{br}"],
                               capture_output=True, text=True, cwd=ctx.ROOT).stdout
        m = re.search(r"@\{(\d+)\}", moved)
        when = int(m.group(1)) if m else int(subprocess.run(["git", "log", "-1", "--format=%ct", br], capture_output=True,
                                                            text=True, cwd=ctx.ROOT).stdout.strip() or time.time())
        found.append((t["worktree"], br, base, max(0.0, (time.time() - when) / 86400)))
    return found


def entry_month(heading: str):
    h = heading.lower()
    if m := re.search(r"(\d{4})-(\d{2})-\d{2}", h):
        return int(m.group(1)), int(m.group(2))
    if m := re.search(r"\b\d{1,2}(?:\s*[–-]\s*\d{1,2})?\s+(" + "|".join(MONTHS) + r")\s+(\d{4})", h):
        return int(m.group(2)), MONTHS[m.group(1)]
    return None


def split_worklog(text: str):
    parts = re.split(r"(?m)^(?=## )", text)
    head, entries, month = parts[0], [], None
    for e in parts[1:]:
        month = entry_month(e.splitlines()[0]) or month   # undated sections belong to the entry above
        entries.append((month, e))
    return head, entries


def old_worklog_entries():
    import datetime
    today = datetime.date.today()
    _, entries = split_worklog((ctx.ROOT / ctx.CFG["worklog"]).read_text(encoding="utf-8"))
    return [e for e in entries if e[0] and e[0] < (today.year, today.month)]


def cmd_rotate(args):
    """Move old WORKLOG entries to docs/worklog/YYYY-MM.md: earlier months, or with --keep N all but the newest N."""
    import datetime
    today = datetime.date.today()
    n_keep = None
    if args:
        if len(args) != 2 or args[0] != "--keep" or not args[1].isdigit() or int(args[1]) < 1:
            sys.exit("usage: docmap.py rotate [--keep N]  (N >= 1: keep the newest N entries, move the rest)")
        n_keep = int(args[1])
    p = ctx.ROOT / ctx.CFG["worklog"]
    head, entries = split_worklog(p.read_text(encoding="utf-8"))
    if n_keep is None:
        movable = [bool(mo and mo < (today.year, today.month)) for mo, _ in entries]
    else:  # newest first: everything after the first N entries moves, whatever its month
        movable = [bool(mo and i >= n_keep) for i, (mo, _) in enumerate(entries)]
    keep = [e for (mo, e), mv in zip(entries, movable) if not mv]
    old = defaultdict(list)
    for (mo, e), mv in zip(entries, movable):
        if mv:
            old[mo].append(e)
    if not old:
        print("nothing to rotate")
    for (y, mth), es in sorted(old.items()):
        f = ctx.ROOT / ctx.CFG["worklog_dir"] / f"{y}-{mth:02d}.md"
        f.parent.mkdir(parents=True, exist_ok=True)
        prev = f.read_text(encoding="utf-8").split("\n", 2)[2].strip() if f.exists() else ""
        moved = relink("".join(es), Path(ctx.CFG["worklog"]).parent, Path(ctx.CFG["worklog_dir"])).rstrip()
        f.write_text(f"# Work log, {y}-{mth:02d}\n\n" + moved + ("\n\n" + prev if prev else "") + "\n", encoding="utf-8")
        print(f"moved {len(es)} entr{'y' if len(es) == 1 else 'ies'} to {f.relative_to(ctx.ROOT)}")
    pointer = f"Earlier months: `{ctx.CFG['worklog_dir']}/YYYY-MM.md`."
    if pointer not in head:
        head = head.rstrip() + f"\n\n{pointer}\n\n"
    p.write_text((head + "".join(keep)).rstrip() + "\n", encoding="utf-8")


def worklog_budget() -> int:
    """worklog_max_tokens, or by default min(read_max_tokens, read_total_max_tokens // 2)."""
    v = ctx.CFG.get("worklog_max_tokens")
    return v if v is not None else min(ctx.CFG["read_max_tokens"], ctx.CFG["read_total_max_tokens"] // 2)


def rotation_allowed() -> tuple[bool, str]:
    """(True, '') in the main worktree on the default branch (or outside git); else (False, why). Rotating writes two
    files (WORKLOG.md and a month file), so doing it on parallel branches doubles their merge conflicts."""
    gd, common = git_out("rev-parse", "--absolute-git-dir").strip(), git_out("rev-parse", "--git-common-dir").strip()
    if not gd:
        return True, ""
    cp = Path(common) if Path(common).is_absolute() else ctx.ROOT / common
    if Path(gd).resolve() != cp.resolve():
        return False, "a linked worktree"
    br = git_out("symbolic-ref", "--quiet", "--short", "HEAD").strip()
    if not br:
        return False, "detached HEAD"
    remote = git_out("symbolic-ref", "--quiet", "--short", "refs/remotes/origin/HEAD").strip()
    default = {remote.split("/", 1)[1]} if "/" in remote else {"main", "master", git_out("config", "init.defaultBranch").strip()} - {""}
    return (True, "") if br in default else (False, f"branch {br}, not the default branch")


def cmd_worklog(args):
    """Insert a dated entry at the top of WORKLOG.md in the date style its newest entry uses (ISO by default); then, on
    the default branch of the main worktree, rotate earlier months and, above worklog_max_tokens, the oldest entries."""
    import datetime
    status, no_rotate = "--status" in args, "--no-rotate" in args
    args = [a for a in args if a not in ("--status", "--no-rotate")]
    if len(args) != 2:
        sys.exit("usage: docmap.py worklog TITLE BODY_FILE|- [--status] [--no-rotate]  (body from a file, or - for stdin)")
    title, src = args
    body = (sys.stdin.read() if src == "-" else Path(src).read_text(encoding="utf-8")).strip()
    if not body:
        sys.exit("worklog: the entry body is empty; say what changed, the commands and results, and what is next")
    today = datetime.date.today()
    p = ctx.ROOT / ctx.CFG["worklog"]
    head, entries = split_worklog(p.read_text(encoding="utf-8") if p.exists() else "# Work log\n\n")
    first = entries[0][1].splitlines()[0] if entries else ""
    long = bool(re.search(r"\b\d{1,2}\s+(" + "|".join(MONTHS) + r")\s+\d{4}", first.lower()))
    date = f"{today.day} {today.strftime('%B')} {today.year}" if long else today.isoformat()
    sep = m.group(1) if (m := re.search(r"\d{4}(\s+[-–—:]\s+)", first)) else " - "
    entry = f"## {date}{sep}{title.strip()}\n\n{body}\n\n"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text((head.rstrip() + "\n\n" + entry + "".join(e for _, e in entries)).rstrip() + "\n", encoding="utf-8")
    print(f"added '## {date}{sep}{title.strip()}' to {ctx.CFG['worklog']}")
    ok, why = (False, "--no-rotate") if no_rotate else rotation_allowed()
    cmd = self_cmd()
    hints = []   # off the default branch: one line naming every rotation that was held back
    if old_worklog_entries():
        if ok:
            cmd_rotate([])
        else:
            hints.append(("has entries from earlier months", f"`python {cmd} rotate`"))
    budget = worklog_budget()
    head, entries = split_worklog(p.read_text(encoding="utf-8"))
    if tokens(head + "".join(e for _, e in entries)) > budget:
        n, total = 0, tokens(head)
        for _, e in entries:
            total += tokens(e)
            if total > budget and n:
                break
            n += 1
        if n < len(entries):
            if ok:
                print(f"{ctx.CFG['worklog']} is over worklog_max_tokens = {budget}: keeping the newest {n} entr{'y' if n == 1 else 'ies'}")
                cmd_rotate(["--keep", str(n)])
            else:
                hints = [(w, c) for w, c in hints if "earlier months" not in w]   # --keep N moves those too
                hints.append((f"is over worklog_max_tokens = {budget}", f"`python {cmd} rotate --keep {n}`"))
    if hints:
        print(f"not rotated ({why}): {ctx.CFG['worklog']} {' and '.join(w for w, _ in hints)}; "
              f"on the default branch run {' then '.join(c for _, c in hints)}")
    if status:
        s = ctx.ROOT / ctx.CFG["status"]
        text = s.read_text(encoding="utf-8") if s.exists() else ""
        new, n = re.subn(r"(Updated\s+)(\d{4}-\d{2}-\d{2}|\d{1,2}\s+[A-Z][a-z]+\s+\d{4})",
                         lambda m: m.group(1) + (f"{today.day} {today.strftime('%B')} {today.year}"
                                                 if not m.group(2)[0:4].isdigit() else today.isoformat()), text, count=1)
        if n:
            s.write_text(new, encoding="utf-8")
            print(f"set the 'Updated' date in {ctx.CFG['status']}; overwrite the snapshot lines that changed")
        else:
            print(f"{ctx.CFG['status']} has no 'Updated <date>' line; update it by hand")


def cmd_worktrees(args):
    """List linked worktrees whose branch is merged; --remove removes the clean ones and deletes their merged branches."""
    found = merged_worktrees()
    if not found:
        print("no merged worktrees")
        return
    for path, br, base, idle in found:
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, cwd=path).stdout.strip()
        note = "  (uncommitted changes: kept)" if dirty else ""
        print(f"{path}  [{br}, merged into {base}, idle {idle:.1f} day(s)]{note}")
        if "--remove" not in args or dirty:
            continue
        rm = subprocess.run(["git", "worktree", "remove", path], capture_output=True, text=True, cwd=ctx.ROOT)
        if rm.returncode != 0:
            print(f"  not removed: {rm.stderr.strip()}")
            continue
        bd = subprocess.run(["git", "branch", "-d", br], capture_output=True, text=True, cwd=ctx.ROOT)
        print(f"  removed; branch {br} " + ("deleted" if bd.returncode == 0 else f"kept: {bd.stderr.strip()}"))
    if "--remove" in args:
        subprocess.run(["git", "worktree", "prune"], cwd=ctx.ROOT)


NUM_PREFIX = re.compile(r"^(\d+)[_.-]")
ISO_DATE_PREFIX = re.compile(r"^\d{4}-(?:0[1-9]|1[0-2])(?:-(?:0[1-9]|[12]\d|3[01]))?(?:[_.-]|$)")


def numbered_prefix(name: str) -> tuple[int, str] | None:
    """(int_value, raw_digits) for a leading numeric prefix (44_foo.py), skipping ISO dates."""
    if ISO_DATE_PREFIX.match(name):
        return None
    m = NUM_PREFIX.match(name)
    return (int(m.group(1)), m.group(1)) if m else None


def cmd_next(args):
    """Print the next free numeric prefix in DIR, keeping zero-padding and scanning local branches and worktrees."""
    d = (args[0] if args else ".").rstrip("/") or "."
    names: set[str] = set()
    target = ctx.ROOT / d
    if target.is_dir():
        names.update(p.name for p in target.iterdir() if p.is_file() and not p.name.startswith("."))
    for br in git_out("for-each-ref", "--format=%(refname:short)", "refs/heads/").splitlines():
        if not br.strip():
            continue
        tree_args = ["ls-tree", "--name-only", br.strip()] + ([] if d == "." else ["--", f"{d}/"])
        for p in git_out(*tree_args).splitlines():
            names.add(Path(p).name)
    for ln in git_out("worktree", "list", "--porcelain").splitlines():
        if ln.startswith("worktree "):
            wt_dir = Path(ln[9:].strip()) / d
            if wt_dir.is_dir():
                names.update(p.name for p in wt_dir.iterdir() if p.is_file() and not p.name.startswith("."))
    nums, padded_widths = [], []
    for name in names:
        if parsed := numbered_prefix(name):
            nums.append(parsed[0])
            if parsed[1].startswith("0") and len(parsed[1]) > 1:
                padded_widths.append(len(parsed[1]))
    nxt = max(nums) + 1 if nums else 1
    width = max(padded_widths) if padded_widths else 0
    print(f"{nxt:0{width}d}" if width else str(nxt))


def ledger_entries() -> list[tuple[str, str, int, str, str, str | None]]:
    """(label, file, line, title, text, superseded by) for every entry of the configured indexes; results are labelled R<n>."""
    gone = superseded_ids()
    out = []
    for ix in ctx.CFG["indexes"]:
        if not (ctx.ROOT / ix["file"]).exists():
            continue
        pat = re.compile(ix["pattern"])
        for ln, head, body in doc_entries(ix["file"]):
            m = pat.match(body.splitlines()[0])
            if not m:
                continue
            title = re.sub(r"\s*\([^()]*\)\s*$", "", (m.group(2) if m.lastindex and m.lastindex >= 2 else head).strip())
            label = f"R{m.group(1)}" if "ids" not in ix and "RESULTS" in ix["file"] else m.group(1)
            out.append((label, ix["file"], ln, title, body, gone.get(m.group(1))))
    return out


def cmd_why(args):
    """Why a symbol, file or line range exists: the commits that touched exactly those lines (git log -L), the decisions and
    results those commits cite, and ledger entries that mention it without being cited."""
    usage = "usage: docmap.py why TARGET [--limit N]  (TARGET: a function, Class.method, path.py:name, a file, or path:START-END)"
    pos, opts = parse_flags(args, usage, valued=("--limit",))
    if len(pos) != 1:
        sys.exit(usage)
    limit, target = limit_opt(opts, 8, usage), pos[0].removeprefix("./")
    path, span, label, symbol = None, None, None, None
    if (m := re.fullmatch(r"(.+?):(\d+)(?:-(\d+))?", target)) and (ctx.ROOT / m.group(1)).is_file():
        path, a = m.group(1), int(m.group(2))
        span = (a, max(a, int(m.group(3) or a)))
        label = f"{path}:{span[0]}-{span[1]}"
    elif (ctx.ROOT / target).is_file():
        path, label = target, f"{target}  (whole file)"
    else:
        g = Graph(analyse(tracked_files()))
        found = find_defs(g, target)
        if not found:
            sys.exit(f"why: {target!r} is not a file, a PATH:START-END range or a Python definition in the repository")
        if len(found) > 1:
            print(f"{len(found)} definitions match {target!r}; qualify it (module.name, Class.method or path.py:name):")
            for d in found[:10]:
                print(f"  {d.key}  {g.mods[d.mod].path}:{d.line}")
            return
        d = found[0]
        path, span, symbol = g.mods[d.mod].path, (d.line, d.end), d.qual.split(".")[-1]
        label = f"{path}:{d.line}-{d.end}  {d.sig}"
    print(label)
    fmt = "--date=short", "--format=%h%x1f%ad%x1f%s%x1f%b%x1e"
    r = git_run("log", "-s", "--no-merges", "-n", str(limit + 1), *fmt, "-L", f"{span[0]},{span[1]}:{path}") if span else None
    if r is None or r.returncode != 0 or not r.stdout.strip():  # a file, an untracked or unreadable span: the file's own history
        r = git_run("log", "-s", "--no-merges", "-n", str(limit + 1), *fmt, "--", path)
    commits = [c.strip("\n").split("\x1f") for c in (r.stdout.split("\x1e") if r is not None and r.returncode == 0 else []) if c.strip()]
    ledger = ledger_entries()
    by_label = {e[0]: e for e in ledger}
    cited = set()
    what = "this span" if span else "this file"
    if commits:
        print(f"Commits touching {what} ({min(len(commits), limit)} shown" + ("; more in git log" if len(commits) > limit else "") + "):")
    else:
        print("No commits found for it (untracked or new?).")
    for short, date, subject, *rest in commits[:limit]:
        print(f"  {date}  {short}  {subject[:100]}")
        for ident in dict.fromkeys(re.findall(r"\b[A-Z]{1,4}-?\d+[a-z]?\b", subject + "\n" + (rest[0] if rest else ""))):
            if ident in by_label:
                cited.add(ident)
                e = by_label[ident]
                print(f"{'':25}{ident}: {e[3][:90]}" + (f" (superseded by {e[5]})" if e[5] else ""))
    needles = [re.compile(re.escape(path))]
    if symbol and len(symbol) >= 5:   # a short name ("run", "step") would match every decision that uses the word
        needles.append(re.compile(rf"(?<![\w.]){re.escape(symbol)}(?!\w)"))
    more = [e for e in ledger if e[0] not in cited and any(n.search(e[4]) for n in needles)][-5:]
    if more:
        print(f"Ledgers mentioning {symbol + ' / ' if symbol else ''}{path} (not cited in commits):")
        for lab, f, ln, title, _t, by in more:
            print(f"  {lab}" + (f" (superseded by {by})" if by else "") + f": {title[:90]}  [{f}:{ln}]")
    sh_ = git_run("rev-parse", "--is-shallow-repository")
    if sh_ is not None and sh_.stdout.strip() == "true":
        print("(shallow clone: history is incomplete; `git fetch --unshallow` for all of it)")
