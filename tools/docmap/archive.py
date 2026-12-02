"""The `archive` command: moving retired docs and rewriting the links and paths that point at them."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from . import ctx
from .ctx import BEGIN, END, FENCED_CODE, GENERATED_BLOCK, INLINE_CODE, RETIRED, git_out, matches, self_cmd, tracked_files, under
from .docs import build_archive_readme
from .lifecycle import append_only_log, doc_status, retired_docs


def relink(text: str, src_dir: Path, dst_dir: Path) -> str:
    """Rewrite relative Markdown links in text moved from src_dir to dst_dir (both relative to the repo root)."""
    def fix(m):
        target = m.group(2)
        if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:|^#|^<|^/", target):
            return m.group(0)
        path, _, frag = target.partition("#")
        new = os.path.relpath(os.path.normpath(src_dir / path), dst_dir).replace(os.sep, "/")
        return f"{m.group(1)}({new}{'#' + frag if frag else ''})"
    masked, restore = mask_code(text)  # examples in fences and inline code stay as written, as in rewrite_links
    return restore(re.sub(r"(\])\(([^)\s]+)\)", fix, masked))


COMPANION_EXT = {".pdf", ".png", ".svg", ".jpg", ".jpeg", ".webp", ".html", ".docx", ".pptx"}   # rendered artifacts of a doc


def archive_plan(files: list[str], dirs: list[str], legacy: list[str]) -> tuple[list[tuple[str, list[tuple[str, str]]]], dict[str, str]]:
    """([(why, [(src, dst), ...]), ...], {folder: new folder}): one group per retired doc (with its same-stem companions), per --legacy file and
    per --dir folder. Destinations keep the layout under docs/ inside archive_dir; on a collision the name (of the doc
    and its companions, or of the folder) gets -YYYY-MM, then -YYYY-MM-2 ..., never overwriting."""
    import datetime
    adir, stamp = ctx.CFG["archive_dir"].rstrip("/"), datetime.date.today().strftime("%Y-%m")
    taken, used, plan, folders = set(), set(), [], {}
    rel = lambda f: f[len("docs/"):] if f.startswith("docs/") else f
    free = lambda d: d not in taken and not (ctx.ROOT / d).exists() and not any(t.startswith(d + "/") for t in taken)

    def place(dst_of):   # dst_of(suffix) -> destinations; first suffix whose destinations are all free
        for k in range(0, 100):
            dsts = dst_of("" if k == 0 else f"-{stamp}" if k == 1 else f"-{stamp}-{k}")
            if all(free(d) for d in dsts):
                taken.update(dsts)
                return dsts
        sys.exit("archive: no free destination name")
    norm = lambda s: re.sub(r"^(\./)+", "", s.replace("\\", "/")).strip("/")
    kept_dirs = []
    for d in sorted({norm(d) for d in dirs}, key=lambda d: d.count("/")):   # outer folders first
        if not d or under(d, adir) or under(adir, d):
            sys.exit(f"archive --dir: {d or '.'!r} is {adir}, inside it or one of its parents; name a folder beside it")
        if any(under(d, k) for k in kept_dirs):
            print(f"(--dir {d} is inside --dir {next(k for k in kept_dirs if under(d, k))}: moved with it)")
            continue
        kept_dirs.append(d)
    for d in kept_dirs:
        members = [f for f in files if under(f, d) and not under(f, adir) and f not in used]
        if not members:
            sys.exit(f"archive --dir: {d!r} holds no files")
        target = f"{adir}/{rel(d)}"
        base = folders[d] = place(lambda sfx: [target + sfx])[0]
        plan.append((f"folder {d}/", [(f, base + f[len(d):]) for f in members]))
        used.update(members)
    picked = {f: f"{st[0]} {st[1]}".strip() for f in retired_docs(files) if (st := doc_status(f))}
    for g in (norm(g) for g in legacy):
        for f in files:
            if matches(f, [g]) and not under(f, adir) and not matches(f, ctx.CFG["archive_keep"]) and f not in picked:
                st = doc_status(f) if f.endswith(".md") else None
                if st is None or st[0] in RETIRED:
                    picked[f] = f"{st[0]} {st[1]}".strip() if st else f"no Status line (--legacy {g})"
    by_dir = defaultdict(list)
    for f in files:
        by_dir[Path(f).parent.as_posix()].append(f)
    for f, why in sorted(picked.items(), key=lambda kv: (not kv[0].endswith(".md"), kv[0])):   # docs first, then loose files
        if f in used:
            continue
        stem, parent = Path(f).stem, Path(f).parent.as_posix()
        group = [f] + (sorted(c for c in by_dir[parent] if c != f and Path(c).stem == stem and c not in used
                              and Path(c).suffix.lower() in COMPANION_EXT and not matches(c, ctx.CFG["archive_keep"]))
                       if f.endswith(".md") else [])   # only a doc brings its rendered copies (PDF, figures)
        dst_dir = Path(f"{adir}/{rel(f)}").parent.as_posix()
        dsts = place(lambda sfx: [f"{dst_dir}/{stem}{sfx}{Path(c).suffix}" for c in group])
        plan.append((why, list(zip(group, dsts))))
        used.update(group)
    return plan, folders


def moved_to(path: str, moved: dict[str, str]) -> str | None:
    """Where a repo path went: exact file moves, or anything inside a moved folder."""
    if path in moved:
        return moved[path]
    for src, dst in moved.items():
        if path.startswith(src + "/"):
            return dst + path[len(src):]
    return None


def mask_code(text: str):
    """(masked text, restore): generated blocks, fenced code blocks and inline code spans swapped for placeholders, so a
    rewrite leaves examples and generated content alone; restore(masked) puts them back."""
    keep = []

    def hold(m):
        keep.append(m.group(0))
        return f"\0{len(keep) - 1}\0"
    s = GENERATED_BLOCK.sub(hold, text)
    s = FENCED_CODE.sub(hold, s)
    s = INLINE_CODE.sub(hold, s)
    return s, lambda masked: re.sub(r"\0(\d+)\0", lambda m: keep[int(m.group(1))], masked)


def rewrite_links(text: str, old_dir: str, new_dir: str, moved: dict[str, str]) -> tuple[str, int]:
    """Relative Markdown links of a file that sat in old_dir and now sits in new_dir, pointed at the moved files'
    new places; links to files that did not move are re-relativised only when the file itself moved. Links inside
    code (fences, inline spans) and generated blocks are left as written."""
    count = 0

    def fix(m):
        nonlocal count
        target = m.group(2)
        if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:|^#|^<|^/", target):
            return m.group(0)
        path, sep, frag = target.partition("#")
        if not path:
            return m.group(0)
        old = os.path.normpath(os.path.join(old_dir, path)).replace(os.sep, "/")
        new = moved_to(old, moved)
        if new is None and old_dir == new_dir:
            return m.group(0)
        new_rel = os.path.relpath(new or old, new_dir or ".").replace(os.sep, "/") + ("/" if path.endswith("/") else "")
        if new_rel == path:
            return m.group(0)
        count += new is not None
        return f"{m.group(1)}({new_rel}{sep}{frag})"
    masked, restore = mask_code(text)
    return restore(re.sub(r"(\])\(([^)\s]+)\)", fix, masked)), count


PATH_TOKEN = re.compile(r"(?<![\w./~:-])((?:\.\.?/|[\w./-]*[\w-]/)[\w./-]*)")   # path-like tokens holding a "/"; not after
                                                                                # ":" (URLs, HEAD:path, host:path)
REWRITE_MAX_BYTES = 1_000_000                                       # bigger files are neither rewritten nor scanned
FENCE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})")


def text_file(f: str) -> str | None:
    """The file's text when it is a text file archive may touch: UTF-8, no NUL byte, at most REWRITE_MAX_BYTES; else None."""
    try:
        if (ctx.ROOT / f).stat().st_size > REWRITE_MAX_BYTES:
            return None
        raw = (ctx.ROOT / f).read_bytes()
        return None if b"\0" in raw else raw.decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def resolve_mention(d: str, core: str, moved: dict[str, str]) -> tuple[str, str] | None:
    """(old repo path, rewritten token) when a path token names a moved file: as a repo-relative path (a leading ./ is
    allowed and kept) or relative to the citing file's folder d (./ and ../ kept in the new token)."""
    slash = "/" if core.endswith("/") else ""
    bare = core.rstrip("/")
    repo = re.sub(r"^(\./)+", "", bare)
    if not repo.startswith("../") and (new := moved_to(repo, moved)) is not None:
        return repo, (bare[: len(bare) - len(repo)] + new + slash)
    full = os.path.normpath(os.path.join(d, bare)).replace(os.sep, "/")
    if full.startswith("..") or (new := moved_to(full, moved)) is None:
        return None
    rel = os.path.relpath(new, d or ".").replace(os.sep, "/")
    if bare.startswith("./") and not rel.startswith("."):
        rel = "./" + rel
    return full, rel + slash


def rewrite_paths(f: str, text: str, moved: dict[str, str], record_only: bool = False):
    """Exact path mentions of moved files in a file that stays: the repo-relative path (`docs/X.md`, `./docs/X.md`, or
    anything under a moved folder `docs/briefs/`) or a relative path that resolves from the file's folder to a moved
    file (`../X.md`, `./X.md`), rewritten in the same prefix style. Tokens end at path boundaries, so `docs/X.md.bak`,
    `olddocs/X.md` and `HEAD:docs/X.md` do not match; bare file names are left alone. Generated blocks are skipped; in
    Markdown, fenced code blocks and inline code holding link syntax are not rewritten but reported as skipped (plain
    inline-code paths are rewritten). record_only: rewrite nothing, report every mention as skipped.
    Returns (new text, [(line, old token, new token)], [(line, old repo path, new repo path)] skipped)."""
    d = Path(f).parent.as_posix()
    d = "" if d == "." else d
    md = f.endswith(".md")
    hits, skipped = [], []

    def fix_line(n, ln, protect_all):
        spans = [] if protect_all or not md else [m.span() for m in INLINE_CODE.finditer(ln) if "](" in m.group(0)]

        def fix(m):
            tok = m.group(1)
            core = tok.rstrip(".")                      # "see docs/X.md." ends a sentence
            if not core or (r := resolve_mention(d, core, moved)) is None:
                return tok
            old_repo, new_tok = r
            if protect_all or any(s <= m.start() < e for s, e in spans):
                skipped.append((n, old_repo, moved_to(old_repo, moved)))
                return tok
            hits.append((n, core, new_tok))
            return new_tok + tok[len(core):]
        return PATH_TOKEN.sub(fix, ln)
    out, in_block, fence = [], False, None
    for n, ln in enumerate(text.split("\n"), 1):
        if BEGIN in ln or END in ln:   # generated blocks are left to `update`
            in_block = BEGIN in ln
            out.append(ln)
            continue
        if in_block:
            out.append(ln)
            continue
        in_code = False
        if md:
            m = FENCE.match(ln)
            if fence is None and m:
                fence, in_code = m.group(1), True
            elif fence is not None:
                in_code = True
                if m and m.group(1)[0] == fence[0] and len(m.group(1)) >= len(fence) and not ln.strip()[len(m.group(1)):].strip():
                    fence = None
        out.append(fix_line(n, ln, record_only or in_code))
    return "\n".join(out), hits, skipped


def no_rewrite_file(f: str) -> bool:
    """A data or config file (archive_no_rewrite, matched case-insensitively): archive lists its mentions, never rewrites them."""
    return matches(f, ctx.CFG["archive_no_rewrite"]) or matches(f.lower(), ctx.CFG["archive_no_rewrite"])


def path_rewrite_candidates(files: list[str], moved: dict[str, str]) -> list[str]:
    """Files whose path mentions `archive` rewrites: text files (`text_file`) that stay live: not moved, not archived,
    not retired, not an append-only log, not the generated map."""
    out = []
    for f in files:
        if moved_to(f, moved) or under(f, ctx.CFG["archive_dir"]) or append_only_log(f) or f == ctx.CFG["map"]:
            continue
        if text_file(f) is None:
            continue
        if f.endswith(".md") and (st := doc_status(f)) and st[0] in RETIRED:
            continue
        out.append(f)
    return out


def archive_mentions(files: list[str], moved: dict[str, str], texts: dict[str, str] | None = None) -> tuple[list[tuple[str, int, str, str]], int]:
    """([(file, line, old path, new path)], n): plain or backtick mentions of moved paths (repo path or file name) left
    in live files (not moved, not archived, not retired), and the number of mentions in the append-only logs, which
    stay as written (history). Markdown links into the moved files or the archive are skipped (they are rewritten).
    `texts` gives the content of files rewritten in memory (the dry run)."""
    adir = ctx.CFG["archive_dir"].rstrip("/")
    names, count = {}, defaultdict(int)
    back = {dst: src for src, dst in moved.items()}
    for f in {back.get(f, f) for f in files} | {s for s in moved if Path(s).suffix}:   # each file once, under its old
        count[Path(f).name] += 1                                                     # path: dry run == --apply
    for src, dst in moved.items():
        names[src] = (src, dst)
        if Path(src).suffix and count[Path(src).name] <= 1:   # a file name alone counts only when no other file has it
            names.setdefault(Path(src).name, (src, dst))
    if not names:
        return [], 0
    pat = re.compile(r"(?<![\w./-])(" + "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True)) + r")(?![\w/-]|\.\w)")
    out, history = [], 0
    for f in files:
        if moved_to(f, moved) or under(f, adir) or f == ctx.CFG["map"]:
            continue
        if f.endswith(".md") and (st := doc_status(f)) and st[0] in RETIRED:
            continue
        text = texts[f] if texts and f in texts else text_file(f)   # the same text-file test as the rewriter
        if text is None:
            continue
        text = re.sub(re.escape(BEGIN) + r".*?" + re.escape(END), lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)
        d = Path(f).parent.as_posix()

        def drop_link(m):
            path = m.group(2).partition("#")[0]
            full = os.path.normpath(os.path.join("" if d == "." else d, path)).replace(os.sep, "/")
            return "" if moved_to(full, moved) or under(full, adir) else m.group(0)
        if f.endswith(".md"):   # real links are rewritten; links inside code stay, so they are listed
            masked, restore = mask_code(text)
            text = restore(re.sub(r"\[([^\]\n]*)\]\(([^)\s]+)\)", drop_link, masked))
        log = append_only_log(f)
        for n, ln in enumerate(text.splitlines(), 1):
            for m in pat.finditer(ln):
                if log:
                    history += 1
                    continue
                src, dst = names[m.group(1)]
                out.append((f, n, src, dst))
    return out, history


def cmd_archive(args):
    """Retire docs: list (default) or move (--apply) historical and superseded docs out of the live folders into
    archive_dir, with their same-stem companions; --dir PATH retires a whole folder, --legacy GLOB also takes files
    matching GLOB that have no Status line. --apply uses git mv, rewrites relative links and every exact path mention
    of a moved file in the live text files (--no-rewrite-paths: links only), updates the archive README and lists the
    mentions left to decide by hand (bare names, code examples, ref:path)."""
    import datetime
    apply, paths = "--apply" in args, "--no-rewrite-paths" not in args
    dirs, legacy, rest = [], [], [a for a in args if a not in ("--apply", "--no-rewrite-paths")]
    while rest:
        flag = rest.pop(0)
        if flag not in ("--dir", "--legacy") or not rest:
            sys.exit("usage: docmap.py archive [--apply] [--no-rewrite-paths] [--dir PATH]... [--legacy GLOB]...")
        (dirs if flag == "--dir" else legacy).append(rest.pop(0))
    cmd, files = self_cmd(), tracked_files()
    plan, folders = archive_plan(files, dirs, legacy)
    if not plan:
        print(f"nothing to archive: no historical or superseded docs outside {ctx.CFG['archive_dir']} and archive_keep")
        return
    pairs_all = [pair for _, pairs in plan for pair in pairs]
    moved = dict(pairs_all) | folders
    n_files = sum(len(pairs) for _, pairs in plan)
    for why, pairs in plan:
        print(f"{pairs[0][0]} -> {pairs[0][1]}  ({why[:100]})")
        for src, dst in pairs[1:]:
            print(f"    + {src} -> {dst}")
    folder = lambda f: "" if Path(f).parent.as_posix() == "." else Path(f).parent.as_posix()
    new_text, md_count, code_hits = {}, defaultdict(int), []   # rewritten content of the files that stay, before any move
    for f in files:
        if f.endswith(".md") and not moved_to(f, moved) and not under(f, ctx.CFG["archive_dir"]) \
                and not no_rewrite_file(f):   # the archive and archive_no_rewrite stay as written
            try:
                text, c = rewrite_links((ctx.ROOT / f).read_text(encoding="utf-8"), folder(f), folder(f), moved)
            except (OSError, UnicodeDecodeError):
                continue
            if c:
                new_text[f], md_count[f] = text, c
    skipped = []   # path mentions the rewriter leaves (code examples; everything under --no-rewrite-paths)
    data_left = []   # path mentions in data and config files (archive_no_rewrite): listed, never rewritten
    for f in path_rewrite_candidates(files, moved):
        keep = no_rewrite_file(f)
        text, hits, skip = rewrite_paths(f, new_text.get(f) or text_file(f), moved, record_only=not paths or keep)
        (data_left if keep else skipped).extend((f, n, old, new) for n, old, new in skip)
        if hits:
            new_text[f] = text
            if f.endswith(".md"):
                md_count[f] += len(hits)
            else:
                code_hits += [(f, n, old, new) for n, old, new in hits]
    no_rewrite = no_rewrite_file
    leftovers = lambda found: sorted(dict.fromkeys(m for m in found + skipped if not no_rewrite(m[0])), key=lambda m: (m[0], m[1]))
    mentions, history = archive_mentions(files, moved, new_text)
    by_key = {}
    for m in data_left + [m for m in mentions if no_rewrite(m[0])]:   # one entry per file, line and moved path
        by_key.setdefault((m[0], m[1], m[2]), m)
    data_left = sorted(by_key.values(), key=lambda m: (m[0], m[1]))
    mentions = leftovers(mentions)
    verb = "" if apply else "would be "
    left_label = "left to decide by hand (not rewritten: " + ("bare names, code examples, ref:path)" if paths else "--no-rewrite-paths)")
    counts = [f"rewritten in Markdown (links{' and paths' if paths else ''}): {verb}{sum(md_count.values())} in {len(md_count)} file(s)",
              f"rewritten in code and scripts: {verb}{len(code_hits)} in {len({h[0] for h in code_hits})} file(s)"
              + (" (run the tests)" if code_hits else "") + ("" if paths else " (--no-rewrite-paths)"),
              f"{left_label}: {len(mentions)} in {len({m[0] for m in mentions})} file(s)",
              f"not rewritten in data and config files (they may carry content hashes): {len(data_left)} in "
              f"{len({m[0] for m in data_left})} file(s)",
              f"{history} mention(s) in append-only logs left as history (DECISIONS, RESULTS, run index, WORKLOG)"]
    if not apply:
        print(f"{n_files} file(s) in {len(plan)} group(s) would move.")
        print("\n".join(c for c in counts if data_left or not c.startswith("not rewritten in data")))
        print(f"Run `python {cmd} archive --apply` (with the same options) to move them.")
        return
    tracked = set(git_out("ls-files").splitlines())
    for src, dst in pairs_all:
        (ctx.ROOT / dst).parent.mkdir(parents=True, exist_ok=True)
        if src in tracked:
            r = subprocess.run(["git", "mv", src, dst], capture_output=True, text=True, cwd=ctx.ROOT)
            if r.returncode != 0:
                sys.exit(f"archive: git mv {src} {dst} failed: {r.stderr.strip()} (files moved so far stay moved; see git status)")
        else:
            os.replace(ctx.ROOT / src, ctx.ROOT / dst)
    for f, text in new_text.items():
        (ctx.ROOT / f).write_text(text, encoding="utf-8")
    for src, dst in pairs_all:   # the moved docs' own relative links follow them
        if dst.endswith(".md"):
            sd, dd = Path(src).parent.as_posix(), Path(dst).parent.as_posix()
            try:
                old = (ctx.ROOT / dst).read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue   # not UTF-8: left byte for byte as it was
            new, _ = rewrite_links(old, "" if sd == "." else sd, dd, moved)
            if new != old:
                (ctx.ROOT / dst).write_text(new, encoding="utf-8")
    today = datetime.date.today().isoformat()
    files = tracked_files()
    if arch := build_archive_readme(files, {dst: (f"`{src}`", today) for src, dst in pairs_all}):
        (ctx.ROOT / arch[0]).write_text(arch[1], encoding="utf-8")
    print(f"moved {n_files} file(s); {arch[0] if arch else 'the archive README'} lists them")
    print(counts[0])
    print(counts[1])   # the same count lines as the dry run; the lists follow them
    for f, n, old, new in code_hits:
        print(f"  {f}:{n}: {old} -> {new}")
    mentions = leftovers(archive_mentions(files, moved)[0])
    print(f"{left_label}: {len(mentions)} in {len({m[0] for m in mentions})} file(s)")
    if mentions:
        print("  (point each to the new path, or drop it)")
    for f, n, src, dst in mentions:
        print(f"  {f}:{n}: {src} -> {dst}")
    if data_left:
        print(counts[3] + " (edit by hand only if no hash or run id depends on them)")
    for f, n, src, dst in data_left:
        print(f"  {f}:{n}: {src} -> {dst}")
    print(counts[4])
    print(f"next: `python {cmd} update`, then `python {cmd} check`; review `git status` and commit")
