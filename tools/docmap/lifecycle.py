"""Doc lifecycle: Status lines, supersessions, results and run-ledger provenance, workflow-card checks; the `docs` command."""
from __future__ import annotations

import re
from pathlib import Path

from . import ctx
from .ctx import DATE, ENTRY_DATE, MONTHS, RETIRED, STATUS_LINE, git_out, mask_markdown, matches, self_cmd, tracked_files, under


def lifecycle_docs(files: list[str]) -> list[str]:
    always = {ctx.CFG["map"], ctx.CFG["status"], ctx.CFG["worklog"], ctx.CFG["facts_out"]} | {ix["file"] for ix in ctx.CFG["indexes"]}
    always |= {f for f in files if f.startswith(ctx.CFG["worklog_dir"] + "/")}  # rotated WORKLOG months
    if isinstance(ctx.CFG.get("runs"), dict) and ctx.CFG["runs"].get("out"):
        always.add(ctx.CFG["runs"]["out"])
    return [f for f in files if f.endswith(".md") and matches(f, ctx.CFG["lifecycle"]) and f not in always
            and not matches(f, ctx.CFG["lifecycle_exempt"] + ctx.CFG["link_exempt"]) and not under(f, ctx.CFG["archive_dir"])]


def doc_status(path: str):
    """(state, rest of the Status line, date) from the first 15 lines, or None."""
    for ln in (ctx.ROOT / path).read_text(encoding="utf-8", errors="replace").splitlines()[:15]:
        m = STATUS_LINE.match(ln.strip())
        if m:
            d = DATE.search(m.group(2))
            return m.group(1).lower(), m.group(2).strip(), d.group(1) if d else None
    return None


def supersessions() -> tuple[dict[str, str], dict[str, str]]:
    """(full, partial), each {id: replacement}, for index entries. An entry is fully superseded only when its status
    says so: the `status:` field of its heading (`## D1. Title (2026-10-30; status: superseded by D7)`) or a `Status:` line
    whose value starts with "superseded by", or, in a heading without a status field, a "(superseded by D7)"
    group (the older form). Any other "superseded by D9" in the heading or Status line ("status: accepted;
    its X superseded by D9", "partly superseded by D9") is a partial supersession, which `check` does not warn about."""
    full, partial = {}, {}
    for ix in ctx.CFG["indexes"]:
        p = ctx.ROOT / ix["file"]
        if "ids" not in ix or not p.exists():
            continue
        by = re.compile(r"superseded by\s+(" + ix["ids"].removeprefix("\\b").removesuffix("\\b") + r")", re.I)
        cur = None
        for ln in p.read_text(encoding="utf-8").splitlines():
            m = re.match(ix["pattern"], ln)
            if m:
                cur = m.group(1)
                f = re.search(r"\bstatus:\s*([^)]*)", ln, re.I)
                # no status field: the older form "## D3. Title (superseded by D7)" stays full; "(partly superseded ...)" not
                h = re.search(r"\(\s*(superseded by[^)]*)\)", ln, re.I)
                value = f.group(1) if f else (h.group(1) if h else "")
            elif cur and (sm := re.match(r"^\s*[-*]?\s*\**Status\**:?\**:?\s*(.*)$", ln, re.I)):
                value = sm.group(1).lstrip("* ")
            else:
                continue
            if hit := by.search(ln):
                whole = by.match(value.strip())
                (full if whole else partial)[cur] = (whole or hit).group(1)
    return full, {i: r for i, r in partial.items() if i not in full}


def superseded_ids() -> dict[str, str]:
    """{id: replacement} for the fully superseded index entries (see `supersessions`)."""
    return supersessions()[0]


def marks_superseded(line: str, ref: str, repl: str | None = None) -> bool:
    """True when the line itself says `ref` is superseded: "supersed..." within 30 characters after it in the same
    sentence ("D3 (superseded by D9) said", "D3, now superseded"), right before it ("supersedes D3"), or "by <repl>"
    (its replacement) later in the same clause or table cell ("D3, whose X is superseded by D9", "D3 (by D9: ...)")."""
    r = re.escape(ref)
    return bool(re.search(rf"\b{r}\b[^.;\n]{{0,30}}?supersed", line, re.I) or re.search(rf"supersed\w*\s+(?:by\s+)?{r}\b", line, re.I)
                or (repl and re.search(rf"\b{r}\b[^.;|\n]*?\bby\s+{re.escape(repl)}\b", line, re.I)))


def lifecycle_findings(files: list[str]):
    """(problems, notes): Status-line problems and citations of fully superseded decisions in live docs. A line that
    says the cited id is superseded (`marks_superseded`) is not reported; another superseded id on that line still is.
    Kept records (`archive_keep`) never fall due: their age is not checked."""
    import datetime
    today, problems, notes = datetime.date.today(), [], []
    sup = superseded_ids()
    for f in lifecycle_docs(files):
        st = doc_status(f)
        if st is None:
            problems.append(f"{f}: no Status line in its first lines (current (verified DATE) | proposal | superseded by X | historical)")
            continue
        state, rest, date = st
        age = (today - datetime.date.fromisoformat(date)).days if date else None
        if matches(f, ctx.CFG["archive_keep"]):
            pass  # a finished record of a live folder: not re-verified, never expires
        elif state == "current" and age is None:
            problems.append(f"{f}: Status current without a verified date")
        elif state == "current" and age > ctx.CFG["verify_max_days"]:
            problems.append(f"{f}: last verified {age} days ago ({date}); re-check it against the code and decisions")
        elif state == "proposal" and age is not None and age > ctx.CFG["proposal_max_days"]:
            problems.append(f"{f}: proposal open for {age} days; if it was decided, supersede it or mark it current")
        if state in ("current", "proposal") and sup:
            text = mask_markdown((ctx.ROOT / f).read_text(encoding="utf-8"), fences=True, inline=True)
            for n, ln in enumerate(text.splitlines(), 1):
                for ref in sorted(set(re.findall(r"\b(?:" + "|".join(map(re.escape, sup)) + r")\b", ln))):
                    if marks_superseded(ln, ref, sup[ref]):
                        continue
                    notes.append(f"{f}:{n}: cites {ref}, superseded by {sup[ref]}; update the claim or say it is superseded")
    return problems, notes


def results_index() -> tuple[str, str]:
    """(file, pattern) for the RESULTS index from CFG['indexes'], falling back to the default."""
    for ix in ctx.CFG["indexes"]:
        if "RESULTS" in ix["file"]:
            return ix["file"], ix["pattern"]
    return "docs/RESULTS.md", r"^#{2,3} (\d+[a-z]?)\.(?!\d)\s*(.+)$"


def results_entries(path: str, pattern: str) -> list[tuple[int, str, str, str]]:
    """(line_no, entry_id, heading, body) for every entry matching `pattern` in `path` (generated blocks masked)."""
    p = ctx.ROOT / path
    if not p.exists():
        return []
    text = mask_markdown(p.read_text(encoding="utf-8", errors="replace"))
    rx = re.compile(pattern)
    entries, cur = [], None
    for n, ln in enumerate(text.splitlines(), 1):
        if m := rx.match(ln):
            if cur:
                entries.append((cur[0], cur[1], cur[2], "\n".join(cur[3])))
            cur = (n, m.group(1), ln, [ln])
        elif cur:
            cur[3].append(ln)
    if cur:
        entries.append((cur[0], cur[1], cur[2], "\n".join(cur[3])))
    return entries


PROVENANCE_FIELDS = (
    ("run/commit", re.compile(r"(?:^|[|;,]\s*|[-*]\s+)(?:run(?:\s*id)?|commit|rev(?:ision)?|git)\s*[:=]\s*[^|\s]", re.I | re.M)),
    ("config", re.compile(r"(?:^|[|;,]\s*|[-*]\s+)(?:config(?:\s*hash)?|cfg|params?)\s*[:=]\s*[^|\s]", re.I | re.M)),
    ("command", re.compile(r"(?:^|[|;,]\s*|[-*]\s+)(?:command|cmd)\s*[:=]\s*[^|\s]", re.I | re.M)),
    ("date", re.compile(r"(?:^|[|;,]\s*|[-*]\s+)date\s*[:=]\s*[^|\s]|\b\d{4}-\d{2}-\d{2}\b", re.I | re.M)),
    ("output", re.compile(r"(?:^|[|;,]\s*|[-*]\s+)(?:output(?:\s*path)?|artifacts?|results?\s*path|out(?:dir)?)\s*[:=]\s*[^|\s]", re.I | re.M)),
)


def entry_dates(text: str) -> list[str]:
    """ISO dates of a result entry's text: ISO as written, and 'D Month YYYY' / 'D Mon YYYY' (English; 'D-D Month' keeps the later day) (O43)."""
    found = DATE.findall(text)
    for m in ENTRY_DATE.finditer(text):
        month = next(i for name, i in MONTHS.items() if name.startswith(m.group(3).lower()[:3]))
        found.append(f"{int(m.group(4)):04d}-{month:02d}-{int(m.group(2) or m.group(1)):02d}")
    return found


def results_provenance_warnings() -> list[str]:
    """Warn on RESULTS.md entries missing provenance fields (run/commit, config, command, date, output).
    When `results_provenance_since` is unset, prints one summary warning so legacy logs are not flooded;
    when set (as a date, or as `results_provenance_since_id`), prints per-entry warnings only for entries dated on or after
    `since` and numbered from `since_id`."""
    if str(ctx.CFG.get("results_provenance", "warn")).lower() == "off":
        return []
    path, pattern = results_index()
    since = str(ctx.CFG.get("results_provenance_since") or "").strip()
    since = (entry_dates(since) or [since])[0] if since else ""
    try:
        since_id = int(ctx.CFG.get("results_provenance_since_id") or 0)
    except (TypeError, ValueError):
        since_id = 0
    out, missing_count = [], 0
    for line_no, entry_id, heading, body in results_entries(path, pattern):
        clean = body.replace("**", "")
        if since_id and (m := re.match(r"\d+", entry_id)) and int(m.group()) < since_id:
            continue
        if since:
            dates = entry_dates(heading) or entry_dates(clean)
            if dates and max(dates) < since:
                continue
        missing = [name for name, rx in PROVENANCE_FIELDS if not rx.search(clean)]
        if missing:
            if since or since_id:
                out.append(f"{path}:{line_no}: result entry {entry_id} missing provenance field(s): {', '.join(missing)}")
            else:
                missing_count += 1
    if not (since or since_id) and missing_count:
        import datetime
        today = datetime.date.today().isoformat()
        noun = "entry lacks" if missing_count == 1 else "entries lack"
        out.append(f'{path}: {missing_count} result {noun} provenance; set results_provenance_since = "{today}" '
                   f'to check only new ones, or results_provenance = "off"')
    return out


def runs_index_ids() -> tuple[str, set[str]]:
    """(runs_file, run_ids) parsed from the run index table (docs/RUNS.md or [tool.docmap.runs].out)."""
    rc = ctx.CFG.get("runs")
    runs_file = rc.get("out", "docs/RUNS.md") if isinstance(rc, dict) else "docs/RUNS.md"
    p = ctx.ROOT / runs_file
    if not p.exists():
        return runs_file, set()
    ids, in_table, col = set(), False, 0
    for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.strip()
        if not s.startswith("|"):
            in_table = False
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if not in_table:
            in_table = True
            col = next((i for i, h in enumerate(cells) if h.strip("*` ").lower() in ("run", "run_id", "run id", "id")), 0)
        elif not re.fullmatch(r"[\s:|-]+", s) and col < len(cells):
            val = cells[col].strip("*`[] ")
            if val:
                ids.add(val)
    return runs_file, ids


def result_run_warnings() -> list[str]:
    """Warn when a RESULTS.md entry names a Run id that is not in the run index (docs/RUNS.md) (O26)."""
    runs_file, known_runs = runs_index_ids()
    if not (ctx.ROOT / runs_file).exists():
        return []
    res_path, res_pat = results_index()
    if not (ctx.ROOT / res_path).exists():
        return []
    # an explicit `Run:` / `Run id:` field; a value in backticks must close right after the id (`scv1 run ...` is a command)
    run_re = re.compile(r"(?:^|[|;,]\s*|[-*]\s+)run(?:\s*id)?\s*[:=]\s*(?:`([A-Za-z0-9_./-]+)`|([A-Za-z0-9_./-]+))", re.I | re.M)
    try:
        id_pattern = re.compile(str(ctx.CFG.get("runs_id_pattern") or "")) if ctx.CFG.get("runs_id_pattern") else None
    except re.error:
        id_pattern = None
    acronyms = not any(r.isalpha() and r.isupper() for r in known_runs)  # then an all-caps word (ELSC) is a cluster or host name
    out = []
    for line_no, entry_id, _head, body in results_entries(res_path, res_pat):
        clean = body.replace("**", "")
        for run_id in dict.fromkeys(a or b for a, b in run_re.findall(clean)):
            if run_id.startswith("<") or run_id in known_runs:
                continue
            if "/" in run_id or re.search(r"\.[A-Za-z][A-Za-z0-9]{0,4}$", run_id):  # a path or file, never a run id
                continue
            if id_pattern and not id_pattern.fullmatch(run_id) or not id_pattern and acronyms and run_id.isalpha() and run_id.isupper():
                continue
            out.append(f"{res_path}:{line_no}: result entry {entry_id} references run '{run_id}', which is not in {runs_file}")
    return out


WF_RANGE_RE = re.compile(r"(?<![A-Za-z0-9_./:-])([A-Za-z0-9_./-]+\.[A-Za-z0-9]+):L?(\d+)(?:-L?(\d+))?(?![A-Za-z0-9_.-])")
WF_LINK_RE = re.compile(r"\]\(([^)#\s]+)#L(\d+)(?:-L?(\d+))?\)")
WF_PATH_RE = re.compile(r"`([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+\.[A-Za-z0-9]+)`")


def workflow_card_warnings(files: list[str]) -> list[str]:
    """Verify workflow cards under `workflows_dir`: file paths exist, line ranges stay within EOF,
    and referenced files have not changed by more than `workflow_churn_lines` since the card's date (O40)."""
    wf_dir = str(ctx.CFG.get("workflows_dir") or "").strip().rstrip("/")
    if not wf_dir:
        return []
    cards = [f for f in files if f.endswith(".md") and under(f, wf_dir) and Path(f).name.lower() != "readme.md"]
    if not cards:
        return []
    churn_limit = int(ctx.CFG.get("workflow_churn_lines", 50) or 0)
    out, line_counts, churn_cache = [], {}, {}

    def file_lines(rel: str) -> int:
        if rel not in line_counts:
            line_counts[rel] = len((ctx.ROOT / rel).read_text(encoding="utf-8", errors="replace").splitlines())
        return line_counts[rel]

    def file_churn(rel: str, since: str) -> int:
        key = (rel, since)
        if key not in churn_cache:
            total = 0
            for ln in git_out("log", f"--since={since}", "--numstat", "--format=", "--", rel).splitlines():
                parts = ln.split("\t")
                if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                    total += int(parts[0]) + int(parts[1])
            churn_cache[key] = total
        return churn_cache[key]

    for card in cards:
        st = doc_status(card)
        if st and st[0] in RETIRED:
            continue
        card_date = st[2] if st else None
        in_files_sec, seen_files = False, set()
        for n, ln in enumerate(mask_markdown((ctx.ROOT / card).read_text(encoding="utf-8", errors="replace"), fences=True).splitlines(), 1):
            s = ln.strip()
            if s.startswith("#"):
                in_files_sec = "files to read" in s.lower()
                continue
            refs: list[tuple[str, int | None, int | None]] = []
            for m in WF_RANGE_RE.finditer(ln):
                refs.append((m.group(1), int(m.group(2)), int(m.group(3)) if m.group(3) else None))
            for m in WF_LINK_RE.finditer(ln):
                target = m.group(1)
                if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", target):
                    continue
                cand = (Path(card).parent / target).resolve()
                try:
                    rel = cand.relative_to(ctx.ROOT.resolve()).as_posix()
                except ValueError:
                    rel = target
                refs.append((rel, int(m.group(2)), int(m.group(3)) if m.group(3) else None))
            matched_paths = {r[0] for r in refs}
            if in_files_sec:
                for m in WF_PATH_RE.finditer(ln):
                    if m.group(1) not in matched_paths:
                        refs.append((m.group(1), None, None))
            for rel, start, end in refs:
                p = ctx.ROOT / rel
                if not p.is_file():
                    out.append(f"{card}:{n}: workflow card references missing file `{rel}`")
                    continue
                seen_files.add(rel)
                if start is not None:
                    n_lines = file_lines(rel)
                    hi = end if end is not None else start
                    rng = f"{start}-{end}" if end is not None else str(start)
                    if start < 1 or (end is not None and end < start):
                        out.append(f"{card}:{n}: invalid line range {rng} in `{rel}`")
                    elif hi > n_lines:
                        out.append(f"{card}:{n}: line range {rng} in `{rel}` points past EOF ({n_lines} lines)")
        if card_date and churn_limit > 0:
            for rel in sorted(seen_files):
                ch = file_churn(rel, card_date)
                if ch > churn_limit:
                    out.append(f"{card}: `{rel}` changed by {ch} lines since {card_date} (workflow_churn_lines = {churn_limit}); re-check its line ranges")
    return out


def retired_docs(files: list[str]) -> list[str]:
    """Lifecycle docs whose Status is historical or superseded, outside archive_dir and archive_keep: what `archive` moves."""
    return [f for f in lifecycle_docs(files) if not matches(f, ctx.CFG["archive_keep"]) and (st := doc_status(f)) and st[0] in RETIRED]


def max_retired_age(retired: list[str], stop: int) -> int:
    """Days since the oldest of these docs got its Status line (git log of that line, else the file's last commit),
    stopping early once one is older than `stop`. A doc that is untracked, or whose Status line changed since HEAD, was
    retired today. Needs full history: in a shallow clone (CI's default fetch-depth 1) every doc looks recent."""
    import datetime
    today, oldest = datetime.date.today(), 0
    dirty = {}
    for ln in git_out("status", "--porcelain", "--", *retired).splitlines():   # one call for all of them
        if len(ln) > 3:
            dirty[ln[3:].strip().strip('"').split(" -> ")[-1]] = ln[:2]
    for f in retired:
        if dirty.get(f) == "??":
            continue
        if f in dirty and any(STATUS_LINE.match(d[1:].strip()) for d in git_out("diff", "-U0", "HEAD", "--", f).splitlines()
                              if d[:1] in "+-" and not d.startswith(("+++", "---"))):
            continue
        line = next((ln.strip() for ln in (ctx.ROOT / f).read_text(encoding="utf-8", errors="replace").splitlines()[:15]
                     if STATUS_LINE.match(ln.strip())), "")
        when = (git_out("log", "-1", "--format=%as", "-S" + line, "--", f).strip() if line else "") \
            or git_out("log", "-1", "--format=%as", "--", f).strip()
        if when:
            oldest = max(oldest, (today - datetime.date.fromisoformat(when)).days)
        if oldest > stop:
            break
    return oldest


def cmd_docs(args):
    """The audit queue: live lifecycle docs (current, proposal, or no Status line) outside archive_keep, oldest
    verification first, then counts of the retired docs and kept records; --all lists every lifecycle doc."""
    show_all = "--all" in args
    rows, retired, kept = [], 0, 0
    for f in lifecycle_docs(tracked_files()):
        st = doc_status(f)
        if not show_all and matches(f, ctx.CFG["archive_keep"]):
            kept += 1
            continue
        if not show_all and st and st[0] in RETIRED:
            retired += 1
            continue
        rows.append((st[2] if st and st[2] else "0000-00-00", f, f"{st[0]} {st[1]}".strip() if st else "NO STATUS LINE"))
    for date, f, st in sorted(rows):
        print(f"{date}  {f}: {st}")
    if not show_all:
        cmd = self_cmd()
        print(f"{retired} retired (historical/superseded)" + (f": `python {cmd} archive` moves them out of the live folders" if retired else ""))
        print(f"{kept} kept records (archive_keep)" + (f"; `python {cmd} docs --all` lists every doc" if retired or kept else ""))


def append_only_log(f: str) -> bool:
    """The append-only logs: the configured indexes (DECISIONS, RESULTS), the run index, the WORKLOG and its months."""
    runs = ctx.CFG["runs"].get("out", "docs/RUNS.md") if isinstance(ctx.CFG.get("runs"), dict) else None   # cmd_runs' default
    return f in {ix["file"] for ix in ctx.CFG["indexes"]} or f in (ctx.CFG["worklog"], runs) or under(f, ctx.CFG["worklog_dir"])
