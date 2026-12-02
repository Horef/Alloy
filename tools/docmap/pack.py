"""The `pack` command: a token-budgeted reading list for a question."""
from __future__ import annotations

import ast
import re
import sys
from collections import defaultdict
from pathlib import Path

from . import ctx
from .ctx import CODE_EXT, git_run, plural, self_cmd, stem, tokens, tracked_files, under
from .docs import doc_entries, find_tier, readme_description
from .git_ops import ledger_entries
from .lang_py import Graph, analyse, field_sites, file_summary, importers, is_test_file, reach


PACK_STOP = {"the", "and", "for", "how", "does", "what", "where", "why", "with", "from", "into", "this", "that", "is", "are", "of", "to", "in", "on", "a"}


def words_of(text: str) -> list[str]:
    """Lower-case word stems of prose or code identifiers: `ClipGrad`, `clip_grad` and "clipping grads" share clip and grad."""
    return [stem(w) for w in re.findall(r"[a-z0-9]+", re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text).lower()) if len(w) >= 2]


def term_score(text: str, terms: list[str]) -> tuple[int, int]:
    """(distinct query terms found, total occurrences) in the text."""
    seen = defaultdict(int)
    for w in words_of(text):
        seen[w] += 1
    hit = [t for t in terms if seen[t]]
    return len(hit), sum(seen[t] for t in hit)


def fill(lines: list[str], allowance: int) -> tuple[list[str], int]:
    """The longest prefix of lines within `allowance` tokens (room kept for a "+K more" line) and the unused tokens."""
    out, used = [], 0
    for i, ln in enumerate(lines):
        cost = tokens(ln) + 1
        if used + cost > allowance - (6 if i < len(lines) - 1 else 0):
            out.append(f"  ... +{len(lines) - i} more")
            return out, max(0, allowance - used - 6)
        out.append(ln)
        used += cost
    return out, allowance - used


def cmd_pack(args):
    """One budgeted orientation brief for a topic: the files, signatures, field flow, live decisions/results/facts, tests and recent
    commits that match the query words (identifiers split, word stems compared), composed from the other views; never over budget."""
    usage = "usage: docmap.py pack QUERY... [--files PATH...] [--budget TOKENS]"
    words, seeds, mode, budget, i = [], [], "q", 4000, 0
    while i < len(args):
        a = args[i]
        if a == "--budget":
            i += 1
            try:
                budget = int(args[i])
            except (IndexError, ValueError):
                sys.exit(usage)
            if budget < 1:
                sys.exit(usage)
        elif a == "--files":
            mode = "f"
        elif a.startswith("--"):
            sys.exit(usage)
        else:
            (seeds if mode == "f" else words).append(a.removeprefix("./").rstrip("/") if mode == "f" else a)
        i += 1
    if not words and not seeds:
        sys.exit(usage)
    terms = [t for t in dict.fromkeys(w for q in words for w in words_of(q)) if t not in PACK_STOP]
    files = tracked_files()
    mods = analyse(files)
    g = Graph(mods)
    by_mod = defaultdict(list)
    for d in g.defs.values():
        by_mod[d.mod].append(d)
    path_mod = {m.path: m for m in mods.values()}
    cards = ctx.CFG["workflows_dir"]
    cands = [f for f in files if Path(f).suffix in CODE_EXT or (f.endswith(".md") and under(f, cards))]
    ranked = []
    for f in cands:
        m = path_mod.get(f)
        text = f"{f} {file_summary(f, path_mod)} " + (" ".join(d.sig for d in by_mod[m.name]) if m else "")
        ranked.append((*term_score(text, terms), f))
    if seeds:
        chosen_all = sorted(((f, ) for f in files if any(under(f, s_) for s_ in seeds) and Path(f).suffix in CODE_EXT | {".md"}))
        score_of = {r[2]: r[:2] for r in ranked}
        picked = sorted((f for (f,) in chosen_all), key=lambda f: (is_test_file(f), -score_of.get(f, (0, 0))[0], -score_of.get(f, (0, 0))[1], f))
        matched_files = len(picked)
    else:
        hits = sorted((r for r in ranked if r[0]), key=lambda r: (is_test_file(r[2]), -r[0], -r[1], r[2]))   # tests have their own section
        picked, matched_files = [r[2] for r in hits], len(hits)
    cap = 12 if seeds else 6
    chosen = picked[:cap]
    sel_mods = [path_mod[f] for f in chosen if f in path_mod]
    imp = importers(mods)
    cmd = self_cmd()
    tested = {m.name: sorted(mods[n].path for n in reach(imp, [m.name]) if is_test_file(mods[n].path))
              for m in sel_mods if not is_test_file(m.path)}   # source module -> the test files that import it, directly or not
    test_names = {}

    def names_in(test_path: str) -> set[str]:
        if test_path not in test_names:
            tree = path_mod[test_path].tree
            test_names[test_path] = set() if tree is None else {n.id if isinstance(n, ast.Name) else n.attr
                                                                for n in ast.walk(tree) if isinstance(n, (ast.Name, ast.Attribute))}
        return test_names[test_path]

    def test_list(paths: list[str], limit: int) -> str:
        return ", ".join(paths[:limit]) + (f" +{len(paths) - limit}" if len(paths) > limit else "")

    ledger = ledger_entries()
    items = []   # (distinct, tf, live, text)
    for lab, f, ln, title, body, by in ledger:
        d, tf = term_score(f"{title} {title} {body}", terms)
        if not d and seeds and any(sd in body for sd in seeds):
            d, tf = 1, 1
        if d:
            best = max((x for x in body.splitlines()[1:] if x.strip()), key=lambda x: term_score(x, terms)[0], default="").strip()
            badge = f" [SUPERSEDED by {by}]" if by else ""
            items.append((d, tf, 0 if by else 1, f"  {lab}{badge}: {title[:80]}  [{f}:{ln}]" + (f"\n      {best[:110]}" if best else "")))
    ledger_files = {e[1] for e in ledger}
    skip = {ctx.CFG["worklog"], ctx.CFG["map"], ctx.CFG["status"], ctx.CFG["facts_out"], *ledger_files}
    for f in files:
        if f.endswith(".md") and f not in skip and not under(f, ctx.CFG["worklog_dir"]) and (f.startswith("docs/") or "/" not in f):
            tier, _label = find_tier(f)
            if tier:
                continue
            for ln, head, body in doc_entries(f):
                d, tf = term_score(f"{head} {head} {body}", terms)
                if d:
                    items.append((d, tf, 1, f"  {f}:{ln}  {head[:90]}"))
    facts = []
    if (ctx.ROOT / ctx.CFG["facts_out"]).exists():
        for row in (ctx.ROOT / ctx.CFG["facts_out"]).read_text(encoding="utf-8").splitlines():
            cells = [c.strip() for c in row.strip("|").split("|")]
            if row.startswith("|") and len(cells) >= 3 and term_score(" ".join(cells), terms)[0]:
                facts.append(f"  fact {cells[0]} = {cells[1][:60]}  [{cells[2][:60]}]")
    items.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3]))
    n_dec = sum(1 for it in items if it[3].lstrip().split(":")[0].split(" ")[0] in {e[0] for e in ledger})

    sections = []
    flines = []
    for f in chosen:
        m = path_mod.get(f)
        n = len(imp.get(m.name, ())) if m else 0
        summary = file_summary(f, path_mod)
        flines.append(f"  {f}" + (f"  {summary[:80]}" if summary else "") + (f"  [imported by {n}]" if n else "")
                      + ("" if not m or m.name not in tested else f"  [tested by {len(tested[m.name])}]" if tested[m.name] else "  [untested]"))
    dirs = list(dict.fromkeys(str(Path(f).parent) for f in chosen if str(Path(f).parent) != "."))
    for d_ in dirs[:3]:
        if desc := readme_description(d_):
            flines.append(f"  {d_}/  {desc[:100]}")
    if len(picked) > len(chosen):
        flines.append(f"  (top {len(chosen)} of {len(picked)} files; narrow with --files PATH)")
    sections.append(("Files", 0.12, flines))

    refs = defaultdict(int)
    for owner, _mod, target, _line, _call in g.refs:
        if owner != target and not owner.startswith(target + "."):
            refs[target] += 1
    syms = []
    for m in sel_mods:
        for d in by_mod[m.name]:
            if d.kind == "method" and (d.qual.count(".") != 1 or (d.qual.split(".")[-1].startswith("_") and not refs[d.key])):
                continue
            if d.kind == "def" and "." in d.qual:
                continue
            syms.append((is_test_file(m.path), -term_score(f"{d.qual} {d.sig}", terms)[0], -refs[d.key], m.path, d))
    syms.sort(key=lambda x: (x[0], x[1], x[2], x[3], x[4].line))
    slines, last = [], None
    for _t, _s, _r, path, d in syms:
        tests = tested.get(d.mod)
        if path != last:
            slines.append(f"  {path}" + ("" if tests is None else f"  [tested by {test_list(tests, 3)}]" if tests else "  [untested]"))
            last = path
        hit = [t for t in tests or () if d.qual.split(".")[-1] in names_in(t)]
        slines.append(f"    {d.line:>5}  {d.sig}" + ("" if not tests else f"  [tests: {test_list(hit, 2)}]" if hit else "  [untested]"))
    sections.append(("Signatures (read the lines before editing)", 0.33, slines))

    flds = []
    for w in dict.fromkeys(words):
        parts = [x for x in w.split(".") if x]
        if not parts or not re.fullmatch(r"[\w.]+", w):
            continue
        found = {"write": [], "read": []}
        for m in sel_mods:
            for kind, line, label, text in field_sites(m, parts):
                if kind in found:
                    found[kind].append(f"    {kind[0].upper()} {m.path}:{line}  {label}  {text[:70]}")
        if found["write"] or found["read"]:
            flds.append(f"  {w}: {plural(len(found['write']), 'write')}, {plural(len(found['read']), 'read')}")
            flds += found["write"][:2] + found["read"][:2]
    sections.append(("Fields (attribute / key flow in these files)", 0.15, flds))

    sections.append(("Decisions, results, docs, facts (live first)", 0.30, [it[3] for it in items] + facts))

    tl = []
    tests = []
    queue = [m.name for m in sel_mods]
    parent = {n: None for n in queue}
    for cur in queue:
        for src in sorted(imp.get(cur, ())):
            if src not in parent:
                parent[src] = cur
                queue.append(src)
    tests = sorted(mods[n].path for n in parent if is_test_file(mods[n].path))
    if tests:
        tl.append("  tests: " + ", ".join(tests[:8]) + (f" (+{len(tests) - 8})" if len(tests) > 8 else ""))
    if chosen:
        r = git_run("log", "-n", "3", "--date=short", "--format=%ad %h %s", "--", *chosen)
        if r is not None and r.returncode == 0 and r.stdout.strip():
            tl.append("  Recent commits:")
            tl += [f"    {ln[:110]}" for ln in r.stdout.splitlines()]
    if sel_mods or items:
        drill = "get D<n> | calls NAME | why NAME | field NAME | tests-for PATH"
        tl.append(f"  drill down: python {cmd} {drill}")
    sections.append(("Tests and recent changes", 0.10, tl))

    head = [f"# pack: {' '.join(words) or ' '.join(seeds)}  (derived orientation pack; read the target lines before editing)"]
    if not (chosen or items or facts):
        print("\n".join(head + ["nothing matched: try other words (identifiers are split on _ and case), or --files PATH"]))
        return
    head.append(f"matched {plural(matched_files, 'file')}, {plural(n_dec, 'decision/result')}, {plural(len(facts), 'fact')}; sections list what fits, the rest is counted")
    out = list(head)
    left = budget - tokens("\n".join(head)) - 1
    total, carry = max(left, 0), 0
    for title, share, lines in sections:
        if not lines:
            continue
        got, carry = fill(lines, int(total * share) + carry)
        out += [f"## {title}"] + got
    text = "\n".join(out)
    while tokens(text) > budget and len(out) > 1:   # the hard guarantee: drop whole lines from the end first
        out.pop()
        text = "\n".join(out)
    print(text[: budget * 4])
