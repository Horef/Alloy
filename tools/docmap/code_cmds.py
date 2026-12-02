"""Code-lookup commands: where, show, uses, calls, deps, map, tests-for, field."""
from __future__ import annotations

import ast
import re
import sys
from collections import defaultdict
from pathlib import Path

from . import ctx
from .ctx import CODE_EXT, limit_opt, parse_flags, plural, self_cmd, tokens, tracked_files, under
from .docs import load_structured
from .hints import changed_py_files, merge_base
from .lang_py import (
    Graph, TYPE_METHODS, analyse, edges_via, field_sites, file_summary, find_defs, find_module, importer_list,
    importers, internal_edges, is_test_file, owner_label, reach, sccs, scope_mods, stub_targets,
)


def cmd_where(args):
    name = args[0]
    mods = analyse(tracked_files())
    defs = [(m, s) for m in mods.values() for s in m.symbols if s[1] == name]
    if not defs:
        print(f"no top-level definition of {name!r}")
    for m, (kind, _n, line, sig) in defs:
        print(f"defined: {m.path}:{line}  {kind} {sig}")
        print("imported by: " + importer_list(mods, m.name, name))
    refs = []
    for m in mods.values():
        if m.tree is None:
            continue
        for node in ast.walk(m.tree):
            hit = (isinstance(node, ast.Name) and node.id == name) or (isinstance(node, ast.Attribute) and node.attr == name)
            if hit:
                refs.append(f"{m.path}:{node.lineno}")
    print(f"references ({len(refs)}):")
    for r in sorted(set(refs), key=lambda s: (s.split(':')[0], int(s.split(':')[1])))[:200]:
        print(f"  {r}")


def cmd_show(args):
    files = tracked_files()
    mods = analyse(files)
    m = find_module(args[0], mods)
    if not m:
        print(file_summary(args[0], {}) or "not a Python module in the repository; read the file directly")
        return
    print(f"{m.path}  (module {m.name})\n\n{m.doc or '(no docstring)'}\n")
    if m.name in (stubs := stub_targets(mods)):
        print(f"forwarding stub: imports of it count for {mods[stubs[m.name]].path}; read that file\n")
    for kind, n, line, sig in m.symbols:
        print(f"  {line:>5}  {kind} {sig}")
    print("\nimported by: " + importer_list(mods, m.name))


def cmd_uses(args):
    mods = analyse(tracked_files())
    m = find_module(args[0], mods)
    if not m:
        sys.exit(f"{args[0]}: not a Python module in the repository")
    out = {}
    for src, dst, _, via in edges_via(mods):
        if src == m.name and dst != m.name:
            out.setdefault(mods[dst].path, set()).update({mods[via].path} if via else ())
    print("imports from the repo: " + (", ".join(p + (f" (via stub {', '.join(sorted(v))})" if v else "") for p, v in sorted(out.items())) or "—"))
    print("imported by: " + importer_list(mods, m.name))


def cmd_calls(args):
    try:
        depth = int(args[args.index("--depth") + 1]) if "--depth" in args else 1
        name = next(a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or args[i - 1] != "--depth"))
    except (IndexError, ValueError, StopIteration):
        sys.exit("usage: docmap.py calls NAME [--depth N]")
    files = tracked_files()
    g = Graph(analyse(files))
    found = find_defs(g, name)
    if not found:
        other = [f for f in files if Path(f).suffix in CODE_EXT - {".py"}
                 and re.search(rf"\b{re.escape(name.split('.')[-1])}\b", (ctx.ROOT / f).read_text(encoding="utf-8", errors="replace"))]
        hint = f"; it appears in {', '.join(other[:5])}: calls reads Python only, grep those files" if other else ""
        sys.exit(f"no Python definition of {name!r}{hint}")
    if len(found) > 5:
        print(f"{len(found)} definitions match {name!r}; qualify it (module.name, Class.method or path.py:name):")
        for d in found:
            print(f"  {d.key}  {g.mods[d.mod].path}:{d.line}")
        return
    by_owner, by_target = defaultdict(list), defaultdict(list)
    for r in g.refs:
        by_owner[r[0]].append(r)
        by_target[r[2]].append(r)
    unres = defaultdict(list)
    for b in g.byname:
        unres[b[0]].append(b)

    owned = {}

    def owners_of(key):  # a class's calls include its methods'
        if key not in owned:
            d = g.defs[key]
            owned[key] = {key} | ({k for k in g.defs if k.startswith(key + ".")} if d.kind == "class" else set())
        return owned[key]

    def callees(key, level, seen, pad):
        hits, called = defaultdict(set), set()
        for o in owners_of(key):
            for _o, _m, t, line, call in by_owner[o]:
                if t not in owners_of(key):
                    hits[t].add(line)
                    called |= {t} if call else set()
        for t in sorted(hits):
            d = g.defs[t]
            print(f"{pad}{t}  {g.mods[d.mod].path}:{d.line}  (line {', '.join(map(str, sorted(hits[t])[:6]))})"
                  + ("" if t in called else "  (reference, not a call)"))
            if level < depth and t not in seen:
                seen.add(t)
                callees(t, level + 1, seen, pad + "    ")

    def callers(key, level, seen, pad):
        rows = sorted({(g.mods[m].path, line, o, m, call) for k in owners_of(key) for o, m, _t, line, call in by_target[k]
                       if o not in owners_of(key)})
        for path, line, o, m, call in rows[:200]:
            print(f"{pad}{path}:{line}  {owner_label(g, o, m)}" + ("" if call else "  (reference, not a call)"))
            if level < depth and o != m and o not in seen:
                seen.add(o)
                callers(o, level + 1, seen, pad + "    ")
        if len(rows) > 200:
            print(f"{pad}... {len(rows) - 200} more")

    names_by_short = defaultdict(list)
    for k, d in g.defs.items():
        names_by_short[d.qual.split(".")[-1]].append(k)
    for d in found:
        print(f"{d.key}  {d.sig}  {g.mods[d.mod].path}:{d.line}-{d.end}")
        print("calls:" if depth == 1 else f"calls (depth {depth}):")
        callees(d.key, 1, {d.key}, "  ")
        mine = [b for o in owners_of(d.key) for b in unres[o]]
        ub = sorted({(b[2], b[4]) for b in mine if b[2] in names_by_short and b[2] not in TYPE_METHODS})
        common = sorted({b[2] for b in mine if b[2] in TYPE_METHODS})
        if ub:
            print("  by name only (not resolved; could be one of):")
            for short_name, text in ub:
                cands = names_by_short[short_name]
                print(f"    {text}()  -> " + ", ".join(cands[:4]) + (f" (+{len(cands) - 4})" if len(cands) > 4 else ""))
        common = [c for c in common if c in names_by_short]
        if common:
            print("  not guessed (dict/list/str method names that the repo also defines): "
                  + ", ".join(f".{c}()" for c in common))
        ext = sorted({x for o in owners_of(d.key) for x in g.other[o]})
        if ext:
            print("  outside the repo: " + ", ".join(ext[:12]) + (f" (+{len(ext) - 12})" if len(ext) > 12 else ""))
        print("called by:")
        callers(d.key, 1, {d.key}, "  ")
        short_name = d.qual.split(".")[-1]
        ob = sorted({(g.mods[b[1]].path, b[3], b[0], b[1], b[4]) for b in g.byname if b[2] == short_name})
        if ob:
            print(f"  by name only (calls of .{short_name}() that could not be resolved):")
            for path, line, o, m, text in ob[:50]:
                print(f"    {path}:{line}  {owner_label(g, o, m)}  {text}()")
        print()


def cmd_deps(args):
    mermaid = "--mermaid" in args
    path = next((a for a in args if not a.startswith("--")), "")
    mods = analyse(tracked_files())
    inside = scope_mods(mods, path)
    if not inside:
        sys.exit(f"no Python modules under {path or 'the repository'!r}: deps reads Python imports only")
    edges, top = defaultdict(set), set()
    for src, dst, _ in internal_edges(mods, toplevel_only=True):
        top.add((src, dst))
    for src, dst, _ in internal_edges(mods):
        if src != dst:
            edges[src].add(dst)
    prefix = []
    if len(inside) > 1:  # shared dotted prefix of the module names, shown once
        for parts in zip(*(k.split(".") for k in inside)):
            if len(set(parts)) > 1:
                break
            prefix.append(parts[0])

    def label(k):
        p = k.split(".")
        if prefix and p == prefix:
            return "__init__"
        return ".".join(p[len(prefix):]) if k in inside and len(p) > len(prefix) else k

    inner = {k: {d for d in edges.get(k, ()) if d in inside} for k in inside}
    cycles_top = sccs(inside, {k: {d for d in v if (k, d) in top} for k, v in inner.items()})
    cycles_all = [c for c in sccs(inside, inner) if not any(set(c) <= set(t) for t in cycles_top)]
    if mermaid:
        ids = {k: f"m{i}" for i, k in enumerate(sorted(inside))}
        print("graph LR")
        for k in sorted(inside):
            print(f'  {ids[k]}["{label(k)}"]')
        for k in sorted(inside):
            for d in sorted(inner[k]):
                print(f"  {ids[k]} {'-->' if (k, d) in top else '-.->'} {ids[d]}")
        for c in cycles_top:
            for k in c:
                print(f"  style {ids[k]} stroke:#c00,stroke-width:2px")
        return
    print(f"deps of {path or 'the repository'}: {len(inside)} modules" + (f", names relative to {'.'.join(prefix)}" if prefix else "")
          + "  (~ = imported inside a function)")
    for k in sorted(inside):
        ins = [("" if (k, d) in top else "~") + label(d) for d in sorted(inner[k])]
        outs = [("" if (k, d) in top else "~") + d for d in sorted(edges.get(k, set()) - set(inside))]
        line = f"  {label(k)} -> " + (", ".join(ins) or "—")
        if outs:
            line += "   | outside: " + ", ".join(outs)
        print(line)
    imp = importers(mods)
    users = sorted({u for k in inside for u in imp.get(k, ()) if u not in inside})
    print("imported from outside by: " + (", ".join(users[:20]) + (f" (+{len(users) - 20})" if len(users) > 20 else "") or "—"))
    for c in cycles_top:
        print("import cycle (top-level imports): " + " <-> ".join(label(k) for k in c))
    for c in cycles_all:
        print("cycle through function-level imports: " + " <-> ".join(label(k) for k in c))
    if not cycles_top and not cycles_all:
        print("no import cycles")


def cmd_map(args):
    try:
        budget = int(args[args.index("--budget") + 1]) if "--budget" in args else 2000
    except (IndexError, ValueError):
        sys.exit("usage: docmap.py map [PATH] [--budget TOKENS]")
    path = next((a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or args[i - 1] != "--budget")), "")
    files = tracked_files()
    mods = analyse(files)
    g = Graph(mods)
    inside = scope_mods(mods, path)
    if not inside:
        sys.exit(f"no Python modules under {path or 'the repository'!r}: map reads Python only")
    ref_files, ref_count = defaultdict(set), defaultdict(int)
    for owner, mod, target, _line, _call in g.refs:
        if owner != target and not owner.startswith(target + "."):
            ref_files[target].add(mods[mod].path)
            ref_count[target] += 1
    imp = importers(mods)

    def score(k):
        d = g.defs[k]
        return (len(ref_files[k]), ref_count[k], len(imp.get(d.mod, ())))

    def mappable(d):  # top-level functions and classes, and methods of top-level classes
        if d.kind == "method":
            return d.qual.count(".") == 1 and (ref_count[d.key] or not d.qual.split(".")[-1].startswith("_"))
        return "." not in d.qual and (ref_count[d.key] or not d.qual.startswith("_"))

    cands = [k for k, d in g.defs.items() if d.mod in inside and mappable(d)]
    cands.sort(key=lambda k: (tuple(-x for x in score(k)), k))
    skipped = sum(1 for f in files if Path(f).suffix in CODE_EXT - {".py"} and (not path or f.startswith(path.rstrip("/") + "/")))

    def render(n):
        chosen = set(cands[:n])
        for k in list(chosen):
            if g.defs[k].cls:
                chosen.add(g.defs[k].cls)
        per_file = defaultdict(list)
        for k in chosen:
            per_file[g.defs[k].mod].append(k)
        order = sorted(per_file, key=lambda m: (-max(score(k)[0] for k in per_file[m]), -len(imp.get(m, ())), mods[m].path))
        out = []
        for m in order:
            mo = mods[m]
            out.append(f"{mo.path}" + (f"  (imported by {len(imp[m])})" if imp.get(m) else "") + (f": {mo.summary[:80]}" if mo.summary else ""))
            for k in sorted(per_file[m], key=lambda k: g.defs[k].line):
                d = g.defs[k]
                used = f"  [{len(ref_files[k])} files]" if ref_files[k] else ""
                out.append(f"  {'  ' if d.cls else ''}{d.line}: {d.sig}{used}")
        rest = len(cands) - n
        if rest > 0:
            out.append(f"... {rest} more symbols; raise --budget or narrow PATH")
        if skipped:
            out.append(f"({skipped} non-Python code files not mapped: not supported)")
        return "\n".join(out)

    lo, hi = 0, len(cands)
    while lo < hi:  # the largest number of top-ranked symbols whose rendering fits the budget
        mid = (lo + hi + 1) // 2
        if tokens(render(mid)) <= budget:
            lo = mid
        else:
            hi = mid - 1
    text = render(lo)
    print(text if tokens(text) <= budget else text[: budget * 4])


def cmd_tests_for(args):
    """The test files that import PATH, directly or through other modules: what to run after editing it."""
    usage = "usage: docmap.py tests-for [PATH...] [--base REF] [--paths]"
    pos, opts = parse_flags(args, usage, valued=("--base",), bools=("--paths",))
    if not pos and "--base" not in opts:
        sys.exit(usage)
    mods = analyse(tracked_files())
    imp = importers(mods)
    starts = []
    for a in pos:
        m = find_module(a, mods)
        if not m:
            sys.exit(f"{a}: not a Python module in the repository")
        starts.append(m.name)
    if base := opts.get("--base"):
        if (mb := merge_base(base)) is None:
            sys.exit(f"--base {base}: not a git revision")
        starts += [m.name for p in changed_py_files(mb) if (m := find_module(p, mods))]
        starts = list(dict.fromkeys(starts))
    parent = reach(imp, starts)
    hits = []
    for n in parent:
        if not is_test_file(mods[n].path):
            continue
        via, c = [], parent[n]
        while c is not None and parent[c] is not None:
            via.append(mods[c].path)
            c = parent[c]
        hits.append((len(via), mods[n].path, via))
    hits.sort()
    if opts.get("--paths"):
        if hits:
            print(" ".join(sorted(h[1] for h in hits)))
        return
    what = ", ".join(mods[n].path for n in starts[:6]) + (f" (+{len(starts) - 6})" if len(starts) > 6 else "")
    if not starts:
        print(f"tests for changes since {base}: no changed Python files")
        return
    print(f"tests for {what}: {plural(len(hits), 'test file')}")
    for _hops, path, via in hits[:20]:
        print(f"  {path}" + (f"  (via {' -> '.join(via)})" if via else ""))
    if len(hits) > 20:
        print(f"  ... +{len(hits) - 20} more")
    if not hits:
        print("  none imports it, directly or through other modules (tests that reach it by path, subprocess or config are not seen)")


def config_hits(files: list[str], parts: list[str], scope: str):
    """(file, dotted path, value) for keys in tracked JSON/TOML files whose path ends with `parts`."""
    import json
    k, found = len(parts), []

    def walk(v, path, f):
        if isinstance(v, dict):
            for key, val in v.items():
                if [*path, str(key)][-k:] == parts:
                    found.append((f, ".".join([*path, str(key)]), json.dumps(val, default=str)[:40]))
                walk(val, [*path, str(key)], f)
        elif isinstance(v, list):
            for item in v[:200]:
                walk(item, path, f)

    for f in files:
        if f.endswith((".json", ".toml")) and (not scope or under(f, scope)) and (ctx.ROOT / f).stat().st_size < 300_000:
            data, err = load_structured(f)
            if err is None:
                walk(data, [], f)
    return found


def cmd_field(args):
    """Every read and write of an attribute or dict key NAME (a.b: a dotted path) in the Python code, split into WRITES and READS."""
    usage = "usage: docmap.py field NAME [PATH] [--writes | --reads] [--limit N]  (alias: key; NAME may be dotted: training.lr)"
    pos, opts = parse_flags(args, usage, valued=("--limit",), bools=("--writes", "--reads"))
    if not pos or len(pos) > 2:
        sys.exit(usage)
    parts = [x for x in pos[0].split(".") if x]
    if not parts:
        sys.exit(usage)
    scope = (pos[1] if len(pos) > 1 else "").removeprefix("./").rstrip("/")
    want_w, want_r = opts.get("--writes", False), opts.get("--reads", False)
    both = not (want_w or want_r) or (want_w and want_r)
    files = tracked_files()
    sites = {"write": [], "read": [], "call": []}
    for m in scope_mods(analyse(files), scope).values():
        if m.tree is not None:
            for kind, line, label, text in field_sites(m, parts):
                sites[kind].append((m.path, line, label, text))
    cfgs = config_hits(files, parts, scope) if both else []
    caps = {"write": limit_opt(opts, 30 if both else 100, usage), "read": limit_opt(opts, 50 if both else 100, usage),
            "config": limit_opt(opts, 10, usage)}
    for v in sites.values():
        v[:] = sorted(set(v))
    nw, nr, nc = len(sites["write"]), len(sites["read"]), len(sites["call"])
    head = f"field {pos[0]!r}: {plural(nw, 'write')}, {plural(nr, 'read')}"
    if nc:
        head += f" (+{plural(nc, 'method call')}; see `python {self_cmd()} calls`)"
    print(head + (f", {len(cfgs)} config {'entry' if len(cfgs) == 1 else 'entries'}" if cfgs else ""))

    def bucket(title, rows, cap, fmt):
        print(f"{title}:")
        for r in rows[:cap]:
            print(fmt(r))
        if len(rows) > cap:
            print(f"  ... +{len(rows) - cap} more (narrow with PATH, --writes or --reads, or raise --limit)")

    if sites["write"] and (want_w or both):
        bucket("WRITES", sites["write"], caps["write"], lambda r: f"  {r[0]}:{r[1]}  {r[2]}  {r[3]}")
    if sites["read"] and (want_r or both):
        bucket("READS", sites["read"], caps["read"], lambda r: f"  {r[0]}:{r[1]}  {r[2]}  {r[3]}")
    if cfgs:
        grouped = defaultdict(list)   # an array of rows repeats one key path many times: one line with a count
        for f, path, value in sorted(cfgs):
            grouped[(f, path)].append(value)

        def cfg_line(r):
            (f, path), values = r
            distinct = list(dict.fromkeys(values))
            shown = ", ".join(distinct[:3]) + (f", ... ({len(distinct)} distinct)" if len(distinct) > 3 else "")
            return f"  {f}  {path} = {shown}" + (f"  x{len(values)}" if len(values) > 1 else "")

        bucket("CONFIGS", list(grouped.items()), caps["config"], cfg_line)
