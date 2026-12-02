"""Changes since a git revision: the Python files that differ, and the info-only hints `check --base REF` prints about them."""
from __future__ import annotations

import ast
import builtins
import re
import sys

from . import ctx
from .ctx import git_run, matches

IGNORED_NUMBERS = (0, 1, -1, 2)   # 0.0, 1.0 and -1.0 compare equal to these
HINT_CAP = 30                     # hints of one kind printed before "... +N more"


def merge_base(ref: str) -> str | None:
    """The commit REF and HEAD diverged from (REF itself when that fails), or None when REF is not a revision."""
    r = git_run("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}")
    if r is None or r.returncode != 0:
        return None
    mb = git_run("merge-base", ref, "HEAD")
    return mb.stdout.strip() if mb is not None and mb.returncode == 0 and mb.stdout.strip() else r.stdout.strip()


def changed_py_files(base: str) -> list[str]:
    """Existing .py files (repo-relative, sorted) that differ between the commit `base` and the working tree: committed since,
    uncommitted and untracked ones. Deleted files are left out."""
    out = set()
    for args in (("diff", "--name-only", "--relative", "--diff-filter=d", "-z", base), ("ls-files", "--others", "--exclude-standard", "-z")):
        r = git_run(*args)
        if r is not None and r.returncode == 0:
            out.update(p for p in r.stdout.split("\0") if p.endswith(".py"))
    return sorted(p for p in out if (ctx.ROOT / p).is_file())


def parse_at(base: str, path: str):
    """The syntax tree of `path` at commit `base`, None when the file did not exist there or does not parse."""
    r = git_run("show", f"{base}:./{path}")
    if r is None or r.returncode != 0:
        return None
    try:
        return ast.parse(r.stdout)
    except (SyntaxError, ValueError):
        return None


def parse_now(path: str):
    try:
        return ast.parse((ctx.ROOT / path).read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError, ValueError, OSError):
        return None


FUNC = (ast.FunctionDef, ast.AsyncFunctionDef)


def functions(tree) -> dict[str, ast.AST]:
    """Top-level functions and the methods of top-level classes, by qualified name."""
    out = {}
    for n in tree.body:
        if isinstance(n, FUNC):
            out[n.name] = n
        elif isinstance(n, ast.ClassDef):
            out.update({f"{n.name}.{m.name}": m for m in n.body if isinstance(m, FUNC)})
    return out


PLAIN_METHODS = {"get", "items", "keys", "values", "append", "extend", "add", "update", "pop", "setdefault", "join", "format",
                 "split", "strip", "startswith", "endswith", "lower", "upper", "copy", "sort", "sorted", "read", "write"}


def called_names(fn) -> set[str]:
    """The dotted names a function calls (`helper`, `self.step`, `np.mean`), without builtins, generic container and string
    methods, and calls on an expression (`d["k"].get`), which say little about what the function does."""
    names = set()
    for n in ast.walk(fn):
        if isinstance(n, ast.Call) and isinstance(n.func, (ast.Name, ast.Attribute)):
            name = ast.unparse(n.func)
            if re.fullmatch(r"[\w.]+", name) and not hasattr(builtins, name) and name.split(".")[-1] not in PLAIN_METHODS:
                names.add(name)
    return names


def drift_hints(path: str, old, new) -> list[tuple[int, str]]:
    """(line, text) for each function that has a docstring, kept it word for word, and changed its parameters or the names it calls."""
    before = functions(old)
    out = []
    for qual, fn in functions(new).items():
        prev = before.get(qual)
        doc = ast.get_docstring(fn)
        if prev is None or not doc or doc != ast.get_docstring(prev):
            continue
        what = []
        if ast.unparse(fn.args) != ast.unparse(prev.args):
            what.append("parameters")
        gone, added = called_names(prev) - called_names(fn), called_names(fn) - called_names(prev)
        if gone or added:
            delta = [f"+{n}" for n in sorted(added)[:3]] + [f"-{n}" for n in sorted(gone)[:3]]
            what.append(f"calls ({', '.join(delta)})")
        if what:
            out.append((fn.lineno, f"info: {path}:{fn.lineno} {qual}: {' and '.join(what)} changed, docstring unchanged — still true?"))
    return out


def numeric_value(node) -> list | None:
    """The numbers of a literal made only of numbers: 0.3, -1, (1, 2.5), [0.1, [0.2]]; None for anything else."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return [node.value]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        inner = numeric_value(node.operand)
        return None if inner is None else [-x if isinstance(node.op, ast.USub) else x for x in inner]
    if isinstance(node, (ast.Tuple, ast.List)) and node.elts:
        nums = [numeric_value(e) for e in node.elts]
        return None if any(x is None for x in nums) else [v for x in nums for v in x]
    return None


def task_constants(tree) -> dict[tuple, tuple[int, str]]:
    """{key: (line, label)} for numeric parameter defaults and module-level numeric assignments, other than 0, 1, -1 and 2."""
    found = {}

    def take(key, node, label):
        nums = numeric_value(node)
        if nums and any(x not in IGNORED_NUMBERS for x in nums):
            found[key] = (node.lineno, f"{label}={ast.unparse(node)}")

    for qual, fn in functions(tree).items():
        a = fn.args
        pos = [*a.posonlyargs, *a.args]
        for arg, d in [*zip(pos[len(pos) - len(a.defaults):], a.defaults), *((x, d) for x, d in zip(a.kwonlyargs, a.kw_defaults) if d)]:
            take(("default", qual, arg.arg, ast.unparse(d)), d, f"default {arg.arg}")
    for n in tree.body:
        targets = n.targets if isinstance(n, ast.Assign) else [n.target] if isinstance(n, ast.AnnAssign) and n.value else []
        for t in targets:
            if isinstance(t, ast.Name):
                take(("const", t.id, ast.unparse(n.value)), n.value, f"constant {t.id}")
    return found


def constant_hints(path: str, old, new) -> list[tuple[int, str]]:
    before = task_constants(old) if old is not None else {}
    return [(line, f"info: {path}:{line} new {label} in general code — from config or data?")
            for key, (line, label) in task_constants(new).items() if key not in before]


def diff_hints(ref: str) -> list[str]:
    """The info lines `check --base REF` prints; they never count as warnings or errors."""
    base = merge_base(ref)
    if base is None:
        print(f"info: --base {ref}: not a git revision; hints skipped", file=sys.stderr)
        return []
    general = ctx.CFG["general_paths"]
    drift, consts = [], []
    for path in changed_py_files(base):
        new = parse_now(path)
        if new is None:
            continue
        old = parse_at(base, path)
        if old is not None:
            drift += [(path, *h) for h in drift_hints(path, old, new)]
        if general and matches(path, general):
            consts += [(path, *h) for h in constant_hints(path, old, new)]
    lines = []
    for group in (drift, consts):
        group.sort(key=lambda h: (h[0], h[1]))
        lines += [h[2] for h in group[:HINT_CAP]]
        if len(group) > HINT_CAP:
            lines.append(f"info: ... +{len(group) - HINT_CAP} more of the same kind")
    return lines
