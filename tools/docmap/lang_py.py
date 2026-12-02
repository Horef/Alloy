"""Python source analysis: module index, import edges, forwarding stubs, file summaries, the call/field graph."""
from __future__ import annotations

import ast
import re
from collections import defaultdict
from pathlib import Path

from . import ctx
from .ctx import CODE_EXT, under


# ---------------------------------------------------------------- Python analysis
class Module:
    def __init__(self, path: str):
        self.path, self.name, self.summary, self.doc = path, module_name(path), "", ""
        self.symbols: list[tuple[str, str, int, str]] = []   # (kind, name, line, signature)
        self.imports: list[tuple[str, str | None, int, bool]] = []  # (module, name, line, toplevel)
        self.tree, self.import_nodes = None, []
        self.stub: str | None = None   # dotted module this file only forwards to (see stub_target)
        try:
            self.tree = ast.parse((ctx.ROOT / path).read_text(encoding="utf-8"), filename=path)
        except (SyntaxError, UnicodeDecodeError, ValueError):
            return
        self.stub = stub_target(self.tree)
        self.doc = ast.get_docstring(self.tree) or ""
        self.summary = self.doc.strip().splitlines()[0] if self.doc.strip() else ""
        for node in self.tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
                self.symbols.append(("def", node.name, node.lineno, f"{node.name}({ast.unparse(node.args)})"))
            elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                meths = [n.name for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                         and (not n.name.startswith("_") or n.name == "__init__")]
                self.symbols.append(("class", node.name, node.lineno, f"{node.name}: " + ", ".join(meths)))
        top = set(map(id, self.tree.body))
        self.import_nodes = sorted((n for n in statements(self.tree.body) if isinstance(n, (ast.Import, ast.ImportFrom))),
                                   key=lambda n: (n.lineno, n.col_offset))
        for node in self.import_nodes:
            if isinstance(node, ast.Import):
                for a in node.names:
                    self.imports.append((a.name, None, node.lineno, id(node) in top))
            elif isinstance(node, ast.ImportFrom):
                base = resolve_relative(self.name, node.module, node.level, path.endswith("__init__.py"))
                for a in node.names:
                    self.imports.append((base, a.name, node.lineno, id(node) in top))


def stub_target(tree) -> str | None:
    """The module a forwarding stub stands in for: `sys.modules[__name__] = importlib.import_module('pkg.mod')` (an assignment
    anywhere in the file, usually under `else:` of an `if __name__ == '__main__'` runpy branch), read from the syntax only."""
    for n in statements(tree.body):
        if not isinstance(n, ast.Assign) or not isinstance(n.value, ast.Call) or not n.value.args:
            continue
        f, arg = n.value.func, n.value.args[0]
        if not ((isinstance(f, ast.Attribute) and f.attr == "import_module") or (isinstance(f, ast.Name) and f.id == "import_module")):
            continue
        if not (isinstance(arg, ast.Constant) and isinstance(arg.value, str)):
            continue
        for t in n.targets:
            if (isinstance(t, ast.Subscript) and ast.unparse(t.value) == "sys.modules"
                    and isinstance(t.slice, ast.Name) and t.slice.id == "__name__"):
                return arg.value
    return None


def statements(body):
    """Every statement, nested ones included, without visiting expressions (imports are statements: much faster than ast.walk)."""
    for s in body:
        yield s
        for field in ("body", "orelse", "finalbody", "handlers", "cases"):
            sub = getattr(s, field, None)
            if isinstance(sub, list):
                yield from statements(sub)


def module_name(path: str) -> str:
    p = Path(path)
    parts = [p.stem] if p.name != "__init__.py" else []
    d = p.parent
    while (ctx.ROOT / d / "__init__.py").exists() and str(d) not in ("", "."):
        parts.insert(0, d.name)
        d = d.parent
    return ".".join(parts) or p.parent.name


def resolve_relative(mod: str, target: str | None, level: int, is_pkg: bool) -> str:
    if level == 0:
        return target or ""
    base = mod.split(".") if is_pkg else mod.split(".")[:-1]
    base = base[: len(base) - (level - 1)] if level > 1 else base
    return ".".join(base + ([target] if target else []))


class ModMap(dict):
    """The modules of one run, by dotted name; holds the stub table so it is computed once (see stub_targets)."""
    stub_cache: dict[str, str] | None = None


def analyse(files: list[str]) -> dict[str, Module]:
    mods: dict[str, Module] = ModMap()
    for f in files:
        if f.endswith(".py") and not under(f, ctx.CFG["archive_dir"]):   # archived code is history: not mapped or checked
            m = Module(f)
            if m.name in mods:  # two loose scripts with the same file name
                m.name = f[:-3].replace("/", ".")
            mods[m.name] = m
    return mods


def stub_targets(mods: dict[str, Module]) -> dict[str, str]:
    """{stub module: the repo module it forwards to}, chains of stubs followed; a stub whose target is not in the repo is left out."""
    if isinstance(mods, ModMap) and mods.stub_cache is not None:
        return mods.stub_cache
    out = {}
    for m in mods.values():
        t, hops = m.stub, 0
        while t in mods and mods[t].stub and hops < 8:
            t, hops = mods[t].stub, hops + 1
        if t in mods and t != m.name and not mods[t].stub:
            out[m.name] = t
    if isinstance(mods, ModMap):
        mods.stub_cache = out
    return out


def edges_via(mods: dict[str, Module], toplevel_only=False):
    """Yield (importer, imported_module, symbol_or_None, via_stub_or_None) for imports that resolve to repo modules; an import of
    a forwarding stub lands on the module it forwards to and names the stub in `via`."""
    stubs = stub_targets(mods)
    for m in mods.values():
        for target, name, _, top in m.imports:
            if toplevel_only and not top:
                continue
            sym = None
            if name and f"{target}.{name}" in mods:
                dst = f"{target}.{name}"
            elif target in mods:
                dst, sym = target, name
            else:  # longest repo prefix, e.g. "pkg.sub.thing" -> "pkg.sub"
                parts = target.split(".")
                dst = next((".".join(parts[:i]) for i in range(len(parts) - 1, 0, -1) if ".".join(parts[:i]) in mods), None)
                if dst is None:
                    continue
            yield (m.name, stubs[dst], sym, dst) if dst in stubs else (m.name, dst, sym, None)


def internal_edges(mods: dict[str, Module], toplevel_only=False):
    """Yield (importer, imported_module, symbol_or_None) for imports that resolve to repo modules (stubs followed)."""
    for src, dst, sym, _via in edges_via(mods, toplevel_only):
        yield src, dst, sym


def importer_list(mods: dict[str, Module], target: str, symbol: str | None = None) -> str:
    """'a.py, b.py (via stub old.py)' for the modules importing `target` (only through `symbol` when given), or '—'."""
    users = {}
    for src, dst, sym, via in edges_via(mods):
        if dst == target and src != dst and (symbol is None or sym == symbol):
            users.setdefault(mods[src].path, set())
            if via:
                users[mods[src].path].add(mods[via].path)
    return ", ".join(p + (f" (via stub {', '.join(sorted(v))})" if v else "") for p, v in sorted(users.items())) or "—"


def importers(mods):
    by = defaultdict(set)
    for src, dst, _ in internal_edges(mods):
        if src != dst:
            by[dst].add(src)
    return by


def reach(imp, starts: list[str]) -> dict[str, str | None]:
    """Every module that imports one of `starts`, directly or through others, with the module it was found from (None for a start);
    breadth first, so the shortest import chain wins."""
    parent = {n: None for n in starts}
    queue = list(starts)
    for cur in queue:
        for src in sorted(imp.get(cur, ())):
            if src not in parent:
                parent[src] = cur
                queue.append(src)
    return parent


# ---------------------------------------------------------------- summaries
def file_summary(path: str, mods_by_path: dict[str, Module]) -> str:
    if path in mods_by_path:
        return mods_by_path[path].summary
    p = ctx.ROOT / path
    try:
        lines = p.read_text(encoding="utf-8").splitlines()[:30]
    except (UnicodeDecodeError, OSError):
        return ""
    if p.suffix == ".md":
        for ln in lines:
            if ln.startswith("#"):
                return ln.lstrip("# ").strip()
    if p.suffix in CODE_EXT or p.suffix in {".toml", ".yml", ".yaml", ".sbatch", ".cfg", ".ini"}:
        for i, ln in enumerate(lines):
            s = ln.strip()
            if s.startswith("#!") or not s:
                continue
            if s.startswith("/*"):
                return block_comment_summary(lines[i:])
            m = re.match(r"^(#|//|--|%|;)\s*(.+)", s)
            return m.group(2).strip() if m else ""
    return ""


def block_comment_summary(lines: list[str]) -> str:
    """First text of a `/* ... */` or `/** ... */` header (one line, or the first ` * text` line)."""
    for n, ln in enumerate(lines):
        t = ln.strip()
        if n == 0:
            t = re.sub(r"^/\*+!?\s*", "", t)
        ended = "*/" in t
        t = re.sub(r"\s*\*+/.*$", "", t)
        t = re.sub(r"^\*+\s?", "", t).strip()
        if t:
            return t
        if ended:
            return ""
    return ""


def find_module(arg: str, mods) -> Module | None:
    arg = arg.removeprefix("./")
    return next((m for m in mods.values() if m.path == arg or m.name == arg), None)


# ---------------------------------------------------------------- code graph: calls, deps, map (Python only)
FUNC = (ast.FunctionDef, ast.AsyncFunctionDef)
DEFS = {ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef}
SKIP = {ast.Constant, ast.Load, ast.Store, ast.Del, ast.Pass, ast.alias, str, int, type(None)} | \
    {c for c in vars(ast).values() if isinstance(c, type) and issubclass(c, (ast.operator, ast.unaryop, ast.cmpop, ast.boolop))}
BUILTINS = set(dir(__import__("builtins")))
TYPE_METHODS = set().union(*(dir(t) for t in (dict, list, str, set, bytes, tuple)))  # x.get(), x.items(): too common to guess


class Def:
    def __init__(self, key, mod, qual, kind, node, cls=None):
        self.key, self.mod, self.qual, self.kind, self.node, self.cls = key, mod, qual, kind, node, cls
        self.line, self.end = node.lineno, getattr(node, "end_lineno", node.lineno)
        if kind == "class":
            bases = ", ".join(ast.unparse(b) for b in node.bases)
            self.sig = f"class {node.name}" + (f"({bases})" if bases else "")
        else:
            ret = f" -> {ast.unparse(node.returns)}" if node.returns else ""
            self.sig = f"def {node.name}({ast.unparse(node.args)}){ret}"
        if len(self.sig) > 110:
            self.sig = self.sig[:107] + "..."


class Graph:
    """Definitions, resolved references and import edges of the repository's Python modules, built once per run.

    A reference is resolved through the module's imports (re-exports followed), `self`/`cls` in methods (base classes
    in the repo followed), `x = Class(...)` in the same function and `self.x.method()` where __init__ sets
    `self.x = Class(...)`. Anything else is kept by name only, never guessed."""

    def __init__(self, mods: dict[str, Module]):
        self.mods = mods
        self.stubs = stub_targets(mods)  # an import of a forwarding stub resolves to the module it forwards to
        self.defs: dict[str, Def] = {}
        self.scope: dict[str, dict[str, str]] = {}   # module -> local name -> dotted target
        self.refs = []      # (owner key, owner module, target key, line, is_call)
        self.byname = []    # (owner key, owner module, name, line, text): calls not resolved
        self.other = defaultdict(list)  # owner key -> external/builtin-free dotted names it calls
        for m in mods.values():
            if m.tree is not None:
                self.scope[m.name] = self._scope(m)
                self._collect(m.tree.body, m.name, "", None)
        self.bases = {k: [b for b in (self._resolve_static(d.mod, x) for x in d.node.bases) if b in self.defs]
                      for k, d in self.defs.items() if d.kind == "class"}
        self.attr_types = {k: self._init_attrs(d) for k, d in self.defs.items() if d.kind == "class"}
        for m in mods.values():
            if m.tree is not None:
                self._scan(m.name, m.name, m.tree, None)

    # -- definitions and module scopes
    def _collect(self, body, mod, prefix, cls):
        for n in body:
            if isinstance(n, FUNC + (ast.ClassDef,)):
                qual = prefix + n.name
                kind = "class" if isinstance(n, ast.ClassDef) else ("method" if cls else "def")
                self.defs[f"{mod}.{qual}"] = Def(f"{mod}.{qual}", mod, qual, kind, n, cls)
                self._collect(n.body, mod, qual + ".", f"{mod}.{qual}" if kind == "class" else None)
            elif isinstance(n, (ast.If, ast.Try, ast.With)):  # definitions under `if TYPE_CHECKING:`, try/except imports
                for part in ("body", "orelse", "finalbody"):
                    self._collect(getattr(n, part, []), mod, prefix, cls)
                for h in getattr(n, "handlers", []):
                    self._collect(h.body, mod, prefix, cls)

    def _scope(self, m: Module) -> dict[str, str]:
        names = {}
        for node in m.import_nodes:
            if isinstance(node, ast.Import):
                for a in node.names:
                    names[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
            elif isinstance(node, ast.ImportFrom):
                base = resolve_relative(m.name, node.module, node.level, m.path.endswith("__init__.py"))
                for a in node.names:
                    if a.name != "*":
                        names[a.asname or a.name] = f"{base}.{a.name}" if base else a.name
        for n in m.tree.body:
            if isinstance(n, FUNC + (ast.ClassDef,)):
                names[n.name] = f"{m.name}.{n.name}"
        return names

    def canon(self, dotted: str, depth=0):
        """('def', key) | ('mod', name) | ('ext', dotted) | ('unres', dotted) for a dotted name."""
        parts = dotted.split(".")
        for i in range(len(parts), 0, -1):
            if ".".join(parts[:i]) in self.stubs:
                dotted = ".".join([self.stubs[".".join(parts[:i])]] + parts[i:])
                parts = dotted.split(".")
                break
        if dotted in self.defs:
            return "def", dotted
        if dotted in self.mods:
            return "mod", dotted
        for i in range(len(parts) - 1, 0, -1):
            mod = ".".join(parts[:i])
            if mod not in self.mods:
                continue
            rest = parts[i:]
            head = f"{mod}.{rest[0]}"
            if head in self.defs and len(rest) >= 2 and self.defs[head].kind == "class":
                k = self.method(head, rest[1])
                return ("def", k) if k and len(rest) == 2 else ("unres", dotted)
            target = self.scope.get(mod, {}).get(rest[0])
            if target and target != head and depth < 8:  # re-exported: follow the import
                return self.canon(".".join([target] + rest[1:]), depth + 1)
            return "unres", dotted
        return "ext", dotted

    def method(self, cls_key: str, name: str, seen=None):
        if f"{cls_key}.{name}" in self.defs:
            return f"{cls_key}.{name}"
        seen = seen or set()
        for b in self.bases.get(cls_key, []):
            if b not in seen:
                seen.add(b)
                k = self.method(b, name, seen)
                if k:
                    return k
        return None

    def _init_attrs(self, cls: Def) -> dict[str, str]:
        """{attribute: repo class} for `self.attr = RepoClass(...)` (also annotated) in the class's __init__."""
        init = next((n for n in cls.node.body if isinstance(n, FUNC) and n.name == "__init__"), None)
        out = {}
        for n in statements(init.body) if init else ():
            if isinstance(n, ast.Assign):
                targets, value = n.targets, n.value
            elif isinstance(n, ast.AnnAssign) and n.value is not None:
                targets, value = [n.target], n.value
            else:
                continue
            k = self._resolve_static(cls.mod, value.func) if isinstance(value, ast.Call) else None
            if k and self.defs[k].kind == "class":
                for t in targets:
                    if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
                        out[t.attr] = k
        return out

    def attr_class(self, cls_key: str, attr: str, seen=None) -> str | None:
        """The repo class `self.attr` holds in `cls_key` or its repo base classes, when __init__ sets it to RepoClass(...)."""
        if attr in self.attr_types.get(cls_key, {}):
            return self.attr_types[cls_key][attr]
        seen = seen or {cls_key}
        for b in self.bases.get(cls_key, []):
            if b not in seen:
                seen.add(b)
                if k := self.attr_class(b, attr, seen):
                    return k
        return None

    def _resolve_static(self, mod, expr):
        parts = dotted_parts(expr)
        if not parts or parts[0] not in self.scope.get(mod, {}):
            return None
        kind, k = self.canon(".".join([self.scope[mod][parts[0]]] + parts[1:]))
        return k if kind == "def" else None

    # -- references inside each owner (module body, class body, function body)
    def _scan(self, owner, mod, node, cls):
        """Resolve the references owned by `node` (not those inside nested defs), then scan the nested defs."""
        inner, callee, items, nested, local, types = set(), set(), [], [], set(), {}
        if isinstance(node, FUNC):
            a = node.args
            local = {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs} | {x.arg for x in (a.vararg, a.kwarg) if x}
        stack = list(node.body)
        while stack:
            n = stack.pop()
            t = type(n)
            if t in SKIP:
                continue
            if t in DEFS:
                nested.append(n)
                stack.extend(n.decorator_list + (n.bases if isinstance(n, ast.ClassDef) else []))
                continue
            if t is ast.Attribute:
                inner.add(id(n.value))
            elif t is ast.Call:
                callee.add(id(n.func))
            elif t is ast.Assign and isinstance(node, FUNC) and len(n.targets) == 1 \
                    and isinstance(n.targets[0], ast.Name) and isinstance(n.value, ast.Call):
                k = self._resolve_static(mod, n.value.func)  # x = Class(...): x.method() resolves
                if k and self.defs[k].kind == "class":
                    types[n.targets[0].id] = k
            if t is ast.Name or t is ast.Attribute:
                ctx = type(n.ctx)
                if ctx is ast.Load:
                    if id(n) not in inner:
                        items.append(n)
                elif t is ast.Name and isinstance(node, FUNC):
                    local.add(n.id)
                if t is ast.Name:
                    continue
            for f in n._fields:  # ast.iter_child_nodes, inlined: this loop is most of the run time
                v = getattr(n, f, None)
                if type(v) is list:
                    stack.extend(v)
                elif isinstance(v, ast.AST):
                    stack.append(v)
        key_of = {n.name: f"{mod}.{n.name}" if owner == mod else f"{owner}.{n.name}" for n in nested}
        here = key_of if isinstance(node, FUNC) else {}  # functions and classes defined in this function
        for n in items:
            self._ref(owner, mod, n, id(n) in callee, cls, local, types, here)
        for n in nested:
            key = key_of[n.name]
            self._scan(key, mod, n, key if isinstance(n, ast.ClassDef) else (cls if isinstance(node, ast.ClassDef) else None))

    def _ref(self, owner, mod, n, is_call, cls, local, types, here):
        parts = dotted_parts(n)
        text = ".".join(parts) if parts else ast.unparse(n)
        line = n.lineno
        if not parts:  # e.g. f(x).g(): only the attribute name is known
            if is_call and isinstance(n, ast.Attribute):
                self.byname.append((owner, mod, n.attr, line, text))
            return
        first, target = parts[0], None
        if first in ("self", "cls") and cls and first in local and len(parts) == 2:
            target = self.method(cls, parts[1])
        elif first == "self" and cls and first in local and len(parts) == 3:  # self.repo.fetch(): self.repo = Repo() in __init__
            held = self.attr_class(cls, parts[1])
            target = self.method(held, parts[2]) if held else None
        elif first in here and first not in local:
            target = here[first] if len(parts) == 1 else self.method(here[first], parts[1]) if len(parts) == 2 else None
        elif first in types and len(parts) == 2:
            target = self.method(types[first], parts[1])
        elif first in local and first not in types:
            if is_call and len(parts) > 1:
                self.byname.append((owner, mod, parts[-1], line, text))
            return
        elif first in self.scope.get(mod, {}):
            kind, k = self.canon(".".join([self.scope[mod][first]] + parts[1:]))
            if kind == "def":
                target = k
            elif kind == "ext":
                if is_call:
                    self.other[owner].append(k)
                return
            elif kind == "mod":
                return
        elif first in BUILTINS and len(parts) == 1:
            return
        if target:
            self.refs.append((owner, mod, target, line, is_call))
        elif is_call:
            self.byname.append((owner, mod, parts[-1], line, text))


def dotted_parts(expr):
    if isinstance(expr, ast.Name):
        return [expr.id]
    if isinstance(expr, ast.Attribute):
        head = dotted_parts(expr.value)
        return head + [expr.attr] if head else None
    return None


def find_defs(g: Graph, name: str) -> list[Def]:
    if ":" in name:  # path.py:Qual.name
        path, _, qual = name.partition(":")
        return [d for d in g.defs.values() if g.mods[d.mod].path == path.removeprefix("./") and d.qual == qual]
    if name in g.defs:
        return [g.defs[name]]
    return sorted((d for d in g.defs.values() if d.key.endswith("." + name)), key=lambda d: d.key)


def owner_label(g: Graph, owner: str, mod: str) -> str:
    return "module level" if owner == mod else f"in {owner[len(mod) + 1:]}"


def scope_mods(mods, path):
    path = (path or "").removeprefix("./").rstrip("/")
    return {k: m for k, m in mods.items() if not path or m.path == path or m.path.startswith(path + "/")}


def sccs(nodes, edges):
    """Strongly connected components with more than one node (import cycles), Tarjan's algorithm, iterative."""
    index, low, on, stack, out, counter = {}, {}, set(), [], [], [0]
    for start in sorted(nodes):
        if start in index:
            continue
        work = [(start, iter(sorted(edges.get(start, ()))))]
        index[start] = low[start] = counter[0]; counter[0] += 1; stack.append(start); on.add(start)
        while work:
            v, it = work[-1]
            for w in it:
                if w not in index:
                    index[w] = low[w] = counter[0]; counter[0] += 1; stack.append(w); on.add(w)
                    work.append((w, iter(sorted(edges.get(w, ())))))
                    break
                if w in on:
                    low[v] = min(low[v], index[w])
            else:
                work.pop()
                if work:
                    low[work[-1][0]] = min(low[work[-1][0]], low[v])
                if low[v] == index[v]:
                    comp = []
                    while True:
                        w = stack.pop(); on.discard(w); comp.append(w)
                        if w == v:
                            break
                    if len(comp) > 1:
                        out.append(sorted(comp))
    return out


def is_test_file(path: str) -> bool:
    p = Path(path)
    return p.name != "conftest.py" and (p.name.startswith("test_") or p.stem.endswith("_test") or any(x in ("tests", "test") for x in p.parts[:-1]))


def field_chain(n) -> list:
    """The keys leading to an expression, root name left out: obj.a["b"].get("c") -> ["a", "b", "c"]; None marks a key that is not a literal."""
    if isinstance(n, ast.Attribute):
        return field_chain(n.value) + [n.attr]
    if isinstance(n, ast.Subscript):
        k = n.slice
        return field_chain(n.value) + [str(k.value) if isinstance(k, ast.Constant) and isinstance(k.value, (str, int)) else None]
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("get", "setdefault", "pop") \
            and n.args and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str):
        return field_chain(n.func.value) + [n.args[0].value]
    return []


def field_sites(m: Module, parts: list[str]):
    """Yield (kind, line, owner label, source line) for reads and writes of the attribute or key path `parts` in one module.
    kind: write (store/del, class-body definition, dict literal key, setdefault/pop/setattr), read (load, .get, `in`, getattr/hasattr)
    or call (obj.name(...): a method, not a field)."""
    k = len(parts)
    lines = (ctx.ROOT / m.path).read_text(encoding="utf-8", errors="replace").splitlines()

    def hit(chain):
        return len(chain) >= k and None not in chain[-k:] and chain[-k:] == parts

    def site(kind, node, qual, in_class):
        label = "module level" if not qual else (f"class {qual}" if in_class else f"in {qual}")
        return kind, node.lineno, label, (lines[node.lineno - 1].strip() if node.lineno <= len(lines) else "")[:100]

    callee, prefix, out = set(), {}, []
    stack = [(m.tree, "", False)]
    while stack:
        n, qual, in_class = stack.pop()
        t = type(n)
        child_qual, child_class = qual, False
        if t in DEFS:
            child_qual, child_class = f"{qual}.{n.name}" if qual else n.name, t is ast.ClassDef
        elif in_class and t in (ast.AnnAssign, ast.Assign):
            for tg in [n.target] if t is ast.AnnAssign else n.targets:
                if isinstance(tg, ast.Name) and hit([tg.id]):
                    out.append(site("write", n, qual, True))
        if t is ast.Call:
            callee.add(id(n.func))
            f = n.func
            if isinstance(f, ast.Attribute) and f.attr in ("get", "setdefault", "pop") and hit(field_chain(n)):
                out.append(site("read" if f.attr == "get" else "write", n, qual, in_class))
            elif isinstance(f, ast.Name) and f.id in ("getattr", "hasattr", "setattr") and len(n.args) >= 2 \
                    and isinstance(n.args[1], ast.Constant) and isinstance(n.args[1].value, str) \
                    and hit(field_chain(n.args[0]) + [n.args[1].value]):
                out.append(site("write" if f.id == "setattr" else "read", n, qual, in_class))
        elif t in (ast.Attribute, ast.Subscript):
            if hit(field_chain(n)):
                if id(n) in callee:
                    out.append(site("call", n, qual, in_class))
                else:
                    out.append(site("write" if isinstance(n.ctx, (ast.Store, ast.Del)) else "read", n, qual, in_class))
        elif t is ast.Compare and isinstance(n.left, ast.Constant) and isinstance(n.left.value, str) \
                and isinstance(n.ops[0], (ast.In, ast.NotIn)) and hit(field_chain(n.comparators[0]) + [n.left.value]):
            out.append(site("read", n, qual, in_class))
        elif t is ast.Dict:
            base = prefix.get(id(n), [])
            for key, val in zip(n.keys, n.values):
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    if hit(base + [key.value]):
                        out.append(site("write", key, qual, in_class))
                    if isinstance(val, ast.Dict):
                        prefix[id(val)] = base + [key.value]
        for c in ast.iter_child_nodes(n):
            stack.append((c, child_qual, child_class))
    return out
