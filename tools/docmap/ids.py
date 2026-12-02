"""Id families (A1, L2, NB-H1): where they are defined and cited, ambiguity and unresolved-id warnings; the `ids` command."""
from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path

from . import ctx
from .ctx import mask_markdown, matches, self_cmd, tracked_files, under
from .lifecycle import append_only_log, doc_status, results_entries, results_index, runs_index_ids


ID_PAT = r"(?:[A-Z][A-Za-z0-9]*-)?[A-Z]+\d+(?:\.\d+)?[a-z]?"   # A1, H5f, R1.2, NB-H1
ID_HEADING = re.compile(r"^#{2,4}[ \t]+(" + ID_PAT + r")(?:[:.](?!\d)|[ \t]+[\u2014\u2013-](?=[ \t]))", re.M)   # "## A1: T", "## A1. T", "## A1 - T" (em/en dash too)
ID_BULLET = re.compile(r"^[-*][ \t]+(" + ID_PAT + r")[.:](?=\s|$)", re.M)
ID_CITE = re.compile(r"(?<![A-Za-z0-9_/-])(" + ID_PAT + r")(?![A-Za-z0-9_/-]|\.\d)")   # not NB-A1 for A1, not L2/3 for L2, not A1.2 for A1


def id_family(i: str) -> str:
    return re.sub(r"\d+(?:\.\d+)?[a-z]?$", "", i)


def id_key(i: str):
    m = re.match(r"(.*?)(\d+)(?:\.(\d+))?([a-z]?)$", i)
    return m.group(1), int(m.group(2)), int(m.group(3) or -1), m.group(4)


def id_range(ids, limit: int = 8) -> str:
    """'A1-A6' for runs of three or more consecutive plain ids of one family, the rest listed."""
    out, run = [], []
    plain = lambda i: re.fullmatch(r"(.*?[A-Z])(\d+)", i)
    for i in sorted(ids, key=id_key):
        p = plain(i)
        if p and run and plain(run[-1]).group(1) == p.group(1) and int(p.group(2)) == int(plain(run[-1]).group(2)) + 1:
            run.append(i)
            continue
        out += [f"{run[0]}-{run[-1]}"] if len(run) >= 3 else run
        run = [i] if p else []
        if not p:
            out.append(i)
    out += [f"{run[0]}-{run[-1]}"] if len(run) >= 3 else run
    return ", ".join(out[:limit]) + (f" (+{len(out) - limit} more)" if len(out) > limit else "")


def id_text(f: str) -> str:
    """A Markdown file without generated blocks, code fences and HTML comments; removed spans keep their line breaks,
    so line numbers still match the file."""
    return mask_markdown((ctx.ROOT / f).read_text(encoding="utf-8", errors="replace"), fences=True, comments=True)


def table_ids(text: str) -> list[str]:
    """First-column ids of Markdown tables whose header's first cell is `id`."""
    ids, in_table, id_col = [], False, False
    for ln in text.splitlines():
        s = ln.strip()
        if not s.startswith("|"):
            in_table = False
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if not in_table:
            in_table, id_col = True, cells[0].strip("*` ").lower() == "id"
        elif id_col and not re.fullmatch(r"[\s:|-]+", s) and re.fullmatch(ID_PAT, c := cells[0].strip("*`[] ")):
            ids.append(c)
    return ids


def defined_ids(text: str) -> set[str]:
    """Ids a file defines (heading, bullet or id-table row) in a family it really numbers: two ids, or <family>1."""
    raw = set(ID_HEADING.findall(text)) | set(ID_BULLET.findall(text)) | set(table_ids(text))
    fams = defaultdict(set)
    for i in raw:
        fams[id_family(i)].add(i)
    return {i for fam, ids in fams.items() if len(ids) >= 2 or fam + "1" in ids for i in ids}


def index_ids(path: str, text: str) -> set[str]:
    """Ids the configured `indexes` define in this file: their `pattern`'s first group, where it looks like an id."""
    out = set()
    for ix in ctx.CFG["indexes"]:
        if ix["file"] == path:
            try:
                out |= {m.group(1) for m in re.finditer(ix["pattern"], text, re.M) if m.groups() and re.fullmatch(ID_PAT, m.group(1))}
            except re.error:
                pass
    return out


def id_scope(f: str) -> str:
    """The workstream subtree an id lives in: docs/<group>/<slug>/ below docs/, else the file's folder."""
    parts = Path(f).parts
    if parts[0] == "docs" and len(parts) >= 4:
        return "/".join(parts[:3]) + "/"
    d = Path(f).parent.as_posix()
    return "./" if d == "." else d + "/"


def id_files(files: list[str]) -> list[str]:
    """Markdown the id check reads: not generated, archived, superseded or historical, throwaway or under verify/."""
    out = []
    for f in files:
        if not f.endswith(".md") or f == ctx.CFG["map"] or matches(f, ctx.CFG["id_scan_exempt"]) or under(f, ctx.CFG["archive_dir"]):
            continue
        if Path(f).name.startswith("_") or "verify" in Path(f).parts[:-1]:
            continue
        if (st := doc_status(f)) and st[0] in ("superseded", "historical"):
            continue
        out.append(f)
    return out


def cite_exempt(i: str) -> bool:
    for e in ctx.CFG["id_cite_exempt"]:
        try:
            if i == e or re.fullmatch(e, i):
                return True
        except re.error:
            pass
    return False


def id_analysis(files: list[str]):
    """(defs {id: files}, ambiguous {id: scopes}, cites {(file, family): ids}, lines {(file, family): [(line, id)]}): ids
    defined in several scopes, and the files outside all of them that cite such an id bare, on a line that names none of
    the defining folders. Ids are read with code spans and URLs removed; the folder names on the raw line, so a slug in
    backticks (`docs/writeups/x/`) still counts."""
    texts = {f: id_text(f) for f in id_files(files)}
    defs = defaultdict(set)
    for f, t in texts.items():
        for i in defined_ids(t) | index_ids(f, t):
            defs[i].add(f)
    ambiguous = {i: sorted({id_scope(f) for f in fs}) for i, fs in defs.items() if len({id_scope(f) for f in fs}) > 1}
    cites, lines = defaultdict(set), defaultdict(list)
    for f, t in (texts.items() if ambiguous else []):
        if append_only_log(f):   # history: its entries are never edited, so a bare citation there cannot be fixed
            continue
        scope = id_scope(f)
        bare = re.sub(r"https?://\S+", "", re.sub(r"(`+)(?!`).*?(?<!`)\1(?!`)", "", t)).splitlines()   # same line count as t
        for n, (raw, ln) in enumerate(zip(t.splitlines(), bare), 1):
            for i in sorted(set(ID_CITE.findall(ln)) & ambiguous.keys(), key=id_key):
                slugs = [s.rstrip("/").rsplit("/", 1)[-1] for s in ambiguous[i] if s != "./"]
                if scope in ambiguous[i] or cite_exempt(i) or any(re.search(r"(?<![\w-])" + re.escape(s) + r"(?![\w-])", raw, re.I) for s in slugs):
                    continue
                cites[(f, id_family(i))].add(i)
                lines[(f, id_family(i))].append((n, i))
    return defs, ambiguous, cites, lines


def id_warnings(files: list[str]) -> list[str]:
    """One warning per id family cited bare outside its defining folders; `ids FAMILY` lists every citation."""
    _, _ambiguous, cites, _lines = id_analysis(files)
    by_fam = defaultdict(set)
    for f, fam in cites:
        by_fam[fam].add(f)
    out = []
    for fam, fs in sorted(by_fam.items()):
        fs = sorted(fs)
        where = f"in {len(fs)} file{'' if len(fs) == 1 else 's'} ({'e.g. ' if len(fs) > 2 else ''}{', '.join(fs[:2])})"
        out.append(f"{fam} ids cited bare {where}: tag them or name the folder; `python {self_cmd()} ids {fam}` lists them")
    return out


TYPED_ID_DEF_HEADING = re.compile(r"^#{2,4}[ \t]+([A-Z][A-Za-z0-9_-]*\d+(?:\.\d+)?[a-z]?)(?:[:.\s\u2014\u2013-]|$)", re.M)
TYPED_ID_DEF_BULLET = re.compile(r"^[-*][ \t]+([A-Z][A-Za-z0-9_-]*\d+(?:\.\d+)?[a-z]?)(?:[.:]|\s|$)", re.M)


def typed_id_warnings(files: list[str]) -> list[str]:
    """Warn when a cited id of a configured `id_resolve` prefix has no definition in the docs (O26).
    Skips prefixes already verified by CFG['indexes'] so D-ids are never double-reported."""
    prefixes = [str(p).strip().rstrip("-") for p in (ctx.CFG.get("id_resolve") or []) if str(p).strip()]
    if not prefixes:
        return []
    covered = set()
    for ix in ctx.CFG["indexes"]:
        if "ids" in ix and (ctx.ROOT / ix["file"]).exists():
            lbl = id_label(ix["ids"])
            if lbl.endswith("<n>"):
                covered.add(lbl[:-3].rstrip("-"))
    active = [p for p in dict.fromkeys(prefixes) if p not in covered]
    if not active:
        return []
    md_files = [f for f in files if f.endswith(".md") and f != ctx.CFG["map"] and not under(f, ctx.CFG["archive_dir"])]
    defined: set[str] = set()
    for f in md_files:
        t = id_text(f)
        defined |= set(TYPED_ID_DEF_HEADING.findall(t)) | set(TYPED_ID_DEF_BULLET.findall(t)) | set(table_ids(t)) | index_ids(f, t)
    res_path, res_pat = results_index()
    for _ln, entry_id, _head, _body in results_entries(res_path, res_pat):
        defined.add(f"R{entry_id}")
        defined.add(f"R-{entry_id}")
    _runs_file, run_ids = runs_index_ids()
    defined |= run_ids
    pats = [re.compile(r"(?<![A-Za-z0-9_/-])(" + re.escape(p) + r"-?\d+(?:\.\d+)?[a-z]?)(?![A-Za-z0-9_/-]|\.\d)") for p in active]
    out = []
    for f in dict.fromkeys(md_files + (["AGENTS.md"] if (ctx.ROOT / "AGENTS.md").exists() else [])):
        if matches(f, ctx.CFG["id_missing_exempt"]):
            continue
        t = id_text(f)
        t = re.sub(r"https?://\S+", "", re.sub(r"(`+)(?!`).*?(?<!`)\1(?!`)", "", t))
        missing = sorted({ref for pat in pats for ref in pat.findall(t) if ref not in defined and not cite_exempt(ref)})
        for ref in missing:
            out.append(f"{f}: cites {ref}, which has no definition in the docs")
    return out


def id_label(ids_re: str) -> str:
    """'A<n>' for an index's `ids` regex such as `\\bA[1-9]\\d*\\b`; the regex itself when it is not that simple."""
    core = ids_re.removeprefix("\\b").removesuffix("\\b")
    fam = re.sub(r"(?:\[[^\]]*\]|\\d)(?:[*+]|\{[^}]*\})?", "", core)
    return fam + "<n>" if re.fullmatch(r"[\w-]+", fam) else ids_re


def cmd_ids(args):
    """Every id family (the letters before the number, with any folder tag), where its ids are defined, and the files
    that cite an id defined in several folders without saying which; families with such ids first. With a FAMILY
    argument: that family only, with every bare citation as file:line."""
    defs, ambiguous, cites, lines = id_analysis(tracked_files())
    fams = defaultdict(dict)
    for i, fs in defs.items():
        fams[id_family(i)][i] = fs
    citers = defaultdict(set)
    for (f, fam), _ids in cites.items():
        citers[fam].add(f)
    if args and args[0] not in fams:
        sys.exit(f"ids: no family {args[0]!r}; families: {', '.join(sorted(fams)) or 'none'}")
    for fam in sorted(fams, key=lambda f: (-sum(i in ambiguous for i in fams[f]), f)):
        if args and fam != args[0]:
            continue
        ids = fams[fam]
        scopes = sorted({id_scope(f) for fs in ids.values() for f in fs})
        print(f"{fam:<8} {len(ids):3d} id(s) in {len(scopes)} place(s): {', '.join(scopes[:4])}{', ...' if len(scopes) > 4 else ''}")
        amb = [i for i in ids if i in ambiguous]
        if amb:
            places = sorted({s for i in amb for s in ambiguous[i]})
            print(f"         defined in several places: {id_range(amb)} ({', '.join(places[:4])}{', ...' if len(places) > 4 else ''})")
            bare = sorted(f for f in citers[fam])
            print("         cited bare in: " + (", ".join(bare[:6]) + (", ..." if len(bare) > 6 else "") if bare else "nowhere outside those places"))
            if args:
                for (f, fm), hits in sorted(lines.items()):
                    if fm == fam:
                        for n, i in hits:
                            print(f"           {f}:{n}  {i}")
    if not fams:
        print("no ids defined (headings `## A1:` / `## A1 - T`, bullets `- A1.`, or the first column of an `id` table)")
