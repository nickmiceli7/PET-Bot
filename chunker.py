#!/usr/bin/env python3
"""Split the files in a manifest into retrieval chunks.

Chunks follow the structure of the code: Python uses the real parser; Java,
JavaScript and Solidity use a small brace-matching lexer that skips strings and
comments; shell and PowerShell split at functions; Markdown splits at headings;
everything else falls back to line windows. Small neighbours are merged and
oversized pieces are split at blank lines, so chunk sizes stay in a useful range.

Every non-blank line of a file ends up in exactly one chunk (data files such as
JSON keep only a head chunk). Line numbers are exact, so answers can cite them.
A chunk's id depends on its content, not its position, so inserting lines above
it does not change the id and the stored embedding can be reused.

  chunker.py --repo . --manifest chunks_manifest.json --out chunks.jsonl
Standard library only.
"""
import argparse, ast, hashlib, json, os, re, sys
from dataclasses import dataclass, field, replace

DEFAULTS = {"chunk_target_chars": 2500, "chunk_max_chars": 6000, "chunk_min_chars": 300,
            "chunk_head_only": {"json": 3000}, "chunk_hard_cap_chars": 8000}
TYPE_RE = re.compile(r"\b(class|interface|enum|record|contract|library|struct)\s+(\w+)")
KEYWORDS = {"if", "for", "while", "switch", "catch", "synchronized", "return", "else", "try",
            "do", "new", "function", "async", "await", "super", "this", "assert"}


@dataclass
class Unit:
    start: int
    end: int
    kind: str
    name: str = ""
    ctx: tuple = ()


@dataclass
class Node:
    start: int
    end: int
    kind: str
    name: str = ""
    children: list = field(default_factory=list)


class Text:
    def __init__(self, text):
        t = text.replace("\r\n", "\n").replace("\r", "\n")
        self.lines = t.split("\n")
        if self.lines and self.lines[-1] == "":
            self.lines.pop()
        self.n = len(self.lines)
        self.cs = [0]
        for l in self.lines:
            self.cs.append(self.cs[-1] + len(l) + 1)

    def chars(self, a, b):
        return self.cs[b] - self.cs[a - 1]

    def slice(self, a, b):
        return "\n".join(self.lines[a - 1:b])


# ---------- structure finders -------------------------------------------------

def attach_up(T, i, prefixes, ends=()):
    """First line of the declaration that ends at line i, including its comments,
    annotations and multi-line signature."""
    j = i
    while j > 1:
        prev = T.lines[j - 2].strip()
        if prev == "":
            break
        if prev.startswith(prefixes) or any(prev.endswith(e) for e in ends):
            j -= 1; continue
        if prefixes != ("#",) and prev[-1] in ";{}":
            break
        if prefixes == ("#",):
            break
        j -= 1                              # continuation of a multi-line signature
    return j


def lex_blocks(T, templates, triple):
    """Return top-level raw blocks as [open_line, close_line, children], skipping
    strings and comments."""
    roots, stack = [], []
    mode = None
    for ln, line in enumerate(T.lines, 1):
        j, L = 0, len(line)
        while j < L:
            if mode == "block":
                k = line.find("*/", j)
                if k < 0: j = L
                else: mode, j = None, k + 2
                continue
            if mode == "tq":
                k = line.find('"""', j)
                if k < 0: j = L
                else: mode, j = None, k + 3
                continue
            if mode == "tmpl":
                k = j
                while k < L and line[k] != "`":
                    k += 2 if line[k] == "\\" else 1
                if k >= L: j = L
                else: mode, j = None, k + 1
                continue
            c = line[j]
            if line.startswith("//", j):
                break
            if c == "/" and line.startswith("/*", j):
                mode, j = "block", j + 2; continue
            if triple and line.startswith('"""', j):
                mode, j = "tq", j + 3; continue
            if templates and c == "`":
                mode, j = "tmpl", j + 1; continue
            if c in "\"'":
                k = j + 1
                while k < L and line[k] != c:
                    k += 2 if line[k] == "\\" else 1
                j = k + 1; continue
            if c == "{":
                blk = [ln, T.n, []]
                (stack[-1][2] if stack else roots).append(blk)
                stack.append(blk)
            elif c == "}" and stack:
                stack.pop()[1] = ln
            j += 1
    return roots


def classify(htxt):
    head = htxt.split("(")[0]
    m = TYPE_RE.search(head)
    if m:
        return m.group(1), m.group(2)
    m = re.search(r"\bfunction\s*\*?\s*(\w+)", htxt) or re.search(r"\b(?:const|let|var)\s+(\w+)\s*=", htxt) \
        or next((x for x in re.finditer(r"(\w+)\s*\(", htxt) if x.group(1) not in KEYWORDS), None)
    if "(" in htxt and m and m.group(1) not in KEYWORDS:
        return "function", m.group(1)
    return "block", ""


def brace_nodes(T, templates, triple):
    prefixes = ("//", "/*", "*", "@")

    def convert(raw):
        o, c, kids = raw
        hs = attach_up(T, o, prefixes, ends=("*/",))
        htxt = " ".join(l.strip() for l in T.lines[hs - 1:o]
                        if not l.strip().startswith(prefixes) and not l.strip().endswith("*/"))
        kind, name = classify(htxt)
        node = Node(hs, c, kind, name)
        if kind in ("class", "interface", "enum", "record", "contract", "library", "struct"):
            node.children = [convert(k) for k in kids]
        return node
    return [convert(r) for r in lex_blocks(T, templates, triple)]


def python_nodes(T, text):
    tree = ast.parse(text)
    defs = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)

    def mk(nd):
        start = min([nd.lineno] + [d.lineno for d in nd.decorator_list])
        while start > 1 and T.lines[start - 2].strip().startswith("#"):
            start -= 1
        node = Node(start, nd.end_lineno, "class" if isinstance(nd, ast.ClassDef) else "function", nd.name)
        if isinstance(nd, ast.ClassDef):
            node.children = [mk(c) for c in nd.body if isinstance(c, defs)]
        return node
    return [mk(n) for n in tree.body if isinstance(n, defs)]


FUNC_SH = re.compile(r"^(\s*)(?:function\s+)?([A-Za-z_][\w:.\-]*)\s*\(\)\s*\{\s*(?:#.*)?$")
FUNC_SH2 = re.compile(r"^(\s*)function\s+([A-Za-z_][\w:.\-]*)\s*(?:\(\))?\s*(?:\{.*)?$")


def shell_nodes(T):
    nodes, i = [], 1
    while i <= T.n:
        m = FUNC_SH.match(T.lines[i - 1]) or FUNC_SH2.match(T.lines[i - 1])
        if m:
            close = re.compile(rf"^{re.escape(m.group(1))}\}}\s*(?:#.*)?$")
            j = next((k for k in range(i + 1, T.n + 1) if close.match(T.lines[k - 1])), None)
            if j:
                s = i
                while s > 1 and T.lines[s - 2].strip().startswith("#"):
                    s -= 1
                nodes.append(Node(s, j, "function", m.group(2)))
                i = j + 1; continue
        i += 1
    return nodes


def markdown_units(T):
    heads, fence = [], False
    for i, l in enumerate(T.lines, 1):
        if l.lstrip().startswith(("```", "~~~")):
            fence = not fence; continue
        m = None if fence else re.match(r"(#{1,3})\s+(\S.*)", l)
        if m:
            heads.append((i, len(m.group(1)), m.group(2).strip()))
    units, stack = [], []
    if not heads or heads[0][0] > 1:
        units.append(Unit(1, (heads[0][0] - 1) if heads else T.n, "section", "intro", ()))
    for k, (ln, lvl, title) in enumerate(heads):
        while stack and stack[-1][0] >= lvl:
            stack.pop()
        stack.append((lvl, title))
        end = heads[k + 1][0] - 1 if k + 1 < len(heads) else T.n
        units.append(Unit(ln, end, "section", title, tuple(t for _, t in stack[:-1])))
    return units


# ---------- tiling, splitting, packing ----------------------------------------

def tile(T, lo, hi, nodes, ctx, gap_kind, cfg):
    units, pos = [], lo
    for nd in nodes:
        if nd.end < pos:
            continue
        nd = replace(nd, start=max(nd.start, pos))
        if nd.start > pos:
            units.append(Unit(pos, nd.start - 1, gap_kind, "", ctx))
        units += expand(T, nd, ctx, cfg)
        pos = nd.end + 1
    if pos <= hi:
        units.append(Unit(pos, hi, gap_kind, "", ctx))
    return units


def expand(T, nd, ctx, cfg):
    if T.chars(nd.start, nd.end) <= cfg["chunk_target_chars"] or not nd.children:
        return [Unit(nd.start, nd.end, nd.kind, nd.name, ctx)]
    inner = ctx + (f"{nd.kind} {nd.name}".strip(),)
    us = tile(T, nd.start, nd.end, nd.children, inner, "members", cfg)
    if us and us[0].start == nd.start and us[0].kind == "members":
        us[0].kind, us[0].name = "header", nd.name
    return us


def split_windows(T, u, cfg):
    target, out, s = cfg["chunk_target_chars"], [], u.start
    while s <= u.end:
        e = s
        while e < u.end and T.chars(s, e + 1) <= target:
            e += 1
        if e < u.end:
            lo = s + int((e - s) * 0.4)
            blank = next((k for k in range(e, lo - 1, -1) if T.lines[k - 1].strip() == ""), None)
            if blank:
                e = blank
        out.append(replace(u, start=s, end=e))
        s = e + 1
    if len(out) > 1:
        for i, x in enumerate(out, 1):
            x.name = f"{u.name} (part {i}/{len(out)})" if u.name else f"part {i}/{len(out)}"
    return out


def common_prefix(a, b):
    out = []
    for x, y in zip(a, b):
        if x != y: break
        out.append(x)
    return tuple(out)


def merge(T, a, b):
    names = [n for n in (a.name, b.name) if n]
    return Unit(a.start, b.end, a.kind if a.kind == b.kind else "group",
                ", ".join(names), common_prefix(a.ctx, b.ctx))


def pack(T, units, cfg, strict):
    out, cur = [], None
    for u in units:
        if cur is None:
            cur = u; continue
        comb = T.chars(cur.start, u.end)
        smallest = min(T.chars(cur.start, cur.end), T.chars(u.start, u.end))
        small, tiny = smallest < cfg["chunk_min_chars"], smallest < cfg["chunk_min_chars"] / 3
        same = (not strict) or cur.ctx == u.ctx
        if ((same and comb <= cfg["chunk_target_chars"])
                or (small and comb <= cfg["chunk_target_chars"] * 1.4)
                or (tiny and comb <= cfg["chunk_max_chars"])):
            cur = merge(T, cur, u)
        else:
            out.append(cur); cur = u
    if cur:
        out.append(cur)
    for u in out:                              # tidy merged names
        parts = [p for p in u.name.split(", ") if p]
        if len(parts) > 3:
            u.name = ", ".join(parts[:3]) + f" +{len(parts) - 3} more"
    return out


# ---------- per-file entry point ----------------------------------------------

def file_units(T, text, lang, cfg):
    head = cfg["chunk_head_only"].get(lang)
    if head:
        e = 1
        while e < T.n and T.chars(1, e + 1) <= head:
            e += 1
        return [Unit(1, e, "data_head", "", ())], True
    try:
        if lang == "python":
            return tile(T, 1, T.n, python_nodes(T, text), (), "top-level", cfg), True
        if lang in ("java", "javascript", "solidity"):
            return tile(T, 1, T.n, brace_nodes(T, lang == "javascript", lang == "java"), (), "top-level", cfg), True
        if lang in ("shell", "powershell"):
            return tile(T, 1, T.n, shell_nodes(T), (), "top-level", cfg), True
        if lang == "markdown":
            return markdown_units(T), False
    except SyntaxError:
        pass
    return [Unit(1, T.n, "text", "", ())], True


def chunk_file(path, text, entry, cfg=None):
    cfg = {**DEFAULTS, **(cfg or {})}
    T = Text(text)
    if T.n == 0:
        return []
    lang = entry.get("language", "other")
    units, strict = file_units(T, text, lang, cfg)
    sized = []
    for u in units:
        sized += split_windows(T, u, cfg) if T.chars(u.start, u.end) > cfg["chunk_max_chars"] else [u]
    chunks, seen = [], {}
    for u in pack(T, sized, cfg, strict):
        body = T.slice(u.start, u.end)
        if not body.strip():
            continue
        if len(body) > cfg["chunk_hard_cap_chars"]:
            body = body[:cfg["chunk_hard_cap_chars"]] + "\n[... line truncated]"
        ctx = " > ".join(u.ctx)
        h = hashlib.sha256(f"{path}\0{ctx}\0{body}".encode()).hexdigest()
        k = seen[h] = seen.get(h, -1) + 1
        chunks.append({"id": hashlib.sha256(f"{h}\0{k}".encode()).hexdigest()[:32], "content_hash": h,
                       "path": path, "start_line": u.start, "end_line": u.end, "kind": u.kind,
                       "name": u.name, "context": ctx, "text": body})
    return chunks


def embed_text(entry, chunk):
    """What gets embedded: the chunk plus enough file context to stand on its own."""
    where = " > ".join(x for x in (chunk["context"], f"{chunk['kind']} {chunk['name']}".strip()) if x)
    head = [f"File: {chunk['path']}", f"Component: {entry.get('component', '')}"]
    if entry.get("summary"):
        head.append(f"File summary: {entry['summary']}")
    if where:
        head.append(f"Location: {where}")
    return "\n".join(head) + "\n\n" + chunk["text"]


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--manifest", default="chatbot/data/manifest.json")
    ap.add_argument("--config", default=os.path.join(here, "config.json"))
    ap.add_argument("--out", default="chunks.jsonl")
    ap.add_argument("--paths", nargs="*", help="only these files (default: every file in the manifest)")
    a = ap.parse_args()
    cfg = {**DEFAULTS, **(json.load(open(a.config)) if os.path.exists(a.config) else {})}
    m = json.load(open(a.manifest))
    files = [f for f in m["files"] if not a.paths or f["path"] in set(a.paths)]
    n_chunks, stale, sizes = 0, 0, []
    with open(a.out, "w") as out:
        for f in files:
            try:
                raw = open(os.path.join(a.repo, f["path"]), "rb").read()
            except OSError:
                stale += 1; continue
            if hashlib.sha256(raw).hexdigest() != f["sha256"]:
                stale += 1; continue
            for c in chunk_file(f["path"], raw.decode("utf-8", "replace"), f, cfg):
                c["file_sha256"] = f["sha256"]
                out.write(json.dumps(c, sort_keys=True) + "\n")
                n_chunks += 1; sizes.append(len(c["text"]))
    sizes.sort()
    q = lambda p: sizes[min(len(sizes) - 1, int(len(sizes) * p))] if sizes else 0
    print(f"{len(files) - stale} files -> {n_chunks} chunks ({stale} skipped: file differs from manifest). "
          f"chars: min {sizes[0] if sizes else 0}, median {q(.5)}, p95 {q(.95)}, max {sizes[-1] if sizes else 0}")


if __name__ == "__main__":
    main()
