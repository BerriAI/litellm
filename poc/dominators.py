"""dominators.py <importtime trace> [top]: which single module, if no longer imported, would unload the most import time.

Builds the static top-level import graph over the modules in the trace, then reports each module's dominated subtree:
the modules reachable from the entry points only through it.
"""

import ast, importlib.util, re, sys
from collections import defaultdict

sys.setrecursionlimit(100000)
self_ms = {}
for line in open(sys.argv[1]):
    m = re.match(r"import time:\s+(\d+) \|\s+(\d+) \| (\s*)(\S+)", line)
    if m:
        self_ms[m[4]] = int(m[1]) / 1e3
import litellm

litellm.completion(model="anthropic/claude-3-haiku", messages=[{"role": "user", "content": "hi"}], mock_response="x")
for loaded in list(sys.modules):
    self_ms.setdefault(loaded, 0.0)
TOP = int(sys.argv[2]) if len(sys.argv) > 2 else 40


def source(name):
    try:
        spec = importlib.util.find_spec(name)
    except Exception:
        return None, False
    if spec is None or not spec.origin or not spec.origin.endswith(".py"):
        return None, False
    return spec.origin, spec.submodule_search_locations is not None


def toplevel_imports(tree):
    stack = list(tree.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            yield node
        elif isinstance(node, (ast.If, ast.Try, ast.With)):
            if isinstance(node, ast.If) and "TYPE_CHECKING" in ast.dump(node.test):
                stack.extend(node.orelse)
                continue
            for field in ("body", "orelse", "finalbody"):
                stack.extend(getattr(node, field, []))
            for handler in getattr(node, "handlers", []):
                stack.extend(handler.body)


edges = defaultdict(set)
for name in self_ms:
    path, is_pkg = source(name)
    if path is None:
        continue
    package = name if is_pkg else name.rpartition(".")[0]
    try:
        tree = ast.parse(open(path).read())
    except Exception:
        continue
    for node in toplevel_imports(tree):
        targets = []
        if isinstance(node, ast.Import):
            targets = [a.name for a in node.names]
        else:
            base = node.module or ""
            if node.level:
                parts = package.split(".")
                parts = parts[: len(parts) - node.level + 1]
                base = ".".join(parts + ([node.module] if node.module else []))
            targets = [base] + [f"{base}.{a.name}" for a in node.names]
        for target in targets:
            parts = target.split(".")
            for i in range(1, len(parts) + 1):
                dep = ".".join(parts[:i])
                if dep in self_ms and dep != name:
                    edges[name].add(dep)

ROOT = "<entry>"
edges[ROOT] = {n for n in ("litellm", "litellm.main", "litellm.chat_completions.dispatch") if n in self_ms}
order, seen = [], set()


def dfs(n):
    seen.add(n)
    for d in sorted(edges[n]):
        if d not in seen:
            dfs(d)
    order.append(n)


dfs(ROOT)
rpo = order[::-1]
index = {n: i for i, n in enumerate(rpo)}
preds = defaultdict(set)
for n in rpo:
    for d in edges[n]:
        if d in index:
            preds[d].add(n)
idom = {ROOT: ROOT}
changed = True
while changed:
    changed = False
    for n in rpo[1:]:
        new = None
        for p in preds[n]:
            if p not in idom:
                continue
            if new is None:
                new = p
                continue
            a, b = p, new
            while a != b:
                while index[a] > index[b]:
                    a = idom[a]
                while index[b] > index[a]:
                    b = idom[b]
            new = a
        if idom.get(n) != new:
            idom[n] = new
            changed = True
subtree = defaultdict(float)
count = defaultdict(int)
for n in rpo[::-1]:
    if n == ROOT:
        continue
    subtree[n] += self_ms.get(n, 0)
    count[n] += 1
    subtree[idom[n]] += subtree[n]
    count[idom[n]] += count[n]
unreached = [n for n in self_ms if n not in index]
print(
    f"{len(index) - 1} of {len(self_ms)} traced modules reached statically; unreached cost {sum(self_ms[n] for n in unreached):.0f}ms"
)
for n in sorted(subtree, key=subtree.get, reverse=True)[:TOP]:
    if n == ROOT:
        continue
    importers = sorted(preds[n] - {ROOT})
    print(
        f"{subtree[n]:6.0f}ms {count[n]:4d} mods  {n}  <- {len(importers)}: {', '.join(i.removeprefix('litellm.') for i in importers[:4])}"
    )
