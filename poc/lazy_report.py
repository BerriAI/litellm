"""lazy_report.py <file> [filter]: why each litellm from-import in <file> stays eager under litellm._lazy_from_imports."""

import ast, sys
from litellm import _lazy_from_imports as L

path = sys.argv[1]
package = path[:-3].replace("/", ".").rpartition(".")[0]
tree = ast.parse(open(path).read())
imports = [n for n in tree.body if isinstance(n, ast.ImportFrom) and n.module != "__future__"]
full = {a.asname or a.name: (L._absolute(n.module, n.level, package), a.name) for n in imports for a in n.names}
origin = {k: v[0] for k, v in full.items()}
shadowed = L._bound_names(tree, frozenset(id(n) for n in imports), full, package)
uses = L._ImportTimeUses(frozenset(n for n in origin if n not in shadowed))
lines = {}
orig = uses.visit_Name


def visit_Name(node):
    before = set(uses.found)
    orig(node)
    if node.id in uses.found - before:
        lines[node.id] = node.lineno


uses.visit_Name = visit_Name
uses.at_import = uses.found
for n in tree.body:
    if n not in imports:
        uses.visit(n)
for name, mod in origin.items():
    if len(sys.argv) > 2 and sys.argv[2] not in mod:
        continue
    why = (
        "shadowed"
        if name in shadowed
        else f"import-time use line {lines.get(name)}"
        if name in uses.at_import
        else "DEFERRED"
    )
    print(f"{name:40s} {mod:55s} {why}")
