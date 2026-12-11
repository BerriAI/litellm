"""POC codemod: turn eager `from .X import ...` lines in litellm/__init__.py into entries of one lazy registry.

usage: python poc/lazy_toplevel.py START_MARKER [KEEP_MODULE ...]
"""

import ast, importlib, os, pathlib, pprint, sys

INIT = pathlib.Path("litellm/__init__.py")
REG = pathlib.Path("litellm/_toplevel_registry.py")
start_marker, keep = sys.argv[1], set(sys.argv[2:])
src = INIT.read_text()
lines = src.splitlines(keepends=True)
only = set(os.environ["ONLY"].split()) if os.environ.get("ONLY") else None
start = 0 if only else next(i for i, l in enumerate(lines) if l.startswith(start_marker)) + 1
end = len(lines) if only else next(i for i, l in enumerate(lines) if l.startswith("### GLOBAL CONFIG ###"))
import litellm

registry, drop = {}, []
import types


def put(name, mod, attr):
    truth = getattr(litellm, name)
    registry[name] = (truth.__name__, "") if isinstance(truth, types.ModuleType) else (mod, attr)


for node in ast.parse(src).body:
    if not (start <= node.lineno <= end):
        continue
    if isinstance(node, ast.ImportFrom):
        mod = ("litellm." if node.level else "") + (node.module or "")
        mod = mod.rstrip(".")
        if node.col_offset:
            continue
        if only is not None:
            if mod not in only:
                continue
        elif (
            not mod.startswith("litellm")
            or mod in keep
            or mod.startswith("litellm.types")
            or mod == "litellm.exceptions"
        ):
            continue
        for a in node.names:
            if a.name == "*":
                m = importlib.import_module(mod)
                names = getattr(m, "__all__", None) or [n for n in vars(m) if not n.startswith("_")]
                for n in names:
                    put(n, mod, n)
            else:
                put(a.asname or a.name, mod, a.name)
        drop.append((node.lineno - 1, node.end_lineno))
for a, b in reversed(drop):
    lines[a:b] = [f"# poc-lazy: {l}" for l in lines[a:b]]
INIT.write_text("".join(lines))
old = {}
if REG.exists():
    ns = {}
    exec(REG.read_text(), ns)
    old = ns["TOPLEVEL"]
old.update(registry)
import os

subs = sorted(
    {
        f.removesuffix(".py")
        for f in os.listdir("litellm")
        if (f.endswith(".py") or os.path.isdir(f"litellm/{f}")) and not f.startswith("_")
    }
)
REG.write_text(
    f"SUBMODULES: frozenset[str] = frozenset({subs!r})\n"
    + "TOPLEVEL: dict[str, tuple[str, str]] = "
    + pprint.pformat(old, width=118)
    + "\n"
)
print(f"lazified {len(drop)} import statements, {len(registry)} names")
