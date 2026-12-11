"""Rewrites `from openai[.pkg] import Name` to import each name from the module that defines it.

That keeps `openai/__init__.py` (and each `openai.types.*/__init__.py`) from running; see litellm/_deferred_packages.py.
Usage: LITELLM_EAGER_PACKAGES=1 python poc/openai_submodule_imports.py [paths...]
"""

import ast, importlib, pkgutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
paths = [Path(p) for p in sys.argv[1:]] or [ROOT / "litellm"]


def is_package(name):
    try:
        return hasattr(importlib.import_module(name), "__path__")
    except Exception:
        return False


def home(pkg, name):
    """Module that defines pkg.name, or None when it cannot be named safely."""
    mod = importlib.import_module(pkg)
    try:
        obj = getattr(mod, name)
    except AttributeError:
        return None
    if isinstance(obj, type(sys)):
        return None
    origin = getattr(obj, "__module__", None)
    if isinstance(origin, str) and origin.startswith("openai") and not is_package(origin):
        try:
            if getattr(importlib.import_module(origin), name, None) is obj:
                return origin
        except Exception:
            pass
    for info in pkgutil.iter_modules(mod.__path__):
        if info.ispkg:
            continue
        try:
            sub = importlib.import_module(f"{pkg}.{info.name}")
        except Exception:
            continue
        if sub.__dict__.get(name) is obj and name in open(sub.__file__).read():
            src = ast.parse(open(sub.__file__).read())
            for node in src.body:
                targets = []
                if isinstance(node, (ast.Assign,)):
                    targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
                elif isinstance(node, (ast.AnnAssign,)) and isinstance(node.target, ast.Name):
                    targets = [node.target.id]
                elif isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                    targets = [node.name]
                if name in targets:
                    return sub.__name__
    return None


changed = skipped = 0
for root in paths:
    for path in sorted(root.rglob("*.py") if root.is_dir() else [root]):
        text = path.read_text()
        if "openai" not in text:
            continue
        lines = text.splitlines(keepends=True)
        edits = []
        for node in ast.walk(ast.parse(text)):
            if not isinstance(node, ast.ImportFrom) or node.level or not node.module:
                continue
            if node.module.split(".")[0] != "openai" or not is_package(node.module):
                continue
            indent = lines[node.lineno - 1][: node.col_offset]
            out, keep = {}, []
            for alias in node.names:
                target = home(node.module, alias.name) if alias.name != "*" else None
                if target is None:
                    keep.append(alias)
                else:
                    out.setdefault(target, []).append(alias)
            if not out:
                skipped += len(keep)
                continue
            fmt = lambda a: f"{a.name} as {a.asname}" if a.asname else a.name
            new = [
                f"{indent if i else ''}from {m} import {', '.join(fmt(a) for a in al)}"
                for i, (m, al) in enumerate(sorted(out.items()))
            ]
            if keep:
                skipped += len(keep)
                new.append(f"{indent}from {node.module} import {', '.join(fmt(a) for a in keep)}")
            edits.append((node.lineno, node.end_lineno, node.col_offset, node.end_col_offset, "\n".join(new)))
        for lineno, end_lineno, col, end_col, new in sorted(edits, reverse=True):
            tail = lines[end_lineno - 1][end_col:]
            lines[lineno - 1 : end_lineno] = [lines[lineno - 1][:col] + new + tail]
            changed += 1
        if edits:
            path.write_text("".join(lines))
print(f"rewrote {changed} import statements; {skipped} names left on the package import")
