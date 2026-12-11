"""POC codemod: move a file's top-level provider imports behind `litellm._providers.providers`.

usage: python poc/lazify.py [--pattern REGEX] [--dry] file...
"""

import ast, pprint, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REG = ROOT / "litellm/_provider_registry.py"
DEFAULT = r"litellm\.llms\.(?!base_llm|custom_httpx|custom_llm\b)"
NS = "_lazy_providers"


def load_registry():
    tree = ast.parse(REG.read_text())
    return ast.literal_eval(tree.body[0].value)


def save_registry(reg):
    REG.write_text(
        "PROVIDER_ATTRIBUTES: dict[str, tuple[str, str, str]] = "
        + pprint.pformat(dict(sorted(reg.items())), width=118)
        + "\n"
    )


def resolve(path: Path, node: ast.ImportFrom) -> str:
    if not node.level:
        return node.module or ""
    pkg = list(path.relative_to(ROOT).with_suffix("").parts)
    if pkg[-1] != "__init__":
        pkg = pkg[:-1]
    else:
        pkg = pkg[:-1]
    base = pkg[: len(pkg) - (node.level - 1)]
    return ".".join(base + ([node.module] if node.module else []))


def lazify(path: Path, pattern: str, reg: dict, dry: bool):
    src = path.read_text()
    tree = ast.parse(src)
    lines = src.split("\n")
    has_future = any(
        isinstance(n, ast.ImportFrom) and n.module == "__future__" and any(a.name == "annotations" for a in n.names)
        for n in tree.body
    )
    cand = {}  # local name -> (module, attr, import node)
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            mod = resolve(path, node)
            if re.match(pattern, mod):
                for a in node.names:
                    if a.name != "*":
                        cand[a.asname or a.name] = (mod, a.name, node)
    if not cand:
        return 0
    inst = {}  # instance name -> (class local name, stmt)
    for node in tree.body:
        tgt = val = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            tgt, val = node.targets[0].id, node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            tgt, val = node.target.id, node.value
        if (
            tgt
            and isinstance(val, ast.Call)
            and isinstance(val.func, ast.Name)
            and val.func.id in cand
            and not val.args
            and not val.keywords
        ):
            inst[tgt] = (val.func.id, node)
    names = set(cand) | set(inst)
    eager, uses, stored = set(), [], {}

    def visit(node, in_func, in_ann, skip=None):
        if node is skip:
            return
        if isinstance(node, ast.Name):
            if node.id in names:
                if isinstance(node.ctx, ast.Load):
                    if in_ann:
                        if not has_future and not in_func:
                            eager.add(node.id)
                    elif not in_func:
                        eager.add(node.id)
                    else:
                        uses.append(node)
                else:
                    stored[node.id] = stored.get(node.id, 0) + 1
            return
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            for n in node.names:
                if n in names:
                    stored[n] = stored.get(n, 0) + 2
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            a = node.args
            for arg in (
                a.posonlyargs
                + a.args
                + a.kwonlyargs
                + ([a.vararg] if a.vararg else [])
                + ([a.kwarg] if a.kwarg else [])
            ):
                if arg.arg in names:
                    stored[arg.arg] = stored.get(arg.arg, 0) + 2
                if arg.annotation is not None:
                    visit(arg.annotation, in_func, True)
            for d in a.defaults + [d for d in a.kw_defaults if d is not None]:
                visit(d, in_func, in_ann)
            if not isinstance(node, ast.Lambda):
                for d in node.decorator_list:
                    visit(d, in_func, in_ann)
                if node.returns is not None:
                    visit(node.returns, in_func, True)
                for s in node.body:
                    visit(s, True, in_ann)
            else:
                visit(node.body, True, in_ann)
            return
        if isinstance(node, ast.AnnAssign):
            visit(node.target, in_func, in_ann)
            visit(node.annotation, in_func, True)
            if node.value is not None:
                visit(node.value, in_func, in_ann)
            return
        if isinstance(node, (ast.ExceptHandler,)) and node.name in names:
            stored[node.name] = stored.get(node.name, 0) + 2
        for c in ast.iter_child_nodes(node):
            visit(c, in_func, in_ann)

    inst_stmts = {id(s) for _, s in inst.values()}
    for node in tree.body:
        if id(node) in inst_stmts:
            continue
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING":
            continue
        visit(node, False, False)
    for n, (cls, _) in inst.items():
        if stored.get(n, 0) > 0:  # the instance stmt itself was skipped, so any store is a rebind
            eager.add(n)
    for n in cand:
        if stored.get(n, 0) > 0:
            eager.add(n)
    for n in list(eager):  # an eager instance keeps its class eager
        if n in inst:
            eager.add(inst[n][0])
    lazy = names - eager
    if not lazy:
        print(f"{path}: nothing lazifiable (eager: {sorted(eager)})")
        return 0
    # registry
    for n in sorted(lazy):
        entry = ("instance", *cand[inst[n][0]][:2]) if n in inst else ("attr", *cand[n][:2])
        if reg.get(n, entry) != entry:
            print(f"  CONFLICT {n}: {reg[n]} vs {entry} in {path}; kept eager")
            lazy.discard(n)
            if n in inst:
                pass
            continue
        reg[n] = entry
    edits = []  # (line0, col0, line1, col1, text) 1-based lines
    for u in uses:
        if u.id in lazy:
            edits.append((u.lineno, u.col_offset, u.end_lineno, u.end_col_offset, f"{NS}.{u.id}"))
    for n, (cls, stmt) in inst.items():
        if n in lazy:
            edits.append((stmt.lineno, 0, stmt.end_lineno, len(lines[stmt.end_lineno - 1]), None))
    done = set()
    for n, (mod, attr, node) in cand.items():
        if id(node) in done:
            continue
        done.add(id(node))
        keep, move = [], []
        for a in node.names:
            (move if (a.asname or a.name) in lazy else keep).append(a)
        if not move:
            continue
        fmt = lambda al: ", ".join(a.name + (f" as {a.asname}" if a.asname else "") for a in al)
        frm = "." * node.level + (node.module or "")
        out = []
        if keep:
            out.append(f"from {frm} import {fmt(keep)}")
        out.append("if TYPE_CHECKING:")
        out.append(f"    from {frm} import {fmt(move)}")
        edits.append((node.lineno, 0, node.end_lineno, len(lines[node.end_lineno - 1]), "\n".join(out)))
    for l0, c0, l1, c1, text in sorted(edits, reverse=True):
        # ast col offsets are utf8 byte offsets
        b0 = lines[l0 - 1].encode()[:c0].decode() if c0 else ""
        b1 = (
            lines[l1 - 1].encode()[c1:].decode()
            if isinstance(c1, int) and text is not None and not text.startswith(("from", "if TYPE"))
            else lines[l1 - 1][c1:]
        )
        if text is None:
            lines[l0 - 1 : l1] = []
        else:
            lines[l0 - 1 : l1] = (b0 + text + b1).split("\n")
    # header: after __future__ / docstring
    ins = 0
    for i, node in enumerate(tree.body):
        if (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and i == 0) or (
            isinstance(node, ast.ImportFrom) and node.module == "__future__"
        ):
            ins = node.end_lineno
    header = ["from typing import TYPE_CHECKING", f"from litellm._providers import providers as {NS}"]
    lines[ins:ins] = header
    new = "\n".join(lines)
    if not any(isinstance(n, ast.FunctionDef) and n.name == "__getattr__" for n in tree.body):
        new = (
            new.rstrip("\n")
            + "\n\n\ndef __getattr__(name: str) -> object:\n    return getattr(_lazy_providers, name)\n"
        )
    ast.parse(new)
    if not dry:
        path.write_text(new)
    print(
        f"{path}: lazified {len(lazy)} names, {sum(1 for e in edits if e[4] and e[4].startswith(NS))} uses; kept eager: {sorted(eager)}"
    )
    return len(lazy)


if __name__ == "__main__":
    args = sys.argv[1:]
    pattern, dry = DEFAULT, False
    while args and args[0].startswith("--"):
        if args[0] == "--pattern":
            pattern = args[1]
            args = args[2:]
        elif args[0] == "--dry":
            dry = True
            args = args[1:]
    reg = load_registry()
    for f in args:
        lazify(Path(f).resolve(), pattern, reg, dry)
    if not dry:
        save_registry(reg)
