"""usage.py <file> <module-prefix>: for each name <file> imports from modules matching the prefix, where it is used.

"import-time" uses (base classes, decorators, defaults, module-level statements) block deferring the import;
"annotation" uses need only TYPE_CHECKING; "runtime" uses are inside function bodies.
"""

import ast, sys

path, prefix = sys.argv[1], sys.argv[2]
tree = ast.parse(open(path).read())
names = {}
for node in tree.body:
    if (
        isinstance(node, ast.ImportFrom)
        and node.module
        and (("." * node.level) + node.module).lstrip(".").startswith(prefix.lstrip("."))
    ):
        for a in node.names:
            names[a.asname or a.name] = node.module
uses = {n: {"import-time": [], "annotation": [], "runtime": []} for n in names}


def visit(node, kind):
    if isinstance(node, ast.Name) and node.id in uses:
        uses[node.id][kind].append(node.lineno)
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        args = node.args
        for a in [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]:
            if a is not None and a.annotation is not None:
                visit(a.annotation, "annotation")
        for d in [*args.defaults, *args.kw_defaults]:
            if d is not None:
                visit(d, kind)
        if not isinstance(node, ast.Lambda):
            for d in node.decorator_list:
                visit(d, kind)
            if node.returns is not None:
                visit(node.returns, "annotation")
            for s in node.body:
                visit(s, "runtime")
        else:
            visit(node.body, "runtime")
        return
    if isinstance(node, ast.AnnAssign):
        visit(node.annotation, "annotation" if kind == "runtime" else kind)
        if node.value is not None:
            visit(node.value, kind)
        return
    for child in ast.iter_child_nodes(node):
        visit(child, kind)


for node in tree.body:
    if not isinstance(node, (ast.Import, ast.ImportFrom)):
        visit(node, "import-time")
for n, u in uses.items():
    print(
        f"{n:45s} {names[n]:50s} import-time={u['import-time'][:4]} ann={len(u['annotation'])} runtime={u['runtime'][:6]}"
    )
