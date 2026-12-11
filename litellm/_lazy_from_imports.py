"""Compiles `litellm.*` modules so a module-level `from litellm.x import name` runs on first use, like PEP 810's `lazy from`.

A name is deferred only when nothing reads it while its module is being imported: no base class, decorator, default
argument, class attribute, or module-level statement. Each function that reads a deferred name gets the import at the top
of its body, signature annotations that mention one become strings, and a module `__getattr__` keeps
`from module import name` and `module.name` working for other modules.
"""

import ast
import importlib
import importlib.util
import marshal
import os
import symtable
import sys
from collections.abc import Callable
from importlib.abc import MetaPathFinder
from importlib.machinery import ModuleSpec, PathFinder, SourceFileLoader
from types import CodeType
from typing import Final

_PREFIXES: Final = ("litellm",)
_EAGER_DECORATOR_MARKERS: Final = ("validat", "serializer", "router.", "app.", "tool", "typer", "dataclass")
_BIND: Final = "__lazy_bind__"
_LOCAL: Final = "__lazy_local_from__"
_FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


def _absolute(module: str | None, level: int, package: str) -> str:
    if level == 0:
        return module or ""
    base: Final = package.rsplit(".", level - 1)[0] if level > 1 else package
    return f"{base}.{module}" if module else base


_SCOPES: Final = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)


def _module_scope_nodes(node: ast.AST):
    for child in ast.iter_child_nodes(node):
        yield child
        if not isinstance(child, _SCOPES):
            yield from _module_scope_nodes(child)


def _bound_names(
    tree: ast.Module, top_level_imports: frozenset[int], origin: dict[str, tuple[str, str | None]], package: str
) -> set[str]:
    """Names the module scope binds to something other than what the candidate imports bind them to."""
    bound: set[str] = {name for node in ast.walk(tree) if isinstance(node, ast.Global) for name in node.names}
    for node in _module_scope_nodes(tree):
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            bound.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name != "__getattr__":
            bound.add(node.name)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, ast.Import) and id(node) not in top_level_imports:
            bound.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and id(node) not in top_level_imports:
            module = _absolute(node.module, node.level, package)
            bound.update(a.asname or a.name for a in node.names if origin.get(a.asname or a.name) != (module, a.name))
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            bound.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            bound.add(node.rest)
    return bound


def _global_reads(table: symtable.SymbolTable, found: dict[tuple[str, int], set[str]]) -> set[str]:
    """Maps each function to the names it or a scope nested in it looks up in the module namespace."""
    reads: Final = {s.get_name() for s in table.get_symbols() if s.is_global() and s.is_referenced()}
    for child in table.get_children():
        reads.update(_global_reads(child, found))
    if table.get_type() == "function":
        found.setdefault((table.get_name(), table.get_lineno()), set()).update(reads)
    return reads


def _imports_fastapi(tree: ast.Module) -> bool:
    return any(
        (isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] == "fastapi")
        or (isinstance(n, ast.Import) and any(a.name.split(".")[0] == "fastapi" for a in n.names))
        for n in tree.body
    )


def _reads_annotations_at_import(function: _FunctionNode) -> bool:
    return any(marker in ast.unparse(d).lower() for d in function.decorator_list for marker in _EAGER_DECORATOR_MARKERS)


class _ImportTimeUses(ast.NodeVisitor):
    """Collects the candidate names that something reads while the module body runs."""

    def __init__(self, candidates: frozenset[str], every_annotation: bool = False) -> None:
        self.candidates: Final = candidates
        self.every_annotation: Final = every_annotation
        self.found: Final[set[str]] = set()

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in self.candidates:
            self.found.add(node.id)

    def _visit_function(self, node: _FunctionNode) -> None:
        for expression in (*node.decorator_list, *node.args.defaults, *node.args.kw_defaults):
            if expression is not None:
                self.visit(expression)
        if self.every_annotation or _reads_annotations_at_import(node):
            for annotation in _signature_annotations(node):
                self.visit(annotation)
        if self.every_annotation:
            for nested in ast.walk(node):
                if nested is not node and isinstance(nested, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    self._visit_function(nested)

    visit_FunctionDef = _visit_function
    visit_AsyncFunctionDef = _visit_function


_BLOCKS: Final = ("body", "orelse", "finalbody")


def _names(nodes: list[ast.AST | None], deferred: frozenset[str]) -> set[str]:
    return {
        n.id
        for node in nodes
        if node is not None
        for n in ast.walk(node)
        if isinstance(n, ast.Name) and n.id in deferred
    }


def _header(statement: ast.stmt) -> list[ast.AST | None]:
    """The parts of a statement that run before any of its nested blocks."""
    if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
        arguments = statement.args
        return [
            *statement.decorator_list,
            *arguments.defaults,
            *arguments.kw_defaults,
            *_signature_annotations(statement),
        ]
    if isinstance(statement, (ast.If, ast.While)):
        return [statement.test]
    if isinstance(statement, (ast.For, ast.AsyncFor)):
        return [statement.iter, statement.target]
    if isinstance(statement, (ast.With, ast.AsyncWith)):
        return list(statement.items)
    if isinstance(statement, (ast.Try, ast.TryStar)):
        return [handler.type for handler in statement.handlers]
    if isinstance(statement, ast.Match):
        return [statement.subject, *(part for case in statement.cases for part in (case.pattern, case.guard))]
    if isinstance(statement, ast.AnnAssign):
        return [statement.target, statement.value]
    return [statement]


class _Deferrer:
    def __init__(self, deferred: frozenset[str], origin: dict[str, tuple[str, str | None]]) -> None:
        self.deferred: Final = deferred
        self.origin: Final = origin

    def block(self, statements: list[ast.stmt], imported: frozenset[str]) -> list[ast.stmt]:
        """Puts each deferred import directly before the first statement in each branch that reads the name."""
        out: list[ast.stmt] = []
        for statement in statements:
            needed = sorted(_names(_header(statement), self.deferred) - imported)
            if needed:
                bind = ast.Expr(ast.Call(ast.Name(_BIND, ast.Load()), [ast.Constant(name) for name in needed], []))
                out.append(ast.copy_location(bind, statement))
            imported = imported | frozenset(needed)
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
                statement.body = self.block(statement.body, frozenset())
            elif not isinstance(statement, ast.ClassDef):
                for field in _BLOCKS:
                    if isinstance(getattr(statement, field, None), list):
                        setattr(statement, field, self.block(getattr(statement, field), imported))
                for part in (*getattr(statement, "handlers", ()), *getattr(statement, "cases", ())):
                    part.body = self.block(part.body, imported)
            out.append(statement)
        return out


def _signature_annotations(function: _FunctionNode) -> list[ast.expr]:
    arguments: Final = function.args
    every: Final = (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs, arguments.vararg, arguments.kwarg)
    annotations: Final = [a.annotation for a in every if a is not None and a.annotation is not None]
    return [*annotations, function.returns] if function.returns is not None else annotations


def _stringify_annotations(function: _FunctionNode, deferred: frozenset[str]) -> None:
    def as_string(annotation: ast.expr | None) -> ast.expr | None:
        if annotation is None or not any(isinstance(n, ast.Name) and n.id in deferred for n in ast.walk(annotation)):
            return annotation
        return ast.copy_location(ast.Constant(ast.unparse(annotation)), annotation)

    arguments: Final = function.args
    for argument in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs, arguments.vararg, arguments.kwarg):
        if argument is not None:
            argument.annotation = as_string(argument.annotation)
    function.returns = as_string(function.returns)


def _top_level_functions(body: list[ast.stmt]) -> list[_FunctionNode]:
    found: list[_FunctionNode] = []
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            found.append(node)
        elif isinstance(node, ast.ClassDef):
            found.extend(_top_level_functions(node.body))
        elif isinstance(node, (ast.If, ast.Try, ast.With)):
            for block in ("body", "orelse", "finalbody"):
                found.extend(_top_level_functions(getattr(node, block, [])))
            for handler in getattr(node, "handlers", []):
                found.extend(_top_level_functions(handler.body))
    return found


def _materialize_star_sources(tree: ast.Module, package: str) -> None:
    body: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names):
            module = _absolute(node.module, node.level, package)
            if module.split(".")[0] in _PREFIXES:
                call = ast.parse(f"__import__('litellm._lazy_from_imports', fromlist=['x']).materialize({module!r})")
                body.extend(ast.copy_location(n, node) for n in call.body)
        body.append(node)
    tree.body = body
    ast.fix_missing_locations(tree)


def _replaces_its_module_class(tree: ast.Module) -> bool:
    return any(
        isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Attribute) and target.attr == "__class__" for target in node.targets)
        for node in tree.body
    )


class _LocalFromImports(ast.NodeTransformer):
    """Turns a first-party `from x import y` inside a function into a lookup that skips the import machinery."""

    def __init__(self, package: str) -> None:
        self.package: Final = package
        self.depth = 0

    def _function(self, node: _FunctionNode) -> _FunctionNode:
        self.depth += 1
        self.generic_visit(node)
        self.depth -= 1
        return node

    visit_FunctionDef = _function
    visit_AsyncFunctionDef = _function

    def visit_ImportFrom(self, node: ast.ImportFrom) -> ast.stmt:
        module: Final = _absolute(node.module, node.level, self.package)
        if not self.depth or module.split(".")[0] not in _PREFIXES or any(a.name == "*" for a in node.names):
            return node
        targets: Final = ast.Tuple([ast.Name(a.asname or a.name, ast.Store()) for a in node.names], ast.Store())
        call: Final = ast.Call(
            ast.Name(_LOCAL, ast.Load()), [ast.Constant(module), *(ast.Constant(a.name) for a in node.names)], []
        )
        return ast.copy_location(ast.Assign([targets], call), node)


def transform(tree: ast.Module, package: str, source: str | None = None) -> ast.Module:
    if _replaces_its_module_class(tree):
        return tree
    tree = _deferred(tree, package, source)
    rewritten: Final = _LocalFromImports(package)
    rewritten.visit(tree)
    start: Final = _insertion_point(tree)
    tree.body[start:start] = ast.parse(f"from litellm._lazy_from_imports import local_from as {_LOCAL}\n").body
    return ast.fix_missing_locations(tree)


def _insertion_point(tree: ast.Module) -> int:
    return next(
        (
            i
            for i, n in enumerate(tree.body)
            if not (isinstance(n, ast.ImportFrom) and n.module == "__future__")
            and not (i == 0 and isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))
        ),
        len(tree.body),
    )


def _deferred(tree: ast.Module, package: str, source: str | None = None) -> ast.Module:
    _materialize_star_sources(tree, package)
    has_getattr: Final = any(
        (isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "__getattr__")
        or (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__getattr__" for t in n.targets))
        for n in tree.body
    )
    imports: Final = [
        n
        for n in tree.body
        if (isinstance(n, ast.ImportFrom) and n.module != "__future__" and all(a.name != "*" for a in n.names))
        or isinstance(n, ast.Import)
    ]
    origin: dict[str, tuple[str, str | None]] = {}
    first_party: set[str] = set()
    for node in imports:
        for alias in node.names:
            if isinstance(node, ast.Import):
                if alias.asname or "." not in alias.name:
                    origin[alias.asname or alias.name] = (alias.name, None)
                continue
            module = _absolute(node.module, node.level, package)
            origin[alias.asname or alias.name] = (module, alias.name)
            if module.split(".")[0] in _PREFIXES:
                first_party.add(alias.asname or alias.name)
    shadowed: Final = _bound_names(tree, frozenset(id(n) for n in imports), origin, package)
    own_children: Final = {
        module.removeprefix(f"{package}.").split(".")[0]
        for module, _ in origin.values()
        if module.startswith(f"{package}.")
    }
    candidates: Final = frozenset(name for name in origin if name not in shadowed and name not in own_children)
    uses: Final = _ImportTimeUses(candidates, _imports_fastapi(tree))
    for node in tree.body:
        if node not in imports:
            uses.visit(node)
    read_in_functions: Final = _names(list(_top_level_functions(tree.body)), candidates)
    deferred: Final = frozenset(n for n in candidates - uses.found if n in first_party or n in read_in_functions)
    if not deferred:
        return tree
    for node in imports:
        node.names = [a for a in node.names if (a.asname or a.name) not in deferred]
    tree.body = [n for n in tree.body if not (isinstance(n, (ast.ImportFrom, ast.Import)) and not n.names)]
    global_reads: dict[tuple[str, int], set[str]] = {}
    if source is not None:
        _global_reads(symtable.symtable(source, "<lazy>", "exec"), global_reads)
    for function in _top_level_functions(tree.body):
        if not _reads_annotations_at_import(function):
            _stringify_annotations(function, deferred)
        looked_up = global_reads.get((function.name, function.lineno))
        deferrer = _Deferrer(deferred if looked_up is None else deferred & looked_up, origin)
        function.body = deferrer.block(function.body, frozenset())
    table: Final = {name: origin[name] for name in sorted(deferred)}
    children: Final = sorted(
        {
            module.removeprefix(f"{package}.").split(".")[0]
            for module, _ in table.values()
            if module.startswith(f"{package}.")
        }
        - set(table)
    )
    binder: Final = ast.parse(
        "from litellm._lazy_from_imports import module_binder as __lazy_module_binder\n"
        f"{_BIND} = __lazy_module_binder(globals(), {table!r})\n"
    )
    hook: Final = ast.parse(
        "from litellm._lazy_from_imports import module_getattr as __lazy_module_getattr\n"
        f"__getattr__ = __lazy_module_getattr(__name__, {table!r}, {'__getattr__' if has_getattr else None}, {children!r})\n"
    )
    start: Final = _insertion_point(tree)
    tree.body[start:start] = binder.body
    tree.body.extend(hook.body)
    return ast.fix_missing_locations(tree)


def _resolve(origin_module: str, attribute: str | None) -> object:
    loaded: Final = importlib.import_module(origin_module)
    if attribute is None:
        return loaded
    try:
        return getattr(loaded, attribute)
    except AttributeError:
        return importlib.import_module(f"{origin_module}.{attribute}")


def local_from(module_name: str, *names: str) -> tuple[object, ...]:
    module: Final = sys.modules.get(module_name) or __import__(module_name, fromlist=names)
    namespace: Final = getattr(module, "__dict__", {})
    return tuple(namespace[name] if name in namespace else _from_import(module_name, name) for name in names)


def _from_import(module_name: str, name: str) -> object:
    module: Final = __import__(module_name, fromlist=[name])
    try:
        return getattr(module, name)
    except AttributeError:
        raise ImportError(f"cannot import name {name!r} from {module_name!r}", name=module_name) from None


_PROVISIONAL: Final[dict[str, dict[str, object]]] = {}


def _may_be_patched() -> bool:
    return "unittest.mock" in sys.modules or "_pytest.monkeypatch" in sys.modules


def module_binder(namespace: dict[str, object], table: dict[str, tuple[str, str | None]]) -> Callable[..., None]:
    for stale in table:
        namespace.pop(stale, None)
    provisional: Final = _PROVISIONAL.setdefault(str(namespace.get("__name__")), {})

    def bind(*names: str) -> None:
        for name in names or table:
            if name in namespace and namespace[name] is not provisional.get(name, provisional):
                continue
            value = _resolve(*table[name])
            namespace[name] = value
            if _may_be_patched():
                provisional[name] = value
            else:
                provisional.pop(name, None)

    return bind


def materialize(module_name: str) -> None:
    bind: Final = getattr(importlib.import_module(module_name), _BIND, None)
    if bind is not None:
        bind()


def module_getattr(
    module_name: str,
    table: dict[str, tuple[str, str | None]],
    fallback: Callable[[str], object] | None,
    children: list[str],
):
    def __getattr__(name: str) -> object:
        try:
            origin_module, attribute = table[name]
        except KeyError:
            if name in children and "__path__" in vars(sys.modules[module_name]):
                return importlib.import_module(f"{module_name}.{name}")
            if fallback is not None:
                return fallback(name)
            raise AttributeError(f"module {module_name!r} has no attribute {name!r}") from None
        value: Final = _resolve(origin_module, attribute)
        if _may_be_patched():
            _PROVISIONAL.setdefault(module_name, {})[name] = value
        return value

    return __getattr__


class _LazyFromLoader(SourceFileLoader):
    def get_code(self, fullname: str) -> CodeType:
        source_path: Final = self.get_filename(fullname)
        stat: Final = os.stat(source_path)
        stamp: Final = (stat.st_mtime_ns, stat.st_size)
        directory, filename = os.path.split(source_path)
        cache_path: Final = os.path.join(
            directory, "__pycache__", f"{filename[:-3]}.{sys.implementation.cache_tag}.lazy"
        )
        try:
            with open(cache_path, "rb") as cached:
                saved_stamp, code = marshal.loads(cached.read())
            if saved_stamp == stamp:
                return code
        except (OSError, ValueError, EOFError, TypeError):
            pass
        package: Final = fullname if self.is_package(fullname) else fullname.rpartition(".")[0]
        with open(source_path, "rb") as source_file:
            source: Final = source_file.read()
        tree: Final = transform(ast.parse(source, source_path), package, importlib.util.decode_source(source))
        code = compile(tree, source_path, "exec", dont_inherit=True, optimize=-1)
        try:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            temporary: Final = f"{cache_path}.{os.getpid()}"
            with open(temporary, "wb") as out:
                marshal.dump((stamp, code), out)
            os.replace(temporary, cache_path)
        except OSError:
            pass
        return code


class _LazyFromFinder(MetaPathFinder):
    def find_spec(self, fullname: str, path: object = None, target: object = None) -> ModuleSpec | None:
        if fullname.split(".")[0] not in _PREFIXES or path is None:
            return None
        spec: Final = PathFinder.find_spec(fullname, path)  # type: ignore[arg-type]
        if spec is not None and type(spec.loader) is SourceFileLoader and spec.origin:
            spec.loader = _LazyFromLoader(fullname, spec.origin)
        return spec


def install() -> None:
    if not any(isinstance(finder, _LazyFromFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _LazyFromFinder())
