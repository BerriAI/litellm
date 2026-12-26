"""
RestrictedPython-based sandbox for custom code guardrails.

User-supplied guardrail source is compiled with ``compile_restricted`` and
executed with curated globals. All attribute access, subscripting, iteration,
and assignment is mediated by RestrictedPython guards, which block dunder
access (``__globals__``, ``__code__``, ``__class__``, ``__setattr__``, etc.)
and reject dangerous AST constructs (``import``, ``exec``, ``eval``,
``compile``, class definitions, etc.) at compile time.

The default ``RestrictingNodeTransformer`` denies ``async def``/``await``,
which breaks the documented async guardrail pattern (``await http_get(...)``).
We subclass it to permit those specific nodes, while keeping every other
restriction intact.
"""

import ast
import operator
from collections.abc import Callable, Mapping
from types import CodeType
from typing import Final

from RestrictedPython import (
    RestrictingNodeTransformer,
    compile_restricted,
    limited_builtins,
    safe_builtins,
    utility_builtins,
)
from RestrictedPython.Eval import default_guarded_getitem
from RestrictedPython.Guards import (
    full_write_guard,
    guarded_iter_unpack_sequence,
    guarded_unpack_sequence,  # pyright: ignore[reportUnknownVariableType]  # RestrictedPython is untyped
    safer_getattr,
)
from RestrictedPython.transformer import copy_locations

from .bounded_execution import budget_ok, budgeted_iter
from .primitives import get_custom_code_primitives


class AsyncAwareTransformer(RestrictingNodeTransformer):
    """Extend the default transformer to allow ``async def`` and ``await``.

    The base class rejects every async AST node outright. ``AsyncFunctionDef``
    has the same ``_fields`` as ``FunctionDef`` and the same security
    semantics, so we delegate to ``visit_FunctionDef`` — name check, argument
    check, print-scope wrapping, and any future additions to that method are
    inherited automatically. ``AsyncWith`` gets the same treatment for the same
    reason: ``node_contents_visit`` only recurses into children, so routing it
    there left ``async with x as (a, b)`` without the unpack guard that
    ``with x as (a, b)`` gets. ``AsyncFor``/``Await`` delegate to
    ``node_contents_visit`` so their children still get transformed.

    ``visit_While`` rewrites ``while test:`` to ``while _budget_ok_() and test:``
    so a loop that never yields is still stopped at the execution deadline;
    ``for`` loops and comprehensions get the same check through ``_getiter_``.
    """

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        return self.visit_FunctionDef(node)

    def visit_While(self, node: ast.While) -> ast.AST:
        visited: Final = self.node_contents_visit(node)
        budget_check: Final = ast.Call(
            func=ast.Name(id="_budget_ok_", ctx=ast.Load()),
            args=[],
            keywords=[],
        )
        test: Final = ast.BoolOp(
            op=ast.And(),
            values=[budget_check, visited.test],
        )
        copy_locations(test, visited.test)
        bounded: Final = ast.While(test=test, body=visited.body, orelse=visited.orelse)
        copy_locations(bounded, visited)
        return bounded

    def visit_AsyncFor(self, node: ast.AsyncFor) -> ast.AST:
        return self.node_contents_visit(node)

    def visit_AsyncWith(self, node: ast.AsyncWith) -> ast.AST:
        return self.visit_With(node)

    def visit_Await(self, node: ast.Await) -> ast.AST:
        return self.node_contents_visit(node)


_INPLACE_OPS: Final[Mapping[str, Callable[[object, object], object]]] = {
    "+=": operator.iadd,
    "-=": operator.isub,
    "*=": operator.imul,
    "/=": operator.itruediv,
    "//=": operator.ifloordiv,
    "%=": operator.imod,
    "**=": operator.ipow,
    "@=": operator.imatmul,
    "&=": operator.iand,
    "|=": operator.ior,
    "^=": operator.ixor,
    "<<=": operator.ilshift,
    ">>=": operator.irshift,
}


def _inplacevar_(op: str, x: object, y: object) -> object:
    # RestrictedPython rewrites ``x += 1`` on a simple name into
    # ``x = _inplacevar_("+=", x, 1)``. The package deliberately ships no
    # default, so we dispatch through ``operator``'s in-place helpers, which
    # honour Python's normal ``__iadd__``/``__add__`` fallback.
    fn: Final = _INPLACE_OPS.get(op)
    if fn is None:
        raise SyntaxError(f"augmented assignment {op!r} is not supported")
    return fn(x, y)


def _build_sandbox_builtins() -> dict[str, object]:
    # ``limited_builtins`` overrides ``list``/``tuple``/``range`` from
    # ``safe_builtins`` with bounds-checking variants (e.g. ``limited_range``
    # rejects ``range(10**18)``). ``utility_builtins`` adds ``set``,
    # ``frozenset``, ``math``, ``random``, and a filtered ``string`` delegator.
    return {
        **safe_builtins,
        **limited_builtins,
        **utility_builtins,
    }


def build_sandbox_globals() -> dict[str, object]:
    """Assemble the globals dict for executing guardrail code.

    Includes the LiteLLM-provided primitives (``regex_match``, ``http_get``,
    ``allow``/``block``/``modify``, etc.) plus the RestrictedPython guards
    that the compiled bytecode expects to find by name.
    """
    return {
        **get_custom_code_primitives(),
        "__builtins__": _build_sandbox_builtins(),
        "_getattr_": safer_getattr,
        "_getitem_": default_guarded_getitem,
        "_getiter_": budgeted_iter,
        "_iter_unpack_sequence_": guarded_iter_unpack_sequence,
        # RestrictedPython emits _unpack_sequence_ for every tuple-unpacking
        # target that is not a for-loop target -- ``a, b = pair``,
        # ``a, *rest = seq``, ``with x as (a, b)`` -- and, like _inplacevar_,
        # ships no default. Without it those statements compile and then raise
        # NameError the first time the guardrail runs.
        "_unpack_sequence_": guarded_unpack_sequence,
        "_write_": full_write_guard,
        "_inplacevar_": _inplacevar_,
        "_budget_ok_": budget_ok,
    }


def compile_sandboxed(source: str | ast.Module, filename: str = "<guardrail>") -> CodeType:
    """Compile guardrail source or a pre-parsed AST module with RestrictedPython's AST transformer.

    Raises ``SyntaxError`` on either a Python syntax error or a restricted
    construct (import, exec, dunder name, etc.).
    """
    return compile_restricted(
        source=source,
        filename=filename,
        mode="exec",
        policy=AsyncAwareTransformer,
    )
