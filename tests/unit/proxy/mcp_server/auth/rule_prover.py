"""Runs a pure rule on unknown sets, so a claim holds for every caller and any number of servers or tools.

A claim is plain Python over the rule's input and one item. Reading a flag, asking whether a set is empty or holds
the item, and reading an optional set each split the run in two; every possible run must end in True."""

from __future__ import annotations

import ast
import sys
from collections.abc import Callable, Collection, Mapping
from dataclasses import fields
from functools import reduce
from types import ModuleType
from typing import Final, NoReturn, TypeVar, cast, get_type_hints

import z3

Grants = TypeVar("Grants")
Claim = Callable[[Grants, str], bool]

MAX_PATHS: Final = 20_000
_SOLVER_STEPS: Final = 5_000_000
_ITEMS: Final = z3.DeclareSort("Item")
_SETS: Final = z3.SetSort(_ITEMS)
_EMPTY: Final = z3.EmptySet(_ITEMS)
_ITEM: Final = z3.Const("item", _ITEMS)


class CouldNotCheck(Exception):
    """Neither proved nor refuted, which fails like a refuted claim but says so."""


class _Path:
    """One run. Past the replayed choices it takes each side the solver cannot rule out, and notes the other one.

    Runs are explored depth first, so the solver still holds all but the last replayed choice."""

    def __init__(self, solver: z3.Solver, replayed: tuple[bool, ...]) -> None:
        self.solver = solver
        self.replayed = replayed
        self.taken: list[bool] = []
        self.alternatives: list[tuple[bool, ...]] = []
        self.constants: dict[str, z3.ExprRef] = {}
        solver.pop(solver.num_scopes() - max(len(replayed) - 1, 0))

    def possible(self, *conditions: z3.BoolRef) -> bool:
        answer: Final = self.solver.check(*conditions)
        if answer == z3.unknown:
            raise CouldNotCheck(f"could not check: the solver gave up, {self.solver.reason_unknown()}")
        return answer == z3.sat

    def choose(self, condition: z3.BoolRef) -> bool:
        position: Final = len(self.taken)
        replaying: Final = position < len(self.replayed)
        chosen: Final = self.replayed[position] if replaying else self.possible(condition)
        if chosen and not replaying and self.possible(z3.Not(condition)):
            self.alternatives.append((*self.taken, False))
        self.taken.append(chosen)
        if position == self.solver.num_scopes():
            self.solver.push()
            self.solver.add(condition if chosen else z3.Not(condition))
        return chosen

    def constant(self, value: str) -> z3.ExprRef:
        if value not in self.constants:
            self.constants[value] = z3.Const(f"constant {value}", _ITEMS)
            if len(self.constants) > 1:
                self.solver.add(z3.Distinct(*self.constants.values()))
        return self.constants[value]


def _refuse(operation: str) -> Callable[..., NoReturn]:
    def refused(*_: object) -> NoReturn:
        raise CouldNotCheck(f"could not check: {operation} on something unknown")

    return refused


class _UnknownItem:
    """The item a claim asks about. It can be any string, so only an unknown set can say whether it holds it."""

    __slots__ = ()
    __class__ = property(lambda _: str)  # isinstance answers as it would for the real item

    __eq__ = _refuse("==")
    __ne__ = _refuse("!=")
    __hash__ = _refuse("a lookup in a written-out set")
    __len__ = _refuse("len()")
    __bool__ = _refuse("a truth test")
    __iter__ = _refuse("a loop")
    __contains__ = _refuse("a substring test")
    __str__ = __format__ = _refuse("formatting")
    __le__ = __lt__ = __ge__ = __gt__ = _refuse("an ordering")
    __getattr__ = _refuse("a method")


def among(item: str, answer: frozenset[str]) -> bool:
    """``item in answer`` for a rule's answer, which is an unknown set or the empty one."""
    return not (type(answer) is frozenset and not answer) and item in answer


class _UnknownSet:
    __slots__ = ("_path", "_set")
    __class__ = property(lambda _: frozenset)  # isinstance answers as it would for the real set

    def __init__(self, path: _Path, expression: z3.ExprRef) -> None:
        self._path = path
        self._set = expression

    def _other(self, other: object) -> z3.ExprRef:
        if isinstance(other, _UnknownSet):
            return other._set
        if isinstance(other, frozenset) and not other:
            return _EMPTY
        raise CouldNotCheck(f"could not check: the rule combines a set with {other!r}")

    def __and__(self, other: object) -> _UnknownSet:
        return _UnknownSet(self._path, z3.SetIntersect(self._set, self._other(other)))

    def __or__(self, other: object) -> _UnknownSet:
        return _UnknownSet(self._path, z3.SetUnion(self._set, self._other(other)))

    __rand__ = __and__
    __ror__ = __or__

    def intersection(self, *others: object) -> _UnknownSet:
        return reduce(_UnknownSet.__and__, others, self)

    def union(self, *others: object) -> _UnknownSet:
        return reduce(_UnknownSet.__or__, others, self)

    def __bool__(self) -> bool:
        return self._path.choose(self._set != _EMPTY)

    def __contains__(self, item: object) -> bool:
        if type(item) not in (_UnknownItem, str):
            raise CouldNotCheck(f"could not check: the rule looks for {item!r} in a set")
        member: Final = _ITEM if type(item) is _UnknownItem else self._path.constant(str(item))
        return self._path.choose(z3.IsMember(member, self._set))

    __iter__ = _refuse("a loop")
    __len__ = _refuse("len()")
    __eq__ = _refuse("==")
    __ne__ = _refuse("!=")
    __hash__ = _refuse("hashing")
    __sub__ = __rsub__ = _refuse("-")
    __le__ = __lt__ = __ge__ = __gt__ = _refuse("an ordering")
    __getattr__ = _refuse("a method")


class _UnknownGrants:
    """Stands in for the rule's input. A flag or a missing set becomes a real bool or None when first read."""

    def __init__(self, path: _Path, kinds: Mapping[str, object]) -> None:
        self.__dict__["_path"] = path
        self.__dict__["_kinds"] = kinds

    def __getattr__(self, name: str) -> object:
        if name.startswith("__") or name not in self._kinds:
            raise AttributeError(name)
        self.__dict__[name] = self._first_read(name)
        return self.__dict__[name]

    def _first_read(self, name: str) -> object:
        kind: Final = self._kinds[name]
        if kind is bool:
            return self._path.choose(z3.Bool(name))
        if kind == frozenset[str]:
            return _UnknownSet(self._path, z3.Const(name, _SETS))
        if kind == frozenset[str] | None:
            if self._path.choose(z3.Bool(f"{name} is None")):
                return None
            return _UnknownSet(self._path, z3.Const(name, _SETS))
        raise CouldNotCheck(f"could not check: {name} is a {kind}")

    __eq__ = __ne__ = _refuse("comparing grants")
    __hash__ = _refuse("hashing grants")


def changed(grants: Grants, **values: object) -> Grants:
    """``dataclasses.replace`` for a claim or a declaration, where the grants may be unknown ones."""
    if not isinstance(grants, _UnknownGrants):
        return type(grants)(**{**{field.name: getattr(grants, field.name) for field in fields(grants)}, **values})
    if unknown := values.keys() - grants._kinds.keys():
        raise TypeError(f"the grants have no field named {', '.join(sorted(unknown))}")
    copy: Final = _UnknownGrants(grants._path, grants._kinds)
    copy.__dict__.update({**grants.__dict__, **values})
    return copy


def _unused(name: str, taken: Collection[str]) -> str:
    return name if name not in taken else _unused(name + "'", taken)


def _concrete(path: _Path, kinds: Mapping[str, object], grants: type[Grants]) -> tuple[Grants, str]:
    """Real sets that follow the same run, so the claim can be tried again without the solver."""
    assert path.possible()
    model: Final = path.solver.model()
    item: Final = model.eval(_ITEM, model_completion=True)
    named: Final = {model.eval(value, model_completion=True).get_id(): name for name, value in path.constants.items()}
    others: Final = [member for member in model.get_universe(_ITEMS) or () if member.get_id() != item.get_id()]
    names: Final = {
        item.get_id(): named.get(item.get_id(), _unused("this", path.constants)),
        **{
            member.get_id(): named.get(member.get_id(), _unused(f"other{n}", path.constants))
            for n, member in enumerate(others, 1)
        },
    }

    def value(name: str, kind: object) -> object:
        if kind is bool:
            return z3.is_true(model.eval(z3.Bool(name), model_completion=True))
        if kind == frozenset[str] | None and z3.is_true(model.eval(z3.Bool(f"{name} is None"), model_completion=True)):
            return None
        contents: Final = z3.Const(name, _SETS)
        return frozenset(
            names[member.get_id()]
            for member in (item, *others)
            if z3.is_true(model.eval(z3.IsMember(member, contents), model_completion=True))
        )

    return grants(**{name: value(name, kind) for name, kind in kinds.items()}), names[item.get_id()]


def _refutation(
    claim: Claim[Grants], path: _Path, kinds: Mapping[str, object], grants: type[Grants]
) -> tuple[Grants, str] | None:
    holds: Final = claim(cast(Grants, _UnknownGrants(path, kinds)), cast(str, _UnknownItem()))
    if type(holds) is not bool:
        raise CouldNotCheck(f"could not check: the claim answered {holds!r}")
    if holds:
        return None
    example: Final = _concrete(path, kinds, grants)
    if claim(*example):
        raise CouldNotCheck(f"could not check: the solver and Python disagree on {example}")
    return example


def counterexample(claim: Claim[Grants], grants: type[Grants]) -> tuple[Grants, str] | None:
    """A setup and an item that make ``claim`` false, or ``None`` once every possible run has ended in True."""
    kinds: Final = {name: kind for name, kind in get_type_hints(grants).items()}
    solver: Final = z3.SimpleSolver()
    solver.set("rlimit", _SOLVER_STEPS)
    waiting: Final[list[tuple[bool, ...]]] = [()]
    for _ in range(MAX_PATHS):
        if not waiting:
            return None
        path = _Path(solver, waiting.pop())
        if (example := _refutation(claim, path, kinds, grants)) is not None:
            return example
        waiting.extend(path.alternatives)
    if waiting:
        raise CouldNotCheck(f"could not check: more than {MAX_PATHS} paths through the rule")
    return None


_SYNTAX: Final = (
    ast.Module, ast.Import, ast.ImportFrom, ast.alias, ast.ClassDef, ast.FunctionDef, ast.arguments, ast.arg,
    ast.AnnAssign, ast.Assign, ast.Expr, ast.Constant, ast.Name, ast.Attribute, ast.Subscript, ast.Slice, ast.Tuple, ast.Starred,
    ast.Load, ast.Store, ast.Return, ast.If, ast.IfExp, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.BinOp,
    ast.BitAnd, ast.BitOr, ast.Compare, ast.In, ast.NotIn, ast.Is, ast.IsNot, ast.Call, ast.keyword, ast.GeneratorExp,
    ast.comprehension,
)  # fmt: skip
_CALLS: Final = frozenset({"bool", "tuple", "frozenset", "dataclass"})
_METHODS: Final = frozenset({"intersection", "union"})
_IMPORTS: Final = frozenset({"__future__", "dataclasses", "typing", "litellm.constants"})


def _problem(node: ast.AST, own: frozenset[str]) -> str | None:
    match node:
        case ast.Compare(ops=ops, comparators=comparators) if any(
            isinstance(op, (ast.Is, ast.IsNot)) and not (isinstance(right, ast.Constant) and right.value is None)
            for op, right in zip(ops, comparators, strict=True)
        ):
            return "`is` with something other than None"
        case ast.Attribute(ctx=ast.Store()) | ast.Subscript(ctx=ast.Store()):
            return f"an assignment to {ast.unparse(node)}"
        case ast.Call(func=ast.Name(id=name)) if name in _CALLS | own:
            return None
        case ast.Call(func=ast.Attribute(attr=name)) if name in _METHODS:
            return None
        case ast.Call():
            return f"a call to {ast.unparse(node.func)}"
        case ast.Import() | ast.ImportFrom() if getattr(node, "module", None) not in _IMPORTS:
            return f"`{ast.unparse(node)}`"
        case _:
            return None if isinstance(node, _SYNTAX) else type(node).__name__


def unsupported_syntax(source: str) -> tuple[str, ...]:
    """Python the solver would silently misread, or that would give the rule a memory, as `line: what`."""
    tree: Final = ast.parse(source)
    own: Final = frozenset(node.name for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)))
    return tuple(
        f"line {getattr(node, 'lineno', 0)}: {problem}"
        for node in ast.walk(tree)
        if (problem := _problem(node, own)) is not None
    )


def _edited(source: str, edit: tuple[str, str]) -> str:
    old, new = edit
    assert source.count(old) == 1, f"this deliberately broken rule no longer applies, update it: {old!r}"
    return source.replace(old, new)


def rule_from(source: str, *edits: tuple[str, str]) -> ModuleType:
    """The rule's module after ``edits``, each of which must still apply to exactly one place."""
    edited: Final = reduce(_edited, edits, source)
    module: Final = ModuleType("edited_access_rule")
    sys.modules[module.__name__] = module
    exec(compile(edited, "edited_access_rule.py", "exec"), module.__dict__)  # noqa: S102  # this checkout's own rule
    return module


def describe(grants: object, item: str) -> str:
    """The setup behind a counterexample, without the fields left at their defaults."""
    stated: Final = {
        field.name: sorted(value) if isinstance(value, frozenset) else value
        for field in fields(grants)
        if (value := getattr(grants, field.name)) != field.default
    }
    return f"asking about {item!r} with {stated}"
