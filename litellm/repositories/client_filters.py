import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from itertools import chain
from typing import Final, Never, TypeAlias

from pydantic import TypeAdapter

from litellm.repositories.client_values import ClientFields
from litellm.repositories.rust_database import utc_instant

CONFIG: Final = ClientFields(
    identity="param_name",
    text=(),
    floats=(),
    integers=(),
    bigints=("reload_revision",),
    flags=(),
    times=("last_run_at",),
    arrays=(),
    json_fields=("param_value",),
    required=("param_name", "reload_revision"),
)
_FIELDS: Final = TypeAdapter(dict[str, object])
_ITEMS: Final = TypeAdapter(tuple[object, ...])
_TEXT: Final = ("contains", "startsWith", "endsWith")
_ORDER: Final = ("lt", "lte", "gt", "gte")
_Term: TypeAlias = tuple[tuple[str, ...], str, object]


@dataclass(frozen=True, slots=True)
class _Filter:
    expression: str
    terms: tuple[_Term, ...]


def _join(parts: Iterable[_Filter], *, negate: bool, either: bool = False, root: bool = False) -> _Filter:
    active: Final = tuple(part for part in parts if part.expression)
    if not active:
        if either and root:
            return _Filter("(true == false)", ())
        return _Filter("", ())
    if len(active) == 1:
        return active[0]
    operator: Final = " || " if either != negate else " && "
    return _Filter(
        "(" + operator.join(part.expression for part in active) + ")",
        tuple(chain.from_iterable(part.terms for part in active)),
    )


def _test(path: tuple[str, ...], op: str, value: object, negate: bool) -> _Filter:
    expression: Final = "($[{}] == false)" if negate else "($[{}] == true)"
    return _Filter(expression, ((path, op, value),))


def _invalid(field: str) -> Never:
    from prisma.errors import FieldNotFoundError

    raise FieldNotFoundError({}, message=f"Invalid filter on {field}")


def _bad_value(field: str) -> Never:
    from prisma.errors import DataError

    raise DataError({}, message=f"Invalid filter value for {field}")


def _missing(field: str) -> Never:
    from prisma.errors import MissingRequiredValueError

    raise MissingRequiredValueError({}, message=f"Missing filter value for {field}")


def _sequence(value: object, field: str) -> tuple[object, ...]:
    if not isinstance(value, (list, tuple)):
        _invalid(field)
    return _ITEMS.validate_python(value)


def _map(value: object, field: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or not all(isinstance(k, str) for k in value):
        _invalid(field)
    return _FIELDS.validate_python(value)


def _value(model: ClientFields, field: str, value: object, *, direct: bool = False) -> object:
    from prisma.errors import DataError, MissingRequiredValueError

    try:
        scalar: Final = model.scalar(field, value)
    except MissingRequiredValueError:
        raise
    except DataError:
        if direct:
            _invalid(field)
        raise
    if field not in model.times or scalar is None:
        return scalar
    stamp: Final = utc_instant(scalar).replace(tzinfo=None).isoformat() if isinstance(scalar, datetime) else str(scalar)
    return stamp.rstrip("0").rstrip(".") if "." in stamp else stamp


def _like(path: tuple[str, ...], op: str, value: object, negate: bool, insensitive: bool) -> _Filter:
    if not isinstance(value, str):
        _bad_value(path[0])
    start: Final = "%" if op in ("contains", "endsWith") else ""
    end: Final = "%" if op in ("contains", "startsWith") else ""
    return _test(path, "ilike" if insensitive else "like", start + value + end, negate)


def _array(field: str, filters: Mapping[str, object], negate: bool) -> _Filter:
    if len(filters) != 1:
        _invalid(field)
    ((op, value),) = filters.items()
    if op == "isEmpty" and isinstance(value, bool):
        return _test((field,), "equals", (), negate != (not value))
    if op == "has" and (isinstance(value, str) or value is None):
        return _test((field,), "hasEvery", (value,), negate)
    if op not in ("hasSome", "hasEvery", "equals"):
        _invalid(field)
    if op == "equals" and value is None:
        return _test((field,), "null", None, negate)
    items: Final = _sequence(value, field)
    if None in items:
        _missing(field)
    if not all(isinstance(item, str) for item in items):
        _invalid(field)
    return _test((field,), op, items, negate)


def _json_term(path: tuple[str, ...], op: str, value: object, negate: bool) -> _Filter:
    from prisma import Json

    field: Final = path[0]
    if op in ("string_contains", "string_starts_with", "string_ends_with"):
        text: Final = {
            "string_contains": "contains",
            "string_starts_with": "startsWith",
            "string_ends_with": "endsWith",
        }
        return _like(path, text[op], value, negate, False)
    if op not in ("equals", "not", "array_contains", "array_starts_with", "array_ends_with", *_ORDER):
        _invalid(field)
    if not isinstance(value, (str, Json)):
        _missing(field)
    if op in ("equals", "not") and isinstance(value, str) and value in ("DbNull", "JsonNull", "AnyNull"):
        null_op: Final = {"DbNull": "null", "JsonNull": "equals", "AnyNull": "anyNull"}[value]
        return _test(path, null_op, None, negate != (op == "not"))
    try:
        parsed: Final[object] = json.loads(value) if isinstance(value, str) else value.data
    except ValueError:
        _invalid(field)
    if op in _ORDER and (isinstance(parsed, bool) or not isinstance(parsed, (str, int, float))):
        _bad_value(field)
    return _test(path, "equals" if op == "not" else op, parsed, negate != (op == "not"))


def _json(field: str, filters: Mapping[str, object], negate: bool) -> _Filter:
    path: Final = _sequence(filters.get("path", ()), field)
    members: Final = tuple(item for item in path if isinstance(item, str))
    if len(path) != len(members) or filters.keys() == {"path"}:
        _invalid(field)
    return _join(
        (_json_term((field, *members), op, arg, negate) for op, arg in filters.items() if op != "path"),
        negate=negate,
    )


def _operation(model: ClientFields, field: str, op: str, arg: object, negate: bool, insensitive: bool) -> _Filter:
    if op in _TEXT or (op == "equals" and insensitive and arg is not None):
        if field not in (model.identity, *model.text):
            _invalid(field)
        return _like((field,), op, arg, negate, insensitive)
    if op in ("in", "notIn") and field not in model.flags:
        if arg is None:
            return _test((field,), "null", _value(model, field, None), negate != (op == "notIn"))
        if not isinstance(arg, (list, tuple)):
            _bad_value(field)
        items: Final = _sequence(arg, field)
        if None in items:
            _missing(field)
        values: Final = tuple(_value(model, field, item) for item in items)
        return _test((field,), "inInsensitive" if insensitive else "in", values, negate != (op == "notIn"))
    if op == "equals" or (op in _ORDER and field not in model.flags):
        if arg is None and op != "equals":
            _missing(field)
        comparison: Final = f"{op}Insensitive" if insensitive and op in _ORDER else op
        return _test((field,), "null" if arg is None else comparison, _value(model, field, arg), negate)
    _invalid(field)


def _scalar_terms(
    model: ClientFields,
    field: str,
    filters: Mapping[str, object],
    negate: bool,
    insensitive: bool,
    *,
    inverted: bool = False,
) -> _Filter:
    from prisma.errors import FieldNotFoundError

    def term(op: str, arg: object) -> _Filter:
        if op != "not":
            return _operation(model, field, op, arg, negate != inverted, insensitive)
        if not isinstance(arg, Mapping):
            return _field(model, field, arg, not negate, insensitive)
        try:
            return _scalar_terms(model, field, _map(arg, field), negate, insensitive, inverted=not inverted)
        except FieldNotFoundError:
            _bad_value(field)

    return _join((term(op, arg) for op, arg in filters.items()), negate=negate)


def _field(model: ClientFields, field: str, value: object, negate: bool, insensitive: bool = False) -> _Filter:
    if field not in model.create_fields:
        _invalid(field)
    if not isinstance(value, Mapping):
        if field in (*model.arrays, *model.json_fields) and value is not None:
            _invalid(field)
        scalar: Final = _value(model, field, value, direct=True)
        if insensitive and scalar is not None:
            return _like((field,), "equals", scalar, negate, True)
        return _test((field,), "null" if scalar is None else "equals", scalar, negate)
    filters: Final = _map(value, field)
    if field in model.arrays:
        return _array(field, filters, negate)
    if field in model.json_fields:
        return _json(field, filters, negate)
    if "mode" in filters and (
        field not in (model.identity, *model.text) or filters["mode"] not in ("default", "insensitive")
    ):
        _invalid(field)
    comparisons: Final = {key: arg for key, arg in filters.items() if key != "mode"}
    return _scalar_terms(model, field, comparisons, negate, filters.get("mode") == "insensitive")


def _clause(model: ClientFields, field: str, value: object, negate: bool, parent: str | None) -> _Filter:
    from prisma.errors import FieldNotFoundError

    if field in ("AND", "OR", "NOT"):
        items: Final = (value,) if isinstance(value, Mapping) and field != "OR" else _sequence(value, field)
        return _join(
            (_where(model, _map(item, field), negate != (field == "NOT"), field) for item in items),
            negate=negate,
            either=field == "OR",
            root=parent is None,
        )
    try:
        return _field(model, field, value, negate)
    except FieldNotFoundError:
        if (
            parent in ("AND", "NOT")
            and field in model.create_fields
            and field not in (*model.arrays, *model.json_fields)
        ):
            _bad_value(field)
        raise


def _where(model: ClientFields, criteria: Mapping[str, object], negate: bool, parent: str | None) -> _Filter:
    return _join((_clause(model, field, value, negate, parent) for field, value in criteria.items()), negate=negate)


def encode(model: ClientFields, criteria: Mapping[str, object]) -> str:
    where: Final = _where(model, criteria, False, None)
    terms: Final = tuple(
        {"position": index, "path": path, "op": op, "arg": arg} for index, (path, op, arg) in enumerate(where.terms)
    )
    expression: Final = where.expression.format(*range(len(terms))) or "true == true"
    return json.dumps({"match": expression, "terms": terms}, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
