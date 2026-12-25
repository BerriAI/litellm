import itertools
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal, TypeAlias

from typing_extensions import assert_never

from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping

from .batch_json_schema_branches import (
    KEYWORDS_VERTEX_REFUSES_AS_NULL,
    SUBSCHEMA_KEYWORDS,
    SUBSCHEMA_LIST_KEYWORDS,
)

_SchemaPath: TypeAlias = tuple[str, ...]
_FieldKind: TypeAlias = Literal["an object", "a list", "a single value"]
_ARRAY_ELEMENT: Final = "[]"
_OBJECT_SUBSCHEMA_KEYWORDS: Final = SUBSCHEMA_KEYWORDS | {"properties"}
_RECENT_SCHEMAS_KEPT: Final = 16


@dataclass(frozen=True, slots=True)
class _SchemaShape:
    fields_by_node: Mapping[_SchemaPath, frozenset[str]]
    fields: frozenset[_SchemaPath]
    null_refusing_fields: frozenset[_SchemaPath]
    kinds: Mapping[_SchemaPath, _FieldKind]


@dataclass(frozen=True, slots=True)
class _NullClash:
    earlier_lineno: int
    nulls_this_line: bool
    path: _SchemaPath


@dataclass(frozen=True, slots=True)
class _KindClash:
    earlier_lineno: int
    path: _SchemaPath
    earlier_kind: _FieldKind
    kind: _FieldKind


_MergeClash: TypeAlias = _NullClash | _KindClash


def _field_kind(value: object) -> _FieldKind | None:
    if value is None:
        return None
    if isinstance(value, (str, int, float)):
        return "a single value"
    if type(value) is dict or isinstance(value, Mapping):
        return "an object"
    return "a list" if type(value) is list else "a single value"


def _schema_shape(schema: object) -> _SchemaShape:
    fields_by_node: Final[dict[_SchemaPath, set[str]]] = {}  # mutable-ok: one pass, frozen on return, 2x faster
    fields: Final[set[_SchemaPath]] = set()  # mutable-ok: same
    null_refusing: Final[set[_SchemaPath]] = set()  # mutable-ok: same
    kinds: Final[dict[_SchemaPath, _FieldKind]] = {}  # mutable-ok: same
    mixed_kinds: Final[set[_SchemaPath]] = set()  # mutable-ok: same
    pending: Final[list[tuple[_SchemaPath, object, bool]]] = [((), schema, False)]  # mutable-ok: same
    while pending:
        path, value, names_properties = pending.pop()
        entries = as_str_mapping(value)
        if entries is None:
            continue
        fields_by_node.setdefault(path, set()).update(entries)
        for key, child in entries.items():
            field = (*path, key)
            fields.add(field)
            kind = _field_kind(child)
            if kind is not None and kinds.setdefault(field, kind) != kind:
                mixed_kinds.add(field)
            if kind != "a list" and (names_properties or key in KEYWORDS_VERTEX_REFUSES_AS_NULL):
                null_refusing.add(field)
            elements = as_object_list(child) if key in SUBSCHEMA_LIST_KEYWORDS and not names_properties else None
            if elements is not None:
                pending.extend(((*field, _ARRAY_ELEMENT), element, False) for element in elements)
            elif kind == "an object" and (names_properties or key in _OBJECT_SUBSCHEMA_KEYWORDS):
                pending.append((field, child, key == "properties" and not names_properties))
    return _SchemaShape(
        fields_by_node=MappingProxyType({node: frozenset(keys) for node, keys in fields_by_node.items()}),
        fields=frozenset(fields),
        null_refusing_fields=frozenset(null_refusing),
        kinds=MappingProxyType({field: kind for field, kind in kinds.items() if field not in mixed_kinds}),
    )


def _shown_path(path: _SchemaPath) -> str:
    return ".".join(path).replace(f".{_ARRAY_ELEMENT}", _ARRAY_ELEMENT)


def _clash_order(clash: _MergeClash) -> tuple[int, int, _SchemaPath]:
    match clash:
        case _KindClash(earlier_lineno=earlier_lineno, path=path):
            return (earlier_lineno, 0, path)
        case _NullClash(earlier_lineno=earlier_lineno, nulls_this_line=nulls_this_line, path=path):
            return (earlier_lineno, 1 + nulls_this_line, path)
        case _:
            assert_never(clash)


def _clash_reason(clash: _MergeClash) -> str:
    match clash:
        case _KindClash(path=path, earlier_kind=earlier_kind, kind=kind):
            return (
                f"where {_shown_path(path)} is {earlier_kind} on that line and {kind} on this one, and BigQuery then "
                "fails the whole batch"
            )
        case _NullClash(nulls_this_line=nulls_this_line, path=path):
            nulled: Final = "this line's json_schema" if nulls_this_line else "that json_schema"
            return f"which would set {_shown_path(path)} to null in {nulled}, and Vertex AI refuses that null"
        case _:
            assert_never(clash)


def _clash_problem(clash: _MergeClash) -> str:
    return (
        f"its json_schema cannot share a Vertex AI batch with the json_schema on line {clash.earlier_lineno}, "
        f"because Vertex AI loads every row of a batch file into one BigQuery table, {_clash_reason(clash)}. Put "
        "rows with these json_schemas in separate batch files"
    )


@dataclass(frozen=True, slots=True)
class _RecordedKind:
    kind: _FieldKind
    lineno: int


class _ColumnJsonSchemas:
    """
    Every schema recorded here loads beside every other one, so a field one of them refuses as null is set by all of
    them that have its parent, and one lookup per field of a new schema finds its clash, never a pass over the earlier
    schemas.
    """

    def __init__(self, max_tracked_fields: int) -> None:
        self._max_tracked_fields = max_tracked_fields
        self._node_linenos: dict[_SchemaPath, int] = {}  # mutable-ok: one entry per new node, copies are quadratic
        self._fields: set[_SchemaPath] = set()  # mutable-ok: same
        self._kinds: dict[_SchemaPath, _RecordedKind] = {}  # mutable-ok: same
        self._null_refusing_linenos: dict[_SchemaPath, dict[str, int]] = {}  # mutable-ok: same
        self._recent_recorded: tuple[Mapping[str, object], ...] = ()

    def _kind_clash(self, field: _SchemaPath, kind: _FieldKind) -> _MergeClash | None:
        earlier: Final = self._kinds.get(field)
        if earlier is None or earlier.kind == kind:
            return None
        return _KindClash(earlier.lineno, path=field, earlier_kind=earlier.kind, kind=kind)

    def _kind_clashes(self, shape: _SchemaShape) -> Iterator[_MergeClash]:
        return (clash for clash in itertools.starmap(self._kind_clash, shape.kinds.items()) if clash is not None)

    def _clashes_nulling_earlier_lines(self, shape: _SchemaShape) -> Iterator[_MergeClash]:
        new_fields: Final = (path for path in shape.null_refusing_fields if path not in self._fields)
        return (
            _NullClash(self._node_linenos[path[:-1]], nulls_this_line=False, path=path)
            for path in new_fields
            if path[:-1] in self._node_linenos
        )

    def _clashes_nulling_this_line_at(self, node: _SchemaPath, keys: frozenset[str]) -> Iterator[_MergeClash]:
        earlier: Final = self._null_refusing_linenos.get(node, {})
        return (_NullClash(earlier[key], nulls_this_line=True, path=(*node, key)) for key in earlier.keys() - keys)

    def _record(self, shape: _SchemaShape, lineno: int) -> bool:
        new_fields: Final = shape.fields - self._fields
        if len(self._fields) + len(new_fields) > self._max_tracked_fields:
            return False
        self._fields.update(new_fields)
        self._node_linenos.update(dict.fromkeys(shape.fields_by_node.keys() - self._node_linenos.keys(), lineno))
        self._kinds.update(
            {field: _RecordedKind(kind, lineno) for field, kind in shape.kinds.items() if field not in self._kinds}
        )
        for field in new_fields & shape.null_refusing_fields:
            self._null_refusing_linenos.setdefault(field[:-1], {})[field[-1]] = lineno
        return True

    def clash(self, schema: Mapping[str, object], lineno: int) -> _MergeClash | None:
        if any(schema is recorded for recorded in self._recent_recorded):
            return None
        shape: Final = _schema_shape(schema)
        nulling_this_line: Final = itertools.chain.from_iterable(
            itertools.starmap(self._clashes_nulling_this_line_at, shape.fields_by_node.items())
        )
        clash: Final = min(
            itertools.chain(self._kind_clashes(shape), self._clashes_nulling_earlier_lines(shape), nulling_this_line),
            key=_clash_order,
            default=None,
        )
        if clash is None and self._record(shape, lineno):
            self._recent_recorded = (*self._recent_recorded[1 - _RECENT_SCHEMAS_KEPT :], schema)
        return clash


class BatchJsonSchemaMerge:
    """
    Vertex loads every row of a batch file into one BigQuery table, so each row's json_schema gains a null for every
    key another row's json_schema sets at the same path, and Vertex fails the row when that key is one it refuses as
    null. Schemas in different columns never merge, so each column keeps its own record.
    """

    def __init__(self, max_tracked_fields: int) -> None:
        self._max_tracked_fields = max_tracked_fields
        self._columns: dict[tuple[str, ...], _ColumnJsonSchemas] = {}  # mutable-ok: one entry per schema column

    def clash_problem(self, column_path: tuple[str, ...], schema: Mapping[str, object], lineno: int) -> str | None:
        column: Final = self._columns.get(column_path) or self._columns.setdefault(
            column_path, _ColumnJsonSchemas(self._max_tracked_fields)
        )
        clash: Final = column.clash(schema, lineno)
        return None if clash is None else _clash_problem(clash)
