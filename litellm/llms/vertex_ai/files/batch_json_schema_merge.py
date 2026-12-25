import itertools
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, TypeAlias

from pydantic import TypeAdapter

from litellm.litellm_core_utils.core_helpers import as_str_mapping

_SchemaPath: TypeAlias = tuple[str, ...]
_JSON_ARRAY: Final = TypeAdapter(tuple[object, ...])
_ARRAY_ELEMENT: Final = "[]"
_SUBSCHEMA_KEYWORDS: Final = frozenset({"items", "additionalProperties"})
_SUBSCHEMA_LIST_KEYWORDS: Final = frozenset({"anyOf", "oneOf", "allOf", "prefixItems"})
_KEYWORDS_VERTEX_REFUSES_AS_NULL: Final = frozenset(
    {
        "type",
        "format",
        "pattern",
        "title",
        "description",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minLength",
        "maxLength",
        "minItems",
        "maxItems",
        "uniqueItems",
        "minProperties",
        "maxProperties",
        "properties",
        *_SUBSCHEMA_KEYWORDS,
    }
)


@dataclass(frozen=True, slots=True)
class _SchemaNode:
    path: _SchemaPath
    fields: Mapping[str, object]
    names_properties: bool


@dataclass(frozen=True, slots=True)
class _SchemaShape:
    fields_by_node: Mapping[_SchemaPath, frozenset[str]]
    null_refusing_fields: frozenset[_SchemaPath]


@dataclass(frozen=True, slots=True)
class _MergeClash:
    earlier_lineno: int
    nulls_this_line: bool
    path: _SchemaPath


def _schema_nodes(value: object, path: _SchemaPath, names_properties: bool) -> Iterator[_SchemaNode]:
    fields: Final = as_str_mapping(value)
    if fields is None:
        return
    yield _SchemaNode(path=path, fields=fields, names_properties=names_properties)
    for key, child in fields.items():
        yield from _child_schema_nodes(key, child, (*path, key), names_properties)


def _child_schema_nodes(
    key: str, child: object, path: _SchemaPath, parent_names_properties: bool
) -> Iterator[_SchemaNode]:
    if parent_names_properties or key in _SUBSCHEMA_KEYWORDS:
        yield from _schema_nodes(child, path, names_properties=False)
    elif key == "properties":
        yield from _schema_nodes(child, path, names_properties=True)
    elif key in _SUBSCHEMA_LIST_KEYWORDS and isinstance(child, list):
        for element in _JSON_ARRAY.validate_python(child):
            yield from _schema_nodes(element, (*path, _ARRAY_ELEMENT), names_properties=False)


def _null_refusing_fields(node: _SchemaNode) -> Iterator[_SchemaPath]:
    return (
        (*node.path, key)
        for key, value in node.fields.items()
        if not isinstance(value, list) and (node.names_properties or key in _KEYWORDS_VERTEX_REFUSES_AS_NULL)
    )


def _node_path(node: _SchemaNode) -> _SchemaPath:
    return node.path


def _schema_shape(schema: object) -> _SchemaShape:
    nodes: Final = sorted(_schema_nodes(schema, (), names_properties=False), key=_node_path)
    by_path: Final = itertools.groupby(nodes, key=_node_path)
    return _SchemaShape(
        fields_by_node=MappingProxyType(
            {path: frozenset(itertools.chain.from_iterable(node.fields for node in group)) for path, group in by_path}
        ),
        null_refusing_fields=frozenset(itertools.chain.from_iterable(map(_null_refusing_fields, nodes))),
    )


def _shown_path(path: _SchemaPath) -> str:
    return ".".join(path).replace(f".{_ARRAY_ELEMENT}", _ARRAY_ELEMENT)


def _clash_order(clash: _MergeClash) -> tuple[int, bool, _SchemaPath]:
    return (clash.earlier_lineno, clash.nulls_this_line, clash.path)


def _clash_problem(clash: _MergeClash) -> str:
    nulled: Final = "this line's json_schema" if clash.nulls_this_line else "that json_schema"
    return (
        f"its json_schema cannot share a Vertex AI batch with the json_schema on line {clash.earlier_lineno}, "
        "because Vertex AI loads every row of a batch file into one BigQuery table, which would set "
        f"{_shown_path(clash.path)} to null in {nulled}, and Vertex AI refuses that null. Put rows with these "
        "json_schemas in separate batch files"
    )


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
        self._null_refusing_linenos: dict[_SchemaPath, dict[str, int]] = {}  # mutable-ok: same

    def _clashes_nulling_earlier_lines(self, shape: _SchemaShape) -> Iterator[_MergeClash]:
        new_fields: Final = (path for path in shape.null_refusing_fields if path not in self._fields)
        return (
            _MergeClash(self._node_linenos[path[:-1]], nulls_this_line=False, path=path)
            for path in new_fields
            if path[:-1] in self._node_linenos
        )

    def _clashes_nulling_this_line_at(self, node: _SchemaPath, keys: frozenset[str]) -> Iterator[_MergeClash]:
        earlier: Final = self._null_refusing_linenos.get(node, {})
        return (_MergeClash(earlier[key], nulls_this_line=True, path=(*node, key)) for key in earlier.keys() - keys)

    def _record(self, shape: _SchemaShape, lineno: int) -> None:
        fields: Final = frozenset(
            itertools.chain.from_iterable(((*node, key) for key in keys) for node, keys in shape.fields_by_node.items())
        )
        new_fields: Final = fields - self._fields
        if len(self._fields) + len(new_fields) > self._max_tracked_fields:
            return
        self._fields.update(new_fields)
        for node in shape.fields_by_node:
            self._node_linenos.setdefault(node, lineno)
        for path in shape.null_refusing_fields:
            self._null_refusing_linenos.setdefault(path[:-1], {}).setdefault(path[-1], lineno)

    def clash(self, schema: Mapping[str, object], lineno: int) -> _MergeClash | None:
        shape: Final = _schema_shape(schema)
        nulling_this_line: Final = itertools.chain.from_iterable(
            itertools.starmap(self._clashes_nulling_this_line_at, shape.fields_by_node.items())
        )
        clash: Final = min(
            itertools.chain(self._clashes_nulling_earlier_lines(shape), nulling_this_line),
            key=_clash_order,
            default=None,
        )
        if clash is None:
            self._record(shape, lineno)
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
