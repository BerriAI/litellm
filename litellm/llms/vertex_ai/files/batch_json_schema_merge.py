import hashlib
import itertools
from collections.abc import Mapping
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
_RECENT_SCHEMAS_KEPT: Final = 16
_MAX_REMEMBERED_SCHEMAS: Final = 100_000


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


@dataclass(frozen=True, slots=True)
class _MissingSchemaClash:
    earlier_lineno: int
    nulls_this_line: bool


_MergeClash: TypeAlias = _NullClash | _KindClash | _MissingSchemaClash


def _field_kind(value: object) -> _FieldKind | None:
    if value is None:
        return None
    if isinstance(value, (str, int, float)):
        return "a single value"
    if type(value) is dict or isinstance(value, Mapping):
        return "an object"
    return "a list" if type(value) is list else "a single value"


_Position: TypeAlias = Literal["schema", "properties", "literal"]


def _child_position(key: str, kind: _FieldKind | None, position: _Position) -> _Position | None:
    if kind is None or kind == "a single value":
        return None
    if position == "literal" or kind == "a list":
        return "literal"
    if position == "properties" or key in SUBSCHEMA_KEYWORDS:
        return "schema"
    return "properties" if key == "properties" else "literal"


def _schema_shape(schema: object) -> _SchemaShape:
    fields_by_node: Final[dict[_SchemaPath, set[str]]] = {}  # mutable-ok: one pass, frozen on return, 2x faster
    fields: Final[set[_SchemaPath]] = set()  # mutable-ok: same
    null_refusing: Final[set[_SchemaPath]] = set()  # mutable-ok: same
    kinds: Final[dict[_SchemaPath, _FieldKind]] = {}  # mutable-ok: same
    mixed_kinds: Final[set[_SchemaPath]] = set()  # mutable-ok: same
    pending: Final[list[tuple[_SchemaPath, object, _Position]]] = [((), schema, "schema")]  # mutable-ok: same

    def note(field: _SchemaPath, value: object) -> _FieldKind | None:
        fields.add(field)
        kind: Final = _field_kind(value)
        if kind is not None and kinds.setdefault(field, kind) != kind:
            mixed_kinds.add(field)
        return kind

    while pending:
        path, value, position = pending.pop()
        elements = as_object_list(value)
        if elements is not None:
            element_path = (*path, _ARRAY_ELEMENT)
            element_position: _Position = "literal" if position == "literal" else "schema"
            for element in elements:
                if note(element_path, element) not in (None, "a single value"):
                    pending.append((element_path, element, element_position))
            continue
        entries = as_str_mapping(value)
        if entries is None:
            continue
        if position != "literal":
            fields_by_node.setdefault(path, set()).update(entries)
        for key, child in entries.items():
            field = (*path, key)
            kind = note(field, child)
            refusable = position == "properties" or (position == "schema" and key in KEYWORDS_VERTEX_REFUSES_AS_NULL)
            if refusable and kind != "a list":
                null_refusing.add(field)
            child_position = _child_position(key, kind, position)
            if child_position == "literal" and kind == "a list" and key in SUBSCHEMA_LIST_KEYWORDS:
                pending.append((field, child, "schema" if position == "schema" else "literal"))
            elif child_position is not None:
                pending.append((field, child, child_position))
    return _SchemaShape(
        fields_by_node=MappingProxyType({node: frozenset(keys) for node, keys in fields_by_node.items()}),
        fields=frozenset(fields),
        null_refusing_fields=frozenset(null_refusing),
        kinds=MappingProxyType({field: kind for field, kind in kinds.items() if field not in mixed_kinds}),
    )


def _shown_path(path: _SchemaPath) -> str:
    return ".".join(path).replace(f".{_ARRAY_ELEMENT}", _ARRAY_ELEMENT)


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
        case _MissingSchemaClash(nulls_this_line=nulls_this_line):
            nulled_line: Final = "this line" if nulls_this_line else "that line"
            return f"which would set the json_schema of {nulled_line} to null, and Vertex AI refuses that null"
        case _:
            assert_never(clash)


def _clash_subject(clash: _MergeClash) -> str:
    match clash:
        case _MissingSchemaClash(earlier_lineno=earlier_lineno, nulls_this_line=True):
            return (
                "it asks for JSON with no json_schema, so it cannot share a Vertex AI batch with the json_schema on "
                f"line {earlier_lineno}"
            )
        case _MissingSchemaClash(earlier_lineno=earlier_lineno, nulls_this_line=False):
            return (
                f"its json_schema cannot share a Vertex AI batch with line {earlier_lineno}, which asks for JSON "
                "with no json_schema"
            )
        case _:
            return f"its json_schema cannot share a Vertex AI batch with the json_schema on line {clash.earlier_lineno}"


def _clash_problem(clash: _MergeClash) -> str:
    return (
        f"{_clash_subject(clash)}, because Vertex AI loads every row of a batch file into one BigQuery table, "
        f"{_clash_reason(clash)}. Put rows with these json_schemas in separate batch files"
    )


def _schema_digest(source_json: str) -> bytes:
    return hashlib.blake2b(source_json.encode(), digest_size=16).digest()


def _is_column(field: _SchemaPath) -> bool:
    return field[-1] != _ARRAY_ELEMENT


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
        self._sorted_null_refusing: dict[_SchemaPath, tuple[str, ...]] = {}  # mutable-ok: same
        self._column_count = 0
        self._schemaless_lineno: int | None = None
        self._recent_recorded: tuple[Mapping[str, object], ...] = ()
        self._recorded_digests: set[bytes] = set()  # mutable-ok: one entry per distinct recorded schema
        self._refused_digests: dict[bytes, _MergeClash] = {}  # mutable-ok: one entry per distinct refused schema

    def _kind_changed(self, field: _SchemaPath, kind: _FieldKind) -> bool:
        recorded: Final = self._kinds.get(field)
        return recorded is not None and recorded.kind != kind

    def _kind_clash(self, shape: _SchemaShape) -> _MergeClash | None:
        changed: Final = itertools.compress(shape.kinds, itertools.starmap(self._kind_changed, shape.kinds.items()))
        path: Final = min(changed, default=None)
        if path is None:
            return None
        earlier: Final = self._kinds[path]
        return _KindClash(earlier.lineno, path=path, earlier_kind=earlier.kind, kind=shape.kinds[path])

    def _clash_nulling_an_earlier_line(self, shape: _SchemaShape) -> _MergeClash | None:
        new_fields: Final = (path for path in shape.null_refusing_fields if path not in self._fields)
        path: Final = min((path for path in new_fields if path[:-1] in self._node_linenos), default=None)
        return None if path is None else _NullClash(self._node_linenos[path[:-1]], nulls_this_line=False, path=path)

    def _first_key_missing_at(self, node: _SchemaPath, keys: frozenset[str]) -> _SchemaPath | None:
        earlier: Final = self._null_refusing_linenos.get(node)
        if earlier is None or earlier.keys() <= keys:
            return None
        ordered: Final = self._sorted_null_refusing.get(node) or self._sorted_null_refusing.setdefault(
            node, tuple(sorted(earlier))
        )
        return next(((*node, key) for key in ordered if key not in keys), None)

    def _clash_nulling_this_line(self, shape: _SchemaShape) -> _MergeClash | None:
        missing: Final = itertools.starmap(self._first_key_missing_at, shape.fields_by_node.items())
        path: Final = min((path for path in missing if path is not None), default=None)
        if path is None:
            return None
        return _NullClash(self._null_refusing_linenos[path[:-1]][path[-1]], nulls_this_line=True, path=path)

    def _record(self, shape: _SchemaShape, lineno: int) -> bool:
        new_fields: Final = shape.fields - self._fields
        new_columns: Final = sum(map(_is_column, new_fields))
        if self._column_count + new_columns > self._max_tracked_fields:
            return False
        self._column_count += new_columns
        self._fields.update(new_fields)
        self._node_linenos.update(dict.fromkeys(shape.fields_by_node.keys() - self._node_linenos.keys(), lineno))
        self._kinds.update(
            {field: _RecordedKind(kind, lineno) for field, kind in shape.kinds.items() if field not in self._kinds}
        )
        for field in new_fields & shape.null_refusing_fields:
            self._null_refusing_linenos.setdefault(field[:-1], {})[field[-1]] = lineno
            self._sorted_null_refusing.pop(field[:-1], None)
        return True

    def schemaless_clash(self, lineno: int) -> _MergeClash | None:
        first_schema_lineno: Final = self._node_linenos.get(())
        if first_schema_lineno is not None:
            return _MissingSchemaClash(first_schema_lineno, nulls_this_line=True)
        if self._schemaless_lineno is None:
            self._schemaless_lineno = lineno
        return None

    def _remember(self, schema: Mapping[str, object], digest: bytes, clash: _MergeClash | None) -> None:
        if len(self._recorded_digests) + len(self._refused_digests) >= _MAX_REMEMBERED_SCHEMAS:
            return
        if clash is None:
            self._recorded_digests.add(digest)
            self._recent_recorded = (*self._recent_recorded[1 - _RECENT_SCHEMAS_KEPT :], schema)
        else:
            self._refused_digests[digest] = clash

    def clash(self, schema: Mapping[str, object], source_json: str, lineno: int) -> _MergeClash | None:
        if self._schemaless_lineno is not None:
            return _MissingSchemaClash(self._schemaless_lineno, nulls_this_line=False)
        if any(schema is recorded for recorded in self._recent_recorded):
            return None
        digest: Final = _schema_digest(source_json)
        if digest in self._recorded_digests:
            return None
        refused_before: Final = self._refused_digests.get(digest)
        if refused_before is not None:
            return refused_before
        shape: Final = _schema_shape(schema)
        clash: Final = (
            self._kind_clash(shape)
            or self._clash_nulling_an_earlier_line(shape)
            or self._clash_nulling_this_line(shape)
        )
        if clash is not None or self._record(shape, lineno):
            self._remember(schema, digest, clash)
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

    def clash_problem(
        self, column_path: tuple[str, ...], schema: Mapping[str, object], source_json: str, lineno: int
    ) -> str | None:
        column: Final = self._columns.get(column_path) or self._columns.setdefault(
            column_path, _ColumnJsonSchemas(self._max_tracked_fields)
        )
        clash: Final = column.clash(schema, source_json, lineno)
        return None if clash is None else _clash_problem(clash)

    def schemaless_problem(self, column_path: tuple[str, ...], lineno: int) -> str | None:
        column: Final = self._columns.get(column_path) or self._columns.setdefault(
            column_path, _ColumnJsonSchemas(self._max_tracked_fields)
        )
        clash: Final = column.schemaless_clash(lineno)
        return None if clash is None else _clash_problem(clash)
