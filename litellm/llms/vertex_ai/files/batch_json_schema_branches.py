import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate, chain, groupby, pairwise, repeat
from types import MappingProxyType
from typing import Final, TypeAlias

from pydantic import TypeAdapter

from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.litellm_core_utils.prompt_templates.common_utils import DEFS_MAX_INLINED_BYTES

_SchemaPath: TypeAlias = tuple[str, ...]

_JSON_OBJECT: Final = TypeAdapter(dict[str, object])
_STRING: Final = frozenset({"string"})
_NUMBER: Final = frozenset({"number", "integer"})
_ARRAY: Final = frozenset({"array"})
_OBJECT: Final = frozenset({"object"})
_TYPES_EACH_KEYWORD_APPLIES_TO: Final = MappingProxyType(
    {
        "format": _STRING,
        "pattern": _STRING,
        "minLength": _STRING,
        "maxLength": _STRING,
        "minimum": _NUMBER,
        "maximum": _NUMBER,
        "exclusiveMinimum": _NUMBER,
        "exclusiveMaximum": _NUMBER,
        "multipleOf": _NUMBER,
        "items": _ARRAY,
        "minItems": _ARRAY,
        "maxItems": _ARRAY,
        "uniqueItems": _ARRAY,
        "minContains": _ARRAY,
        "maxContains": _ARRAY,
        "properties": _OBJECT,
        "additionalProperties": _OBJECT,
        "minProperties": _OBJECT,
        "maxProperties": _OBJECT,
    }
)
_NEUTRAL_FILLERS: Final = MappingProxyType({"title": "", "description": "", "readOnly": False, "nullable": False})
_NO_OP_VALUES: Final = MappingProxyType(
    {"format": "", "pattern": "", "minLength": 0, "minItems": 0, "uniqueItems": False}
)
_KEYWORDS_VERTEX_REFUSES_AS_NULL: Final = frozenset({"type", *_NEUTRAL_FILLERS, *_TYPES_EACH_KEYWORD_APPLIES_TO})
_SUBSCHEMA_KEYWORDS: Final = frozenset({"items", "additionalProperties"})
_SUBSCHEMA_LIST_KEYWORDS: Final = frozenset({"anyOf", "oneOf", "allOf", "prefixItems"})
_MISSING: Final = object()
_CACHED_SCHEMA_MAX_CHARS: Final = 65_536


@dataclass(frozen=True, slots=True)
class UnloadableJsonSchema:
    reason: str


_NESTS_TOO_DEEP: Final = UnloadableJsonSchema(
    f"json_schema nests deeper than {DEFAULT_MAX_RECURSE_DEPTH} levels, so it cannot go in a Vertex AI batch"
)
_GROWS_PAST_BUDGET: Final = UnloadableJsonSchema(
    f"json_schema grows by more than {DEFS_MAX_INLINED_BYTES:,} bytes once its anyOf, oneOf, allOf, and "
    "prefixItems schemas carry the keys BigQuery needs, so it cannot go in a Vertex AI batch"
)


class _GrowthBudget:
    __slots__ = ("_bytes_left",)

    def __init__(self, bytes_left: int) -> None:
        self._bytes_left: int = bytes_left

    def spend(self, size: int) -> bool:
        self._bytes_left -= size
        return self._bytes_left >= 0


@dataclass(frozen=True, slots=True)
class _Entries:
    path: _SchemaPath
    entries: tuple[Mapping[str, object], ...]
    owners: tuple[Mapping[str, object], ...]
    names_properties: bool
    budget: _GrowthBudget


@dataclass(frozen=True, slots=True)
class _Column:
    key: str
    aligned_at: Mapping[int, object]
    filler: object


def _unloadable(path: _SchemaPath, reason: str) -> UnloadableJsonSchema:
    return UnloadableJsonSchema(
        f"json_schema schemas under {'.'.join(path)} cannot go in a Vertex AI batch, because {reason}"
    )


def _json_kind(value: object) -> str | None:
    if value is None:
        return None
    if as_str_mapping(value) is not None:
        return "object"
    return "array" if as_object_list(value) is not None else "scalar"


def _json_kinds(values: Iterable[object]) -> frozenset[str]:
    return frozenset(kind for kind in map(_json_kind, values) if kind is not None)


def _declared_types(schema: Mapping[str, object]) -> frozenset[str] | None:
    declared: Final = schema.get("type")
    if isinstance(declared, str):
        return frozenset({declared})
    names: Final = as_object_list(declared)
    return None if names is None else frozenset(name for name in names if isinstance(name, str))


def _takes_a_filler(schema: Mapping[str, object], keyword: str) -> bool:
    if keyword in _NEUTRAL_FILLERS:
        return True
    applies_to: Final = _TYPES_EACH_KEYWORD_APPLIES_TO.get(keyword)
    declared: Final = _declared_types(schema)
    return applies_to is not None and declared is not None and not (applies_to & declared)


def _filler_skeleton(value: object, names_properties: bool) -> object:
    entries: Final = as_str_mapping(value)
    if entries is None:
        return value
    if names_properties:
        return {name: _filler_skeleton(child, names_properties=False) for name, child in entries.items()}
    return {
        key: _keyword_filler(key, child)
        for key, child in entries.items()
        if key in _KEYWORDS_VERTEX_REFUSES_AS_NULL and _json_kind(child) in ("object", "scalar")
    }


def _keyword_filler(key: str, value: object) -> object:
    neutral: Final = _NEUTRAL_FILLERS.get(key)
    if neutral is not None and type(neutral) is type(value):
        return neutral
    return _filler_skeleton(value, names_properties=key == "properties")


def _entry_json_bytes(key: str, value: object) -> int:
    return len(json.dumps(key)) + 4 + _schema_json_bytes(value)


def _schema_json_bytes(value: object) -> int:
    entries: Final = as_str_mapping(value)
    if entries is not None:
        return 2 + sum(_entry_json_bytes(key, child) for key, child in entries.items())
    elements: Final = as_object_list(value)
    if elements is not None:
        return 2 + sum(2 + _schema_json_bytes(child) for child in elements)
    return len(json.dumps(value))


def _holds_schema_lists(value: object, levels: int) -> bool:
    if levels < 0:
        return True
    entries: Final = as_str_mapping(value)
    if entries is not None:
        return any(
            key in _SUBSCHEMA_LIST_KEYWORDS or _holds_schema_lists(child, levels - 1) for key, child in entries.items()
        )
    elements: Final = as_object_list(value)
    return elements is not None and any(_holds_schema_lists(child, levels - 1) for child in elements)


def _nests_deeper_than(value: object, levels: int) -> bool:
    if levels < 0:
        return True
    entries: Final = as_str_mapping(value)
    children: Final = entries.values() if entries is not None else as_object_list(value) or ()
    return any(_nests_deeper_than(child, levels - 1) for child in children)


def _shown_key(group: _Entries, key: str) -> str:
    return f"properties.{key}" if group.names_properties else key


def _filler(group: _Entries, key: str, value: object) -> object:
    if _json_kind(value) not in ("object", "scalar"):
        return _MISSING
    if group.names_properties:
        return _filler_skeleton(value, names_properties=False)
    if key not in _KEYWORDS_VERTEX_REFUSES_AS_NULL:
        return _MISSING
    return _keyword_filler(key, value)


def _keys_with_the_entries_setting_them(
    entries: tuple[Mapping[str, object], ...],
) -> Iterator[tuple[str, tuple[int, ...]]]:
    first_seen: Final = MappingProxyType(
        {key: order for order, key in enumerate(dict.fromkeys(chain.from_iterable(entries)))}
    )
    settings: Final = sorted(
        chain.from_iterable(zip(entry, repeat(index)) for index, entry in enumerate(entries)),
        key=lambda setting: first_seen[setting[0]],
    )
    return (
        (key, tuple(index for _, index in same_key))
        for key, same_key in groupby(settings, key=lambda setting: setting[0])
    )


def _aligned_values(
    group: _Entries, key: str, present: tuple[object, ...], owners: tuple[Mapping[str, object], ...]
) -> tuple[object, ...] | UnloadableJsonSchema:
    if group.names_properties:
        return _aligned_schemas(present, (*group.path, "properties", key), group.budget)
    if key in _SUBSCHEMA_KEYWORDS:
        return _aligned_schemas(present, (*group.path, key), group.budget)
    if key == "properties":
        return _aligned_entries(present, owners, group.path, names_properties=True, budget=group.budget)
    if key in _SUBSCHEMA_LIST_KEYWORDS:
        return _aligned_schema_lists(present, (*group.path, key), group.budget)
    return present


def _missing_entries_filler(
    group: _Entries, key: str, aligned_at: Mapping[int, object], first_aligned: object
) -> object | UnloadableJsonSchema:
    filler: Final = _filler(group, key, first_aligned)
    if filler is _MISSING:
        return _MISSING
    filled_keyword: Final = "properties" if group.names_properties else key
    missing_owners: Final = (owner for index, owner in enumerate(group.owners) if index not in aligned_at)
    if all(_takes_a_filler(owner, filled_keyword) for owner in missing_owners):
        return filler
    if not group.names_properties and key in _NO_OP_VALUES:
        return _NO_OP_VALUES[key]
    shown: Final = _shown_key(group, key)
    return _unloadable(
        group.path,
        f"only some of them set {shown}, and Vertex AI refuses the null that BigQuery puts in the others",
    )


def _column(
    group: _Entries, key: str, aligned_at: Mapping[int, object], first_aligned: object
) -> _Column | UnloadableJsonSchema:
    missing: Final = len(group.entries) - len(aligned_at)
    filler: Final = _MISSING if missing == 0 else _missing_entries_filler(group, key, aligned_at, first_aligned)
    if isinstance(filler, UnloadableJsonSchema):
        return filler
    if filler is not _MISSING and not group.budget.spend(missing * _entry_json_bytes(key, filler)):
        return _GROWS_PAST_BUDGET
    return _Column(key=key, aligned_at=aligned_at, filler=filler)


def _aligned_column(group: _Entries, key: str, present_at: tuple[int, ...]) -> _Column | UnloadableJsonSchema:
    present: Final = tuple(group.entries[index][key] for index in present_at)
    if len(_json_kinds(present)) > 1:
        return _unloadable(
            group.path,
            f"they set {_shown_key(group, key)} to different kinds of JSON value, which one BigQuery column cannot hold",
        )
    aligned: Final = _aligned_values(group, key, present, tuple(group.owners[index] for index in present_at))
    if isinstance(aligned, UnloadableJsonSchema):
        return aligned
    return _column(group, key, MappingProxyType(dict(zip(present_at, aligned))), aligned[0])


def _aligned_entry(
    entry: Mapping[str, object], index: int, columns: Mapping[str, _Column], filling: tuple[_Column, ...]
) -> Mapping[str, object]:
    return {
        **{key: columns[key].aligned_at[index] for key in entry},
        **{column.key: column.filler for column in filling if index not in column.aligned_at},
    }


def _aligned_entries(
    entries: Sequence[object],
    owners: Sequence[Mapping[str, object]],
    path: _SchemaPath,
    names_properties: bool,
    budget: _GrowthBudget,
) -> tuple[object, ...] | UnloadableJsonSchema:
    mappings: Final = tuple(entry for entry in map(as_str_mapping, entries) if entry is not None)
    if len(mappings) < len(entries):
        return tuple(entries)
    group: Final = _Entries(
        path=path, entries=mappings, owners=tuple(owners), names_properties=names_properties, budget=budget
    )
    results: Final = tuple(
        _aligned_column(group, key, present_at) for key, present_at in _keys_with_the_entries_setting_them(mappings)
    )
    failure: Final = next((result for result in results if isinstance(result, UnloadableJsonSchema)), None)
    if failure is not None:
        return failure
    columns: Final = tuple(result for result in results if isinstance(result, _Column))
    by_key: Final = MappingProxyType({column.key: column for column in columns})
    filling: Final = tuple(column for column in columns if column.filler is not _MISSING)
    return tuple(_aligned_entry(mapping, index, by_key, filling) for index, mapping in enumerate(mappings))


def _aligned_schemas(
    schemas: Sequence[object], path: _SchemaPath, budget: _GrowthBudget
) -> tuple[object, ...] | UnloadableJsonSchema:
    if len(schemas) == 1 and not _holds_schema_lists(schemas[0], DEFAULT_MAX_RECURSE_DEPTH):
        return tuple(schemas)
    if len(_json_kinds(schemas)) > 1:
        return _unloadable(path, "some of them are objects and others are not, which one BigQuery column cannot hold")
    owners: Final = tuple(owner for owner in map(as_str_mapping, schemas) if owner is not None)
    return _aligned_entries(schemas, owners, path, names_properties=False, budget=budget)


def _aligned_schema_lists(
    lists: Sequence[object], path: _SchemaPath, budget: _GrowthBudget
) -> tuple[object, ...] | UnloadableJsonSchema:
    elements: Final = tuple(element for element in map(as_object_list, lists) if element is not None)
    if len(elements) < len(lists):
        return tuple(lists)
    aligned: Final = _aligned_schemas(tuple(chain.from_iterable(elements)), path, budget)
    if isinstance(aligned, UnloadableJsonSchema):
        return aligned
    bounds: Final = pairwise(accumulate((len(element) for element in elements), initial=0))
    return tuple(list(aligned[start:end]) for start, end in bounds)


def _aligned_schema_json(schema_json: str) -> str | UnloadableJsonSchema:
    json_schema: Final = _JSON_OBJECT.validate_json(schema_json)
    if _nests_deeper_than(json_schema, DEFAULT_MAX_RECURSE_DEPTH):
        return _NESTS_TOO_DEEP
    aligned: Final = _aligned_schemas((json_schema,), (), _GrowthBudget(DEFS_MAX_INLINED_BYTES))
    if isinstance(aligned, UnloadableJsonSchema):
        return aligned
    return json.dumps(aligned[0])


@lru_cache(maxsize=8)
def _cached_aligned_schema_json(schema_json: str) -> str | UnloadableJsonSchema | None:
    aligned: Final = _aligned_schema_json(schema_json)
    return None if isinstance(aligned, str) and len(aligned) > _CACHED_SCHEMA_MAX_CHARS else aligned


def _reused_aligned_schema_json(schema_json: str) -> str | UnloadableJsonSchema:
    cached: Final = _cached_aligned_schema_json(schema_json) if len(schema_json) <= _CACHED_SCHEMA_MAX_CHARS else None
    return _aligned_schema_json(schema_json) if cached is None else cached


def json_schema_with_branch_keys_aligned(
    json_schema: Mapping[str, object],
) -> Mapping[str, object] | UnloadableJsonSchema:
    if not _holds_schema_lists(json_schema, DEFAULT_MAX_RECURSE_DEPTH):
        return json_schema
    aligned: Final = _reused_aligned_schema_json(json.dumps(json_schema))
    if isinstance(aligned, UnloadableJsonSchema):
        return aligned
    return _JSON_OBJECT.validate_json(aligned)
