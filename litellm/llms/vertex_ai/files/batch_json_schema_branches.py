import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import accumulate, chain, pairwise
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
        "properties": _OBJECT,
        "additionalProperties": _OBJECT,
        "minProperties": _OBJECT,
        "maxProperties": _OBJECT,
    }
)
_ANNOTATION_KEYWORDS: Final = frozenset({"title", "description"})
_KEYWORDS_VERTEX_REFUSES_AS_NULL: Final = frozenset({"type", *_ANNOTATION_KEYWORDS, *_TYPES_EACH_KEYWORD_APPLIES_TO})
_SUBSCHEMA_KEYWORDS: Final = frozenset({"items", "additionalProperties"})
_SUBSCHEMA_LIST_KEYWORDS: Final = frozenset({"anyOf", "oneOf", "allOf", "prefixItems"})
_MISSING: Final = object()


@dataclass(frozen=True, slots=True)
class _Entries:
    path: _SchemaPath
    entries: tuple[Mapping[str, object], ...]
    owners: tuple[Mapping[str, object], ...]
    names_properties: bool


def _unloadable(path: _SchemaPath, reason: str) -> ValueError:
    return ValueError(f"json_schema schemas under {'.'.join(path)} cannot go in a Vertex AI batch, because {reason}")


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
    if keyword in _ANNOTATION_KEYWORDS:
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
        key: _filler_skeleton(child, names_properties=key == "properties")
        for key, child in entries.items()
        if key in _KEYWORDS_VERTEX_REFUSES_AS_NULL and _json_kind(child) in ("object", "scalar")
    }


def _shown_key(group: _Entries, key: str) -> str:
    return f"properties.{key}" if group.names_properties else key


def _filler(group: _Entries, key: str, value: object) -> object:
    if _json_kind(value) not in ("object", "scalar"):
        return _MISSING
    if group.names_properties:
        return _filler_skeleton(value, names_properties=False)
    if key not in _KEYWORDS_VERTEX_REFUSES_AS_NULL:
        return _MISSING
    return _filler_skeleton(value, names_properties=key == "properties")


def _filled(group: _Entries, index: int, key: str, filler: object) -> object:
    if filler is _MISSING:
        return _MISSING
    if _takes_a_filler(group.owners[index], "properties" if group.names_properties else key):
        return filler
    shown: Final = _shown_key(group, key)
    raise _unloadable(
        group.path,
        f"only some of them set {shown}. BigQuery sets {shown} to null in the others, and Vertex AI refuses that "
        f"null. Give each of them the same {shown}",
    )


def _aligned_values(
    group: _Entries, key: str, present: tuple[object, ...], owners: tuple[Mapping[str, object], ...]
) -> tuple[object, ...]:
    if group.names_properties:
        return _aligned_schemas(present, (*group.path, "properties", key))
    if key in _SUBSCHEMA_KEYWORDS:
        return _aligned_schemas(present, (*group.path, key))
    if key == "properties":
        return _aligned_entries(present, owners, group.path, names_properties=True)
    if key in _SUBSCHEMA_LIST_KEYWORDS:
        return _aligned_schema_lists(present, (*group.path, key))
    return present


def _aligned_column(group: _Entries, key: str) -> tuple[object, ...]:
    values: Final = tuple(entry.get(key, _MISSING) for entry in group.entries)
    present_at: Final = tuple(index for index, value in enumerate(values) if value is not _MISSING)
    present: Final = tuple(values[index] for index in present_at)
    if len(_json_kinds(present)) > 1:
        raise _unloadable(
            group.path,
            f"they set {_shown_key(group, key)} to different kinds of JSON value, which one BigQuery column cannot hold",
        )
    owners: Final = tuple(group.owners[index] for index in present_at)
    aligned: Final = MappingProxyType(dict(zip(present_at, _aligned_values(group, key, present, owners))))
    filler: Final = _filler(group, key, aligned[present_at[0]])
    return tuple(
        aligned[index] if index in aligned else _filled(group, index, key, filler) for index in range(len(values))
    )


def _aligned_entries(
    entries: Sequence[object], owners: Sequence[Mapping[str, object]], path: _SchemaPath, names_properties: bool
) -> tuple[object, ...]:
    mappings: Final = tuple(entry for entry in map(as_str_mapping, entries) if entry is not None)
    if len(mappings) < len(entries):
        return tuple(entries)
    group: Final = _Entries(path=path, entries=mappings, owners=tuple(owners), names_properties=names_properties)
    keys: Final = tuple(dict.fromkeys(chain.from_iterable(mappings)))
    columns: Final = tuple(_aligned_column(group, key) for key in keys)
    return tuple(
        {key: column[index] for key, column in zip(keys, columns) if column[index] is not _MISSING}
        for index in range(len(mappings))
    )


def _aligned_schemas(schemas: Sequence[object], path: _SchemaPath) -> tuple[object, ...]:
    if len(_json_kinds(schemas)) > 1:
        raise _unloadable(path, "some of them are objects and others are not, which one BigQuery column cannot hold")
    owners: Final = tuple(owner for owner in map(as_str_mapping, schemas) if owner is not None)
    return _aligned_entries(schemas, owners, path, names_properties=False)


def _aligned_schema_lists(lists: Sequence[object], path: _SchemaPath) -> tuple[object, ...]:
    elements: Final = tuple(element for element in map(as_object_list, lists) if element is not None)
    if len(elements) < len(lists):
        return tuple(lists)
    aligned: Final = _aligned_schemas(tuple(chain.from_iterable(elements)), path)
    bounds: Final = pairwise(accumulate((len(element) for element in elements), initial=0))
    return tuple(list(aligned[start:end]) for start, end in bounds)


def _schema_json_bytes(value: object, depth: int = 0) -> Iterator[int]:
    if depth > DEFAULT_MAX_RECURSE_DEPTH:
        raise ValueError(
            f"json_schema nests deeper than {DEFAULT_MAX_RECURSE_DEPTH} levels, so it cannot go in a Vertex AI batch"
        )
    entries: Final = as_str_mapping(value)
    elements: Final = as_object_list(value)
    if entries is not None:
        yield 2
        for key, child in entries.items():
            yield len(key) + 4
            yield from _schema_json_bytes(child, depth + 1)
    elif elements is not None:
        yield 2
        for child in elements:
            yield 1
            yield from _schema_json_bytes(child, depth + 1)
    else:
        yield len(value) + 2 if isinstance(value, str) else len(json.dumps(value))


def json_schema_with_branch_keys_aligned(json_schema: Mapping[str, object]) -> Mapping[str, object]:
    limit: Final = sum(_schema_json_bytes(json_schema)) + DEFS_MAX_INLINED_BYTES
    (aligned,) = _aligned_schemas((json_schema,), ())
    if any(size > limit for size in accumulate(_schema_json_bytes(aligned))):
        raise ValueError(
            f"json_schema grows by more than {DEFS_MAX_INLINED_BYTES:,} bytes once its anyOf, oneOf, allOf, and "
            "prefixItems schemas carry the keys BigQuery needs, so it cannot go in a Vertex AI batch"
        )
    return _JSON_OBJECT.validate_python(aligned)
