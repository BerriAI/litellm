import json
import math
from collections.abc import Callable, Sequence
from typing import Final, Protocol

from pydantic import BaseModel, TypeAdapter
from pydantic_core import to_jsonable_python
from typing_extensions import Never

from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH
from litellm.litellm_core_utils.attribute_shapes import require_attributes

UNSERIALIZABLE_OBJECT: Final = "Unserializable Object"


class _Orderable(Protocol):
    def __lt__(self, other: Never, /) -> bool: ...


def _orderable(value: object) -> _Orderable:
    return require_attributes(value, _Orderable, "__lt__")


def _sorted_set_members(members: Sequence[object]) -> list[object]:
    present: Final = tuple(member for member in members if member is not None)
    try:
        ordered: Final = sorted(_orderable(member) for member in present)
    except (AttributeError, TypeError):
        return sorted(present, key=lambda member: (type(member).__name__, repr(member))) + [None] * (
            len(members) - len(present)
        )
    return [*ordered, *([None] * (len(members) - len(present)))]


def strip_null_bytes(value: str) -> str:
    """Strip NUL bytes, which PostgreSQL text/jsonb columns reject (error 22P05)."""
    return value.replace("\x00", "")


def _finite_or_none(value: float | None) -> float | None:
    return None if isinstance(value, float) and not math.isfinite(value) else value


def _bounded(value: float | None, integer_limit: int | None) -> float | None:
    if integer_limit is None or isinstance(value, bool) or not isinstance(value, int):
        return value
    return max(-integer_limit, min(integer_limit, value))


def safe_json_structure(
    data: object,
    max_depth: int = DEFAULT_MAX_RECURSE_DEPTH,
    value_transform: Callable[[str | None, str], str] | None = None,
    key: str | None = None,
    *,
    non_finite_as_null: bool = False,
    integer_limit: int | None = None,
) -> object:
    """
    Rebuild data out of JSON-native pieces while detecting circular references.
    If a circular reference is detected then a marker string is returned.
    NUL bytes are stripped from strings to prevent PostgreSQL 22P05 errors. With
    non_finite_as_null, NaN and infinite floats become null, since jsonb rejects them.
    With integer_limit, integers are clamped to that magnitude.

    value_transform, when given, is applied to every string leaf (and to the
    str() fallback for non-serializable objects) with the mapping key the leaf
    was reached under, so callers can rewrite values without touching structure.
    key is the mapping key data itself was reached under, when the caller has one.
    """

    def _transform(key: str | None, value: str) -> str:
        return value if value_transform is None else value_transform(key, value)

    def _serialize(obj: object, seen: set[int], depth: int, key: str | None = None) -> object:
        # Check for maximum depth.
        if depth > max_depth:
            return "MaxDepthExceeded"
        # Base-case: if it is a primitive, simply return it.
        if isinstance(obj, str):
            cleaned = obj.replace("\x00", "") if "\x00" in obj else obj
            return _transform(key, cleaned)
        if isinstance(obj, (int, float, bool, type(None))):
            bounded: Final = _bounded(obj, integer_limit)
            return _finite_or_none(bounded) if non_finite_as_null else bounded
        # Check for circular reference.
        if id(obj) in seen:
            return "CircularReference Detected"
        seen.add(id(obj))
        if isinstance(obj, dict):
            mapping_result: Final = {
                (clean_k := k.replace("\x00", "") if "\x00" in k else k): _serialize(v, seen, depth + 1, clean_k)
                for k, v in obj.items()
                if isinstance(k, str)
            }
            seen.remove(id(obj))
            return mapping_result
        elif isinstance(obj, list):
            list_result: Final = [_serialize(item, seen, depth + 1, key) for item in obj]
            seen.remove(id(obj))
            return list_result
        elif isinstance(obj, tuple):
            tuple_result: Final = tuple(_serialize(item, seen, depth + 1, key) for item in obj)
            seen.remove(id(obj))
            return tuple_result
        elif isinstance(obj, (set, frozenset)):
            members: Final = [_serialize(item, seen, depth + 1, key) for item in obj]
            set_result: Final = _sorted_set_members(members)
            seen.remove(id(obj))
            return set_result
        elif isinstance(obj, BaseModel):
            dumped: Final = obj.model_dump()
            model_result: Final = _serialize(dumped, seen, depth + 1, key)
            seen.remove(id(obj))
            return model_result
        else:
            # Fall back to string conversion for non-serializable objects.
            try:
                return _transform(key, strip_null_bytes(str(obj)))
            except Exception:
                return UNSERIALIZABLE_OBJECT

    return _serialize(data, set(), 0, key)


def safe_dumps(
    data: object,
    max_depth: int = DEFAULT_MAX_RECURSE_DEPTH,
    value_transform: Callable[[str | None, str], str] | None = None,
    *,
    non_finite_as_null: bool = False,
) -> str:
    """Serialize data to JSON text through safe_json_structure."""
    return json.dumps(
        safe_json_structure(data, max_depth, value_transform, non_finite_as_null=non_finite_as_null), default=str
    )


_JSONABLE: Final = TypeAdapter(object)


def jsonable_or_str(value: object) -> object:
    try:
        return _JSONABLE.validate_python(to_jsonable_python(value, fallback=str))
    except ValueError:
        return str(value)
