import json
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Final, Protocol

from pydantic import BaseModel, TypeAdapter
from pydantic_core import to_jsonable_python
from typing_extensions import Never

from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH
from litellm.litellm_core_utils.attribute_shapes import require_attributes

UNSERIALIZABLE_OBJECT: Final = "Unserializable Object"
_SURROGATE: Final = re.compile("[\ud800-\udfff]")
_FAST_MAX_DIRECT_DEPTH: Final = 64
_EXIT_CONTAINER: Final = object()
_DIRECT_SIMPLE_SCALARS: Final[frozenset[type]] = frozenset((type(None), int, bool))
_DIRECT_CONTAINERS: Final[frozenset[type]] = frozenset((dict, list, tuple))


def _as_exact_dict(value: object) -> Mapping[object, object] | None:
    if type(value) is dict:
        return value  # pyright: ignore[reportUnknownVariableType]  # exact plain dict narrowed to read-only Mapping
    return None


def _as_exact_sequence(value: object) -> Sequence[object] | None:
    if type(value) is list or type(value) is tuple:
        return value  # pyright: ignore[reportUnknownVariableType]  # exact plain list or tuple
    return None


def _direct_container_children(container: object) -> Iterable[object] | None:
    exact_dict: Final = _as_exact_dict(container)
    if exact_dict is not None:
        for k in exact_dict:
            if type(k) is not str or "\x00" in k:
                return None
        return exact_dict.values()
    return _as_exact_sequence(container)


def _can_direct_json_dumps_iterative(data: object, max_depth: int, non_finite_as_null: bool) -> bool:
    depth_limit: Final = min(_FAST_MAX_DIRECT_DEPTH, max_depth)
    active: Final = set[int]()
    stack: Final = list[tuple[object, int]](((data, 0),))
    while stack:
        container, depth = stack.pop()
        if container is _EXIT_CONTAINER:
            active.remove(depth)
            continue
        children = _direct_container_children(container)
        if children is None:
            return False
        cid = id(container)
        next_depth = depth + 1
        entered = False
        for v in children:
            vt = type(v)
            if vt is str:
                if isinstance(v, str) and "\x00" in v:
                    return False
            elif vt in _DIRECT_SIMPLE_SCALARS:
                continue
            elif vt is float:
                if non_finite_as_null and isinstance(v, float) and not math.isfinite(v):
                    return False
            elif vt in _DIRECT_CONTAINERS:
                if not v:
                    continue
                if next_depth >= depth_limit:
                    return False
                vid = id(v)
                if vid == cid or vid in active:
                    return False
                if not entered:
                    active.add(cid)
                    stack.append((_EXIT_CONTAINER, cid))
                    entered = True
                stack.append((v, next_depth))
            else:
                return False
    return True


def _can_direct_json_dumps(data: object, max_depth: int, non_finite_as_null: bool) -> bool:
    if max_depth < 0:
        return False
    dt: Final = type(data)
    if dt is str:
        return isinstance(data, str) and "\x00" not in data
    if dt in _DIRECT_SIMPLE_SCALARS:
        return True
    if dt is float:
        return not non_finite_as_null or (isinstance(data, float) and math.isfinite(data))
    if dt in _DIRECT_CONTAINERS:
        if not data:
            return True
        if max_depth == 0:
            return False
        return _can_direct_json_dumps_iterative(data, max_depth, non_finite_as_null)
    return False


def _empty_json_literal(data: object) -> str | None:
    dt: Final = type(data)
    if dt is dict:
        return None if data else "{}"
    if dt is list or dt is tuple:
        return None if data else "[]"
    return None


class _Orderable(Protocol):
    def __lt__(self, other: Never, /) -> bool: ...


def _orderable(value: object) -> _Orderable:
    return require_attributes(value, _Orderable, "__lt__")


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
        elif isinstance(obj, set):
            members: Final = [_serialize(item, seen, depth + 1, key) for item in obj]
            present: Final = sorted(_orderable(member) for member in members if member is not None)
            set_result: Final = present + [None] * members.count(None)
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
    ensure_ascii: bool = True,
) -> str:
    """
    Serialize data to JSON text through safe_json_structure.

    With ensure_ascii=False, non-ASCII text is written as is. Surrogate code points stay
    escaped because they cannot be encoded as UTF-8.
    """
    if value_transform is None and max_depth >= 0:
        empty_literal: Final = _empty_json_literal(data)
        if empty_literal is not None:
            return empty_literal
        if _can_direct_json_dumps(data, max_depth, non_finite_as_null):
            direct_text: Final = json.dumps(data, ensure_ascii=ensure_ascii)
            return direct_text if ensure_ascii or direct_text.isascii() else escape_surrogates(direct_text)
    text: Final = json.dumps(
        safe_json_structure(data, max_depth, value_transform, non_finite_as_null=non_finite_as_null),
        default=str,
        ensure_ascii=ensure_ascii,
    )
    return text if ensure_ascii or text.isascii() else escape_surrogates(text)


def escape_surrogates(json_text: str) -> str:
    """Write surrogate code points in JSON text as \\uXXXX escapes, since they cannot be encoded as UTF-8."""
    if type(json_text) is str and json_text.isascii():
        return json_text
    return _SURROGATE.sub(_escape_code_point, json_text)


def _escape_code_point(match: re.Match[str]) -> str:
    return f"\\u{ord(match.group()):04x}"


_JSONABLE: Final = TypeAdapter(object)


def jsonable_or_str(value: object) -> object:
    try:
        return _JSONABLE.validate_python(to_jsonable_python(value, fallback=str))
    except ValueError:
        return str(value)
