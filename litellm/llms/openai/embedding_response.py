import json
import math
from collections.abc import Mapping, Sequence
from typing import Final, cast  # noqa: TID251  # narrows decoded JSON the isinstance checks already verified

from openai.types import CreateEmbeddingResponse

try:
    from meteorjson import loads as _loads
except ImportError:
    from json import loads as _loads

_FLOAT_ONLY: Final = frozenset({float})
# The fast decoder keeps ints from -(2**63) to 2**64 - 1 and rounds the rest to floats
_ROUNDED_INT_MAGNITUDE: Final = float(2**63)


def _as_float(value: object) -> object:
    if not isinstance(value, int):
        return value
    coerced: Final = float(value)
    return coerced if coerced == value else value


def _as_floats(vector: object) -> object:
    if not isinstance(vector, list) or _FLOAT_ONLY.issuperset(map(type, vector)):  # pyright: ignore[reportUnknownArgumentType, reportUnknownVariableType]  # decoded JSON
        return vector  # pyright: ignore[reportUnknownVariableType]  # decoded JSON
    return [_as_float(value) for value in vector]  # pyright: ignore[reportUnknownArgumentType, reportUnknownVariableType]  # decoded JSON


def _may_hold_a_rounded_integer(body: object) -> bool:
    pending: Final[list[object]] = [body]  # mutable-ok: a stack, since recursion overflows on a deeply nested body
    while pending:
        value: object = pending.pop()
        if isinstance(value, float) and abs(value) >= _ROUNDED_INT_MAGNITUDE:
            return True
        if isinstance(value, dict):
            pending.extend(value.values())  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]  # decoded JSON
        elif isinstance(value, list):
            pending.extend(value)  # pyright: ignore[reportUnknownArgumentType]  # decoded JSON
    return False


def _vector_may_hold_a_rounded_integer(vector: object) -> bool:
    if not isinstance(vector, list):
        return _may_hold_a_rounded_integer(vector)
    try:
        return math.hypot(*vector) >= _ROUNDED_INT_MAGNITUDE  # pyright: ignore[reportUnknownArgumentType]  # decoded JSON
    except (TypeError, OverflowError):
        return _may_hold_a_rounded_integer(vector)  # pyright: ignore[reportUnknownArgumentType]  # decoded JSON


def _body_and_vectors(content: bytes, payload: object) -> tuple[Mapping[str, object], Mapping[int, object]]:
    if not isinstance(payload, dict):
        raise TypeError(f"Unexpected embedding response: {content[:500]!r}")
    body: Final = cast("Mapping[str, object]", payload)  # cast-ok: JSON objects have str keys
    data: Final = body.get("data")
    items: Final = cast("Sequence[object]", data) if isinstance(data, list) else ()  # cast-ok: narrowed by isinstance
    return body, {
        index: cast("dict[str, object]", item).pop("embedding")  # cast-ok: JSON objects have str keys
        for index, item in enumerate(items)
        if isinstance(item, dict) and "embedding" in item
    }


def _stdlib_body_and_vectors(content: bytes) -> tuple[Mapping[str, object], Mapping[int, object]]:
    payload: Final[object] = json.loads(content)
    return _body_and_vectors(content, payload)


def _decoded_body_and_vectors(content: bytes) -> tuple[Mapping[str, object], Mapping[int, object]]:
    """
    The body as the SDK's stdlib decoder reads it. The fast decoder rejects NaN, Infinity, a byte order mark, UTF-16,
    UTF-32 and deep nesting, and rounds an integer wider than 64 bits to a float, so the stdlib decodes those bodies.
    """
    try:
        payload: Final[object] = _loads(content)
    except ValueError:
        return _stdlib_body_and_vectors(content)
    body, vectors = _body_and_vectors(content, payload)
    if _may_hold_a_rounded_integer(body) or any(map(_vector_may_hold_a_rounded_integer, vectors.values())):
        return _stdlib_body_and_vectors(content)
    return body, vectors


def embedding_response_dict(
    content: bytes,
) -> dict[str, object]:  # mutable-ok: callers hand it to convert_to_model_response_object, which takes a dict
    """
    The dict the OpenAI SDK's parsed embedding response dumps to, built without the SDK visiting every float,
    which costs about 3 microseconds each.

    Raises JSONDecodeError when the body is not JSON and TypeError when it is not a JSON object.
    """
    body, vectors = _decoded_body_and_vectors(content)
    dumped: Final = CreateEmbeddingResponse.model_construct(**body).model_dump()  # pyright: ignore[reportArgumentType]  # the keys are the upstream body's, not model_construct's own parameters
    dumped_items: Final = cast("Sequence[dict[str, object]]", dumped["data"])  # cast-ok: dump of a list of models
    for index, vector in vectors.items():
        dumped_items[index]["embedding"] = _as_floats(vector)
    return dumped
