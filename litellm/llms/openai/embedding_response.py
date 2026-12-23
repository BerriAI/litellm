from collections.abc import Mapping, Sequence
from typing import Final, cast  # noqa: TID251  # narrows decoded JSON the isinstance checks already verified

from openai._legacy_response import LegacyAPIResponse
from openai._models import construct_type
from openai.types import CreateEmbeddingResponse

try:
    from meteorjson import loads as _loads
except ImportError:
    from json import loads as _loads

_FLOAT_ONLY: Final = frozenset({float})
_NO_VECTOR: Final[Sequence[object]] = ()


def _items(payload: object) -> Sequence[dict[str, object]] | None:  # mutable-ok: each item's vector is swapped out
    if not isinstance(payload, dict):
        return None
    items: Final = cast("Mapping[str, object]", payload).get("data")  # cast-ok: JSON objects have str keys
    if not isinstance(items, list):
        return None
    if not all(isinstance(item, dict) and isinstance(item.get("embedding"), list) for item in items):  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # decoded JSON
        return None
    return cast("Sequence[dict[str, object]]", items)  # cast-ok: every item was checked above


def _sdk_coerced(vector: object) -> object:
    if isinstance(vector, list) and _FLOAT_ONLY.issuperset(map(type, vector)):  # pyright: ignore[reportUnknownArgumentType, reportUnknownVariableType]  # decoded JSON
        return vector  # pyright: ignore[reportUnknownVariableType]  # decoded JSON
    return construct_type(type_=list[float], value=vector)


def embedding_response_dict(
    raw_response: LegacyAPIResponse[CreateEmbeddingResponse],
) -> dict[str, object] | None:  # mutable-ok: callers hand it to convert_to_model_response_object, which takes a dict
    """
    `raw_response.parse().model_dump()` without the SDK visiting every float, which costs about 3 microseconds each.

    Returns None for any body the SDK treats differently from a JSON object of float vectors, so the caller parses it.
    """
    http_response: Final = raw_response.http_response
    content_type: Final = str(http_response.headers.get("content-type", "*"))
    if not content_type.split(";", 1)[0].strip().endswith("json"):
        return None
    if getattr(getattr(raw_response, "_client", None), "_strict_response_validation", False):
        return None
    try:
        payload: Final[object] = _loads(http_response.content)
    except ValueError:
        return None
    items: Final = _items(payload)
    if items is None:
        return None
    vectors: Final = tuple(item["embedding"] for item in items)
    for item in items:
        item["embedding"] = _NO_VECTOR
    parsed: Final = construct_type(type_=CreateEmbeddingResponse, value=payload)
    if not isinstance(parsed, CreateEmbeddingResponse):
        return None
    dumped: Final = parsed.model_dump()
    dumped_items: Final = cast("Sequence[dict[str, object]]", dumped["data"])  # cast-ok: dump of a list of models
    for dumped_item, vector in zip(dumped_items, vectors, strict=True):
        dumped_item["embedding"] = _sdk_coerced(vector)
    return dumped
