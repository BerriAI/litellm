from collections.abc import Mapping, Sequence
from typing import Final, cast  # noqa: TID251  # narrows decoded JSON the isinstance checks already verified

from openai.types import CreateEmbeddingResponse

try:
    from meteorjson import loads as _loads
except ImportError:
    from json import loads as _loads

_FLOAT_ONLY: Final = frozenset({float})
_NO_VECTOR: Final[Sequence[object]] = ()


def _as_floats(vector: object) -> object:
    if not isinstance(vector, list) or _FLOAT_ONLY.issuperset(map(type, vector)):  # pyright: ignore[reportUnknownArgumentType, reportUnknownVariableType]  # decoded JSON
        return vector  # pyright: ignore[reportUnknownVariableType]  # decoded JSON
    return [float(value) if isinstance(value, int) else value for value in vector]  # pyright: ignore[reportUnknownVariableType]  # decoded JSON


def embedding_response_dict(
    content: bytes,
) -> dict[str, object]:  # mutable-ok: callers hand it to convert_to_model_response_object, which takes a dict
    """
    The dict the OpenAI SDK's parsed embedding response dumps to, built without the SDK visiting every float,
    which costs about 3 microseconds each.

    Raises JSONDecodeError when the body is not JSON and TypeError when it is not a JSON object.
    """
    payload: Final[object] = _loads(content)
    if not isinstance(payload, dict):
        raise TypeError(f"Unexpected embedding response: {content[:500]!r}")
    body: Final = cast("Mapping[str, object]", payload)  # cast-ok: JSON objects have str keys
    data: Final = body.get("data")
    items: Final = cast("Sequence[object]", data) if isinstance(data, list) else ()  # cast-ok: narrowed by isinstance
    vectors: Final = {
        index: cast("dict[str, object]", item).pop("embedding")  # cast-ok: JSON objects have str keys
        for index, item in enumerate(items)
        if isinstance(item, dict) and "embedding" in item
    }
    dumped: Final = CreateEmbeddingResponse.model_construct(**body).model_dump()  # pyright: ignore[reportArgumentType]  # the keys are the upstream body's, not model_construct's own parameters
    dumped_items: Final = cast("Sequence[dict[str, object]]", dumped["data"])  # cast-ok: dump of a list of models
    for index, vector in vectors.items():
        dumped_items[index]["embedding"] = _as_floats(vector)
    return dumped
