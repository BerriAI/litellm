"""Typed view of `StandardLoggingPayload["response"]`.

The payload keeps the flat value callbacks and log sinks already read. `parse_logged_response` lifts the keys
litellm knows into typed attributes and leaves every other key in `extra`, and `logged_response_to_wire` splats
them back into the flat value.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Final, Literal, TypeAlias

from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping

_EMPTY: Final[Mapping[str, object]] = MappingProxyType({})


def _empty() -> Mapping[str, object]:
    return _EMPTY


@dataclass(frozen=True, slots=True)
class LoggedChoice:
    message: Mapping[str, object] | None = None
    finish_reason: str | None = None
    extra: Mapping[str, object] = field(default_factory=_empty)


@dataclass(frozen=True, slots=True)
class LoggedChatResponse:
    choices: tuple[LoggedChoice, ...]
    id: str | None = None
    model: str | None = None
    service_tier: str | None = None
    usage: Mapping[str, object] | None = None
    extra: Mapping[str, object] = field(default_factory=_empty)
    kind: Literal["chat"] = "chat"


@dataclass(frozen=True, slots=True)
class LoggedEmbedding:
    embedding: Sequence[object] | str
    index: int | None = None
    extra: Mapping[str, object] = field(default_factory=_empty)


@dataclass(frozen=True, slots=True)
class LoggedEmbeddingResponse:
    data: tuple[LoggedEmbedding, ...]
    model: str | None = None
    usage: Mapping[str, object] | None = None
    extra: Mapping[str, object] = field(default_factory=_empty)
    kind: Literal["embedding"] = "embedding"


@dataclass(frozen=True, slots=True)
class LoggedImage:
    url: str | None = None
    b64_json: str | None = None
    revised_prompt: str | None = None
    extra: Mapping[str, object] = field(default_factory=_empty)


@dataclass(frozen=True, slots=True)
class LoggedImageResponse:
    data: tuple[LoggedImage, ...]
    created: int | None = None
    usage: Mapping[str, object] | None = None
    extra: Mapping[str, object] = field(default_factory=_empty)
    kind: Literal["image"] = "image"


@dataclass(frozen=True, slots=True)
class LoggedRerankResult:
    index: int | None = None
    relevance_score: float | None = None
    extra: Mapping[str, object] = field(default_factory=_empty)


@dataclass(frozen=True, slots=True)
class LoggedRerankResponse:
    results: tuple[LoggedRerankResult, ...]
    id: str | None = None
    meta: Mapping[str, object] | None = None
    extra: Mapping[str, object] = field(default_factory=_empty)
    kind: Literal["rerank"] = "rerank"


@dataclass(frozen=True, slots=True)
class LoggedTextResponse:
    text: str
    kind: Literal["text"] = "text"


@dataclass(frozen=True, slots=True)
class LoggedItemsResponse:
    items: tuple[object, ...]
    kind: Literal["items"] = "items"


@dataclass(frozen=True, slots=True)
class LoggedOtherResponse:
    extra: Mapping[str, object]
    kind: Literal["other"] = "other"


LoggedResponse: TypeAlias = (
    LoggedChatResponse
    | LoggedEmbeddingResponse
    | LoggedImageResponse
    | LoggedRerankResponse
    | LoggedTextResponse
    | LoggedItemsResponse
    | LoggedOtherResponse
)

_CHOICE_KEYS: Final[Mapping[str, type | tuple[type, ...]]] = MappingProxyType(
    {"message": Mapping, "finish_reason": str}
)
_CHAT_KEYS: Final[Mapping[str, type | tuple[type, ...]]] = MappingProxyType(
    {"choices": list, "id": str, "model": str, "service_tier": str, "usage": Mapping}
)
_EMBEDDING_ROW_KEYS: Final[Mapping[str, type | tuple[type, ...]]] = MappingProxyType(
    {"embedding": (list, str), "index": int}
)
_EMBEDDING_KEYS: Final[Mapping[str, type | tuple[type, ...]]] = MappingProxyType(
    {"data": list, "model": str, "usage": Mapping}
)
_IMAGE_ROW_KEYS: Final[Mapping[str, type | tuple[type, ...]]] = MappingProxyType(
    {"url": str, "b64_json": str, "revised_prompt": str}
)
_IMAGE_KEYS: Final[Mapping[str, type | tuple[type, ...]]] = MappingProxyType(
    {"data": list, "created": int, "usage": Mapping}
)
_RERANK_ROW_KEYS: Final[Mapping[str, type | tuple[type, ...]]] = MappingProxyType(
    {"index": int, "relevance_score": (int, float)}
)
_RERANK_KEYS: Final[Mapping[str, type | tuple[type, ...]]] = MappingProxyType(
    {"results": list, "id": str, "meta": Mapping}
)


def _str_or_none(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _int_or_none(value: object) -> int | None:
    return value if isinstance(value, int) else None


def _float_or_none(value: object) -> float | None:
    return value if isinstance(value, (int, float)) else None


def _rows(value: object) -> tuple[Mapping[str, object], ...] | None:
    """The rows of a list whose every entry is a mapping; an empty or mixed list has no typed rows."""
    raw: Final = as_object_list(value)
    rows: Final = tuple(as_str_mapping(row) for row in raw or ())
    typed: Final = tuple(row for row in rows if row is not None)
    return typed if typed and len(typed) == len(rows) else None


def _without(source: Mapping[str, object], lifted: Mapping[str, object]) -> Mapping[str, object]:
    return MappingProxyType({key: value for key, value in source.items() if key not in lifted})


def _lifted(source: Mapping[str, object], known: Mapping[str, type | tuple[type, ...]]) -> Mapping[str, object]:
    return {
        key: source[key]
        for key, expected in known.items()
        if isinstance(source.get(key), expected) and not isinstance(source.get(key), bool)
    }


def _choice(raw: Mapping[str, object]) -> LoggedChoice:
    lifted: Final = _lifted(raw, _CHOICE_KEYS)
    return LoggedChoice(
        message=as_str_mapping(lifted.get("message")),
        finish_reason=_str_or_none(lifted.get("finish_reason")),
        extra=_without(raw, lifted),
    )


def _chat(raw: Mapping[str, object]) -> LoggedChatResponse | None:
    raw_choices: Final = as_object_list(raw.get("choices"))
    if raw_choices is None:
        return None

    choices: Final = tuple(as_str_mapping(choice) for choice in raw_choices)
    if any(choice is None for choice in choices):
        return None
    lifted: Final = _lifted(raw, _CHAT_KEYS)
    return LoggedChatResponse(
        choices=tuple(_choice(choice) for choice in choices if choice is not None),
        id=_str_or_none(lifted.get("id")),
        model=_str_or_none(lifted.get("model")),
        service_tier=_str_or_none(lifted.get("service_tier")),
        usage=as_str_mapping(lifted.get("usage")),
        extra=_without(raw, lifted),
    )


def _embedding(raw: Mapping[str, object]) -> LoggedEmbeddingResponse | None:
    rows: Final = _rows(raw.get("data"))
    if rows is None:
        return None
    lifted_rows: Final = tuple(_lifted(row, _EMBEDDING_ROW_KEYS) for row in rows)
    vectors: Final = tuple(
        vector if isinstance(vector := row_lifted.get("embedding"), str) else as_object_list(vector)
        for row_lifted in lifted_rows
    )
    if any(vector is None for vector in vectors):
        return None
    lifted: Final = _lifted(raw, _EMBEDDING_KEYS)
    return LoggedEmbeddingResponse(
        data=tuple(
            LoggedEmbedding(
                embedding=vector,
                index=_int_or_none(row_lifted.get("index")),
                extra=_without(row, row_lifted),
            )
            for row, row_lifted, vector in zip(rows, lifted_rows, vectors, strict=True)
            if vector is not None
        ),
        model=_str_or_none(lifted.get("model")),
        usage=as_str_mapping(lifted.get("usage")),
        extra=_without(raw, lifted),
    )


def _image_row(row: Mapping[str, object]) -> LoggedImage:
    lifted: Final = _lifted(row, _IMAGE_ROW_KEYS)
    return LoggedImage(
        url=_str_or_none(lifted.get("url")),
        b64_json=_str_or_none(lifted.get("b64_json")),
        revised_prompt=_str_or_none(lifted.get("revised_prompt")),
        extra=_without(row, lifted),
    )


def _image(raw: Mapping[str, object]) -> LoggedImageResponse | None:
    rows: Final = _rows(raw.get("data"))
    if rows is None or not all("url" in row or "b64_json" in row for row in rows):
        return None
    lifted: Final = _lifted(raw, _IMAGE_KEYS)
    return LoggedImageResponse(
        data=tuple(_image_row(row) for row in rows),
        created=_int_or_none(lifted.get("created")),
        usage=as_str_mapping(lifted.get("usage")),
        extra=_without(raw, lifted),
    )


def _rerank_row(row: Mapping[str, object]) -> LoggedRerankResult:
    lifted: Final = _lifted(row, _RERANK_ROW_KEYS)
    return LoggedRerankResult(
        index=_int_or_none(lifted.get("index")),
        relevance_score=_float_or_none(lifted.get("relevance_score")),
        extra=_without(row, lifted),
    )


def _rerank(raw: Mapping[str, object]) -> LoggedRerankResponse | None:
    rows: Final = _rows(raw.get("results"))
    if rows is None or not all("relevance_score" in row for row in rows):
        return None
    lifted: Final = _lifted(raw, _RERANK_KEYS)
    return LoggedRerankResponse(
        results=tuple(_rerank_row(row) for row in rows),
        id=_str_or_none(lifted.get("id")),
        meta=as_str_mapping(lifted.get("meta")),
        extra=_without(raw, lifted),
    )


def parse_logged_response(response: object) -> LoggedResponse | None:
    """Tag a logged response by its shape. Anything that is not a string, list or mapping has no typed view."""
    if isinstance(response, str):
        return LoggedTextResponse(text=response)
    items: Final = as_object_list(response)
    if items is not None:
        return LoggedItemsResponse(items=tuple(items))
    mapping: Final = as_str_mapping(response)
    if mapping is None:
        return None
    return (
        _chat(mapping)
        or _embedding(mapping)
        or _image(mapping)
        or _rerank(mapping)
        or LoggedOtherResponse(extra=mapping)
    )


def _present(known: Mapping[str, object]) -> Mapping[str, object]:
    return {key: value for key, value in known.items() if value is not None}


def _choice_to_wire(choice: LoggedChoice) -> Mapping[str, object]:
    return {**_present({"message": choice.message, "finish_reason": choice.finish_reason}), **choice.extra}


def logged_response_to_wire(response: LoggedResponse) -> str | Sequence[object] | Mapping[str, object]:
    """The flat value `parse_logged_response` was given, with `extra` splatted back beside the typed keys."""
    match response:
        case LoggedTextResponse(text=text):
            return text
        case LoggedItemsResponse(items=items):
            return list(items)
        case LoggedOtherResponse(extra=extra):
            return extra
        case LoggedEmbeddingResponse():
            return {
                "data": [
                    {**_present({"embedding": row.embedding, "index": row.index}), **row.extra} for row in response.data
                ],
                **_present({"model": response.model, "usage": response.usage}),
                **response.extra,
            }
        case LoggedImageResponse():
            return {
                "data": [
                    {
                        **_present({"url": row.url, "b64_json": row.b64_json, "revised_prompt": row.revised_prompt}),
                        **row.extra,
                    }
                    for row in response.data
                ],
                **_present({"created": response.created, "usage": response.usage}),
                **response.extra,
            }
        case LoggedRerankResponse():
            return {
                "results": [
                    {**_present({"index": row.index, "relevance_score": row.relevance_score}), **row.extra}
                    for row in response.results
                ],
                **_present({"id": response.id, "meta": response.meta}),
                **response.extra,
            }
        case LoggedChatResponse():
            return {
                "choices": [_choice_to_wire(choice) for choice in response.choices],
                **_present(
                    {
                        "id": response.id,
                        "model": response.model,
                        "service_tier": response.service_tier,
                        "usage": response.usage,
                    }
                ),
                **response.extra,
            }
