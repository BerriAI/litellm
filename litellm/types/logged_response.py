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


LoggedResponse: TypeAlias = LoggedChatResponse | LoggedTextResponse | LoggedItemsResponse | LoggedOtherResponse

_CHOICE_KEYS: Final[Mapping[str, type | tuple[type, ...]]] = MappingProxyType(
    {"message": Mapping, "finish_reason": str}
)
_CHAT_KEYS: Final[Mapping[str, type | tuple[type, ...]]] = MappingProxyType(
    {"choices": list, "id": str, "model": str, "service_tier": str, "usage": Mapping}
)


def _str_or_none(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _without(source: Mapping[str, object], lifted: Mapping[str, object]) -> Mapping[str, object]:
    return MappingProxyType({key: value for key, value in source.items() if key not in lifted})


def _lifted(source: Mapping[str, object], known: Mapping[str, type | tuple[type, ...]]) -> Mapping[str, object]:
    return {key: source[key] for key, expected in known.items() if isinstance(source.get(key), expected)}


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
    return _chat(mapping) or LoggedOtherResponse(extra=mapping)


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
