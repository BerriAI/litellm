from collections.abc import Mapping, Sequence
from functools import reduce
from types import MappingProxyType
from typing import Final

from pydantic import TypeAdapter, ValidationError

from litellm.litellm_core_utils.core_helpers import as_str_mapping

_EVENT: Final = TypeAdapter(Mapping[str, object])
_NOTHING: Final[Mapping[str, object]] = MappingProxyType({})


def _event(sse_line: str) -> Mapping[str, object] | None:
    if not sse_line.startswith("data:"):
        return None
    try:
        return _EVENT.validate_json(sse_line.removeprefix("data:"))
    except ValidationError:
        return None


def _field(event: Mapping[str, object], *path: str) -> object:
    return reduce(lambda node, key: (as_str_mapping(node) or _NOTHING).get(key), path, event)


def _joined(events: Sequence[Mapping[str, object]], *path: str) -> str:
    return "".join(part for event in events if isinstance(part := _field(event, "delta", "message", *path), str))


def _by_index(events: Sequence[Mapping[str, object]], *types: str) -> tuple[tuple[Mapping[str, object], ...], ...]:
    chosen: Final = tuple(event for event in events if event.get("type") in types)
    indexes: Final = tuple(dict.fromkeys(event.get("index") for event in chosen))
    return tuple(tuple(event for event in chosen if event.get("index") == index) for index in indexes)


def _tool_call(events: Sequence[Mapping[str, object]]) -> Mapping[str, object]:
    return {
        "id": _joined(events, "tool_calls", "id"),
        "type": "function",
        "function": {
            "name": _joined(events, "tool_calls", "function", "name"),
            "arguments": _joined(events, "tool_calls", "function", "arguments"),
        },
    }


def cohere_v2_reply_from_stream(sse_lines: Sequence[str]) -> Mapping[str, object] | None:
    """The reply and usage a non-streamed Cohere v2 chat body carries, or None when the stream never reported usage."""
    events: Final = tuple(event for line in sse_lines if (event := _event(line)) is not None)
    message_end: Final = next((event for event in events if event.get("type") == "message-end"), _NOTHING)
    usage: Final = as_str_mapping(_field(message_end, "delta", "usage"))
    if usage is None:
        return None
    message: Final = {
        "content": [{"type": "text", "text": _joined(events, "content", "text")}],
        "tool_calls": [_tool_call(call) for call in _by_index(events, "tool-call-start", "tool-call-delta")],
        "citations": [
            _field(event, "delta", "message", "citations") for event in events if event.get("type") == "citation-start"
        ],
    }
    return {
        "message": {"role": "assistant", **{key: value for key, value in message.items() if value}},
        "finish_reason": _field(message_end, "delta", "finish_reason"),
        "usage": usage,
    }
