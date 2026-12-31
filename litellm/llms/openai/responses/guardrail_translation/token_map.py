from collections import deque
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Iterator, Mapping
from dataclasses import dataclass
from io import StringIO
from types import MappingProxyType
from typing import Final, NamedTuple

from pydantic import BaseModel

from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.litellm_core_utils.guardrail_token_map import (
    UNRESTORABLE_TOKEN_MAP,
    RefusedTokenMap,
    StreamingTokenText,
    TokenMap,
    asks_for_a_json_reply,
    executes_or_hides_tool_calls,
    restored_json,
    restored_json_reply,
    restored_text,
    token_maps_of,
)
from litellm.litellm_core_utils.internal_call_metadata import is_background_response
from litellm.llms.base_llm.guardrail_translation.utils import stream_item_field, stream_item_items
from litellm.responses.additional_tools import with_additional_tools_hoisted


def requests_json_text(request: Mapping[str, object]) -> bool:
    return asks_for_a_json_reply(request, None, request_text=request.get("text"))


def rejects_responses_token_map(request: Mapping[str, object]) -> bool:
    extra: Final = as_str_mapping(request.get("extra_body")) or {}
    effective: Final = with_additional_tools_hoisted({**request, **extra}, drop_params=False)
    if is_background_response(effective) or executes_or_hides_tool_calls(effective):
        return True
    offered: Final = (as_str_mapping(tool) or {} for tool in as_object_list(effective.get("tools")) or ())
    return any(executes_or_hides_tool_calls(tool) for tool in offered if tool.get("type") == "namespace")


def _with_field(item: object, field: str, value: object) -> object:
    if isinstance(item, BaseModel):
        return item.model_copy(update={field: value})
    fields: Final = as_str_mapping(item)
    return {**fields, field: value} if fields is not None else item


def _with_children(item: object, field: str, restore: Callable[[object], object]) -> object:
    children: Final = stream_item_items(item, field)
    if not children:
        return item
    return _with_field(item, field, [restore(child) for child in children])


class _ChannelKey(NamedTuple):
    kind: str
    item: object
    output: object
    part: object


def _channel(event: object, kind: str) -> _ChannelKey:
    index: Final = "summary_index" if kind == "response.reasoning_summary_text" else "content_index"
    return _ChannelKey(
        kind,
        stream_item_field(event, "item_id"),
        stream_item_field(event, "output_index"),
        stream_item_field(event, index),
    )


_DELTA_FIELDS: Final = MappingProxyType(
    {
        "response.output_text": "text",
        "response.refusal": "refusal",
        "response.reasoning_summary_text": "text",
        "response.function_call_arguments": "arguments",
    }
)
_ITEM_EVENTS: Final = ("response.output_item.added", "response.output_item.done")
_PART_EVENTS: Final = (
    "response.content_part.added",
    "response.content_part.done",
    "response.reasoning_summary_part.added",
    "response.reasoning_summary_part.done",
)
_SNAPSHOTS: Final = (
    "response.created",
    "response.in_progress",
    "response.completed",
    "response.incomplete",
    "response.failed",
)


@dataclass(slots=True)
class _Event:
    value: object
    ready: bool = True

    def delta(self, text: str) -> None:
        self.value = _with_field(self.value, "delta", text)


class _DeltaStream:
    """Retain the last unsettled event so finishing its field preserves the provider's event order and IDs."""

    def __init__(self, token_map: TokenMap, document: Callable[[str], str] | None, *, structured_text: bool) -> None:
        self.cursor: Final = StreamingTokenText(token_map, as_json=structured_text)
        self.buffer_document = document is not None and not structured_text
        self.released = 0
        self.document: Final = document
        self.parts: Final = StringIO()
        self.last: _Event | None = None

    def append(self, value: object, text: str) -> _Event:
        if self.last is not None:
            self.last.ready = True
        if self.document is not None:
            _ = self.parts.write(text)
            self.buffer_document = self.buffer_document or "\\" in text
        settled: Final = "" if self.buffer_document else self.cursor.append(text)
        self.released += len(settled)
        event: Final = _Event(
            _with_field(value, "delta", settled), ready=not self.buffer_document and not self.cursor.has_pending
        )
        self.last = None if event.ready else event
        return event

    def finish(self) -> None:
        if self.last is None:
            return
        previous: Final = stream_item_field(self.last.value, "delta")
        suffix: Final = (
            self.document(self.parts.getvalue())[self.released :]
            if self.buffer_document and self.document is not None
            else self.cursor.finish()
        )
        self.last.delta(f"{previous}{suffix}")
        self.last.ready = True


@dataclass(frozen=True, slots=True)
class ResponsesTokenRestorer:
    token_map: TokenMap
    json_output: bool

    @classmethod
    def for_request(
        cls, token_map: TokenMap, request_data: Mapping[str, object], logging_obj: object
    ) -> "ResponsesTokenRestorer":
        structured: Final = token_maps_of(logging_obj).native_json_reply or asks_for_a_json_reply(
            request_data, logging_obj, request_text=request_data.get("text")
        )
        return cls(token_map, structured)

    def restore_string(self, item: object, field: str, document: Callable[[str], str] | None = None) -> object:
        value: Final = stream_item_field(item, field)
        if not isinstance(value, str) or not value:
            return item
        restored: Final = document(value) if document is not None else restored_text(value, self.token_map).text
        return _with_field(item, field, restored) if restored != value else item

    def document(self, kind: str) -> Callable[[str], str] | None:
        if kind == "response.function_call_arguments":
            return lambda text: restored_json(text, self.token_map)
        if kind == "response.output_text" and self.json_output:
            return lambda text: restored_json_reply(text, self.token_map)
        return None

    def _part(self, part: object) -> object:
        match stream_item_field(part, "type"):
            case "output_text":
                return self.restore_string(part, "text", self.document("response.output_text"))
            case "refusal":
                return self.restore_string(part, "refusal")
            case "summary_text":
                return self.restore_string(part, "text")
            case _:
                return part

    def _item(self, item: object) -> object:
        match stream_item_field(item, "type"):
            case "function_call":
                return self.restore_string(item, "arguments", self.document("response.function_call_arguments"))
            case "reasoning":
                return _with_children(item, "summary", self._part)
            case "message":
                return _with_children(item, "content", self._part)
            case _:
                return item

    def reply(self, response: object) -> object:
        if is_background_response(response):
            raise RefusedTokenMap(message=UNRESTORABLE_TOKEN_MAP, should_wrap_with_default_message=False)
        return _with_children(response, "output", self._item)

    def snapshot(self, event: object, event_type: object) -> object:
        if event_type in _ITEM_EVENTS:
            return _with_field(event, "item", self._item(stream_item_field(event, "item")))
        if event_type in _PART_EVENTS:
            return _with_field(event, "part", self._part(stream_item_field(event, "part")))
        if event_type in _SNAPSHOTS:
            return _with_field(event, "response", self.reply(stream_item_field(event, "response")))
        return event

    async def stream(self, events: AsyncIterator[object]) -> AsyncGenerator[object, None]:
        ordering: Final = _OrderedEvents(self)
        try:
            async for event in events:
                for ready in ordering.accept(event):
                    yield ready
        except Exception:
            for ready in ordering.finish():
                yield ready
            raise
        for ready in ordering.finish():
            yield ready


def restored_client_response(
    response: object, token_map: TokenMap, request_data: Mapping[str, object], logging_obj: object
) -> object:
    return ResponsesTokenRestorer.for_request(token_map, request_data, logging_obj).reply(response)


class _OrderedEvents:
    def __init__(self, restorer: ResponsesTokenRestorer) -> None:
        self.restorer: Final = restorer
        self.pending: Final = deque[_Event]()
        self.channels: Final = dict[_ChannelKey, _DeltaStream]()

    def _release(self) -> Iterator[object]:
        while self.pending and self.pending[0].ready:
            yield self.pending.popleft().value

    def finish(self) -> Iterator[object]:
        for channel in self.channels.values():
            channel.finish()
        self.channels.clear()
        return self._release()

    def _finish_item(self, event: object, event_type: object) -> None:
        output: Final = stream_item_field(event, "output_index")
        part: Final = stream_item_field(
            event, "summary_index" if event_type == "response.reasoning_summary_part.done" else "content_index"
        )
        ending: Final = tuple(
            key
            for key in self.channels
            if key.output == output and (event_type == "response.output_item.done" or key.part == part)
        )
        for key in ending:
            self.channels.pop(key).finish()

    def _stage(self, event: object, event_type: object) -> _Event:
        kind, _, phase = event_type.rpartition(".") if isinstance(event_type, str) else ("", "", "")
        field: Final = _DELTA_FIELDS.get(kind)
        if field is not None and phase == "delta" and isinstance(delta := stream_item_field(event, "delta"), str):
            key: Final = _channel(event, kind)
            if key not in self.channels:
                self.channels[key] = _DeltaStream(
                    self.restorer.token_map,
                    self.restorer.document(kind),
                    structured_text=kind == "response.output_text" and self.restorer.json_output,
                )
            return self.channels[key].append(event, delta)
        if field is not None and phase == "done":
            ended: Final = self.channels.pop(_channel(event, kind), None)
            if ended is not None:
                ended.finish()
            return _Event(self.restorer.restore_string(event, field, self.restorer.document(kind)))
        if event_type in (
            "response.output_item.done",
            "response.content_part.done",
            "response.reasoning_summary_part.done",
        ):
            self._finish_item(event, event_type)
        return _Event(self.restorer.snapshot(event, event_type))

    def accept(self, event: object) -> Iterator[object]:
        event_type: Final = stream_item_field(event, "type")
        self.pending.append(self._stage(event, event_type))
        if event_type in ("response.completed", "response.failed", "response.incomplete", "error"):
            return self.finish()
        return self._release()
