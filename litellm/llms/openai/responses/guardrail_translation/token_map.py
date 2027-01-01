from collections import deque
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Iterator, Mapping
from dataclasses import dataclass
from io import StringIO
from types import MappingProxyType
from typing import Final, NamedTuple

from pydantic import BaseModel

from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.litellm_core_utils.dot_notation_indexing import delete_nested_values
from litellm.litellm_core_utils.guardrail_token_map import (
    UNRESTORABLE_TOKEN_MAP,
    RefusedTokenMap,
    StreamingJsonReply,
    StreamingTokenText,
    TokenMap,
    asks_for_a_json_reply,
    executes_or_hides_tool_calls,
    restored_json_fields,
    restored_json_reply,
    restored_text,
    token_maps_of,
)
from litellm.litellm_core_utils.internal_call_metadata import is_background_response
from litellm.llms.base_llm.guardrail_translation.utils import stream_item_field, stream_item_items
from litellm.llms.openai.responses.guardrail_translation.citation_offsets import (
    Position,
    StreamPositions,
    completed_positions,
    positions_at_end,
)
from litellm.responses.additional_tools import with_additional_tools_hoisted


def _request_text(request: Mapping[str, object]) -> object:
    text: Final = request.get("text")
    schema: Final = request.get("text_format")
    if text is not None or schema is None:
        return text
    if isinstance(schema, type):
        return {"format": {"type": "json_schema"}} if issubclass(schema, BaseModel) else None
    return {"format": schema}


def requests_json_text(request: Mapping[str, object], logging_obj: object = None) -> bool:
    extra: Final = as_str_mapping(request.get("extra_body"))
    if extra is not None and "text" in extra:
        return asks_for_a_json_reply({}, None, request_text=extra["text"])
    text: Final = _request_text(request)
    dropped: Final = as_object_list(request.get("additional_drop_params"))
    if dropped:
        fields: Final = delete_nested_values(
            {"text": text, "response_format": request.get("response_format")},
            (path for path in dropped if isinstance(path, str)),
        )
        return asks_for_a_json_reply(fields, None, request_text=fields.get("text"))
    return asks_for_a_json_reply(request, logging_obj, request_text=text)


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


def _restored_annotation(annotation: object, position: Position) -> object | None:
    kind: Final = stream_item_field(annotation, "type")
    if kind == "file_citation":
        index: Final = stream_item_field(annotation, "index")
        if isinstance(index, int):
            target: Final = position(index, right=True)
            return _with_field(annotation, "index", target) if target is not None else None
    if kind not in ("url_citation", "container_file_citation"):
        return annotation
    start: Final = stream_item_field(annotation, "start_index")
    end: Final = stream_item_field(annotation, "end_index")
    if not isinstance(start, int) or not isinstance(end, int) or not 0 <= start <= end:
        return annotation
    left: Final = position(start, right=False)
    inclusive: Final = kind == "container_file_citation"
    right: Final = position(end + int(inclusive), right=True)
    if left is None or right is None:
        return None
    return _with_field(_with_field(annotation, "start_index", left), "end_index", right - int(inclusive))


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

    def resolve_annotation(self, position: Position, *, final: bool) -> None:
        annotation: Final = stream_item_field(self.value, "annotation")
        mapped: Final = _restored_annotation(annotation, position)
        if mapped is not None:
            self.value = _with_field(self.value, "annotation", mapped)
        self.ready = final or mapped is not None


class _DeltaStream:
    """Retain the last unsettled event so finishing its field preserves the provider's event order and IDs."""

    def __init__(
        self, token_map: TokenMap, document: Callable[[str], str] | None, *, structured_text: bool, output_text: bool
    ) -> None:
        self.parts: Final = StringIO()
        self.cursor: Final = (
            StreamingJsonReply(token_map, source=self.parts) if structured_text else StreamingTokenText(token_map)
        )
        self.offsets: Final = StreamPositions(token_map) if output_text and not structured_text else None
        self.buffer_document = document is not None and not structured_text
        self.released = 0
        self.document: Final = document
        self.last: _Event | None = None

    def append(self, value: object, text: str) -> _Event:
        if self.last is not None:
            self.last.ready = True
        if self.buffer_document:
            _ = self.parts.write(text)
        settled: Final = "" if self.buffer_document else self.cursor.append(text)
        if self.offsets is not None and not self.buffer_document:
            self.offsets.append(text, settled, pending=self.cursor.has_pending)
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
        if self.offsets is not None and not self.buffer_document:
            self.offsets.append("", suffix, pending=False)
        self.last.delta(f"{previous}{suffix}")
        self.last.ready = True
        self.last = None


@dataclass(frozen=True, slots=True)
class ResponsesTokenRestorer:
    token_map: TokenMap
    json_output: bool

    @classmethod
    def for_request(
        cls, token_map: TokenMap, request_data: Mapping[str, object], logging_obj: object
    ) -> "ResponsesTokenRestorer":
        selected: Final = token_maps_of(logging_obj).native_json_reply
        return cls(token_map, requests_json_text(request_data, logging_obj) if selected is None else selected)

    def restore_string(self, item: object, field: str, document: Callable[[str], str] | None = None) -> object:
        value: Final = stream_item_field(item, field)
        if not isinstance(value, str) or not value:
            return item
        restored: Final = document(value) if document is not None else restored_text(value, self.token_map).text
        return _with_field(item, field, restored) if restored != value else item

    def document(self, kind: str) -> Callable[[str], str] | None:
        if kind == "response.function_call_arguments":
            return lambda text: restored_json_fields(text, self.token_map)
        if kind == "response.output_text" and self.json_output:
            return lambda text: restored_json_reply(text, self.token_map, strings_only=True)
        return None

    def _output_part(self, part: object) -> object:
        changed: Final = self.restore_string(part, "text", self.document("response.output_text"))
        if changed is part or not stream_item_items(part, "annotations"):
            return changed
        raw: Final = stream_item_field(part, "text")
        visible: Final = stream_item_field(changed, "text")
        if not isinstance(raw, str) or not isinstance(visible, str):
            return changed
        positions: Final = completed_positions(raw, self.token_map, structured=self.json_output)
        return _with_children(changed, "annotations", lambda a: _restored_annotation(a, positions) or a)

    def _part(self, part: object) -> object:
        match stream_item_field(part, "type"):
            case "output_text":
                return self._output_part(part)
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


def _indexed(item: object, field: str, index: object) -> object | None:
    entries: Final = stream_item_items(item, field)
    return entries[index] if isinstance(index, int) and 0 <= index < len(entries) else None


def _cited_part(event: object, event_type: object, key: _ChannelKey) -> object | None:
    if event_type == "response.content_part.done":
        return stream_item_field(event, "part") if _channel(event, key.kind) == key else None
    if event_type == "response.output_item.done" and stream_item_field(event, "output_index") == key.output:
        return _indexed(stream_item_field(event, "item"), "content", key.part)
    if event_type in ("response.completed", "response.incomplete", "response.failed"):
        item: Final = _indexed(stream_item_field(event, "response"), "output", key.output)
        return _indexed(item, "content", key.part)
    return None


class _OrderedEvents:
    def __init__(self, restorer: ResponsesTokenRestorer) -> None:
        self.restorer: Final = restorer
        self.pending: Final = deque[_Event]()
        self.channels: Final = dict[_ChannelKey, _DeltaStream]()
        self.annotations: Final = dict[_ChannelKey, deque[_Event]]()
        self.finished_text: Final = dict[_ChannelKey, Position]()

    def _annotation(self, event: object) -> _Event:
        key: Final = _channel(event, "response.output_text")
        channel: Final = self.channels.get(key)
        known: Final = self.finished_text.get(key)
        position: Final = known or (
            channel.offsets.position
            if channel is not None and channel.offsets is not None and not channel.buffer_document
            else None
        )
        annotation: Final = stream_item_field(event, "annotation")
        if stream_item_field(annotation, "type") not in ("url_citation", "container_file_citation", "file_citation"):
            return _Event(event)
        mapped: Final = _restored_annotation(annotation, position) if position is not None else None
        if mapped is not None:
            return _Event(_with_field(event, "annotation", mapped))
        holder: Final = _Event(event, ready=False)
        self.annotations.setdefault(key, deque()).append(holder)
        return holder

    def _finish_annotations(self, key: _ChannelKey, position: Position) -> None:
        self.finished_text[key] = position
        self._advance_annotations(key, position, final=True)

    def _advance_annotations(self, key: _ChannelKey, position: Position, *, final: bool) -> None:
        waiting: Final = self.annotations.get(key)
        if waiting is None:
            return
        while waiting:
            waiting[0].resolve_annotation(position, final=final)
            if not waiting[0].ready:
                return
            _ = waiting.popleft()
        del self.annotations[key]

    def _resolve_snapshots(self, event: object, event_type: object) -> None:
        def resolve(key: _ChannelKey) -> None:
            part: Final = _cited_part(event, event_type, key)
            raw: Final = stream_item_field(part, "text")
            if not isinstance(raw, str):
                return
            self._finish_annotations(
                key, positions_at_end(raw, self.restorer.token_map, structured=self.restorer.json_output)
            )

        for key in tuple(self.annotations):
            resolve(key)

    def _text_done(self, event: object, changed: object, ended: _DeltaStream | None) -> None:
        raw: Final = stream_item_field(event, "text")
        visible: Final = stream_item_field(changed, "text")
        if not isinstance(raw, str) or not isinstance(visible, str):
            return
        key: Final = _channel(event, "response.output_text")
        offsets: Final = ended.offsets if ended is not None and not ended.buffer_document else None
        if offsets is not None and offsets.position(len(raw), right=True) == len(visible):
            self._finish_annotations(key, offsets.position)
        else:
            self._finish_annotations(
                key, positions_at_end(raw, self.restorer.token_map, structured=self.restorer.json_output)
            )

    def _close_channel(self, key: _ChannelKey, channel: _DeltaStream) -> None:
        channel.finish()
        if key.kind != "response.output_text":
            return
        if channel.offsets is None and channel.document is not None:
            if key not in self.annotations:
                return
            raw: Final = channel.parts.getvalue()
            position: Final = positions_at_end(raw, self.restorer.token_map, structured=True)
            self._finish_annotations(key, position)
        elif channel.offsets is not None:
            self._finish_annotations(key, channel.offsets.position)

    def _release(self) -> Iterator[object]:
        while self.pending and self.pending[0].ready:
            yield self.pending.popleft().value

    def finish(self) -> Iterator[object]:
        for key, channel in self.channels.items():
            self._close_channel(key, channel)
        self.channels.clear()
        for waiting in self.annotations.values():
            for holder in waiting:
                holder.ready = True
        self.annotations.clear()
        self.finished_text.clear()
        return self._release()

    def _finish_item(self, event: object, event_type: object) -> None:
        output: Final = stream_item_field(event, "output_index")
        part: Final = stream_item_field(
            event, "summary_index" if event_type == "response.reasoning_summary_part.done" else "content_index"
        )

        def ends(key: _ChannelKey) -> bool:
            return key.output == output and (event_type == "response.output_item.done" or key.part == part)

        for key in tuple(filter(ends, self.channels)):
            self._close_channel(key, self.channels.pop(key))
        for key in tuple(filter(ends, self.finished_text)):
            del self.finished_text[key]

    def _append_delta(self, event: object, kind: str, delta: str) -> _Event:
        key: Final = _channel(event, kind)
        if key not in self.channels:
            self.channels[key] = _DeltaStream(
                self.restorer.token_map,
                self.restorer.document(kind),
                structured_text=kind == "response.output_text" and self.restorer.json_output,
                output_text=kind == "response.output_text",
            )
        channel: Final = self.channels[key]
        holder: Final = channel.append(event, delta)
        if key in self.annotations and channel.offsets is not None and not channel.buffer_document:
            self._advance_annotations(key, channel.offsets.position, final=False)
        return holder

    def _stage(self, event: object, event_type: object) -> _Event:
        if event_type == "response.output_text.annotation.added":
            return self._annotation(event)
        kind, _, phase = event_type.rpartition(".") if isinstance(event_type, str) else ("", "", "")
        field: Final = _DELTA_FIELDS.get(kind)
        if field is not None and phase == "delta" and isinstance(delta := stream_item_field(event, "delta"), str):
            return self._append_delta(event, kind, delta)
        if field is not None and phase == "done":
            ended: Final = self.channels.pop(_channel(event, kind), None)
            if ended is not None:
                ended.finish()
            changed: Final = self.restorer.restore_string(event, field, self.restorer.document(kind))
            if kind == "response.output_text":
                self._text_done(event, changed, ended)
            return _Event(changed)
        if event_type in (
            "response.output_item.done",
            "response.content_part.done",
            "response.reasoning_summary_part.done",
        ):
            self._finish_item(event, event_type)
        return _Event(self.restorer.snapshot(event, event_type))

    def accept(self, event: object) -> Iterator[object]:
        event_type: Final = stream_item_field(event, "type")
        if self.annotations and event_type in (*_SNAPSHOTS, *_ITEM_EVENTS, *_PART_EVENTS):
            self._resolve_snapshots(event, event_type)
        self.pending.append(self._stage(event, event_type))
        if event_type in ("response.completed", "response.failed", "response.incomplete", "error"):
            return self.finish()
        return self._release()
