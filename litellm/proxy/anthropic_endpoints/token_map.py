import codecs
import io
import json
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Mapping
from contextlib import aclosing
from typing import Final

from pydantic import BaseModel, TypeAdapter

from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, loads_json_object
from litellm.litellm_core_utils.guardrail_token_map import (
    GuardrailTokenMaps,
    NativeTokenMapRoute,
    StreamingTokenText,
    TokenMap,
    restored_json,
    restored_json_fields,
    restored_json_reply,
    restored_text,
    token_maps_of,
)
from litellm.llms.anthropic.chat.guardrail_translation.handler import AnthropicMessagesHandler, is_server_tool_use
from litellm.llms.anthropic.messages.stream_assembly import anthropic_sse_frames
from litellm.llms.anthropic.messages.utils import requested_output_format
from litellm.llms.custom_httpx.sse_lines import aiter_sse_lines
from litellm.proxy.guardrails._content_utils import map_tool_json_text

_STRING: Final = TypeAdapter(str)


def _with_fields(original: object, fields: Mapping[str, object]) -> object:
    if isinstance(original, BaseModel):
        return original.model_copy(update=fields)
    return {**(as_str_mapping(original) or {}), **fields}


def _fields(block: object) -> Mapping[str, object]:
    return block.model_dump() if isinstance(block, BaseModel) else as_str_mapping(block) or {}


def _input_value(value: object, token_map: TokenMap) -> object:
    def restore(field: str) -> str:
        encoded: Final = json.dumps(field, ensure_ascii=False)
        return _STRING.validate_json(restored_json_fields(encoded, token_map))

    return map_tool_json_text(value, restore)


def _restored_block(block: object, token_map: TokenMap, *, json_text: bool) -> object:
    match _fields(block):
        case {"type": "text", "text": str() as text}:
            changed: Final = (
                restored_json_reply(text, token_map, strings_only=True)
                if json_text
                else restored_text(text, token_map).text
            )
            return _with_fields(block, {"text": changed}) if changed != text else block
        case {"type": "tool_use", "input": value} as fields if not is_server_tool_use(fields):
            return _with_fields(block, {"input": _input_value(value, token_map)})
        case _:
            return block


def _json_format(params: Mapping[str, object]) -> bool:
    fmt: Final = requested_output_format(params)
    return fmt is not None and fmt.get("type") == "json_schema"


def _json_text(request_data: Mapping[str, object], logging_obj: object) -> bool:
    return token_maps_of(logging_obj).native_json_reply or _json_format(request_data)


def restored_messages_reply(
    response: object, token_map: TokenMap, request_data: Mapping[str, object], logging_obj: object = None
) -> object:
    blocks: Final = AnthropicMessagesHandler.response_content(response)
    if not blocks:
        return response
    json_text: Final = _json_text(request_data, logging_obj)
    content: Final = [_restored_block(block, token_map, json_text=json_text) for block in blocks]
    return _with_fields(response, {"content": content})


async def _decoded(stream: AsyncIterable[str | bytes]) -> AsyncIterator[str]:
    decoder: Final = codecs.getincrementaldecoder("utf-8")()
    async for chunk in stream:
        yield decoder.decode(chunk) if isinstance(chunk, bytes) else chunk
    tail: Final = decoder.decode(b"", final=True)
    if tail:
        yield tail


async def _frames(stream: AsyncIterable[str | bytes]) -> AsyncIterator[str]:
    held: Final = io.StringIO()
    async for line in aiter_sse_lines(_decoded(stream)):
        _ = held.write(line + "\n")
        if not line:
            yield held.getvalue()
            _ = held.seek(0)
            _ = held.truncate()
    if held.tell():
        yield held.getvalue()


def _event_frame(event: Mapping[str, object], raw: str = "") -> str:
    fields: Final = tuple(line for line in raw.split("\n") if line and line.partition(":")[0] != "data")
    header: Final = fields if raw else (f"event: {event['type']}",)
    return "\n".join((*header, f"data: {json.dumps(event, ensure_ascii=False)}", "", ""))


class _StructuredText:
    """A quoted JSON value can contain JSON of its own. Its closing quote settles the escaping level."""

    def __init__(self, token_map: TokenMap) -> None:
        self._tokens: Final = token_map
        self._prose: Final = StreamingTokenText(token_map, as_json=True)
        self._document: bool | None = None
        self._quoted: io.StringIO | None = None
        self._escaped: bool = False

    def append(self, text: str) -> str:
        if self._document is None:
            start: Final = text.lstrip()
            if not start:
                return text
            self._document = start.startswith(("{", "["))
        if not self._document:
            return self._prose.append(text)
        visible: Final = io.StringIO()
        for char in text:
            if self._quoted is None:
                if char != '"':
                    _ = visible.write(char)
                    continue
                self._quoted = io.StringIO()
                _ = self._quoted.write(char)
                continue
            _ = self._quoted.write(char)
            if self._escaped:
                self._escaped = False
            elif char == "\\":
                self._escaped = True
            elif char == '"':
                _ = visible.write(restored_json_fields(self._quoted.getvalue(), self._tokens))
                self._quoted = None
        return visible.getvalue()

    def finish(self) -> str:
        if self._quoted is not None:
            return restored_json_fields(self._quoted.getvalue(), self._tokens)
        return self._prose.finish()


class _Block:
    def __init__(self, kind: str, token_map: TokenMap, *, json_text: bool) -> None:
        self.kind: Final = kind
        self._tokens: Final = token_map
        self._document: Final = io.StringIO() if kind == "tool_use" else None
        self._text: Final = _StructuredText(token_map) if json_text else StreamingTokenText(token_map)

    def append(self, piece: str) -> str:
        if self._document is None:
            return self._text.append(piece)
        _ = self._document.write(piece)
        return ""

    def finish(self) -> str:
        if self._document is None:
            return self._text.finish()
        raw: Final = self._document.getvalue()
        parsed: Final = loads_json_object(raw)
        if parsed is None:
            return restored_json(raw, self._tokens)
        return json.dumps(_input_value(parsed, self._tokens), ensure_ascii=False)


class _MessageStream:
    def __init__(self, token_map: TokenMap, *, json_text: bool) -> None:
        self._tokens: Final = token_map
        self._json_text: Final = json_text
        self._blocks: Final[dict[int, _Block]] = {}  # mutable-ok: one cursor per open content block

    def _close_block(self, index: int) -> str:
        closed: Final = self._blocks.pop(index, None)
        if closed is None or not (last := closed.finish()):
            return ""
        ending: Final = (
            {"type": "text_delta", "text": last}
            if closed.kind == "text"
            else {"type": "input_json_delta", "partial_json": last}
        )
        return _event_frame({"type": "content_block_delta", "index": index, "delta": ending})

    def finish(self) -> str:
        return "".join(self._close_block(index) for index in tuple(self._blocks))

    def frame(self, raw: str) -> str:
        frames: Final = anthropic_sse_frames((raw,))
        if not frames:
            return raw
        event: Final = frames[0].event
        match event:
            case {"type": "content_block_start", "index": int() as index, "content_block": opening}:
                block: Final = as_str_mapping(opening)
                if block is None or is_server_tool_use(block):
                    return raw
                kind: Final = block.get("type")
                if not isinstance(kind, str) or kind not in ("text", "tool_use"):
                    return raw
                state: Final = _Block(kind, self._tokens, json_text=self._json_text)
                self._blocks[index] = state
                if kind == "text" and isinstance(text := block.get("text"), str):
                    return (
                        raw
                        if (visible_text := state.append(text)) == text
                        else _event_frame({**event, "content_block": {**block, "text": visible_text}}, raw)
                    )
                start: Final = _restored_block(block, self._tokens, json_text=self._json_text)
                return raw if start == block else _event_frame({**event, "content_block": start}, raw)
            case {"type": "content_block_delta", "index": int() as index, "delta": delta}:
                block_state: Final = self._blocks.get(index)
                fields: Final = as_str_mapping(delta) or {}
                if block_state is None:
                    return raw
                field, delta_kind = (
                    ("text", "text_delta") if block_state.kind == "text" else ("partial_json", "input_json_delta")
                )
                piece: Final = fields.get(field)
                if fields.get("type") != delta_kind or not isinstance(piece, str):
                    return raw
                visible: Final = block_state.append(piece)
                return raw if visible == piece else _event_frame({**event, "delta": {**fields, field: visible}}, raw)
            case {"type": "content_block_stop", "index": int() as index}:
                return self._close_block(index) + raw
            case {"type": "error" | "message_stop"}:
                return self.finish() + raw
            case _:
                return raw


async def restored_messages_stream(
    stream: AsyncGenerator[str, None], token_maps: GuardrailTokenMaps, request_data: Mapping[str, object]
) -> AsyncGenerator[str, None]:
    json_text: Final = _json_text(request_data, request_data.get("litellm_logging_obj"))
    state: Final = _MessageStream(token_maps.begin_stream(), json_text=json_text)
    try:
        async with aclosing(stream):
            async for frame in _frames(stream):
                yield state.frame(frame)
            if tail := state.finish():
                yield tail
    finally:
        token_maps.drop()


def client_messages_stream(
    stream: AsyncGenerator[str, None], request_data: Mapping[str, object]
) -> AsyncGenerator[str, None]:
    token_maps: Final = token_maps_of(request_data.get("litellm_logging_obj"))
    return restored_messages_stream(stream, token_maps, request_data) if token_maps.restores_reply() else stream


def _rejects_tools(data: Mapping[str, object]) -> bool:
    if data.get("mcp_servers") or data.get("functions") or data.get("function_call"):
        return True
    tools: Final = (as_str_mapping(tool) or {} for tool in as_object_list(data.get("tools")) or ())
    return any(tool.get("type") not in (None, "custom") or "input_schema" not in tool for tool in tools)


MESSAGES_TOKEN_MAP_ROUTE: Final = NativeTokenMapRoute(
    "anthropic_messages", restored_messages_reply, _rejects_tools, _json_format
)
