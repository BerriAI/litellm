import json
from collections.abc import AsyncGenerator, Mapping
from contextlib import aclosing
from typing import Final

import pytest
from pydantic import BaseModel, ConfigDict, TypeAdapter

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.guardrail_token_map import GuardrailTokenMaps, token_map_of
from litellm.llms.anthropic.messages.stream_assembly import anthropic_sse_frames
from litellm.proxy.anthropic_endpoints.token_map import restored_messages_reply, restored_messages_stream
from litellm.types.llms.anthropic import AnthropicResponseContentBlockText, AnthropicResponseContentBlockToolUse


class _Message(BaseModel):
    model_config = ConfigDict(frozen=True)
    content: list[AnthropicResponseContentBlockText | AnthropicResponseContentBlockToolUse]


def test_client_copy_preserves_tool_input_keys_and_types_and_the_original_masked_response() -> None:
    value: Final = 'Alice "A"\\Jones\n'
    inputs: Final = {"<V>": [42, True, json.dumps({"name": "<V>"})]}
    original: Final = _Message(
        content=[
            AnthropicResponseContentBlockText(type="text", text="<V>"),
            AnthropicResponseContentBlockToolUse(type="tool_use", id="id<V>", name="tool<V>", input=inputs),
        ]
    )
    client: Final = restored_messages_reply(original, token_map_of({"<V>": value}), {})
    assert isinstance(client, _Message)
    text, tool = client.content
    assert isinstance(text, AnthropicResponseContentBlockText) and text.text == value
    assert isinstance(tool, AnthropicResponseContentBlockToolUse)
    decoded: Final = TypeAdapter(dict[str, tuple[int, bool, str]]).validate_python(tool.model_dump()["input"])
    count, enabled, body = decoded["<V>"]
    assert (tool.id, tool.name, count, enabled, json.loads(body)) == ("id<V>", "tool<V>", 42, True, {"name": value})
    assert original.content[0].model_dump()["text"] == "<V>"
    assert original.content[1].model_dump()["input"] == inputs


def _frame(kind: str, index: int, field: str, data: Mapping[str, object]) -> str:
    return f"event: {kind}\ndata: {json.dumps({'type': kind, 'index': index, field: data}, ensure_ascii=False)}\n\n"


@pytest.mark.asyncio
async def test_interleaved_blocks_release_settled_text_and_drop_the_map_on_disconnect() -> None:
    maps: Final = GuardrailTokenMaps()
    maps.open_slot("privacy")
    maps.keep("privacy", {"<V>": "restored"})
    start: Final = "content_block_start"
    delta: Final = "content_block_delta"
    first: Final = _frame(start, 0, "content_block", {"type": "text", "text": ""})
    second: Final = _frame(start, 1, "content_block", {"type": "text", "text": ""})
    left: Final = _frame(delta, 0, "delta", {"type": "text_delta", "text": "🙂<"})
    right: Final = _frame(delta, 1, "delta", {"type": "text_delta", "text": "V>"})
    end: Final = _frame(delta, 0, "delta", {"type": "text_delta", "text": "V>"})

    async def source() -> AsyncGenerator[str, None]:
        yield first + second + left
        yield right[:12]
        yield right[12:] + end
        pytest.fail("the client disconnected before reading another event")

    async with aclosing(restored_messages_stream(source(), maps, {})) as stream:
        received: Final = [await anext(stream) for _ in range(5)]
    contents: Final = tuple(frame.event["delta"] for frame in anthropic_sse_frames(received) if "delta" in frame.event)
    assert contents == (
        {"type": "text_delta", "text": "🙂"},
        {"type": "text_delta", "text": "V>"},
        {"type": "text_delta", "text": "restored"},
    )
    assert not maps.restores_reply()


@pytest.mark.asyncio
async def test_schema_text_releases_settled_fields_and_restores_a_nested_json_string() -> None:
    maps: Final = GuardrailTokenMaps()
    maps.open_slot("privacy")
    maps.keep("privacy", {"<V>": 'A "B"\\C\n'})
    structured: Final = {"output_config": {"format": {"type": "json_schema"}}}
    nested: Final = json.dumps({"contact": "<V>"})
    opening: Final = json.dumps({"title": 'first\nline and "quote"'})[:-1] + ","
    rest: Final = '"body":' + json.dumps(nested) + "}"
    stop: Final = 'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'

    async def source() -> AsyncGenerator[str, None]:
        yield _frame("content_block_start", 0, "content_block", {"type": "text", "text": ""})
        for piece in (opening, *rest):
            yield _frame("content_block_delta", 0, "delta", {"type": "text_delta", "text": piece})
        yield stop

    async with aclosing(restored_messages_stream(source(), maps, structured)) as stream:
        _ = await anext(stream)
        assert anthropic_sse_frames((await anext(stream),))[0].event["delta"] == {"type": "text_delta", "text": opening}
        later: Final = [frame async for frame in stream]
    fields: Final = tuple(event.event.get("delta") for event in anthropic_sse_frames(later))
    pieces: Final = (piece["text"] for delta in fields if (piece := as_str_mapping(delta)) is not None)
    strings: Final = TypeAdapter(dict[str, str])
    restored: Final = strings.validate_json(opening + "".join(str(piece) for piece in pieces))
    assert strings.validate_json(restored["body"])["contact"] == 'A "B"\\C\n'


@pytest.mark.asyncio
async def test_a_native_error_preserves_the_partial_text_and_releases_the_request_map() -> None:
    maps: Final = GuardrailTokenMaps()
    maps.open_slot("privacy")
    maps.keep("privacy", {"<V>": "restored"})
    error: Final = 'event: error\ndata: {"type":"error","error":{"type":"overloaded_error","message":"busy"}}\n\n'

    async def source() -> AsyncGenerator[str, None]:
        yield _frame("content_block_start", 0, "content_block", {"type": "text", "text": ""})
        yield _frame("content_block_delta", 0, "delta", {"type": "text_delta", "text": "<V> then <"})
        yield error

    received: Final = [frame async for frame in restored_messages_stream(source(), maps, {})]
    events: Final = anthropic_sse_frames(received)
    assert tuple(event.event.get("delta") for event in events[1:-1]) == (
        {"type": "text_delta", "text": "restored then "},
        {"type": "text_delta", "text": "<"},
    )
    assert received[-1].endswith(error)
    assert not maps.restores_reply()
