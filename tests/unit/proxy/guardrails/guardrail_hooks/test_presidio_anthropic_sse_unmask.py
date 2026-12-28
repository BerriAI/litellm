"""Regression tests for Anthropic /v1/messages output_parse_pii streaming restore.

Issue 42476: native ``/v1/messages`` streams reach Presidio as raw SSE bytes.
A placeholder is often split across ``text_delta`` events and HTTP chunks, so
restore has to hold an unfinished suffix instead of rewriting each frame alone.
"""

import json
from collections.abc import AsyncIterator, Sequence
from typing import Final

import pytest

from litellm.proxy.guardrails.guardrail_hooks.presidio import OPTIONAL_PresidioPIIMasking

_PLACEHOLDER: Final = "<PERSON_1>"
_RESTORED_NAME: Final = "John Smith"
_MASKED_SENTENCE: Final = f"My colleague {_PLACEHOLDER} ships software."
_RESTORED_SENTENCE: Final = f"My colleague {_RESTORED_NAME} ships software."
_REQUEST: Final = {"metadata": {"pii_tokens": {_PLACEHOLDER: _RESTORED_NAME}}}


def _sse_event(event: dict[str, object], newline: str = "\n") -> bytes:
    payload: Final = json.dumps(event, separators=(",", ":"))
    return f"event: {event['type']}{newline}data: {payload}{newline}{newline}".encode()


def _text_stream(
    deltas: Sequence[str],
    *,
    newline: str = "\n",
    prefix_events: Sequence[dict[str, object]] = (),
    suffix_events: Sequence[dict[str, object]] = (),
    index: int = 0,
) -> bytes:
    events: Final = (
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": "claude-haiku-4-5",
                "stop_reason": None,
                "usage": {"input_tokens": 8, "output_tokens": 0},
            },
        },
        *prefix_events,
        {"type": "content_block_start", "index": index, "content_block": {"type": "text", "text": ""}},
        *(
            {"type": "content_block_delta", "index": index, "delta": {"type": "text_delta", "text": delta}}
            for delta in deltas
        ),
        {"type": "content_block_stop", "index": index},
        *suffix_events,
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 12},
        },
        {"type": "message_stop"},
    )
    return b"".join(_sse_event(event, newline=newline) for event in events)


def _assembled_text_deltas(stream_bytes: bytes, index: int | None = None) -> str:
    texts: list[str] = []
    for raw_event in stream_bytes.decode("utf-8").replace("\r\n", "\n").split("\n\n"):
        data_line: str | None = next(
            (line[5:].strip() for line in raw_event.split("\n") if line.startswith("data:")), None
        )
        if data_line is None:
            continue
        payload: object = json.loads(data_line)
        if not isinstance(payload, dict) or payload.get("type") != "content_block_delta":
            continue
        if index is not None and payload.get("index") != index:
            continue
        delta: object = payload.get("delta")
        if isinstance(delta, dict) and delta.get("type") == "text_delta" and isinstance(delta.get("text"), str):
            texts.append(delta["text"])
    return "".join(texts)


async def _unmasked_bytes(chunks: Sequence[bytes]) -> bytes:
    guardrail: Final = OPTIONAL_PresidioPIIMasking(mock_testing=True, output_parse_pii=True)

    async def stream() -> AsyncIterator[bytes]:
        for chunk in chunks:
            yield chunk

    collected: Final = [chunk async for chunk in guardrail._stream_pii_unmasking(stream(), dict(_REQUEST))]
    return b"".join(chunk if isinstance(chunk, bytes) else str(chunk).encode() for chunk in collected)


@pytest.mark.asyncio
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
async def test_split_placeholder_is_restored_on_anthropic_messages_sse(newline: str) -> None:
    stream_bytes: Final = _text_stream(("My colleague <PERSON", "_1> ships software."), newline=newline)
    assert _assembled_text_deltas(stream_bytes) == _MASKED_SENTENCE

    restored: Final = await _unmasked_bytes((stream_bytes,))

    assert _assembled_text_deltas(restored) == _RESTORED_SENTENCE
    assert _PLACEHOLDER not in restored.decode("utf-8")


@pytest.mark.asyncio
async def test_placeholder_split_across_http_chunks_and_frames_is_restored() -> None:
    stream_bytes: Final = _text_stream(("My colleague <PERSON", "_1> ships software."))
    split_at: Final = stream_bytes.index(b"<PERSON") + 4
    restored: Final = await _unmasked_bytes((stream_bytes[:split_at], stream_bytes[split_at:]))

    assert _assembled_text_deltas(restored) == _RESTORED_SENTENCE
    assert _PLACEHOLDER not in restored.decode("utf-8")


@pytest.mark.asyncio
async def test_thinking_block_is_left_intact_while_text_placeholder_is_restored() -> None:
    stream_bytes: Final = _text_stream(
        ("Hello <PERSON", "_1>"),
        prefix_events=(
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "thinking", "thinking": ""},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "thinking_delta", "thinking": "plan <PERSON_1>"},
            },
            {"type": "content_block_stop", "index": 0},
        ),
        index=1,
    )

    restored: Final = await _unmasked_bytes((stream_bytes,))
    decoded: Final = restored.decode("utf-8")

    assert "plan <PERSON_1>" in decoded
    assert _assembled_text_deltas(restored, index=1) == f"Hello {_RESTORED_NAME}"
    assert '"type":"thinking_delta"' in decoded.replace(" ", "")


@pytest.mark.asyncio
async def test_multi_text_stream_restores_each_text_block_around_tool_use() -> None:
    events: Final = (
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": "claude-haiku-4-5",
                "stop_reason": None,
                "usage": {"input_tokens": 8, "output_tokens": 0},
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Ask <PERSON"}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "_1> first."}},
        {"type": "content_block_stop", "index": 0},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "tool_use", "id": "tool_1", "name": "lookup", "input": {}},
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": '{"name":"<PERSON_1>"}'},
        },
        {"type": "content_block_stop", "index": 1},
        {"type": "content_block_start", "index": 2, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 2, "delta": {"type": "text_delta", "text": "Then <PERSON_1>."}},
        {"type": "content_block_stop", "index": 2},
        {"type": "message_stop"},
    )
    stream_bytes: Final = b"".join(_sse_event(event) for event in events)

    restored: Final = await _unmasked_bytes((stream_bytes,))
    decoded: Final = restored.decode("utf-8")

    assert _assembled_text_deltas(restored, index=0) == f"Ask {_RESTORED_NAME} first."
    assert _assembled_text_deltas(restored, index=2) == f"Then {_RESTORED_NAME}."
    assert "<PERSON_1>" in decoded
    assert "tool_use" in decoded
    assert "input_json_delta" in decoded


@pytest.mark.asyncio
async def test_non_streaming_style_complete_placeholder_still_restores_in_one_delta() -> None:
    stream_bytes: Final = _text_stream((_MASKED_SENTENCE,))

    restored: Final = await _unmasked_bytes((stream_bytes,))

    assert _assembled_text_deltas(restored) == _RESTORED_SENTENCE


@pytest.mark.asyncio
async def test_non_streaming_anthropic_message_restores_placeholders() -> None:
    from unittest.mock import MagicMock

    guardrail: Final = OPTIONAL_PresidioPIIMasking(mock_testing=True, output_parse_pii=True)
    response: Final = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-4-5",
        "content": [{"type": "text", "text": _MASKED_SENTENCE}],
        "stop_reason": "end_turn",
    }

    restored: Final = await guardrail.async_post_call_success_hook(
        data=dict(_REQUEST),
        user_api_key_dict=MagicMock(),
        response=response,  # type: ignore[arg-type]
    )

    assert isinstance(restored, dict)
    content: Final = restored.get("content")
    assert isinstance(content, list)
    first_block: Final = content[0]
    assert isinstance(first_block, dict)
    assert first_block.get("text") == _RESTORED_SENTENCE


@pytest.mark.asyncio
async def test_anthropic_passthrough_stream_runs_presidio_unmask_hook() -> None:
    from unittest.mock import MagicMock, patch

    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import _stream_with_post_call_guardrails

    stream_bytes: Final = _text_stream(("My colleague <PERSON", "_1> ships software."))

    async def upstream() -> AsyncIterator[bytes]:
        yield stream_bytes

    guardrail: Final = OPTIONAL_PresidioPIIMasking(mock_testing=True, output_parse_pii=True)

    async def hook(
        *, user_api_key_dict: object, response: AsyncIterator[object], request_data: dict
    ) -> AsyncIterator[object]:
        async for chunk in guardrail.async_post_call_streaming_iterator_hook(
            user_api_key_dict=user_api_key_dict,  # type: ignore[arg-type]
            response=response,
            request_data=request_data,
        ):
            yield chunk

    proxy_logging_obj: Final = MagicMock()
    proxy_logging_obj.needs_iterator_wrap.return_value = True
    proxy_logging_obj.async_post_call_streaming_iterator_hook = hook

    with patch("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_obj):
        restored: Final = b"".join(
            [
                chunk
                async for chunk in _stream_with_post_call_guardrails(
                    stream=upstream(),
                    request_data=dict(_REQUEST),
                    user_api_key_dict=MagicMock(),
                    url="https://api.anthropic.com/v1/messages",
                )
            ]
        )

    assert _assembled_text_deltas(restored) == _RESTORED_SENTENCE


@pytest.mark.asyncio
async def test_non_messages_anthropic_passthrough_stream_is_not_wrapped() -> None:
    from unittest.mock import MagicMock, patch

    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import _stream_with_post_call_guardrails

    stream_bytes: Final = b'{"ok":true}'

    async def upstream() -> AsyncIterator[bytes]:
        yield stream_bytes

    proxy_logging_obj: Final = MagicMock()
    proxy_logging_obj.needs_iterator_wrap.return_value = True

    with patch("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_obj):
        restored: Final = b"".join(
            [
                chunk
                async for chunk in _stream_with_post_call_guardrails(
                    stream=upstream(),
                    request_data=dict(_REQUEST),
                    user_api_key_dict=MagicMock(),
                    url="https://api.anthropic.com/v1/messages/count_tokens",
                )
            ]
        )

    proxy_logging_obj.async_post_call_streaming_iterator_hook.assert_not_called()
    assert restored == stream_bytes


