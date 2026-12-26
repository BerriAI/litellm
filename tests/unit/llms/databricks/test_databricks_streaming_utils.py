"""
Regression test for the databricks streaming chunk parser.

OpenAI-compatible servers (e.g. Vertex AI Model Garden vLLM endpoints) send a final
usage-only chunk with an empty `choices` list when `stream_options.include_usage` is
set. `chunk_parser` previously did `choices[0]` unconditionally, raising
`IndexError` -> `MidStreamFallbackError` and crashing the stream.
"""

import json
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.llms.databricks.streaming_utils import ModelResponseIterator
from litellm.types.utils import ModelResponseStream


def test_chunk_parser_handles_empty_choices_usage_chunk():
    """A usage-only final chunk (empty choices) must not raise IndexError."""
    iterator = ModelResponseIterator(streaming_response=None, sync_stream=True)
    usage_only_chunk = {
        "id": "chatcmpl-x",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "m",
        "choices": [],
        "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28},
    }

    result = iterator.chunk_parser(chunk=usage_only_chunk)

    assert result.choices == []
    assert (result.usage.prompt_tokens, result.usage.completion_tokens) == (20, 8)


def test_chunk_parser_empty_choices_without_usage():
    """An empty-choices chunk with no usage block carries no usage, no error."""
    iterator = ModelResponseIterator(streaming_response=None, sync_stream=True)
    chunk = {
        "id": "chatcmpl-x",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "m",
        "choices": [],
    }

    result = iterator.chunk_parser(chunk=chunk)

    assert result.choices == []
    assert getattr(result, "usage", None) is None


def test_chunk_parser_keeps_cached_tokens_on_usage_only_chunk():
    iterator = ModelResponseIterator(streaming_response=None, sync_stream=True)
    usage_only_chunk = {
        "id": "chatcmpl-x",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "m",
        "choices": [],
        "usage": {
            "prompt_tokens": 340,
            "completion_tokens": 1,
            "total_tokens": 341,
            "prompt_tokens_details": {"cached_tokens": 320},
        },
    }

    result = iterator.chunk_parser(chunk=usage_only_chunk)

    assert result.usage.prompt_tokens_details.cached_tokens == 320


def _sse_event(body: dict[str, object]) -> bytes:
    return f"data: {json.dumps(body)}\n\n".encode()


@pytest.mark.respx(assert_all_called=True)
def test_stream_usage_after_finish_chunk_reaches_the_caller(respx_mock: respx.MockRouter) -> None:
    chunk_header: Final = {"id": "chatcmpl-x", "object": "chat.completion.chunk", "created": 1, "model": "sabia-3"}
    stream_body: Final = b"".join(
        (
            _sse_event({**chunk_header, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "144"}}]}),
            _sse_event({**chunk_header, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
            _sse_event(
                {
                    **chunk_header,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 340,
                        "completion_tokens": 1,
                        "total_tokens": 341,
                        "prompt_tokens_details": {"cached_tokens": 320},
                    },
                }
            ),
            b"data: [DONE]\n\n",
        )
    )
    respx_mock.post("http://upstream.test/chat/completions").mock(
        return_value=httpx.Response(200, headers={"content-type": "text/event-stream"}, content=stream_body)
    )

    stream: Final = litellm.completion(
        model="maritalk/sabia-3",
        api_base="http://upstream.test",
        api_key="sk-test",
        messages=[{"role": "user", "content": "What is 12*12?"}],
        stream=True,
        stream_options={"include_usage": True},
    )
    usages: Final = [chunk.usage for chunk in stream if getattr(chunk, "usage", None)]

    assert [(usage.prompt_tokens, usage.prompt_tokens_details.cached_tokens) for usage in usages] == [(340, 320)]


def _reasoning_then_two_tool_calls_stream() -> bytes:
    chunk_header: Final = {"id": "chatcmpl-x", "object": "chat.completion.chunk", "created": 1, "model": "m"}

    def tool_call(index: int, name: str) -> dict[str, object]:
        return {
            "index": index,
            "id": f"call_{name}",
            "type": "function",
            "function": {"name": name, "arguments": '{"city": "Paris"}'},
        }

    deltas: Final = (
        {"role": "assistant", "reasoning_content": "Look up "},
        {"reasoning_content": "both values."},
        {"tool_calls": [tool_call(0, "get_weather"), tool_call(1, "get_time")]},
    )
    return b"".join(
        (
            *(_sse_event({**chunk_header, "choices": [{"index": 0, "delta": delta}]}) for delta in deltas),
            _sse_event({**chunk_header, "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}),
            _sse_event(
                {
                    **chunk_header,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 85,
                        "completion_tokens": 64,
                        "total_tokens": 149,
                        "completion_tokens_details": {"reasoning_tokens": 40},
                    },
                }
            ),
            b"data: [DONE]\n\n",
        )
    )


@pytest.mark.respx(assert_all_called=True)
def test_stream_relays_reasoning_and_every_parallel_tool_call(respx_mock: respx.MockRouter) -> None:
    respx_mock.post("http://upstream.test/chat/completions").mock(
        return_value=httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=_reasoning_then_two_tool_calls_stream()
        )
    )

    chunks: Final = list(litellm.completion(**_STREAM_ARGS))
    deltas: Final = [chunk.choices[0].delta for chunk in chunks if chunk.choices]
    usages: Final = [chunk.usage for chunk in chunks if getattr(chunk, "usage", None)]

    assert "".join(getattr(delta, "reasoning_content", None) or "" for delta in deltas) == "Look up both values."
    assert [(call.index, call.function.name) for delta in deltas for call in delta.tool_calls or []] == [
        (0, "get_weather"),
        (1, "get_time"),
    ]
    assert [chunk.choices[0].finish_reason for chunk in chunks if chunk.choices][-1] == "tool_calls"
    assert [usage.completion_tokens_details.reasoning_tokens for usage in usages] == [40]


def _stream_with_sse_fields(fields: str) -> bytes:
    chunk_header: Final = {"id": "chatcmpl-x", "object": "chat.completion.chunk", "created": 1, "model": "m"}
    events: Final = (
        {**chunk_header, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}}]},
        {**chunk_header, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {**chunk_header, "choices": [], "usage": {"prompt_tokens": 74, "completion_tokens": 52, "total_tokens": 126}},
    )
    return "".join(f"{fields.format(n=n)}data: {json.dumps(event)}\n\n" for n, event in enumerate(events, 1)).encode()


_STREAM_ARGS: Final = {
    "model": "maritalk/sabia-3",
    "api_base": "http://upstream.test",
    "api_key": "sk-test",
    "messages": [{"role": "user", "content": "Reply with the single word: ok"}],
    "stream": True,
    "stream_options": {"include_usage": True},
}

_ID_EVENT_RETRY_AND_COMMENT: Final = "id: {n}\nevent: message\nretry: 3000\n: keep-alive\n"


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    "fields",
    [_ID_EVENT_RETRY_AND_COMMENT, "x-trace: {n}\n", "id\n"],
    ids=["id-event-retry-comment", "unknown-field", "bare-field-name"],
)
def test_stream_usage_survives_sse_non_data_fields(respx_mock: respx.MockRouter, fields: str) -> None:
    respx_mock.post("http://upstream.test/chat/completions").mock(
        return_value=httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=_stream_with_sse_fields(fields)
        )
    )

    stream: Final = litellm.completion(**_STREAM_ARGS)
    usages: Final = [chunk.usage for chunk in stream if getattr(chunk, "usage", None)]

    assert [(usage.prompt_tokens, usage.completion_tokens) for usage in usages] == [(74, 52)]


def _text_finish_and_prompt_tokens(chunk: object) -> tuple[str | None, str | None, int | None]:
    if not isinstance(chunk, ModelResponseStream):
        return ("unparsed", None, None)
    usage: Final = getattr(chunk, "usage", None)
    prompt_tokens: Final = usage.prompt_tokens if usage is not None else None
    if not chunk.choices:
        return (None, None, prompt_tokens)
    return (chunk.choices[0].delta.content, chunk.choices[0].finish_reason, prompt_tokens)


@pytest.mark.asyncio
async def test_async_stream_skips_sse_non_data_fields_and_keeps_the_usage_chunk():
    async def lines():
        for line in _stream_with_sse_fields(_ID_EVENT_RETRY_AND_COMMENT).decode().split("\n"):
            yield line

    chunks: Final = [chunk async for chunk in ModelResponseIterator(streaming_response=lines(), sync_stream=False)]
    assert [_text_finish_and_prompt_tokens(chunk) for chunk in chunks] == [
        ("ok", None, None),
        (None, "stop", None),
        (None, None, 74),
    ]


def test_chunk_parser_keeps_usage_on_the_finish_chunk():
    iterator: Final = ModelResponseIterator(streaming_response=None, sync_stream=True)

    result: Final = iterator.chunk_parser(
        chunk={
            "id": "chatcmpl-x",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "m",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 340, "completion_tokens": 1, "total_tokens": 341},
        }
    )

    assert _text_finish_and_prompt_tokens(result) == (None, "stop", 340)


_SSE_LINES_WITH_BLANK_SEPARATORS: Final = (
    'data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"m",'
    '"choices":[{"index":0,"delta":{"content":"144"},"finish_reason":null}]}',
    "",
    'data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"m",'
    '"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}',
    "",
    "data: {not json",
    "",
    'data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[],'
    '"usage":{"prompt_tokens":340,"completion_tokens":1,"total_tokens":341}}',
    "",
    "data: [DONE]",
    "",
)


@pytest.mark.asyncio
async def test_async_stream_skips_blank_sse_lines_and_keeps_the_usage_chunk():
    async def lines():
        for line in _SSE_LINES_WITH_BLANK_SEPARATORS:
            yield line

    chunks: Final = [chunk async for chunk in ModelResponseIterator(streaming_response=lines(), sync_stream=False)]

    assert [_text_finish_and_prompt_tokens(chunk) for chunk in chunks] == [
        ("144", None, None),
        (None, "stop", None),
        ("unparsed", None, None),
        (None, None, 340),
    ]


class _UnreadableChunk(ValueError):
    pass


def test_sync_stream_value_error_surfaces_as_runtime_error():
    def lines():
        yield _SSE_LINES_WITH_BLANK_SEPARATORS[0]
        raise _UnreadableChunk("unreadable chunk")

    with pytest.raises(RuntimeError, match="unreadable chunk"):
        list(ModelResponseIterator(streaming_response=lines(), sync_stream=True))


@pytest.mark.asyncio
async def test_async_stream_value_error_surfaces_as_runtime_error():
    async def lines():
        yield _SSE_LINES_WITH_BLANK_SEPARATORS[0]
        raise _UnreadableChunk("unreadable chunk")

    with pytest.raises(RuntimeError, match="unreadable chunk"):
        [chunk async for chunk in ModelResponseIterator(streaming_response=lines(), sync_stream=False)]


@pytest.mark.asyncio
async def test_async_stream_without_done_marker_ends_after_the_last_chunk():
    async def lines():
        for line in _SSE_LINES_WITH_BLANK_SEPARATORS[:4]:
            yield line

    chunks: Final = [chunk async for chunk in ModelResponseIterator(streaming_response=lines(), sync_stream=False)]

    assert [_text_finish_and_prompt_tokens(chunk)[:2] for chunk in chunks] == [("144", None), (None, "stop")]
