"""
Tests for AnthropicSSEStream, the object translate_completion_output_params_streaming
hands to the proxy for /v1/messages streaming. It must emit the same SSE bytes as
the wrapper's async_anthropic_sse_wrapper, propagate aclose into it, and expose the
wrapper's chunks/messages/model so disconnect-time partial billing can read them.
"""

from datetime import datetime
from typing import Final
from unittest.mock import MagicMock

import pytest

from litellm.llms.anthropic.pass_through.adapters.streaming_iterator import (
    AnthropicSSEStream,
    AnthropicStreamWrapper,
)
from litellm.types.utils import Delta, StreamingChoices


def _make_chunk(delta: Delta, finish_reason: str | None = None) -> MagicMock:
    chunk = MagicMock()
    chunk.choices = [StreamingChoices(finish_reason=finish_reason, index=0, delta=delta, logprobs=None)]
    chunk.usage = None
    chunk._hidden_params = {}
    return chunk


class _AsyncStream:
    def __init__(self, items: list[MagicMock]):
        self._it = iter(items)
        self.chunks = list(items)
        self.messages: list[dict] = [{"role": "user", "content": "hi"}]

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self._it)
        except StopIteration:
            raise StopAsyncIteration


def _streamed_events() -> AnthropicSSEStream:
    upstream: Final = _AsyncStream(
        [
            _make_chunk(Delta(content="Once")),
            _make_chunk(Delta(content=" upon"), finish_reason="stop"),
        ]
    )
    wrapper: Final = AnthropicStreamWrapper(completion_stream=upstream, model="gpt-4o-mini")
    wrapper._message_id = "msg_test"
    return AnthropicSSEStream(wrapper)


@pytest.mark.asyncio
async def test_sse_stream_yields_identical_bytes_to_the_wrappers_sse_wrapper():
    upstream_a: Final = _AsyncStream(
        [_make_chunk(Delta(content="Once")), _make_chunk(Delta(content=" upon"), finish_reason="stop")]
    )
    wrapper_a: Final = AnthropicStreamWrapper(completion_stream=upstream_a, model="gpt-4o-mini")
    wrapper_a._message_id = "msg_test"
    expected: Final = [event async for event in wrapper_a.async_anthropic_sse_wrapper()]

    actual: Final = [event async for event in _streamed_events()]

    assert actual == expected


@pytest.mark.asyncio
async def test_sse_stream_aclose_ends_the_wrapped_stream():
    stream: Final = _streamed_events()

    first: Final = await stream.__anext__()
    assert first.startswith(b"event: message_start")
    await stream.aclose()
    with pytest.raises(StopAsyncIteration):
        await stream.__anext__()


def test_sse_stream_exposes_chunks_messages_and_model():
    stream: Final = _streamed_events()

    assert stream.model == "gpt-4o-mini"
    assert stream.messages == [{"role": "user", "content": "hi"}]
    chunks: Final = stream.chunks
    assert isinstance(chunks, list) and len(chunks) == 2


def test_bridged_stream_carries_the_chat_streams_provider_headers_to_the_proxy():
    from litellm.llms.anthropic.pass_through.adapters.handler import ANTHROPIC_ADAPTER
    from litellm.router_utils.add_retry_fallback_headers import get_hidden_params_dict

    provider_headers: Final = {"llm_provider-x-firerouter-served-model": "served-model-1"}
    upstream: Final = _AsyncStream([_make_chunk(Delta(content="hi"), finish_reason="stop")])
    upstream._hidden_params = {"additional_headers": provider_headers, "model_id": "chat-deployment"}

    stream: Final = ANTHROPIC_ADAPTER.translate_completion_output_params_streaming(upstream, model="test-model")

    assert get_hidden_params_dict(stream) == {"additional_headers": provider_headers}
    assert (
        get_hidden_params_dict(
            ANTHROPIC_ADAPTER.translate_completion_output_params_streaming(
                _AsyncStream([_make_chunk(Delta(content="hi"), finish_reason="stop")]), model="test-model"
            )
        )
        == {}
    )


def test_bridged_stream_keeps_its_provider_headers_when_the_response_cache_wraps_it():
    from litellm.caching.caching_handler import LLMCachingHandler
    from litellm.llms.anthropic.pass_through.adapters.handler import ANTHROPIC_ADAPTER
    from litellm.llms.anthropic.pass_through.messages.response_cache import AnthropicMessagesStreamCacheWriter
    from litellm.router_utils.add_retry_fallback_headers import get_hidden_params_dict

    provider_headers: Final = {"llm_provider-x-firerouter-served-model": "served-model-1"}
    upstream: Final = _AsyncStream([_make_chunk(Delta(content="hi"), finish_reason="stop")])
    upstream._hidden_params = {"additional_headers": provider_headers}
    stream: Final = ANTHROPIC_ADAPTER.translate_completion_output_params_streaming(upstream, model="test-model")
    assert isinstance(stream, AnthropicSSEStream)

    cached: Final = AnthropicMessagesStreamCacheWriter(
        stream=stream,
        caching_handler=LLMCachingHandler(
            original_function=lambda: None, request_kwargs={}, start_time=datetime(2026, 1, 1)
        ),
    )

    assert get_hidden_params_dict(cached) == {"additional_headers": provider_headers}
