import asyncio
import json
from typing import Any, AsyncIterator, Dict, Final, List

import pytest
import pytest_asyncio


import datetime
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence

import httpx
import respx

import litellm
from litellm import Router
from litellm._internal_context import in_post_response_phase
from litellm.caching.caching import Cache, CacheMode, LiteLLMCacheType
from litellm.caching.caching_handler import _PENDING_CACHE_WRITES, LLMCachingHandler, in_memory_cache_obj
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.caching.redis_cache import RedisCache
from litellm.constants import EXACT_CACHE_NO_PARTITION, EXACT_CACHE_PARTITION_METADATA_KEY
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.hidden_params import get_hidden_params
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.litellm_core_utils.tool_fields import truncate_tool_name
from litellm.llms.anthropic.messages.native import handler
from litellm.llms.anthropic.messages.native.response_cache import (
    AnthropicMessagesStreamCacheWriter,
    CachedAnthropicMessagesStreamIterator,
)

STREAM_EVENTS: List[bytes] = [
    b'event: message_start\ndata: {"type": "message_start", "message": {"id": "msg_stream_1", "type": "message", '
    b'"role": "assistant", "model": "claude-sonnet-4-5", "content": [], "stop_reason": null, '
    b'"usage": {"input_tokens": 10, "output_tokens": 0}}}\n\n',
    b'event: content_block_start\ndata: {"type": "content_block_start", "index": 0, '
    b'"content_block": {"type": "text", "text": ""}}\n\n',
    b'event: content_block_delta\ndata: {"type": "content_block_delta", "index": 0, '
    b'"delta": {"type": "text_delta", "text": "ALPHA"}}\n\n',
    b'event: content_block_stop\ndata: {"type": "content_block_stop", "index": 0}\n\n',
    b'event: message_delta\ndata: {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, '
    b'"usage": {"output_tokens": 3}}\n\n',
    b'event: message_stop\ndata: {"type": "message_stop"}\n\n',
]


def _anthropic_response(message_id: str, text: str) -> Dict[str, Any]:
    return {
        "id": message_id,
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5",
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 3},
    }


class _CountingHandler:
    """Stands in for the provider dispatch so cache hits are observable as skipped calls."""

    def __init__(self, results: List[Any]) -> None:
        self.results = results
        self.calls: List[Dict[str, Any]] = []

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.results[min(len(self.calls) - 1, len(self.results) - 1)]


async def _byte_stream(chunks: List[bytes]) -> AsyncIterator[bytes]:
    for chunk in chunks:
        yield chunk


async def _collect(stream: AsyncIterator[bytes]) -> List[bytes]:
    return [chunk async for chunk in stream]


@pytest_asyncio.fixture(autouse=True, loop_scope="function")
async def _drain_logging_worker():
    yield
    await GLOBAL_LOGGING_WORKER.flush()


@pytest.fixture
def local_cache():
    previous_cache = litellm.cache
    litellm.cache = Cache(type=LiteLLMCacheType.LOCAL)
    yield litellm.cache
    litellm.cache = previous_cache


@pytest.fixture
def request_kwargs() -> Dict[str, Any]:
    return {
        "model": "anthropic/claude-sonnet-4-5",
        "custom_llm_provider": "anthropic",
        "api_key": "fake-key",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "which greek letter?"}],
    }


@pytest.mark.asyncio
async def test_non_streaming_request_is_served_from_cache(local_cache, request_kwargs, monkeypatch):
    fake_handler = _CountingHandler([_anthropic_response("msg_1", "ALPHA"), _anthropic_response("msg_2", "BETA")])
    monkeypatch.setattr(handler, "anthropic_messages_handler", fake_handler)

    first = await handler.anthropic_messages(**request_kwargs)
    await asyncio.sleep(0)
    second = await handler.anthropic_messages(**request_kwargs)

    assert len(fake_handler.calls) == 1
    assert first == second
    assert second["content"][0]["text"] == "ALPHA"


@pytest.mark.asyncio
async def test_cache_key_separates_different_system_prompts(local_cache, request_kwargs, monkeypatch):
    """`system` has no OpenAI equivalent; if it is dropped from the cache key the
    second request is answered with the first system prompt's response."""
    fake_handler = _CountingHandler([_anthropic_response("msg_1", "ALPHA"), _anthropic_response("msg_2", "BETA")])
    monkeypatch.setattr(handler, "anthropic_messages_handler", fake_handler)

    first = await handler.anthropic_messages(**request_kwargs, system="Always answer ALPHA")
    await asyncio.sleep(0)
    second = await handler.anthropic_messages(**request_kwargs, system="Always answer BETA")

    assert len(fake_handler.calls) == 2
    assert first["content"][0]["text"] == "ALPHA"
    assert second["content"][0]["text"] == "BETA"


@pytest.mark.parametrize("anthropic_param", [{"top_k": 5}, {"stop_sequences": ["STOP"]}])
@pytest.mark.asyncio
async def test_cache_key_separates_anthropic_native_params(local_cache, request_kwargs, monkeypatch, anthropic_param):
    fake_handler = _CountingHandler([_anthropic_response("msg_1", "ALPHA"), _anthropic_response("msg_2", "BETA")])
    monkeypatch.setattr(handler, "anthropic_messages_handler", fake_handler)

    await handler.anthropic_messages(**request_kwargs)
    await asyncio.sleep(0)
    await handler.anthropic_messages(**request_kwargs, **anthropic_param)

    assert len(fake_handler.calls) == 2


TOOL_USE_WITHOUT_ARGUMENTS_EVENTS: Final[List[bytes]] = [
    STREAM_EVENTS[0],
    b'event: content_block_start\ndata: {"type": "content_block_start", "index": 0, '
    b'"content_block": {"type": "tool_use", "id": "toolu_1", "name": "get_time", "input": {}}}\n\n',
    b'event: content_block_delta\ndata: {"type": "content_block_delta", "index": 0, '
    b'"delta": {"type": "input_json_delta", "partial_json": ""}}\n\n',
    STREAM_EVENTS[3],
    b'event: message_delta\ndata: {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, '
    b'"usage": {"output_tokens": 3}}\n\n',
    STREAM_EVENTS[5],
]

CRLF_STREAM_IN_ONE_CHUNK: Final[List[bytes]] = [b"".join(STREAM_EVENTS).replace(b"\n", b"\r\n")]

LINE_SEPARATOR_TEXT_EVENTS: Final[List[bytes]] = [
    *STREAM_EVENTS[:2],
    b"event: content_block_delta\ndata: "
    + json.dumps(
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "A B"}},
        ensure_ascii=False,
    ).encode()
    + b"\n\n",
    *STREAM_EVENTS[3:],
]

NON_JSON_DATA_LINE_EVENTS: Final[List[bytes]] = [STREAM_EVENTS[0], b"data: [DONE]\n\n", *STREAM_EVENTS[1:]]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "events",
    [
        STREAM_EVENTS,
        TOOL_USE_WITHOUT_ARGUMENTS_EVENTS,
        CRLF_STREAM_IN_ONE_CHUNK,
        LINE_SEPARATOR_TEXT_EVENTS,
        NON_JSON_DATA_LINE_EVENTS,
    ],
    ids=["text", "tool-use-without-arguments", "crlf-in-one-chunk", "line-separator-in-text", "non-json-data-line"],
)
async def test_streaming_request_is_replayed_from_cache(local_cache, request_kwargs, monkeypatch, events):
    fake_handler = _CountingHandler([_byte_stream(events), _byte_stream([b"event: never_used\n\n"])])
    monkeypatch.setattr(handler, "anthropic_messages_handler", fake_handler)

    first = await _collect(await handler.anthropic_messages(**request_kwargs, stream=True))
    await asyncio.sleep(0)
    second_stream = await handler.anthropic_messages(**request_kwargs, stream=True)
    second = await _collect(second_stream)

    assert len(fake_handler.calls) == 1
    assert first == events
    assert second == events
    assert second_stream._hidden_params["cache_hit"] is True


@pytest.mark.asyncio
async def test_streaming_cache_is_not_shared_with_non_streaming(local_cache, request_kwargs, monkeypatch):
    fake_handler = _CountingHandler([_byte_stream(STREAM_EVENTS), _anthropic_response("msg_2", "ALPHA")])
    monkeypatch.setattr(handler, "anthropic_messages_handler", fake_handler)

    await _collect(await handler.anthropic_messages(**request_kwargs, stream=True))
    non_streaming = await handler.anthropic_messages(**request_kwargs)

    assert len(fake_handler.calls) == 2
    assert non_streaming["content"][0]["text"] == "ALPHA"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "empty_events",
    [
        [STREAM_EVENTS[0], STREAM_EVENTS[4], STREAM_EVENTS[5]],
        [STREAM_EVENTS[0], STREAM_EVENTS[1], STREAM_EVENTS[3], STREAM_EVENTS[4], STREAM_EVENTS[5]],
    ],
    ids=["no-blocks", "only-an-empty-text-block"],
)
async def test_stream_without_output_is_not_cached(local_cache, request_kwargs, monkeypatch, empty_events):
    fake_handler = _CountingHandler(
        [_byte_stream(empty_events), _byte_stream(STREAM_EVENTS), _byte_stream([b"event: never_used\n\n"])]
    )
    monkeypatch.setattr(handler, "anthropic_messages_handler", fake_handler)

    empty = await _collect(await handler.anthropic_messages(**request_kwargs, stream=True))
    await asyncio.sleep(0)
    refilled = await _collect(await handler.anthropic_messages(**request_kwargs, stream=True))
    await asyncio.sleep(0)
    replayed = await _collect(await handler.anthropic_messages(**request_kwargs, stream=True))

    assert empty == empty_events
    assert refilled == STREAM_EVENTS
    assert replayed == STREAM_EVENTS
    assert len(fake_handler.calls) == 2


@pytest.mark.asyncio
async def test_failed_stream_is_not_cached(local_cache, request_kwargs, monkeypatch):
    error_events = STREAM_EVENTS[:3] + [
        b'event: error\ndata: {"type": "error", "error": {"type": "overloaded_error", "message": "overloaded"}}\n\n'
    ]
    fake_handler = _CountingHandler([_byte_stream(error_events), _byte_stream(STREAM_EVENTS)])
    monkeypatch.setattr(handler, "anthropic_messages_handler", fake_handler)

    failed = await _collect(await handler.anthropic_messages(**request_kwargs, stream=True))
    replayed = await _collect(await handler.anthropic_messages(**request_kwargs, stream=True))

    assert failed == error_events
    assert len(fake_handler.calls) == 2
    assert replayed == STREAM_EVENTS


@pytest.mark.asyncio
async def test_multibyte_utf8_split_across_chunks_streams_and_caches(local_cache, request_kwargs, monkeypatch):
    """aiter_bytes() can split a multi-byte character across chunks; per-chunk
    strict decoding raised UnicodeDecodeError mid-stream and broke the client."""
    multibyte_delta = (
        'event: content_block_delta\ndata: {"type": "content_block_delta", "index": 0, '
        '"delta": {"type": "text_delta", "text": "ALPHA €"}}\n\n'
    ).encode("utf-8")
    split_at = multibyte_delta.index("€".encode("utf-8")) + 1
    chunks = STREAM_EVENTS[:2] + [multibyte_delta[:split_at], multibyte_delta[split_at:]] + STREAM_EVENTS[3:]
    fake_handler = _CountingHandler([_byte_stream(chunks), _byte_stream([b"event: never_used\n\n"])])
    monkeypatch.setattr(handler, "anthropic_messages_handler", fake_handler)

    first = await _collect(await handler.anthropic_messages(**request_kwargs, stream=True))
    await asyncio.sleep(0)
    second = await _collect(await handler.anthropic_messages(**request_kwargs, stream=True))

    assert len(fake_handler.calls) == 1
    assert first == chunks
    assert b"".join(second) == b"".join(chunks)


@pytest.mark.asyncio
async def test_message_stop_split_across_chunks_still_caches(local_cache, request_kwargs, monkeypatch):
    """The terminal `event: message_stop` line can arrive split across two
    chunks; per-chunk line matching missed it, so the stream was never stored."""
    stop_event = STREAM_EVENTS[-1]
    chunks = STREAM_EVENTS[:-1] + [stop_event[:10], stop_event[10:]]
    fake_handler = _CountingHandler([_byte_stream(chunks), _byte_stream([b"event: never_used\n\n"])])
    monkeypatch.setattr(handler, "anthropic_messages_handler", fake_handler)

    first = await _collect(await handler.anthropic_messages(**request_kwargs, stream=True))
    await asyncio.sleep(0)
    second = await _collect(await handler.anthropic_messages(**request_kwargs, stream=True))

    assert len(fake_handler.calls) == 1
    assert first == chunks
    assert b"".join(second) == b"".join(chunks)


@pytest.mark.asyncio
async def test_error_event_split_across_chunks_is_not_cached(local_cache, request_kwargs, monkeypatch):
    error_event = (
        b'event: error\ndata: {"type": "error", "error": {"type": "overloaded_error", "message": "overloaded"}}\n\n'
    )
    chunks = STREAM_EVENTS[:4] + [error_event[:8], error_event[8:]] + STREAM_EVENTS[4:]
    fake_handler = _CountingHandler([_byte_stream(chunks), _byte_stream(STREAM_EVENTS)])
    monkeypatch.setattr(handler, "anthropic_messages_handler", fake_handler)

    failed = await _collect(await handler.anthropic_messages(**request_kwargs, stream=True))
    replayed = await _collect(await handler.anthropic_messages(**request_kwargs, stream=True))

    assert failed == chunks
    assert len(fake_handler.calls) == 2
    assert replayed == STREAM_EVENTS


@pytest.mark.asyncio
async def test_abandoned_stream_is_not_cached(local_cache, request_kwargs, monkeypatch):
    fake_handler = _CountingHandler([_byte_stream(STREAM_EVENTS), _byte_stream(STREAM_EVENTS)])
    monkeypatch.setattr(handler, "anthropic_messages_handler", fake_handler)

    partial_stream = await handler.anthropic_messages(**request_kwargs, stream=True)
    await partial_stream.__anext__()
    await partial_stream.aclose()

    replayed = await _collect(await handler.anthropic_messages(**request_kwargs, stream=True))

    assert len(fake_handler.calls) == 2
    assert replayed == STREAM_EVENTS


@pytest.mark.asyncio
async def test_cached_stream_replay_logs_once_when_polled_after_exhaustion():
    from unittest.mock import AsyncMock, MagicMock, patch

    from litellm.llms.anthropic.messages.native.response_cache import (
        CachedAnthropicMessagesStreamIterator,
    )
    from litellm.proxy.pass_through_endpoints.streaming_handler import (
        PassThroughStreamingHandler,
    )

    logging_obj = MagicMock()
    logging_obj.model_call_details = {}
    iterator = CachedAnthropicMessagesStreamIterator(
        events=[event.decode("utf-8") for event in STREAM_EVENTS],
        litellm_logging_obj=logging_obj,
        request_body={"model": "claude-sonnet-4-5"},
    )

    with patch.object(
        PassThroughStreamingHandler,
        "route_streaming_logging_to_handler",
        new=AsyncMock(),
    ) as mock_route:
        assert await _collect(iterator) == STREAM_EVENTS
        for _ in range(2):
            with pytest.raises(StopAsyncIteration):
                await iterator.__anext__()
        await asyncio.sleep(0)

    mock_route.assert_called_once()


class _ReplayRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.logged: list[object] = []

    async def async_log_success_event(
        self,
        kwargs: dict[str, object],
        response_obj: object,
        start_time: datetime.datetime,
        end_time: datetime.datetime,
    ) -> None:
        self.logged.append(kwargs.get("completion_start_time"))


@pytest.mark.asyncio
async def test_cached_stream_replay_logs_when_its_first_event_was_replayed():
    recorder: Final = _ReplayRecorder()
    logging_obj: Final = LiteLLMLoggingObj(
        model="claude-sonnet-4-5",
        messages=[{"role": "user", "content": "which greek letter?"}],
        stream=True,
        call_type="anthropic_messages",
        start_time=datetime.datetime(2026, 10, 20, 12, 0, 0),
        litellm_call_id="cached-replay",
        function_id="cached-replay",
        dynamic_async_success_callbacks=[recorder],
    )
    logging_obj.update_environment_variables(
        model="claude-sonnet-4-5",
        user="",
        optional_params={},
        litellm_params={"custom_llm_provider": "anthropic"},
        custom_llm_provider="anthropic",
    )
    iterator: Final = CachedAnthropicMessagesStreamIterator(
        events=[event.decode("utf-8") for event in STREAM_EVENTS],
        litellm_logging_obj=logging_obj,
        request_body={"model": "claude-sonnet-4-5", "stream": True},
    )

    _ = await iterator.__anext__()
    first_event_at: Final = iterator.completion_start_time
    _ = await _collect(iterator)
    await GLOBAL_LOGGING_WORKER.flush()

    assert first_event_at is not None
    assert recorder.logged == [first_event_at]


class _HeldBackStream:
    has_buffered_provider_output = True

    def __aiter__(self) -> "_HeldBackStream":
        return self

    async def __anext__(self) -> bytes:
        raise StopAsyncIteration


class _AttributedStream:
    """Stream stub carrying the billing attributes the disconnect helper reads."""

    def __init__(self, chunks: list) -> None:
        self.chunks = [object()]
        self.messages = [{"role": "user", "content": "hi"}]
        self.model = "gpt-4o-mini"
        self._pending = list(chunks)

    def __aiter__(self) -> "_AttributedStream":
        return self

    async def __anext__(self) -> bytes:
        if not self._pending:
            raise StopAsyncIteration
        return self._pending.pop(0)


@pytest.mark.asyncio
async def test_cache_writer_exposes_inner_stream_billing_attributes(request_kwargs):
    caching_handler = LLMCachingHandler(
        original_function=handler.anthropic_messages,
        request_kwargs=dict(request_kwargs),
        start_time=datetime.datetime.now(),
    )
    inner = _AttributedStream(STREAM_EVENTS)
    writer = AnthropicMessagesStreamCacheWriter(stream=inner, caching_handler=caching_handler)

    assert writer.chunks is inner.chunks
    assert writer.messages is inner.messages
    assert writer.model == "gpt-4o-mini"
    assert await _collect(writer) == STREAM_EVENTS


@pytest.mark.asyncio
async def test_stream_cache_write_runs_in_post_response_phase(request_kwargs, monkeypatch):
    """Every event, message_stop included, is already with the client when the stream write
    runs, so it must not hold the stream open and the redis span it logs must detach from the
    request trace like the chat completions write does. The marker must not leak into the consumer."""
    phases: list[bool] = []
    write_started = asyncio.Event()
    release_write = asyncio.Event()

    class _PhaseRecordingCache:
        supported_call_types = ["anthropic_messages"]
        cache = None

        async def async_add_cache(self, result, dynamic_cache_object=None, **kwargs):
            phases.append(in_post_response_phase())
            write_started.set()
            await release_write.wait()

    monkeypatch.setattr(litellm, "cache", _PhaseRecordingCache())
    caching_handler = LLMCachingHandler(
        original_function=handler.anthropic_messages,
        request_kwargs=dict(request_kwargs),
        start_time=datetime.datetime.now(),
    )
    writer = AnthropicMessagesStreamCacheWriter(stream=_byte_stream(STREAM_EVENTS), caching_handler=caching_handler)

    collected = await asyncio.wait_for(_collect(writer), timeout=1)
    assert collected == STREAM_EVENTS, "the stream must close without waiting for the write"
    assert in_post_response_phase() is False, "the phase must not leak into the stream consumer"
    await asyncio.wait_for(write_started.wait(), timeout=1)
    release_write.set()
    assert phases == [True], "async_add_cache must observe the post-response phase"


def test_cache_writer_forwards_has_buffered_provider_output(request_kwargs):
    caching_handler = LLMCachingHandler(
        original_function=handler.anthropic_messages,
        request_kwargs=dict(request_kwargs),
        start_time=datetime.datetime.now(),
    )
    held_back = AnthropicMessagesStreamCacheWriter(stream=_HeldBackStream(), caching_handler=caching_handler)
    assert held_back.has_buffered_provider_output is True
    replayable = AnthropicMessagesStreamCacheWriter(stream=_byte_stream(STREAM_EVENTS), caching_handler=caching_handler)
    assert replayable.has_buffered_provider_output is False


_OPENAI_MODEL: Final = {"model": "openai/gpt-5.4-mini", "api_key": "fake-key"}
_SELF_HOSTED_MODEL: Final = {
    "model": "hosted_vllm/my-model",
    "api_base": "https://vllm.example.test/v1",
    "api_key": "fake-key",
}
_RESPONSES_URL: Final = r"https://api\.openai\.com/v1/responses"
_VLLM_CHAT_URL: Final = r"https://vllm\.example\.test/v1/chat/completions"
_RESPONSES_BODY: Final = {
    "id": "resp_1",
    "object": "response",
    "created_at": 1,
    "status": "completed",
    "model": "gpt-5.4-mini",
    "output": [
        {
            "type": "message",
            "id": "msg_1",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "ALPHA", "annotations": []}],
        }
    ],
    "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
}
_CHAT_BODY: Final = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1,
    "model": "my-model",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ALPHA"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}
_BRIDGED_MODELS: Final = [
    pytest.param(_OPENAI_MODEL, _RESPONSES_URL, _RESPONSES_BODY, id="responses-bridge"),
    pytest.param(_SELF_HOSTED_MODEL, _VLLM_CHAT_URL, _CHAT_BODY, id="chat-bridge"),
]


@pytest.fixture
def caller_cache_key() -> str:
    return f"caller-chosen-key-{uuid.uuid4().hex}"


async def _await_cache_writes() -> None:
    await asyncio.wait_for(asyncio.gather(*tuple(_PENDING_CACHE_WRITES)), timeout=10)


async def _bridged_messages_call(model_params: Mapping[str, object], cache_key: str | None) -> Mapping[str, object]:
    response: Final = await handler.anthropic_messages(
        **model_params,
        max_tokens=16,
        messages=[{"role": "user", "content": "which greek letter?"}],
        **({} if cache_key is None else {"cache_key": cache_key}),
    )
    await _await_cache_writes()
    return response


@pytest.mark.usefixtures("router_redis")
@pytest.mark.parametrize("model_params, upstream_url, upstream_body", _BRIDGED_MODELS)
@pytest.mark.asyncio
async def test_caller_cache_key_hit_on_a_bridged_model_returns_an_anthropic_message(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    caller_cache_key: str,
    model_params: Mapping[str, object],
    upstream_url: str,
    upstream_body: Mapping[str, object],
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "cache", Cache(type=LiteLLMCacheType.REDIS, url="redis://router-unit.example:6379/0"))
    upstream: Final = respx_mock.post(url__regex=upstream_url).mock(
        return_value=httpx.Response(200, json=dict(upstream_body))
    )

    fresh: Final = await _bridged_messages_call(model_params, caller_cache_key)
    cached: Final = await _bridged_messages_call(model_params, caller_cache_key)

    assert upstream.call_count == 1
    assert (fresh["type"], cached["type"]) == ("message", "message")
    assert cached["content"] == fresh["content"]


@pytest.mark.usefixtures("router_redis")
@pytest.mark.parametrize("model_params, upstream_url, upstream_body", _BRIDGED_MODELS)
@pytest.mark.asyncio
async def test_a_repeat_on_a_bridged_model_is_served_from_the_worker_copy_while_redis_is_down(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    caller_cache_key: str,
    model_params: Mapping[str, object],
    upstream_url: str,
    upstream_body: Mapping[str, object],
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    redis_backed: Final = Cache(type=LiteLLMCacheType.REDIS, url="redis://router-unit.example:6379/0")
    monkeypatch.setattr(litellm, "cache", redis_backed)
    upstream: Final = respx_mock.post(url__regex=upstream_url).mock(
        return_value=httpx.Response(200, json=dict(upstream_body))
    )

    fresh: Final = await _bridged_messages_call(model_params, caller_cache_key)
    assert isinstance(redis_backed.cache, RedisCache)
    redis_backed.cache.async_redis_conn_pool.connection_kwargs["server"].connected = False
    repeats: Final = [await _bridged_messages_call(model_params, caller_cache_key) for _ in range(2)]

    assert upstream.call_count == 1
    assert [repeat["type"] for repeat in repeats] == ["message", "message"]
    assert [repeat["content"] for repeat in repeats] == [fresh["content"], fresh["content"]]


class _RecordsReads(InMemoryCache):
    def __init__(self) -> None:
        super().__init__()
        self.keys_read: List[str] = []

    async def async_get_cache(self, key: str, **kwargs: object) -> object:
        self.keys_read.append(key)
        return await super().async_get_cache(key, **kwargs)


@pytest.mark.parametrize("sends_cache_key", [True, False], ids=["caller-cache-key", "no-cache-key"])
@pytest.mark.parametrize("model_params, upstream_url, upstream_body", _BRIDGED_MODELS)
@pytest.mark.asyncio
async def test_a_cached_repeat_on_a_bridged_model_reads_the_cache_once(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    caller_cache_key: str,
    model_params: Mapping[str, object],
    upstream_url: str,
    upstream_body: Mapping[str, object],
    sends_cache_key: bool,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    backend: Final = _RecordsReads()
    recorded_cache: Final = Cache(type=LiteLLMCacheType.LOCAL)
    recorded_cache.cache = backend
    monkeypatch.setattr(litellm, "cache", recorded_cache)
    upstream: Final = respx_mock.post(url__regex=upstream_url).mock(
        return_value=httpx.Response(200, json=dict(upstream_body))
    )

    cache_key: Final = caller_cache_key if sends_cache_key else None
    fresh: Final = await _bridged_messages_call(model_params, cache_key)
    reads_before_repeat: Final = len(backend.keys_read)
    repeat: Final = await _bridged_messages_call(model_params, cache_key)

    assert upstream.call_count == 1
    assert repeat["content"] == fresh["content"]
    assert len(backend.keys_read) - reads_before_repeat == 1


_TWO_TOOL_CALL_HISTORY: Final = [
    {"role": "user", "content": "what is the weather in paris and rome?"},
    {
        "role": "assistant",
        "content": [
            {"type": "tool_use", "id": "toolu_paris", "name": "get_weather", "input": {"city": "paris"}},
            {"type": "tool_use", "id": "toolu_rome", "name": "get_weather", "input": {"city": "rome"}},
        ],
    },
    {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "toolu_paris", "content": "sunny"},
            {"type": "tool_result", "tool_use_id": "toolu_rome", "content": "rainy"},
        ],
    },
]
_WEATHER_TOOL: Final = {
    "name": "get_weather",
    "description": "Current weather for a city",
    "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
}


async def _bridged_tool_history_call(model_params: Mapping[str, object], cache_key: str) -> Mapping[str, object]:
    response: Final = await handler.anthropic_messages(
        **model_params,
        max_tokens=16,
        messages=_TWO_TOOL_CALL_HISTORY,
        tools=[_WEATHER_TOOL],
        cache_key=cache_key,
    )
    await _await_cache_writes()
    return response


@pytest.mark.parametrize("model_params, upstream_url, upstream_body", _BRIDGED_MODELS)
@pytest.mark.usefixtures("local_cache")
@pytest.mark.asyncio
async def test_a_keyed_repeat_of_a_tool_history_within_max_messages_on_a_bridged_model_is_served_from_cache(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    caller_cache_key: str,
    model_params: Mapping[str, object],
    upstream_url: str,
    upstream_body: Mapping[str, object],
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    upstream: Final = respx_mock.post(url__regex=upstream_url).mock(
        return_value=httpx.Response(200, json=dict(upstream_body))
    )

    fresh: Final = await _bridged_tool_history_call(model_params, caller_cache_key)
    repeat: Final = await _bridged_tool_history_call(model_params, caller_cache_key)

    assert upstream.call_count == 1
    assert repeat["content"] == fresh["content"]


async def _bridged_stream_hidden_params(model_params: Mapping[str, object], cache_key: str) -> Mapping[str, object]:
    stream: Final = await handler.anthropic_messages(
        **model_params,
        max_tokens=16,
        messages=[{"role": "user", "content": "which greek letter?"}],
        cache_key=cache_key,
        stream=True,
    )
    await _collect(stream)
    await _await_cache_writes()
    return get_hidden_params(stream) or {}


@pytest.mark.parametrize("model_params, upstream_url, upstream_body", _BRIDGED_MODELS)
@pytest.mark.usefixtures("local_cache")
@pytest.mark.asyncio
async def test_a_streamed_cache_hit_on_a_bridged_model_reports_the_hit_and_its_cache_key(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    caller_cache_key: str,
    model_params: Mapping[str, object],
    upstream_url: str,
    upstream_body: Mapping[str, object],
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    upstream: Final = respx_mock.post(url__regex=upstream_url).mock(
        return_value=httpx.Response(200, json=dict(upstream_body))
    )

    await _bridged_messages_call(model_params, caller_cache_key)
    hidden_params: Final = await _bridged_stream_hidden_params(model_params, caller_cache_key)

    assert upstream.call_count == 1
    assert hidden_params.get("cache_hit") is True
    assert hidden_params.get("cache_key") == caller_cache_key


@pytest.mark.parametrize("model_params, upstream_url, upstream_body", _BRIDGED_MODELS)
@pytest.mark.usefixtures("local_cache")
@pytest.mark.asyncio
async def test_a_streamed_cache_hit_on_a_bridged_model_replays_the_cached_text_in_one_delta(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    caller_cache_key: str,
    model_params: Mapping[str, object],
    upstream_url: str,
    upstream_body: Mapping[str, object],
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    reply: Final = "alpha beta gamma delta"
    upstream: Final = respx_mock.post(url__regex=upstream_url).mock(
        return_value=httpx.Response(200, json=json.loads(json.dumps(upstream_body).replace("ALPHA", reply)))
    )

    await _bridged_messages_call(model_params, caller_cache_key)
    stream: Final = await handler.anthropic_messages(
        **model_params,
        max_tokens=16,
        messages=[{"role": "user", "content": "which greek letter?"}],
        cache_key=caller_cache_key,
        stream=True,
    )
    events: Final = b"".join(await _collect(stream))

    assert upstream.call_count == 1
    assert _text_deltas(_sse_payloads(events)) == (reply,)


class _WritesLandOnTheNextRead(InMemoryCache):
    def __init__(self) -> None:
        super().__init__()
        self.pending_writes: List[tuple[str, object, Dict[str, object]]] = []

    async def async_set_cache(self, key: str, value: object, **kwargs: object) -> None:
        self.pending_writes.append((key, value, kwargs))

    async def async_get_cache(self, key: str, **kwargs: object) -> object:
        if self.pending_writes:
            landed_key, landed_value, landed_kwargs = self.pending_writes.pop(0)
            self.set_cache(key=landed_key, value=landed_value, **landed_kwargs)
        return self.get_cache(key=key, **kwargs)


@pytest.mark.parametrize("model_params, upstream_url, upstream_body", _BRIDGED_MODELS)
@pytest.mark.asyncio
async def test_an_immediate_repeat_on_a_cache_with_slow_writes_is_served_from_cache(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    caller_cache_key: str,
    model_params: Mapping[str, object],
    upstream_url: str,
    upstream_body: Mapping[str, object],
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    slow_cache: Final = Cache(type=LiteLLMCacheType.LOCAL)
    slow_cache.cache = _WritesLandOnTheNextRead()
    monkeypatch.setattr(litellm, "cache", slow_cache)
    upstream: Final = respx_mock.post(url__regex=upstream_url).mock(
        return_value=httpx.Response(200, json=dict(upstream_body))
    )

    fresh: Final = await _bridged_messages_call(model_params, caller_cache_key)
    repeat: Final = await _bridged_messages_call(model_params, caller_cache_key)

    assert upstream.call_count == 1
    assert (fresh["type"], repeat["type"]) == ("message", "message")
    assert repeat["content"] == fresh["content"]


@pytest.mark.parametrize("model_params, upstream_url, upstream_body", _BRIDGED_MODELS)
@pytest.mark.asyncio
async def test_a_bridged_messages_call_is_cached_when_the_cache_skips_the_bridged_call_type(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    caller_cache_key: str,
    model_params: Mapping[str, object],
    upstream_url: str,
    upstream_body: Mapping[str, object],
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(
        litellm,
        "cache",
        Cache(type=LiteLLMCacheType.LOCAL, supported_call_types=["anthropic_messages", "aanthropic_messages"]),
    )
    upstream: Final = respx_mock.post(url__regex=upstream_url).mock(
        return_value=httpx.Response(200, json=dict(upstream_body))
    )

    fresh: Final = await _bridged_messages_call(model_params, caller_cache_key)
    cached: Final = await _bridged_messages_call(model_params, caller_cache_key)

    assert upstream.call_count == 1
    assert (fresh["type"], cached["type"]) == ("message", "message")
    assert cached["content"] == fresh["content"]


@pytest.mark.parametrize("model_params, upstream_url, upstream_body", _BRIDGED_MODELS)
@pytest.mark.asyncio
async def test_bridged_model_keeps_its_own_response_cache_when_messages_calls_are_not_cached(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    caller_cache_key: str,
    model_params: Mapping[str, object],
    upstream_url: str,
    upstream_body: Mapping[str, object],
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(
        litellm,
        "cache",
        Cache(type=LiteLLMCacheType.LOCAL, excluded_call_types=["anthropic_messages", "aanthropic_messages"]),
    )
    upstream: Final = respx_mock.post(url__regex=upstream_url).mock(
        return_value=httpx.Response(200, json=dict(upstream_body))
    )

    fresh: Final = await _bridged_messages_call(model_params, caller_cache_key)
    cached: Final = await _bridged_messages_call(model_params, caller_cache_key)

    assert upstream.call_count == 1
    assert (fresh["type"], cached["type"]) == ("message", "message")
    assert cached["content"] == fresh["content"]


_QDRANT_URL: Final = "https://qdrant.example.test"
_QDRANT_COLLECTION: Final = f"{_QDRANT_URL}/collections/messages-cache"
_EMBEDDING_BODY: Final = {
    "object": "list",
    "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
    "model": "text-embedding-3-small",
    "usage": {"prompt_tokens": 1, "total_tokens": 1},
}


def _qdrant_semantic_cache(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, search_results: Sequence[Mapping[str, object]]
) -> respx.Route:
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key")
    respx_mock.get(f"{_QDRANT_COLLECTION}/exists").mock(
        return_value=httpx.Response(200, json={"result": {"exists": True}})
    )
    respx_mock.get(_QDRANT_COLLECTION).mock(return_value=httpx.Response(200, json={"result": {}}))
    respx_mock.put(url__regex=rf"{_QDRANT_COLLECTION}/index").mock(return_value=httpx.Response(200, json={"result": {}}))
    respx_mock.post(url__regex=rf"{_QDRANT_COLLECTION}/points/search").mock(
        return_value=httpx.Response(200, json={"result": search_results})
    )
    respx_mock.post(url__regex=r"https://api\.openai\.com/v1/embeddings").mock(
        return_value=httpx.Response(200, json=_EMBEDDING_BODY)
    )
    monkeypatch.setattr(
        litellm,
        "cache",
        Cache(
            type=LiteLLMCacheType.QDRANT_SEMANTIC,
            qdrant_api_base=_QDRANT_URL,
            qdrant_collection_name="messages-cache",
            similarity_threshold=0.9,
            qdrant_semantic_cache_embedding_model="openai/text-embedding-3-small",
        ),
    )
    return respx_mock.put(url__regex=rf"{_QDRANT_COLLECTION}/points(\?.*)?$").mock(
        return_value=httpx.Response(200, json={"result": {}})
    )


@pytest.mark.parametrize("model_params, upstream_url, upstream_body", _BRIDGED_MODELS)
@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
async def test_on_a_semantic_cache_a_bridged_messages_call_stores_only_the_anthropic_message(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    caller_cache_key: str,
    model_params: Mapping[str, object],
    upstream_url: str,
    upstream_body: Mapping[str, object],
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    stored_points: Final = _qdrant_semantic_cache(monkeypatch, respx_mock, search_results=[])
    respx_mock.post(url__regex=upstream_url).mock(return_value=httpx.Response(200, json=dict(upstream_body)))

    response: Final = await _bridged_messages_call(model_params, caller_cache_key)

    stored: Final = tuple(json.loads(call.request.content)["points"][0]["payload"] for call in stored_points.calls)
    assert response["type"] == "message"
    assert len(stored) == 1
    assert "'type': 'message'" in stored[0]["response"]


async def _cache_a_responses_api_entry(cache_key: str) -> None:
    await litellm.aresponses(**_OPENAI_MODEL, input="which greek letter?", cache_key=cache_key)


async def _cache_a_chat_completion_entry(cache_key: str) -> None:
    await litellm.acompletion(
        **_SELF_HOSTED_MODEL,
        messages=[{"role": "user", "content": "which greek letter?"}],
        cache_key=cache_key,
    )


@pytest.mark.parametrize(
    "cache_other_endpoints_entry, model_params, upstream_url, upstream_body",
    [
        pytest.param(_cache_a_responses_api_entry, _OPENAI_MODEL, _RESPONSES_URL, _RESPONSES_BODY, id="responses"),
        pytest.param(_cache_a_chat_completion_entry, _SELF_HOSTED_MODEL, _VLLM_CHAT_URL, _CHAT_BODY, id="chat"),
    ],
)
@pytest.mark.usefixtures("local_cache")
@pytest.mark.asyncio
async def test_another_endpoints_entry_under_the_caller_cache_key_is_served_as_an_anthropic_message(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    caller_cache_key: str,
    cache_other_endpoints_entry: Callable[[str], Awaitable[None]],
    model_params: Mapping[str, object],
    upstream_url: str,
    upstream_body: Mapping[str, object],
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    upstream: Final = respx_mock.post(url__regex=upstream_url).mock(
        return_value=httpx.Response(200, json=dict(upstream_body))
    )
    await cache_other_endpoints_entry(caller_cache_key)
    await _await_cache_writes()

    response: Final = await _bridged_messages_call(model_params, caller_cache_key)

    assert response["type"] == "message"
    assert response["content"][0]["text"] == "ALPHA"
    assert upstream.call_count == 1


_CHAT_STREAM_BODY: Final = (
    b'data: {"id": "chatcmpl-2", "object": "chat.completion.chunk", "created": 1, "model": "my-model", '
    b'"choices": [{"index": 0, "delta": {"role": "assistant", "content": "BETA"}, "finish_reason": null}]}\n\n'
    b'data: {"id": "chatcmpl-2", "object": "chat.completion.chunk", "created": 1, "model": "my-model", '
    b'"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}\n\n'
    b"data: [DONE]\n\n"
)


async def _streamed_chat_bridge_text(cache_key: str) -> str:
    stream: Final = await handler.anthropic_messages(
        **_SELF_HOSTED_MODEL,
        max_tokens=16,
        messages=[{"role": "user", "content": "which greek letter?"}],
        cache_key=cache_key,
        stream=True,
    )
    return "".join(_text_deltas(_sse_payloads(b"".join(await _collect(stream)))))


def _streams_from_the_provider(respx_mock: respx.MockRouter) -> respx.Route:
    return respx_mock.post(url__regex=_VLLM_CHAT_URL).mock(
        return_value=httpx.Response(200, content=_CHAT_STREAM_BODY, headers={"content-type": "text/event-stream"})
    )


@pytest.mark.usefixtures("local_cache")
@pytest.mark.asyncio
async def test_a_streamed_call_whose_cache_key_holds_an_entry_its_bridge_cannot_serve_streams_from_the_provider(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, caller_cache_key: str
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post(url__regex=_RESPONSES_URL).mock(return_value=httpx.Response(200, json=_RESPONSES_BODY))
    provider: Final = _streams_from_the_provider(respx_mock)
    await _cache_a_responses_api_entry(caller_cache_key)
    await _await_cache_writes()

    text: Final = await _streamed_chat_bridge_text(caller_cache_key)

    assert text == "BETA"
    assert json.loads(provider.calls.last.request.content)["stream"] is True


@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
async def test_on_a_semantic_cache_a_streamed_call_near_a_chat_entry_replays_it_as_an_anthropic_stream(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, caller_cache_key: str
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    near_chat_entry: Final = {
        "score": 0.99,
        "payload": {"litellm_cache_key": caller_cache_key, "text": "which greek letter?", "response": json.dumps(_CHAT_BODY)},
    }
    stored_points: Final = _qdrant_semantic_cache(monkeypatch, respx_mock, search_results=[near_chat_entry])
    provider: Final = _streams_from_the_provider(respx_mock)

    text: Final = await _streamed_chat_bridge_text(caller_cache_key)
    await _await_cache_writes()

    assert text == "ALPHA"
    assert provider.call_count == 0
    assert stored_points.call_count == 0


_LONG_TOOL_NAME: Final = "mcp__weather__" + "get_the_forecast_" * 4
_TOOL_SEARCH_ENTRY: Final = {
    **_RESPONSES_BODY,
    "output": [
        {
            "type": "tool_search_call",
            "id": "tsc_1",
            "call_id": "call_search",
            "execution": "client",
            "arguments": {"query": "weather"},
            "status": "completed",
        }
    ],
}
_WEB_SEARCH_ENTRY: Final = {
    **_RESPONSES_BODY,
    "output": [
        {
            "type": "web_search_call",
            "id": "ws_1",
            "status": "completed",
            "action": {
                "type": "search",
                "query": "which greek letter?",
                "sources": [{"type": "url", "url": "https://en.wikipedia.org/wiki/Alpha"}],
            },
        },
        *_RESPONSES_BODY["output"],
    ],
}
_LONG_TOOL_NAME_CHAT_ENTRY: Final = {
    **_CHAT_BODY,
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": truncate_tool_name(_LONG_TOOL_NAME), "arguments": "{}"},
                    }
                ],
            },
            "finish_reason": "tool_calls",
        }
    ],
}


@pytest.mark.parametrize(
    "model_params, entry, tools, expected_blocks, expected_stop_reason",
    [
        pytest.param(
            {**_OPENAI_MODEL, "model_info": {"deferred_tools": "native"}},
            _TOOL_SEARCH_ENTRY,
            [{"name": "ToolSearch", "input_schema": {"type": "object"}}],
            [("tool_use", "ToolSearch")],
            "tool_use",
            id="tool-search",
        ),
        pytest.param(
            {
                "model": "my-gpt",
                "custom_llm_provider": "openai",
                "api_key": "fake-key",
                "model_info": {"deferred_tools": "native"},
            },
            _TOOL_SEARCH_ENTRY,
            [{"name": "ToolSearch", "input_schema": {"type": "object"}}],
            [("tool_use", "ToolSearch")],
            "tool_use",
            id="tool-search-on-a-named-provider",
        ),
        pytest.param(
            _OPENAI_MODEL,
            _WEB_SEARCH_ENTRY,
            [{"type": "web_search_20250305", "name": "web_search", "max_uses": 1}],
            [("server_tool_use", "web_search"), ("web_search_tool_result", None), ("text", None)],
            "end_turn",
            id="web-search",
        ),
        pytest.param(
            _SELF_HOSTED_MODEL,
            _LONG_TOOL_NAME_CHAT_ENTRY,
            [{"name": _LONG_TOOL_NAME, "input_schema": {"type": "object"}}],
            [("tool_use", _LONG_TOOL_NAME)],
            "tool_use",
            id="long-tool-name",
        ),
    ],
)
@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
async def test_on_a_semantic_cache_a_near_entry_keeps_the_tool_calls_the_request_asked_for(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    caller_cache_key: str,
    model_params: Mapping[str, object],
    entry: Mapping[str, object],
    tools: Sequence[Mapping[str, object]],
    expected_blocks: Sequence[tuple[str, str | None]],
    expected_stop_reason: str,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    near_entry: Final = {
        "score": 0.99,
        "payload": {"litellm_cache_key": caller_cache_key, "text": "which greek letter?", "response": json.dumps(entry)},
    }
    _qdrant_semantic_cache(monkeypatch, respx_mock, search_results=[near_entry])
    providers: Final = (
        respx_mock.post(url__regex=_RESPONSES_URL).mock(return_value=httpx.Response(200, json=_RESPONSES_BODY)),
        respx_mock.post(url__regex=_VLLM_CHAT_URL).mock(return_value=httpx.Response(200, json=dict(_CHAT_BODY))),
    )

    response: Final = await handler.anthropic_messages(
        **model_params,
        max_tokens=16,
        messages=[{"role": "user", "content": "which greek letter?"}],
        tools=tools,
        cache_key=caller_cache_key,
    )

    assert [(block["type"], block.get("name")) for block in response["content"]] == expected_blocks
    assert response["stop_reason"] == expected_stop_reason
    assert [provider.call_count for provider in providers] == [0, 0]


_WEATHER_TOOL: Final = {"name": "get_weather", "input_schema": {"type": "object"}}
_WEATHER_CALL_CHAT_BODY: Final = {
    **_CHAT_BODY,
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "paris"}'},
                    }
                ],
            },
            "finish_reason": "tool_calls",
        }
    ],
}
_WEATHER_CALL_RESPONSES_BODY: Final = {
    **_RESPONSES_BODY,
    "output": [
        {
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_1",
            "name": "get_weather",
            "arguments": '{"city": "paris"}',
            "status": "completed",
        }
    ],
}
_CLASSIFIER_URL: Final = r"https://api\.openai\.com/v1/chat/completions"
_CLASSIFIER_BODY: Final = {
    **_CHAT_BODY,
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": json.dumps({"verdicts": {"call_1": {"flagged": True, "explanation": "reads the weather"}}}),
            },
            "finish_reason": "stop",
        }
    ],
}


@pytest.mark.parametrize(
    "model_params, upstream_url, upstream_body",
    [
        pytest.param(_OPENAI_MODEL, _RESPONSES_URL, _WEATHER_CALL_RESPONSES_BODY, id="responses-bridge"),
        pytest.param(_SELF_HOSTED_MODEL, _VLLM_CHAT_URL, _WEATHER_CALL_CHAT_BODY, id="chat-bridge"),
    ],
)
@pytest.mark.asyncio
async def test_a_keyed_repeat_on_an_opt_in_cache_reuses_the_safeguards_verdict_without_another_classifier_call(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    caller_cache_key: str,
    model_params: Mapping[str, object],
    upstream_url: str,
    upstream_body: Mapping[str, object],
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "cache", Cache(type=LiteLLMCacheType.LOCAL, mode=CacheMode.default_off))
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.general_settings", {"safeguards_classifier_model": "classifier"}
    )
    upstream: Final = respx_mock.post(url__regex=upstream_url).mock(
        return_value=httpx.Response(200, json=dict(upstream_body))
    )
    classifier: Final = respx_mock.post(url__regex=_CLASSIFIER_URL).mock(
        return_value=httpx.Response(200, json=_CLASSIFIER_BODY)
    )
    classifier_router: Final = Router(
        model_list=[
            {
                "model_name": "classifier",
                "litellm_params": {"model": "openai/classifier", "api_key": "<API_KEY>"},
            }
        ],
        cache_responses=True,
    )

    async def keyed_call() -> Mapping[str, object]:
        response: Final = await handler.anthropic_messages(
            **model_params,
            max_tokens=16,
            messages=[{"role": "user", "content": "what is the weather in paris?"}],
            tools=[_WEATHER_TOOL],
            safeguards=[{"type": "dangerous_tool_use"}],
            litellm_router=classifier_router,
            cache_key=caller_cache_key,
            cache={"use-cache": True},
        )
        await _await_cache_writes()
        return response

    fresh: Final = await keyed_call()
    repeat: Final = await keyed_call()

    assert (upstream.call_count, classifier.call_count) == (1, 1)
    assert repeat["content"] == fresh["content"]
    assert repeat["safeguard_results"] == fresh["safeguard_results"]


@pytest.mark.parametrize(
    "partitions, provider_calls",
    [
        pytest.param(("team-a", "team-b", "team-a"), (2, 2), id="another-partition-pays-its-own-verdict"),
        pytest.param((EXACT_CACHE_NO_PARTITION, EXACT_CACHE_NO_PARTITION), (2, 2), id="withheld-cache-never-stores"),
    ],
)
@pytest.mark.parametrize(
    "model_params, upstream_url, upstream_body",
    [
        pytest.param(_OPENAI_MODEL, _RESPONSES_URL, _WEATHER_CALL_RESPONSES_BODY, id="responses-bridge"),
        pytest.param(_SELF_HOSTED_MODEL, _VLLM_CHAT_URL, _WEATHER_CALL_CHAT_BODY, id="chat-bridge"),
    ],
)
@pytest.mark.asyncio
async def test_a_cached_safeguards_verdict_stays_inside_the_callers_exact_cache_partition(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    caller_cache_key: str,
    model_params: Mapping[str, object],
    upstream_url: str,
    upstream_body: Mapping[str, object],
    partitions: Sequence[str],
    provider_calls: tuple[int, int],
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "cache", Cache(type=LiteLLMCacheType.LOCAL, mode=CacheMode.default_off))
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.general_settings", {"safeguards_classifier_model": "classifier"}
    )
    upstream: Final = respx_mock.post(url__regex=upstream_url).mock(
        return_value=httpx.Response(200, json=dict(upstream_body))
    )
    classifier: Final = respx_mock.post(url__regex=_CLASSIFIER_URL).mock(
        return_value=httpx.Response(200, json=_CLASSIFIER_BODY)
    )
    classifier_router: Final = Router(
        model_list=[
            {
                "model_name": "classifier",
                "litellm_params": {"model": "openai/classifier", "api_key": "<API_KEY>"},
            }
        ],
        cache_responses=True,
    )

    async def keyed_call(partition: str) -> None:
        await handler.anthropic_messages(
            **model_params,
            max_tokens=16,
            messages=[{"role": "user", "content": "what is the weather in paris?"}],
            tools=[_WEATHER_TOOL],
            safeguards=[{"type": "dangerous_tool_use"}],
            litellm_router=classifier_router,
            cache_key=caller_cache_key,
            cache={"use-cache": True},
            litellm_metadata={EXACT_CACHE_PARTITION_METADATA_KEY: partition},
        )
        await _await_cache_writes()

    for partition in partitions:
        await keyed_call(partition)

    assert (upstream.call_count, classifier.call_count) == provider_calls


@pytest.mark.parametrize(
    "cache_mode, cache_controls",
    [
        pytest.param(CacheMode.default_on, None, id="default-cache"),
        pytest.param(CacheMode.default_off, {"use-cache": True}, id="opt-in-cache"),
    ],
)
@pytest.mark.asyncio
async def test_a_keyed_repeat_keeps_its_verdict_when_the_cache_skips_chat_completions(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    caller_cache_key: str,
    cache_mode: CacheMode,
    cache_controls: Mapping[str, object] | None,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(
        litellm,
        "cache",
        Cache(
            type=LiteLLMCacheType.LOCAL,
            mode=cache_mode,
            supported_call_types=["anthropic_messages", "aanthropic_messages", "aresponses", "responses"],
        ),
    )
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.general_settings", {"safeguards_classifier_model": "classifier"}
    )
    upstream: Final = respx_mock.post(url__regex=_RESPONSES_URL).mock(
        return_value=httpx.Response(200, json=dict(_WEATHER_CALL_RESPONSES_BODY))
    )
    classifier: Final = respx_mock.post(url__regex=_CLASSIFIER_URL).mock(
        return_value=httpx.Response(200, json=_CLASSIFIER_BODY)
    )
    classifier_router: Final = Router(
        model_list=[
            {
                "model_name": "classifier",
                "litellm_params": {"model": "openai/classifier", "api_key": "<API_KEY>"},
            }
        ],
        cache_responses=True,
    )

    async def keyed_call() -> Mapping[str, object]:
        response: Final = await handler.anthropic_messages(
            **_OPENAI_MODEL,
            max_tokens=16,
            messages=[{"role": "user", "content": "what is the weather in paris?"}],
            tools=[_WEATHER_TOOL],
            safeguards=[{"type": "dangerous_tool_use"}],
            litellm_router=classifier_router,
            cache_key=caller_cache_key,
            **({} if cache_controls is None else {"cache": dict(cache_controls)}),
        )
        await _await_cache_writes()
        return response

    fresh: Final = await keyed_call()
    repeat: Final = await keyed_call()

    assert (upstream.call_count, classifier.call_count) == (1, 1)
    assert repeat["safeguard_results"] == fresh["safeguard_results"]


_SUMMARY_URL: Final = r"https://api\.openai\.com/v1/chat/completions"


def _summary_body(summary: str) -> Mapping[str, object]:
    return {
        "id": "chatcmpl-summary",
        "object": "chat.completion",
        "created": 1,
        "model": "summary",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": f"<summary>{summary}</summary>"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
    }


@pytest.mark.asyncio
async def test_a_keyed_repeat_keeps_its_compaction_summary_after_the_summary_entry_is_gone(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    caller_cache_key: str,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "cache", Cache(type=LiteLLMCacheType.LOCAL))
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.general_settings", {"context_management_summary_model": "summary"}
    )
    monkeypatch.setattr(litellm, "token_counter", lambda *args, **kwargs: 200_000)
    upstream: Final = respx_mock.post(url__regex=_VLLM_CHAT_URL).mock(
        return_value=httpx.Response(200, json=dict(_WEATHER_CALL_CHAT_BODY))
    )
    summaries: Final = respx_mock.post(url__regex=_SUMMARY_URL).mock(
        side_effect=[
            httpx.Response(200, json=dict(_summary_body("the user asked about paris"))),
            httpx.Response(200, json=dict(_summary_body("a different summary"))),
        ]
    )
    summary_router: Final = Router(
        model_list=[
            {"model_name": "summary", "litellm_params": {"model": "openai/summary", "api_key": "<API_KEY>"}}
        ],
        cache_responses=True,
    )

    async def keyed_call() -> Mapping[str, object]:
        response: Final = await handler.anthropic_messages(
            **_SELF_HOSTED_MODEL,
            max_tokens=16,
            messages=[
                {"role": "user", "content": "what is the weather in paris?"},
                {"role": "assistant", "content": "let me check"},
                {"role": "user", "content": "go ahead"},
            ],
            tools=[_WEATHER_TOOL],
            context_management={"edits": [{"type": "compact_20260112"}]},
            litellm_router=summary_router,
            cache_key=caller_cache_key,
        )
        await _await_cache_writes()
        return response

    fresh: Final = await keyed_call()
    for key in [key for key in litellm.cache.cache.cache_dict if key != caller_cache_key]:
        litellm.cache.cache.delete_cache(key)
    repeat: Final = await keyed_call()

    assert [block["type"] for block in fresh["content"]][:1] == ["compaction"]
    assert (upstream.call_count, summaries.call_count) == (1, 1)
    assert repeat["content"] == fresh["content"]
    assert repeat.get("usage") == fresh.get("usage")


async def _responses_call(cache_key: str) -> object:
    return await litellm.aresponses(**_OPENAI_MODEL, input="which greek letter?", cache_key=cache_key)


async def _chat_call(cache_key: str) -> object:
    return await litellm.acompletion(
        **_SELF_HOSTED_MODEL,
        messages=[{"role": "user", "content": "which greek letter?"}],
        cache_key=cache_key,
    )


async def _sync_chat_call(cache_key: str) -> object:
    return litellm.completion(
        **_SELF_HOSTED_MODEL,
        messages=[{"role": "user", "content": "which greek letter?"}],
        cache_key=cache_key,
    )


_UNPARSEABLE_TOOL_CALL_CHAT_BODY: Final = {
    **_CHAT_BODY,
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": paris}'},
                    }
                ],
            },
            "finish_reason": "tool_calls",
        }
    ],
}


async def _keyed_unparseable_chat_entry_on_an_exact_cache(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, cache_key: str
) -> respx.Route:
    monkeypatch.setattr(litellm, "cache", Cache(type=LiteLLMCacheType.LOCAL))
    provider: Final = respx_mock.post(url__regex=_VLLM_CHAT_URL).mock(
        side_effect=[
            httpx.Response(200, json=_UNPARSEABLE_TOOL_CALL_CHAT_BODY),
            httpx.Response(200, json=dict(_CHAT_BODY)),
        ]
    )
    await _chat_call(cache_key)
    await _await_cache_writes()
    return provider


async def _near_unparseable_chat_entry_on_a_semantic_cache(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, cache_key: str
) -> respx.Route:
    near_entry: Final = {
        "score": 0.99,
        "payload": {
            "litellm_cache_key": cache_key,
            "text": "which greek letter?",
            "response": json.dumps(_UNPARSEABLE_TOOL_CALL_CHAT_BODY),
        },
    }
    _qdrant_semantic_cache(monkeypatch, respx_mock, search_results=[near_entry])
    return respx_mock.post(url__regex=_VLLM_CHAT_URL).mock(return_value=httpx.Response(200, json=dict(_CHAT_BODY)))


@pytest.mark.parametrize(
    "cache_an_unparseable_chat_entry",
    [
        pytest.param(_keyed_unparseable_chat_entry_on_an_exact_cache, id="exact-cache"),
        pytest.param(_near_unparseable_chat_entry_on_a_semantic_cache, id="semantic-cache"),
    ],
)
@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
async def test_a_bridged_messages_call_treats_a_chat_entry_with_unparseable_tool_arguments_as_a_miss(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    caller_cache_key: str,
    cache_an_unparseable_chat_entry: Callable[[pytest.MonkeyPatch, respx.MockRouter, str], Awaitable[respx.Route]],
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    provider: Final = await cache_an_unparseable_chat_entry(monkeypatch, respx_mock, caller_cache_key)
    provider_calls_before: Final = provider.call_count

    response: Final = await _bridged_messages_call(_SELF_HOSTED_MODEL, caller_cache_key)

    assert response["type"] == "message"
    assert response["content"][0]["text"] == "ALPHA"
    assert provider.call_count == provider_calls_before + 1


@pytest.mark.usefixtures("local_cache")
@pytest.mark.asyncio
async def test_a_chat_call_still_serves_its_own_entry_with_unparseable_tool_arguments(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, caller_cache_key: str
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    provider: Final = respx_mock.post(url__regex=_VLLM_CHAT_URL).mock(
        return_value=httpx.Response(200, json=_UNPARSEABLE_TOOL_CALL_CHAT_BODY)
    )
    await _chat_call(caller_cache_key)
    await _await_cache_writes()

    repeat: Final = await _chat_call(caller_cache_key)

    assert provider.call_count == 1
    assert isinstance(repeat, litellm.ModelResponse)
    assert repeat.choices[0].message.tool_calls[0].function.arguments == '{"city": paris}'


@pytest.mark.usefixtures("router_redis")
@pytest.mark.asyncio
async def test_a_bridged_messages_call_on_a_worker_still_holding_a_replaced_unparseable_chat_entry_serves_the_new_one(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, caller_cache_key: str
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "cache", Cache(type=LiteLLMCacheType.REDIS, url="redis://router-unit.example:6379/0"))
    provider: Final = respx_mock.post(url__regex=_VLLM_CHAT_URL).mock(
        side_effect=[
            httpx.Response(200, json=_UNPARSEABLE_TOOL_CALL_CHAT_BODY),
            httpx.Response(200, json=dict(_CHAT_BODY)),
            httpx.Response(200, json=dict(_CHAT_BODY)),
        ]
    )
    await _chat_call(caller_cache_key)
    await _await_cache_writes()
    await _chat_call(caller_cache_key)
    stale_worker_copy: Final = in_memory_cache_obj.get_cache(caller_cache_key)
    await _bridged_messages_call(_SELF_HOSTED_MODEL, caller_cache_key)
    in_memory_cache_obj.set_cache(caller_cache_key, stale_worker_copy)

    repeat: Final = await _bridged_messages_call(_SELF_HOSTED_MODEL, caller_cache_key)

    assert stale_worker_copy is not None
    assert repeat["content"] == [{"type": "text", "text": "ALPHA"}]
    assert provider.call_count == 2


def _chat_reply(request: httpx.Request) -> httpx.Response:
    if json.loads(request.content).get("stream") is True:
        return httpx.Response(200, content=_CHAT_STREAM_BODY, headers={"content-type": "text/event-stream"})
    return httpx.Response(200, json=dict(_CHAT_BODY))


@pytest.mark.asyncio
async def test_a_streamed_bridged_messages_call_on_an_unparseable_chat_entry_streams_from_the_provider(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, caller_cache_key: str
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    await _keyed_unparseable_chat_entry_on_an_exact_cache(monkeypatch, respx_mock, caller_cache_key)
    provider: Final = respx_mock.post(url__regex=_VLLM_CHAT_URL).mock(side_effect=_chat_reply)

    text: Final = await _streamed_chat_bridge_text(caller_cache_key)

    assert text == "BETA"
    assert json.loads(provider.calls.last.request.content)["stream"] is True


@pytest.mark.asyncio
async def test_a_retried_native_messages_call_leaves_a_chat_entry_with_unparseable_tool_arguments_to_the_chat_client(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, caller_cache_key: str
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    chat_upstream: Final = await _keyed_unparseable_chat_entry_on_an_exact_cache(
        monkeypatch, respx_mock, caller_cache_key
    )
    messages_upstream: Final = respx_mock.post(url__regex=_ANTHROPIC_URL).mock(side_effect=_anthropic_reply)
    messages: Final = [{"role": "user", "content": "which greek letter?"}]
    shared_logging_obj: Final = LiteLLMLoggingObj(
        model="claude-sonnet-4-5",
        messages=messages,
        stream=False,
        call_type="anthropic_messages",
        start_time=datetime.datetime(2026, 12, 23, 12, 0, 0),
        litellm_call_id="retried-call",
        function_id="retried-call",
    )

    replies: Final = [
        await handler.anthropic_messages(
            **_NATIVE_MODEL,
            max_tokens=16,
            messages=messages,
            cache_key=caller_cache_key,
            litellm_logging_obj=shared_logging_obj,
        )
        for _ in range(2)
    ]
    await _await_cache_writes()
    chat_repeat: Final = await _chat_call(caller_cache_key)

    assert [reply["type"] for reply in replies] == ["message", "message"]
    assert messages_upstream.call_count == 2
    assert chat_upstream.call_count == 1
    assert chat_repeat.choices[0].message.tool_calls[0].function.arguments == '{"city": paris}'


@pytest.mark.parametrize(
    "call_other_endpoint, model_params, upstream_url, upstream_body",
    [
        pytest.param(_responses_call, _OPENAI_MODEL, _RESPONSES_URL, _RESPONSES_BODY, id="responses"),
        pytest.param(_chat_call, _SELF_HOSTED_MODEL, _VLLM_CHAT_URL, _CHAT_BODY, id="chat"),
        pytest.param(_sync_chat_call, _SELF_HOSTED_MODEL, _VLLM_CHAT_URL, _CHAT_BODY, id="sync-chat"),
    ],
)
@pytest.mark.usefixtures("local_cache")
@pytest.mark.asyncio
async def test_a_bridged_messages_call_serves_the_same_models_own_endpoint_under_the_caller_cache_key(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    caller_cache_key: str,
    call_other_endpoint: Callable[[str], Awaitable[object]],
    model_params: Mapping[str, object],
    upstream_url: str,
    upstream_body: Mapping[str, object],
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    upstream: Final = respx_mock.post(url__regex=upstream_url).mock(
        return_value=httpx.Response(200, json=dict(upstream_body))
    )
    await _bridged_messages_call(model_params, caller_cache_key)

    response: Final = await call_other_endpoint(caller_cache_key)

    assert getattr(response, "object", None) == upstream_body["object"]
    assert upstream.call_count == 1


@pytest.mark.parametrize(
    "call_other_endpoint, upstream_url, upstream_body",
    [
        pytest.param(_responses_call, _RESPONSES_URL, _RESPONSES_BODY, id="responses"),
        pytest.param(_chat_call, _VLLM_CHAT_URL, _CHAT_BODY, id="chat"),
        pytest.param(_sync_chat_call, _VLLM_CHAT_URL, _CHAT_BODY, id="sync-chat"),
    ],
)
@pytest.mark.usefixtures("local_cache")
@pytest.mark.asyncio
async def test_a_messages_entry_under_the_caller_cache_key_is_a_cache_miss_for_other_endpoints(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    caller_cache_key: str,
    call_other_endpoint: Callable[[str], Awaitable[object]],
    upstream_url: str,
    upstream_body: Mapping[str, object],
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post(url__regex=_ANTHROPIC_URL).mock(side_effect=_anthropic_reply)
    upstream: Final = respx_mock.post(url__regex=upstream_url).mock(
        return_value=httpx.Response(200, json=dict(upstream_body))
    )
    await _native_json_call(cache_key=caller_cache_key)

    response: Final = await call_other_endpoint(caller_cache_key)

    assert getattr(response, "object", None) == upstream_body["object"]
    assert upstream.call_count == 1


@pytest.mark.parametrize("call_chat", [pytest.param(_chat_call, id="async"), pytest.param(_sync_chat_call, id="sync")])
@pytest.mark.usefixtures("local_cache")
@pytest.mark.asyncio
async def test_a_responses_api_entry_under_the_caller_cache_key_is_a_cache_miss_for_a_chat_call(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    caller_cache_key: str,
    call_chat: Callable[[str], Awaitable[object]],
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post(url__regex=_RESPONSES_URL).mock(return_value=httpx.Response(200, json=dict(_RESPONSES_BODY)))
    chat_upstream: Final = respx_mock.post(url__regex=_VLLM_CHAT_URL).mock(
        return_value=httpx.Response(200, json=dict(_CHAT_BODY))
    )
    await _responses_call(caller_cache_key)
    await _await_cache_writes()

    response: Final = await call_chat(caller_cache_key)

    assert getattr(response, "object", None) == "chat.completion"
    assert chat_upstream.call_count == 1


@pytest.mark.usefixtures("local_cache")
@pytest.mark.asyncio
async def test_without_a_caller_cache_key_a_bridged_messages_call_still_caches_its_chat_completion(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    upstream: Final = respx_mock.post(url__regex=_VLLM_CHAT_URL).mock(
        return_value=httpx.Response(200, json=dict(_CHAT_BODY))
    )
    prompt: Final = [{"role": "user", "content": "which greek letter?"}]

    messages_reply: Final = await handler.anthropic_messages(**_SELF_HOSTED_MODEL, max_tokens=16, messages=prompt)
    await _await_cache_writes()
    chat_reply: Final = await litellm.acompletion(**_SELF_HOSTED_MODEL, messages=prompt, max_tokens=16)

    assert messages_reply["type"] == "message"
    assert chat_reply.choices[0].message.content == "ALPHA"
    assert upstream.call_count == 1


_ANTHROPIC_URL: Final = r"https://api\.anthropic\.com/v1/messages"
_NATIVE_MODEL: Final = {"model": "anthropic/claude-sonnet-4-5", "api_key": "fake-key"}


def _anthropic_reply(request: httpx.Request) -> httpx.Response:
    if json.loads(request.content).get("stream") is True:
        return httpx.Response(200, content=b"".join(STREAM_EVENTS), headers={"content-type": "text/event-stream"})
    return httpx.Response(200, json=_anthropic_response("msg_json", "BRAVO"))


async def _native_json_call(**cache_params: str) -> Mapping[str, object]:
    response: Final = await handler.anthropic_messages(
        **_NATIVE_MODEL,
        max_tokens=16,
        messages=[{"role": "user", "content": "which greek letter?"}],
        **cache_params,
    )
    await _await_cache_writes()
    return response


def _sse_payloads(events: bytes) -> tuple[Mapping[str, Any], ...]:
    data_lines: Final = tuple(line for line in events.split(b"\n") if line.startswith(b"data: "))
    return tuple(json.loads(line.removeprefix(b"data: ")) for line in data_lines)


def _text_deltas(payloads: tuple[Mapping[str, Any], ...]) -> tuple[str, ...]:
    deltas: Final = tuple(payload.get("delta", {}) for payload in payloads)
    return tuple(delta["text"] for delta in deltas if delta.get("type") == "text_delta")


async def _native_stream_call(**cache_params: str) -> bytes:
    events: Final = b"".join(
        await _collect(
            await handler.anthropic_messages(
                **_NATIVE_MODEL,
                max_tokens=16,
                messages=[{"role": "user", "content": "which greek letter?"}],
                stream=True,
                **cache_params,
            )
        )
    )
    await _await_cache_writes()
    return events


@pytest.mark.usefixtures("local_cache")
@pytest.mark.asyncio
async def test_a_streamed_messages_entry_under_the_caller_cache_key_is_replayed_to_a_json_call(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    caller_cache_key: str,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    upstream: Final = respx_mock.post(url__regex=_ANTHROPIC_URL).mock(side_effect=_anthropic_reply)
    await _native_stream_call(cache_key=caller_cache_key)

    response: Final = await _native_json_call(cache_key=caller_cache_key)

    assert response["type"] == "message"
    assert response["content"] == [{"type": "text", "text": "ALPHA"}]
    assert upstream.call_count == 1


async def _native_json_text(cache_key: str) -> tuple[str, ...]:
    response: Final = await _native_json_call(cache_key=cache_key)
    assert response["type"] == "message"
    return tuple(block["text"] for block in response["content"])


async def _native_streamed_text(cache_key: str) -> tuple[str, ...]:
    return _text_deltas(_sse_payloads(await _native_stream_call(cache_key=cache_key)))


@pytest.mark.parametrize(
    "native_text", [pytest.param(_native_json_text, id="json"), pytest.param(_native_streamed_text, id="streamed")]
)
@pytest.mark.parametrize(
    "cache_other_endpoints_entry",
    [
        pytest.param(_cache_a_chat_completion_entry, id="chat-entry"),
        pytest.param(_cache_a_responses_api_entry, id="responses-entry"),
    ],
)
@pytest.mark.usefixtures("local_cache")
@pytest.mark.asyncio
async def test_a_native_messages_call_serves_another_endpoints_entry_under_the_caller_cache_key_as_an_anthropic_message(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    caller_cache_key: str,
    cache_other_endpoints_entry: Callable[[str], Awaitable[None]],
    native_text: Callable[[str], Awaitable[tuple[str, ...]]],
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post(url__regex=_VLLM_CHAT_URL).mock(return_value=httpx.Response(200, json=_CHAT_BODY))
    respx_mock.post(url__regex=_RESPONSES_URL).mock(return_value=httpx.Response(200, json=_RESPONSES_BODY))
    messages_upstream: Final = respx_mock.post(url__regex=_ANTHROPIC_URL).mock(side_effect=_anthropic_reply)
    await cache_other_endpoints_entry(caller_cache_key)
    await _await_cache_writes()

    assert await native_text(caller_cache_key) == ("ALPHA",)
    assert messages_upstream.call_count == 0


@pytest.mark.usefixtures("router_redis")
@pytest.mark.asyncio
async def test_a_chat_entry_under_messages_calls_keeps_serving_chat_calls_after_redis_goes_down(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    caller_cache_key: str,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    redis_backed: Final = Cache(type=LiteLLMCacheType.REDIS, url="redis://router-unit.example:6379/0")
    monkeypatch.setattr(litellm, "cache", redis_backed)
    chat_upstream: Final = respx_mock.post(url__regex=_VLLM_CHAT_URL).mock(
        return_value=httpx.Response(200, json=dict(_CHAT_BODY))
    )
    messages_upstream: Final = respx_mock.post(url__regex=_ANTHROPIC_URL).mock(side_effect=_anthropic_reply)
    await _cache_a_chat_completion_entry(caller_cache_key)
    await _await_cache_writes()

    messages_replies: Final = [await _native_json_call(cache_key=caller_cache_key) for _ in range(2)]
    assert isinstance(redis_backed.cache, RedisCache)
    redis_backed.cache.async_redis_conn_pool.connection_kwargs["server"].connected = False
    after_redis_went_down: Final = await _chat_call(caller_cache_key)

    assert [response["content"] for response in messages_replies] == [[{"type": "text", "text": "ALPHA"}]] * 2
    assert messages_upstream.call_count == 0
    assert getattr(after_redis_went_down, "object", None) == "chat.completion"
    assert chat_upstream.call_count == 1


def _sse(event: Mapping[str, object]) -> bytes:
    return f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()


_SEARCH_CITATION: Final = {
    "type": "web_search_result_location",
    "url": "https://example.test/alpha",
    "title": "Alpha",
    "cited_text": "alpha",
    "encrypted_index": "abc",
}
_WEB_SEARCH_STREAM_EVENTS: Final = (
    STREAM_EVENTS[0],
    _sse(
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {}},
        }
    ),
    _sse(
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": json.dumps({"query": "greek letters"})},
        }
    ),
    _sse({"type": "content_block_stop", "index": 0}),
    _sse({"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}}),
    _sse(
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "citations_delta", "citation": _SEARCH_CITATION},
        }
    ),
    _sse({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "ALPHA"}}),
    _sse({"type": "content_block_stop", "index": 1}),
    STREAM_EVENTS[4],
    STREAM_EVENTS[5],
)


def _anthropic_web_search_reply(request: httpx.Request) -> httpx.Response:
    if json.loads(request.content).get("stream") is True:
        return httpx.Response(
            200, content=b"".join(_WEB_SEARCH_STREAM_EVENTS), headers={"content-type": "text/event-stream"}
        )
    return httpx.Response(200, json=_anthropic_response("msg_json", "BRAVO"))


@pytest.mark.usefixtures("local_cache")
@pytest.mark.asyncio
async def test_a_streamed_web_search_reply_replayed_to_a_json_call_keeps_its_search_input_and_citations(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    caller_cache_key: str,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    upstream: Final = respx_mock.post(url__regex=_ANTHROPIC_URL).mock(side_effect=_anthropic_web_search_reply)
    await _native_stream_call(cache_key=caller_cache_key)

    response: Final = await _native_json_call(cache_key=caller_cache_key)

    assert response["content"] == [
        {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "greek letters"}},
        {"type": "text", "text": "ALPHA", "citations": [_SEARCH_CITATION]},
    ]
    assert upstream.call_count == 1


_FULL_USAGE: Final = {
    "input_tokens": 10,
    "cache_creation_input_tokens": 2,
    "cache_read_input_tokens": 3,
    "cache_creation": {"ephemeral_5m_input_tokens": 2, "ephemeral_1h_input_tokens": 0},
    "output_tokens": 3,
    "server_tool_use": {"web_search_requests": 1},
    "service_tier": "standard",
}
_START_USAGE: Final = {key: value for key, value in _FULL_USAGE.items() if key != "server_tool_use"}
_DELTA_USAGE: Final = {key: value for key, value in _FULL_USAGE.items() if key not in ("cache_creation", "service_tier")}


def _anthropic_full_usage_reply(request: httpx.Request) -> httpx.Response:
    if json.loads(request.content).get("stream") is True:
        events: Final = (
            _sse(
                {
                    "type": "message_start",
                    "message": {**_anthropic_response("msg_stream_1", ""), "content": [], "usage": _START_USAGE},
                }
            ),
            *STREAM_EVENTS[1:4],
            _sse({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": _DELTA_USAGE}),
            STREAM_EVENTS[5],
        )
        return httpx.Response(200, content=b"".join(events), headers={"content-type": "text/event-stream"})
    return httpx.Response(200, json={**_anthropic_response("msg_json", "BRAVO"), "usage": _FULL_USAGE})


async def _json_usage(cache_key: str) -> Mapping[str, object]:
    return (await _native_json_call(cache_key=cache_key))["usage"]


async def _streamed_usage(cache_key: str) -> Mapping[str, object]:
    events: Final = _sse_payloads(await _native_stream_call(cache_key=cache_key))
    start: Final = next(event["message"]["usage"] for event in events if event["type"] == "message_start")
    delta: Final = next(event["usage"] for event in events if event["type"] == "message_delta")
    return {**start, **{key: value for key, value in delta.items() if value is not None}}


@pytest.mark.parametrize(
    "first_call, replayed_call",
    [
        pytest.param(_streamed_usage, _json_usage, id="stream-replayed-as-json"),
        pytest.param(_json_usage, _streamed_usage, id="json-replayed-as-stream"),
    ],
)
@pytest.mark.usefixtures("local_cache")
@pytest.mark.asyncio
async def test_a_reply_replayed_in_the_other_stream_mode_keeps_its_full_usage(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    caller_cache_key: str,
    first_call: Callable[[str], Awaitable[Mapping[str, object]]],
    replayed_call: Callable[[str], Awaitable[Mapping[str, object]]],
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    upstream: Final = respx_mock.post(url__regex=_ANTHROPIC_URL).mock(side_effect=_anthropic_full_usage_reply)

    fresh: Final = await first_call(caller_cache_key)
    replayed: Final = await replayed_call(caller_cache_key)

    assert fresh == replayed == _FULL_USAGE
    assert upstream.call_count == 1


_CONTEXT_MANAGEMENT: Final = {
    "applied_edits": [{"type": "clear_tool_uses_20250919", "cleared_tool_uses": 2, "cleared_input_tokens": 50}]
}


def _anthropic_context_management_reply(request: httpx.Request) -> httpx.Response:
    if json.loads(request.content).get("stream") is True:
        events: Final = (
            *STREAM_EVENTS[:4],
            _sse(
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn"},
                    "usage": {"output_tokens": 3},
                    "context_management": _CONTEXT_MANAGEMENT,
                }
            ),
            STREAM_EVENTS[5],
        )
        return httpx.Response(200, content=b"".join(events), headers={"content-type": "text/event-stream"})
    return httpx.Response(
        200, json={**_anthropic_response("msg_json", "BRAVO"), "context_management": _CONTEXT_MANAGEMENT}
    )


async def _json_context_management(cache_key: str) -> object:
    return (await _native_json_call(cache_key=cache_key)).get("context_management")


async def _streamed_context_management(cache_key: str) -> object:
    events: Final = _sse_payloads(await _native_stream_call(cache_key=cache_key))
    return next(event.get("context_management") for event in events if event["type"] == "message_delta")


@pytest.mark.parametrize(
    "first_call, replayed_call",
    [
        pytest.param(_streamed_context_management, _json_context_management, id="stream-replayed-as-json"),
        pytest.param(_json_context_management, _streamed_context_management, id="json-replayed-as-stream"),
    ],
)
@pytest.mark.usefixtures("local_cache")
@pytest.mark.asyncio
async def test_a_reply_replayed_in_the_other_stream_mode_keeps_its_context_management(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    caller_cache_key: str,
    first_call: Callable[[str], Awaitable[object]],
    replayed_call: Callable[[str], Awaitable[object]],
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    upstream: Final = respx_mock.post(url__regex=_ANTHROPIC_URL).mock(side_effect=_anthropic_context_management_reply)

    fresh: Final = await first_call(caller_cache_key)
    replayed: Final = await replayed_call(caller_cache_key)

    assert fresh == replayed == _CONTEXT_MANAGEMENT
    assert upstream.call_count == 1


_MCP_TOOL_USE: Final = {"type": "mcp_tool_use", "id": "mcptoolu_1", "name": "search", "server_name": "docs"}
_REFUSAL_STOP_DETAILS: Final = {"type": "refusal", "explanation": "declined"}
_CONTAINER: Final = {"id": "container_1", "expires_at": "2026-12-21T00:00:00Z"}
_MCP_REFUSAL_STREAM_EVENTS: Final = (
    STREAM_EVENTS[0],
    _sse({"type": "content_block_start", "index": 0, "content_block": {**_MCP_TOOL_USE, "input": {}}}),
    _sse(
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": json.dumps({"q": "cache"})},
        }
    ),
    _sse({"type": "content_block_stop", "index": 0}),
    _sse({"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}}),
    _sse({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "ALPHA"}}),
    _sse({"type": "content_block_stop", "index": 1}),
    _sse(
        {
            "type": "message_delta",
            "delta": {
                "stop_reason": "refusal",
                "stop_sequence": None,
                "stop_details": _REFUSAL_STOP_DETAILS,
                "container": _CONTAINER,
            },
            "usage": {"output_tokens": 3},
        }
    ),
    STREAM_EVENTS[5],
)


def _anthropic_mcp_refusal_reply(request: httpx.Request) -> httpx.Response:
    if json.loads(request.content).get("stream") is True:
        return httpx.Response(
            200, content=b"".join(_MCP_REFUSAL_STREAM_EVENTS), headers={"content-type": "text/event-stream"}
        )
    return httpx.Response(200, json=_anthropic_response("msg_json", "BRAVO"))


@pytest.mark.usefixtures("local_cache")
@pytest.mark.asyncio
async def test_a_streamed_reply_replayed_to_a_json_call_keeps_its_mcp_tool_input_stop_details_and_container(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    caller_cache_key: str,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    upstream: Final = respx_mock.post(url__regex=_ANTHROPIC_URL).mock(side_effect=_anthropic_mcp_refusal_reply)
    await _native_stream_call(cache_key=caller_cache_key)

    response: Final = await _native_json_call(cache_key=caller_cache_key)

    assert response["content"] == [{**_MCP_TOOL_USE, "input": {"q": "cache"}}, {"type": "text", "text": "ALPHA"}]
    assert (response["stop_reason"], response["stop_details"], response["container"]) == (
        "refusal",
        _REFUSAL_STOP_DETAILS,
        _CONTAINER,
    )
    assert upstream.call_count == 1


_COMPACTION_BLOCK: Final = {
    "type": "compaction",
    "content": "The user asked for the weather in Paris.",
    "encrypted_content": "opaque-compaction-state",
}
_PROGRAMMATIC_TOOL_USE: Final = {
    "type": "tool_use",
    "id": "toolu_1",
    "name": "get_weather",
    "caller": {"type": "code_execution_20260120", "tool_id": "srvtoolu_0"},
}
_COMPACTION_TOOL_STREAM_EVENTS: Final = (
    STREAM_EVENTS[0],
    _sse({"type": "content_block_start", "index": 0, "content_block": {"type": "compaction", "content": None}}),
    _sse(
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {
                "type": "compaction_delta",
                "content": _COMPACTION_BLOCK["content"],
                "encrypted_content": _COMPACTION_BLOCK["encrypted_content"],
            },
        }
    ),
    _sse({"type": "content_block_stop", "index": 0}),
    _sse({"type": "content_block_start", "index": 1, "content_block": {**_PROGRAMMATIC_TOOL_USE, "input": {}}}),
    _sse(
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": json.dumps({"city": "Paris"})},
        }
    ),
    _sse({"type": "content_block_stop", "index": 1}),
    _sse({"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 3}}),
    STREAM_EVENTS[5],
)


def _anthropic_compaction_tool_reply(request: httpx.Request) -> httpx.Response:
    if json.loads(request.content).get("stream") is True:
        return httpx.Response(
            200, content=b"".join(_COMPACTION_TOOL_STREAM_EVENTS), headers={"content-type": "text/event-stream"}
        )
    return httpx.Response(200, json=_anthropic_response("msg_json", "BRAVO"))


@pytest.mark.usefixtures("local_cache")
@pytest.mark.asyncio
async def test_a_streamed_reply_replayed_to_a_json_call_keeps_its_compaction_summary_and_tool_caller(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    caller_cache_key: str,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    upstream: Final = respx_mock.post(url__regex=_ANTHROPIC_URL).mock(side_effect=_anthropic_compaction_tool_reply)
    await _native_stream_call(cache_key=caller_cache_key)

    response: Final = await _native_json_call(cache_key=caller_cache_key)

    assert response["content"] == [_COMPACTION_BLOCK, {**_PROGRAMMATIC_TOOL_USE, "input": {"city": "Paris"}}]
    assert upstream.call_count == 1


@pytest.mark.usefixtures("local_cache")
@pytest.mark.asyncio
async def test_a_json_messages_entry_under_the_caller_cache_key_is_replayed_to_a_streamed_call(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    caller_cache_key: str,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    upstream: Final = respx_mock.post(url__regex=_ANTHROPIC_URL).mock(side_effect=_anthropic_reply)
    await _native_json_call(cache_key=caller_cache_key)

    events: Final = _sse_payloads(await _native_stream_call(cache_key=caller_cache_key))

    assert _text_deltas(events) == ("BRAVO",)
    assert events[-1]["type"] == "message_stop"
    assert upstream.call_count == 1


@pytest.mark.usefixtures("local_cache")
@pytest.mark.asyncio
async def test_a_messages_reply_without_a_type_field_is_served_from_cache(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    typeless_reply: Final = {key: value for key, value in _anthropic_response("msg_1", "ALPHA").items() if key != "type"}
    upstream: Final = respx_mock.post(url__regex=_ANTHROPIC_URL).mock(
        return_value=httpx.Response(200, json=typeless_reply)
    )

    fresh: Final = await _native_json_call()
    cached: Final = await _native_json_call()

    assert cached["content"] == fresh["content"]
    assert upstream.call_count == 1


def _responses_reply(status: str) -> Callable[[httpx.Request], httpx.Response]:
    body: Final = {
        **_RESPONSES_BODY,
        "status": status,
        "incomplete_details": {"reason": "max_output_tokens"} if status == "incomplete" else None,
    }
    events: Final = (
        {"type": "response.created", "sequence_number": 0, "response": {**body, "status": "in_progress", "output": []}},
        {
            "type": "response.output_text.delta",
            "sequence_number": 1,
            "item_id": "msg_1",
            "output_index": 0,
            "content_index": 0,
            "delta": "ALPHA",
        },
        {"type": f"response.{status}", "sequence_number": 2, "response": body},
    )

    def reply(request: httpx.Request) -> httpx.Response:
        if json.loads(request.content).get("stream") is not True:
            return httpx.Response(200, json=body)
        return httpx.Response(
            200, content=b"".join(_sse(event) for event in events), headers={"content-type": "text/event-stream"}
        )

    return reply


def _chat_reply_cut_at_max_tokens(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        content=_CHAT_STREAM_BODY.replace(b'"finish_reason": "stop"', b'"finish_reason": "length"'),
        headers={"content-type": "text/event-stream"},
    )


async def _bridged_messages_reply(
    model_params: Mapping[str, object], cache_key: str, *, stream: bool
) -> tuple[str, str | None]:
    if not stream:
        message: Final = await _bridged_messages_call(model_params, cache_key)
        return "".join(block["text"] for block in message["content"]), message["stop_reason"]
    events: Final = b"".join(
        await _collect(
            await handler.anthropic_messages(
                **model_params,
                max_tokens=16,
                messages=[{"role": "user", "content": "which greek letter?"}],
                cache_key=cache_key,
                stream=True,
            )
        )
    )
    await _await_cache_writes()
    payloads: Final = _sse_payloads(events)
    stop_reasons: Final = tuple(
        payload["delta"].get("stop_reason") for payload in payloads if payload.get("type") == "message_delta"
    )
    return "".join(_text_deltas(payloads)), stop_reasons[-1] if stop_reasons else None


@pytest.mark.parametrize("stream", [False, True], ids=["json", "streamed"])
@pytest.mark.usefixtures("local_cache")
@pytest.mark.asyncio
async def test_a_chat_entry_under_the_caller_cache_key_serves_a_responses_bridged_messages_call(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, caller_cache_key: str, stream: bool
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post(url__regex=_VLLM_CHAT_URL).mock(return_value=httpx.Response(200, json=_CHAT_BODY))
    provider: Final = respx_mock.post(url__regex=_RESPONSES_URL).mock(side_effect=_responses_reply("completed"))
    await _cache_a_chat_completion_entry(caller_cache_key)
    await _await_cache_writes()

    reply: Final = await _bridged_messages_reply(_OPENAI_MODEL, caller_cache_key, stream=stream)

    assert reply == ("ALPHA", "end_turn")
    assert provider.call_count == 0


async def _responses_api_reply_kind(model_params: Mapping[str, object], cache_key: str, *, stream: bool) -> object:
    response: Final = await litellm.aresponses(
        **model_params, input="which greek letter?", cache_key=cache_key, stream=stream
    )
    if not stream:
        return getattr(response, "object", None)
    events: Final = [event async for event in response]
    return getattr(events[-1], "type", None)


@pytest.mark.parametrize(
    "stream, reply_kind", [(False, "response"), (True, "response.completed")], ids=["json", "streamed"]
)
@pytest.mark.usefixtures("local_cache")
@pytest.mark.asyncio
async def test_a_direct_responses_call_serves_a_chat_entry_under_its_cache_key_as_a_responses_api_reply(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, caller_cache_key: str, stream: bool, reply_kind: str
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post(url__regex=_VLLM_CHAT_URL).mock(return_value=httpx.Response(200, json=_CHAT_BODY))
    provider: Final = respx_mock.post(url__regex=_RESPONSES_URL).mock(side_effect=_responses_reply("completed"))
    await _cache_a_chat_completion_entry(caller_cache_key)
    await _await_cache_writes()

    assert await _responses_api_reply_kind(_OPENAI_MODEL, caller_cache_key, stream=stream) == reply_kind
    assert provider.call_count == 0


async def _responses_bridged_messages_call(cache_key: str) -> object:
    return await _bridged_messages_reply(_OPENAI_MODEL, cache_key, stream=False)


async def _streamed_responses_bridged_messages_call(cache_key: str) -> object:
    return await _bridged_messages_reply(_OPENAI_MODEL, cache_key, stream=True)


async def _native_messages_call(cache_key: str) -> object:
    return await _native_json_call(cache_key=cache_key)


async def _streamed_native_messages_call(cache_key: str) -> object:
    return await _native_stream_call(cache_key=cache_key)


@pytest.mark.parametrize(
    "call_other_endpoint",
    [
        pytest.param(_responses_call, id="responses"),
        pytest.param(_responses_bridged_messages_call, id="responses-bridged-messages"),
        pytest.param(_streamed_responses_bridged_messages_call, id="streamed-responses-bridged-messages"),
        pytest.param(_native_messages_call, id="native-messages"),
        pytest.param(_streamed_native_messages_call, id="streamed-native-messages"),
    ],
)
@pytest.mark.usefixtures("local_cache")
@pytest.mark.asyncio
async def test_a_chat_entry_under_the_caller_cache_key_keeps_serving_chat_calls_after_another_endpoint_uses_it(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    caller_cache_key: str,
    call_other_endpoint: Callable[[str], Awaitable[object]],
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    chat_upstream: Final = respx_mock.post(url__regex=_VLLM_CHAT_URL).mock(
        return_value=httpx.Response(200, json=_CHAT_BODY)
    )
    respx_mock.post(url__regex=_RESPONSES_URL).mock(side_effect=_responses_reply("completed"))
    respx_mock.post(url__regex=_ANTHROPIC_URL).mock(side_effect=_anthropic_reply)
    await _cache_a_chat_completion_entry(caller_cache_key)
    await _await_cache_writes()

    await call_other_endpoint(caller_cache_key)
    await _await_cache_writes()
    repeat: Final = await _chat_call(caller_cache_key)

    assert getattr(repeat, "object", None) == "chat.completion"
    assert chat_upstream.call_count == 1


@pytest.mark.parametrize(
    "stream, reply_kind", [(False, "response"), (True, "response.completed")], ids=["json", "streamed"]
)
@pytest.mark.usefixtures("local_cache")
@pytest.mark.asyncio
async def test_a_responses_call_on_the_chat_completions_bridge_serves_its_chat_entry_as_a_responses_api_reply(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, caller_cache_key: str, stream: bool, reply_kind: str
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    provider: Final = respx_mock.post(url__regex=_VLLM_CHAT_URL).mock(
        return_value=httpx.Response(200, json=_CHAT_BODY)
    )
    await _cache_a_chat_completion_entry(caller_cache_key)
    await _await_cache_writes()

    bridged_model: Final = {**_SELF_HOSTED_MODEL, "use_chat_completions_api": True}
    assert await _responses_api_reply_kind(bridged_model, caller_cache_key, stream=stream) == reply_kind
    assert provider.call_count == 1


@pytest.mark.parametrize(
    "model_params, upstream_url, cut_short_reply",
    [
        pytest.param(_OPENAI_MODEL, _RESPONSES_URL, _responses_reply("incomplete"), id="responses-bridge"),
        pytest.param(_SELF_HOSTED_MODEL, _VLLM_CHAT_URL, _chat_reply_cut_at_max_tokens, id="chat-bridge"),
    ],
)
@pytest.mark.usefixtures("local_cache")
@pytest.mark.asyncio
async def test_a_keyed_streamed_reply_cut_at_max_tokens_on_a_bridged_model_is_served_from_cache(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    caller_cache_key: str,
    model_params: Mapping[str, object],
    upstream_url: str,
    cut_short_reply: Callable[[httpx.Request], httpx.Response],
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    provider: Final = respx_mock.post(url__regex=upstream_url).mock(side_effect=cut_short_reply)

    fresh: Final = await _bridged_messages_reply(model_params, caller_cache_key, stream=True)
    repeat: Final = await _bridged_messages_reply(model_params, caller_cache_key, stream=True)

    assert provider.call_count == 1
    assert fresh[1] == "max_tokens"
    assert repeat == fresh


@pytest.mark.usefixtures("local_cache")
@pytest.mark.asyncio
async def test_a_direct_responses_stream_cut_at_max_tokens_is_not_served_from_cache(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, caller_cache_key: str
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    provider: Final = respx_mock.post(url__regex=_RESPONSES_URL).mock(side_effect=_responses_reply("incomplete"))

    fresh: Final = await _responses_api_reply_kind(_OPENAI_MODEL, caller_cache_key, stream=True)
    await _await_cache_writes()
    repeat: Final = await _responses_api_reply_kind(_OPENAI_MODEL, caller_cache_key, stream=True)

    assert (fresh, repeat) == ("response.incomplete", "response.incomplete")
    assert provider.call_count == 2
