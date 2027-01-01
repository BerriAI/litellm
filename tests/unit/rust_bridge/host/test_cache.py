import asyncio
import datetime
import uuid
from collections.abc import AsyncIterator, Callable
from typing import Final

import pytest

import litellm
from litellm.llms.anthropic.messages.native.agentic_streaming_iterator import AgenticAnthropicStreamingIterator
from litellm.llms.anthropic.messages.native.streaming_iterator import AnthropicMessagesStreamingResponse
from litellm.llms.anthropic.messages.utils import anthropic_sse_frame
from litellm.caching.caching import Cache, SerializedResponse
from litellm.caching.caching_handler import _PENDING_CACHE_WRITES, LLMCachingHandler, response_cache_tiers
from litellm.caching.dual_cache import DualCache
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.caching.redis_cache import RedisCache
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.anthropic.messages.native.response_cache import AnthropicMessagesStreamCacheWriter
from litellm.rust_bridge.host.cache import (
    caching_handler,
    configured_cache,
    lookup,
    remember_unclamped,
    store_response,
    store_stream,
    store_verbatim,
    stream_hit,
    stream_writer,
    wrap_stream,
)
from litellm.types.caching import CACHED_STREAM_EVENTS_KEY, LiteLLMCacheType


def test_configured_cache_preserves_identity_and_observes_runtime_replacement(monkeypatch: pytest.MonkeyPatch) -> None:
    initial: Final = Cache(type=LiteLLMCacheType.LOCAL)
    replacement: Final = Cache(type=LiteLLMCacheType.LOCAL)
    monkeypatch.setattr(litellm, "cache", initial)
    assert configured_cache() is initial

    monkeypatch.setattr(litellm, "cache", replacement)
    assert configured_cache() is replacement

    monkeypatch.setattr(litellm, "cache", None)
    assert configured_cache() is None


_REQUEST: Final = {"model": "claude-sonnet-4-5", "messages": [{"role": "user", "content": "hi"}]}


def _unique_request() -> dict[str, object]:
    return {**_REQUEST, "messages": [{"role": "user", "content": f"hi {uuid.uuid4()}"}]}


async def _stored(response: dict[str, object], store: Callable[..., None] = store_response) -> object:
    cache: Final = Cache(type=LiteLLMCacheType.LOCAL)
    store(cache, response, **_REQUEST)
    await asyncio.gather(*_PENDING_CACHE_WRITES)
    return await cache.async_get_cache(**_REQUEST)


@pytest.mark.asyncio
async def test_store_response_drops_only_the_rust_marker_header_from_the_cached_entry() -> None:
    stored: Final = await _stored(
        {
            "id": "msg_1",
            "_hidden_params": {"additional_headers": {"x-litellm-rust": "true", "llm_provider-x": "1"}, "model": "m"},
        }
    )
    assert stored == {
        "id": "msg_1",
        "_hidden_params": {"additional_headers": {"llm_provider-x": "1"}, "model": "m"},
    }


@pytest.mark.asyncio
async def test_store_response_keeps_an_entry_without_the_rust_marker_unchanged() -> None:
    response: Final = {"id": "msg_2", "_hidden_params": {"additional_headers": {"llm_provider-x": "1"}}}
    assert await _stored(response) == response


async def _events() -> AsyncIterator[bytes]:
    yield b"event: message_stop\ndata: {}\n\n"


async def anthropic_messages() -> None:
    return None


def _logging() -> Logging:
    return Logging(
        model="claude-sonnet-4-5",
        messages=[],
        stream=True,
        call_type="anthropic_messages",
        start_time=datetime.datetime.now(),
        litellm_call_id="messages",
        function_id="messages",
    )


def test_wrap_stream_hands_the_stream_to_the_cache_writer_the_client_wrapper_uses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache: Final = Cache(type=LiteLLMCacheType.LOCAL, supported_call_types=["anthropic_messages"])
    monkeypatch.setattr(litellm, "cache", cache)
    stream: Final = _events()

    wrapped: Final = wrap_stream(cache, anthropic_messages, stream, None, **_REQUEST, litellm_logging_obj=_logging())

    assert isinstance(wrapped, AnthropicMessagesStreamCacheWriter)
    assert wrapped.stream is stream


def test_wrap_stream_leaves_a_stream_the_cache_would_not_store(monkeypatch: pytest.MonkeyPatch) -> None:
    cache: Final = Cache(type=LiteLLMCacheType.LOCAL, supported_call_types=["anthropic_messages"])
    monkeypatch.setattr(litellm, "cache", cache)
    stream: Final = _events()

    assert (
        wrap_stream(
            cache,
            anthropic_messages,
            stream,
            None,
            **_REQUEST,
            cache={"no-store": True},
            litellm_logging_obj=_logging(),
        )
        is stream
    )


@pytest.mark.asyncio
async def test_store_verbatim_keeps_the_rust_marker_header_in_the_cached_entry() -> None:
    response: Final[dict[str, object]] = {
        "id": "msg_3",
        "_hidden_params": {"additional_headers": {"x-litellm-rust": "true", "llm_provider-x": "1"}},
    }
    assert await _stored(response, store_verbatim) == response


@pytest.mark.asyncio
@pytest.mark.parametrize("store", [store_response, store_verbatim])
@pytest.mark.parametrize("content", [[], [{"type": "text", "text": ""}]])
async def test_a_message_without_output_is_never_stored(
    store: Callable[..., None], content: list[dict[str, object]]
) -> None:
    assert await _stored({"id": "msg_4", "type": "message", "content": content}, store) is None


def test_wrap_stream_writes_through_the_handler_that_read_the_cache_over_a_later_call_s(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache: Final = Cache(type=LiteLLMCacheType.LOCAL, supported_call_types=["anthropic_messages"])
    monkeypatch.setattr(litellm, "cache", cache)
    logging_obj: Final = _logging()
    read: Final = LLMCachingHandler(
        original_function=anthropic_messages, request_kwargs=dict(_REQUEST), start_time=datetime.datetime.now()
    )
    logging_obj.llm_caching_handler = LLMCachingHandler(
        original_function=anthropic_messages, request_kwargs={}, start_time=datetime.datetime.now()
    )

    wrapped: Final = wrap_stream(
        cache, anthropic_messages, _events(), read, **_REQUEST, litellm_logging_obj=logging_obj
    )

    assert isinstance(wrapped, AnthropicMessagesStreamCacheWriter)
    assert wrapped.caching_handler is read


async def _message_events() -> AsyncIterator[bytes]:
    yield b'event: message_start\ndata: {"type": "message_start", "message": {"id": "msg_7", "content": []}}\n\n'
    yield b'event: content_block_delta\ndata: {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "7"}}\n\n'
    yield b'event: message_stop\ndata: {"type": "message_stop"}\n\n'


@pytest.mark.asyncio
async def test_a_clamped_no_cache_stream_python_serves_is_stored_where_the_next_plain_call_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache: Final = Cache(type=LiteLLMCacheType.LOCAL, supported_call_types=["anthropic_messages"])
    monkeypatch.setattr(litellm, "cache", cache)
    asked: Final = {**_REQUEST, "max_tokens": 640000}
    refresh_logging: Final = _logging()
    remember_unclamped(refresh_logging, asked["max_tokens"])

    wrapped: Final = wrap_stream(
        cache,
        anthropic_messages,
        _message_events(),
        None,
        **{**asked, "max_tokens": 64000},
        cache={"no-cache": True},
        litellm_logging_obj=refresh_logging,
    )
    assert isinstance(wrapped, AnthropicMessagesStreamCacheWriter)
    served: Final = [chunk async for chunk in wrapped]
    await asyncio.gather(*_PENDING_CACHE_WRITES)
    plain_logging: Final = _logging()

    assert len(served) == 3
    assert await lookup(cache, anthropic_messages, **asked, litellm_logging_obj=plain_logging) is not None
    assert stream_hit(plain_logging) is not None


class _ReadPausedAfterRedis(RedisCache):
    def __init__(self, url: str, fetched: asyncio.Event, release: asyncio.Event) -> None:
        super().__init__(url=url)
        self.fetched: Final = fetched
        self.release: Final = release

    async def async_get_cache(  # pyright: ignore[reportIncompatibleMethodOverride]  # forwards the Redis read unchanged
        self,
        key: str,
        parent_otel_span: object = None,
        **kwargs: object,  # kwargs-ok: the Redis read's own keyword arguments
    ) -> object:
        value: Final = await super().async_get_cache(key, parent_otel_span, **kwargs)  # pyright: ignore[reportArgumentType]  # forwarded as received
        self.fetched.set()
        await self.release.wait()
        return value


@pytest.mark.asyncio
async def test_a_plain_read_that_overlaps_a_refresh_does_not_put_the_old_message_back_in_worker_memory(
    monkeypatch: pytest.MonkeyPatch, router_redis: tuple[RedisCache, object]
) -> None:
    request: Final = _unique_request()
    url: Final = router_redis[0].redis_kwargs["url"]
    cache: Final = Cache(type=LiteLLMCacheType.REDIS, url=url, supported_call_types=["anthropic_messages"])
    monkeypatch.setattr(litellm, "cache", cache)
    old: Final = {"id": "msg_old", "type": "message", "content": [{"type": "text", "text": "1"}]}
    refreshed: Final = {**old, "id": "msg_refreshed"}
    store_response(cache, old, **request, litellm_logging_obj=_logging())
    await asyncio.gather(*_PENDING_CACHE_WRITES)
    worker: Final = response_cache_tiers(cache)
    assert worker is not None
    worker.in_memory_cache.delete_cache(cache.get_cache_key(**request))
    fetched: Final = asyncio.Event()
    release: Final = asyncio.Event()
    overlapping: Final = DualCache(
        redis_cache=_ReadPausedAfterRedis(url, fetched, release), in_memory_cache=worker.in_memory_cache
    )

    plain_read: Final = asyncio.create_task(cache.async_get_cache(dynamic_cache_object=overlapping, **request))
    await fetched.wait()
    store_response(cache, refreshed, **request, cache={"no-cache": True}, litellm_logging_obj=_logging())
    await asyncio.gather(*_PENDING_CACHE_WRITES)
    release.set()
    await plain_read

    assert await cache.async_get_cache(dynamic_cache_object=worker, **request) == refreshed


@pytest.mark.asyncio
async def test_editing_a_refreshed_message_after_it_is_stored_leaves_the_cached_message_unchanged(
    monkeypatch: pytest.MonkeyPatch, router_redis: tuple[RedisCache, object]
) -> None:
    request: Final = _unique_request()
    cache: Final = Cache(
        type=LiteLLMCacheType.REDIS, url=router_redis[0].redis_kwargs["url"], supported_call_types=["anthropic_messages"]
    )
    monkeypatch.setattr(litellm, "cache", cache)
    served: Final[dict[str, object]] = {"id": "msg_8", "type": "message", "content": [{"type": "text", "text": "8"}]}
    store_response(cache, served, **request, cache={"no-cache": True}, litellm_logging_obj=_logging())
    await asyncio.gather(*_PENDING_CACHE_WRITES)

    served["content"] = [{"type": "text", "text": "edited after serving"}]

    assert await cache.async_get_cache(dynamic_cache_object=response_cache_tiers(cache), **request) == {
        "id": "msg_8",
        "type": "message",
        "content": [{"type": "text", "text": "8"}],
    }


@pytest.mark.asyncio
async def test_a_refresh_another_instance_stores_reaches_this_worker_after_its_own_plain_write(
    monkeypatch: pytest.MonkeyPatch, router_redis: tuple[RedisCache, object]
) -> None:
    request: Final = _unique_request()
    cache: Final = Cache(
        type=LiteLLMCacheType.REDIS, url=router_redis[0].redis_kwargs["url"], supported_call_types=["anthropic_messages"]
    )
    monkeypatch.setattr(litellm, "cache", cache)
    assert isinstance(cache.cache, RedisCache)
    old: Final = {"id": "msg_old", "type": "message", "content": [{"type": "text", "text": "1"}]}
    refreshed: Final = {**old, "id": "msg_refreshed"}
    store_response(cache, old, **request, litellm_logging_obj=_logging())
    await asyncio.gather(*_PENDING_CACHE_WRITES)
    other_instance: Final = DualCache(redis_cache=cache.cache, in_memory_cache=InMemoryCache())

    await cache.async_add_cache(refreshed, dynamic_cache_object=other_instance, **request)

    assert await cache.async_get_cache(dynamic_cache_object=response_cache_tiers(cache), **request) == refreshed


@pytest.mark.asyncio
async def test_a_clamped_refresh_stream_is_stored_for_the_plain_call_after_inner_turns_stored_their_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache: Final = Cache(type=LiteLLMCacheType.LOCAL, supported_call_types=["anthropic_messages"])
    monkeypatch.setattr(litellm, "cache", cache)
    asked: Final = {**_REQUEST, "max_tokens": 640000}
    clamped: Final = {**asked, "max_tokens": 64000}
    shared_logging: Final = _logging()
    remember_unclamped(shared_logging, asked["max_tokens"])
    inner_turn: Final = {**clamped, "messages": [*_REQUEST["messages"], {"role": "assistant", "content": "tool"}]}
    store_response(
        cache,
        {"id": "msg_inner", "type": "message", "content": [{"type": "text", "text": "tool"}]},
        **inner_turn,
        cache={"no-cache": True},
        litellm_logging_obj=shared_logging,
    )

    wrapped: Final = wrap_stream(
        cache,
        anthropic_messages,
        _message_events(),
        None,
        **clamped,
        cache={"no-cache": True},
        litellm_logging_obj=shared_logging,
    )
    assert isinstance(wrapped, AnthropicMessagesStreamCacheWriter)
    _ = [chunk async for chunk in wrapped]
    await asyncio.gather(*_PENDING_CACHE_WRITES)
    plain_logging: Final = _logging()

    assert await lookup(cache, anthropic_messages, **asked, litellm_logging_obj=plain_logging) is not None
    assert stream_hit(plain_logging) is not None


@pytest.mark.asyncio
async def test_a_plain_message_is_stored_where_its_repeat_reads_after_inner_turns_read_the_cache_themselves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache: Final = Cache(type=LiteLLMCacheType.LOCAL, supported_call_types=["anthropic_messages"])
    monkeypatch.setattr(litellm, "cache", cache)
    shared_logging: Final = _logging()
    inner_turn: Final = {**_REQUEST, "messages": [*_REQUEST["messages"], {"role": "assistant", "content": "tool"}]}
    final_answer: Final = {"id": "msg_outer", "type": "message", "content": [{"type": "text", "text": "done"}]}
    assert await lookup(cache, anthropic_messages, **_REQUEST, litellm_logging_obj=shared_logging) is None
    assert await lookup(cache, anthropic_messages, **inner_turn, litellm_logging_obj=shared_logging) is None
    store_response(
        cache,
        {"id": "msg_inner", "type": "message", "content": [{"type": "text", "text": "tool"}]},
        **inner_turn,
        litellm_logging_obj=shared_logging,
    )

    store_response(cache, final_answer, **_REQUEST, litellm_logging_obj=shared_logging)
    await asyncio.gather(*_PENDING_CACHE_WRITES)

    assert await lookup(cache, anthropic_messages, **_REQUEST, litellm_logging_obj=_logging()) == final_answer


def test_caching_handler_is_the_one_the_logging_object_holds() -> None:
    logging_obj: Final = _logging()
    assert caching_handler(litellm_logging_obj=logging_obj) is None
    handler: Final = LLMCachingHandler(
        original_function=anthropic_messages, request_kwargs={}, start_time=datetime.datetime.now()
    )
    logging_obj.llm_caching_handler = handler
    assert caching_handler(litellm_logging_obj=logging_obj) is handler


@pytest.mark.asyncio
async def test_a_hit_without_stream_events_is_not_replayed_as_a_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    cache: Final = Cache(type=LiteLLMCacheType.LOCAL, supported_call_types=["anthropic_messages"])
    monkeypatch.setattr(litellm, "cache", cache)
    store_response(cache, {"id": "msg_5", "type": "message", "content": [{"type": "text", "text": "hi"}]}, **_REQUEST)
    await asyncio.gather(*_PENDING_CACHE_WRITES)
    logging_obj: Final = _logging()

    assert await lookup(cache, anthropic_messages, **_REQUEST, litellm_logging_obj=logging_obj) is not None
    assert stream_hit(logging_obj) is None


@pytest.mark.asyncio
async def test_a_hit_on_an_entry_a_bridged_provider_wrote_serves_the_message_without_the_stored_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache: Final = Cache(type=LiteLLMCacheType.LOCAL, supported_call_types=["anthropic_messages"])
    monkeypatch.setattr(litellm, "cache", cache)
    message: Final = {
        "id": "msg_6",
        "type": "message",
        "model": "databricks/meta-llama-3.3-70b-instruct",
        "content": [{"type": "text", "text": "OK"}],
    }
    await cache.async_add_cache(SerializedResponse(response=message, model_prefix="databricks/"), **_REQUEST)
    logging_obj: Final = _logging()

    assert await lookup(cache, anthropic_messages, **_REQUEST, litellm_logging_obj=logging_obj) == message
    assert logging_obj.cached_model_prefix == "databricks/"


_PROVIDER_FRAMES: Final = tuple(
    anthropic_sse_frame(event)
    for event in (
        {"type": "message_start", "message": {"id": "msg_1", "role": "assistant", "model": "m", "content": []}},
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "tool_use", "id": "toolu_1", "name": "litellm_web_search", "input": {}},
        },
        {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": "{}"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 1}},
        {"type": "message_stop"},
    )
)


async def _provider_stream() -> AsyncIterator[bytes]:
    for frame in _PROVIDER_FRAMES:
        yield frame


class _SearchingHandler:
    async def _call_agentic_completion_hooks(self, **_: object) -> dict[str, object]:
        return {
            "id": "msg_2",
            "type": "message",
            "role": "assistant",
            "model": "m",
            "content": [{"type": "text", "text": "searched answer"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }


def _stream_over(logging_obj: Logging, hold_back: bool) -> AnthropicMessagesStreamingResponse:
    return AnthropicMessagesStreamingResponse(
        completion_stream=AgenticAnthropicStreamingIterator(
            completion_stream=_provider_stream(),
            http_handler=_SearchingHandler(),
            model="m",
            messages=[],
            anthropic_messages_provider_config=None,
            anthropic_messages_optional_request_params={},
            logging_obj=logging_obj,
            custom_llm_provider="anthropic",
            kwargs={},
            hold_back=hold_back,
            server_fulfilled_tool_names=frozenset({"litellm_web_search"}) if hold_back else frozenset(),
        ),
        hidden_params={},
        litellm_logging_obj=logging_obj,
    )


async def _cached_events_after_serving(monkeypatch: pytest.MonkeyPatch, hold_back: bool) -> tuple[str, list[str]]:
    cache: Final = Cache(type=LiteLLMCacheType.LOCAL, supported_call_types=["anthropic_messages"])
    monkeypatch.setattr(litellm, "cache", cache)
    request: Final = {**_REQUEST, "stream": True}
    logging_obj: Final = _logging()
    logging_obj.llm_caching_handler = LLMCachingHandler(
        original_function=anthropic_messages, request_kwargs=dict(request), start_time=datetime.datetime.now()
    )

    served: Final = stream_writer(logging_obj, _stream_over(logging_obj, hold_back))
    assert isinstance(served, AnthropicMessagesStreamCacheWriter)
    sent: Final = b"".join([frame async for frame in served if isinstance(frame, bytes)]).decode()
    await store_stream(
        cache,
        {CACHED_STREAM_EVENTS_KEY: [frame.decode() for frame in _PROVIDER_FRAMES]},
        **request,
        litellm_logging_obj=logging_obj,
    )
    await asyncio.gather(*_PENDING_CACHE_WRITES)

    cached: Final = await cache.async_get_cache(**request)
    assert isinstance(cached, dict)
    return sent, list(cached[CACHED_STREAM_EVENTS_KEY])


@pytest.mark.asyncio
async def test_a_stream_holding_back_a_server_tool_call_is_cached_as_the_caller_received_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent, cached = await _cached_events_after_serving(monkeypatch, hold_back=True)

    assert "searched answer" in sent
    assert "litellm_web_search" not in sent
    assert "".join(cached) == sent


@pytest.mark.asyncio
async def test_a_stream_that_holds_nothing_back_is_cached_as_the_provider_sent_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, cached = await _cached_events_after_serving(monkeypatch, hold_back=False)

    assert cached == [frame.decode() for frame in _PROVIDER_FRAMES]


@pytest.mark.asyncio
async def test_a_fallback_stream_is_cached_after_a_stream_holding_back_a_tool_call_failed_unserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache: Final = Cache(type=LiteLLMCacheType.LOCAL, supported_call_types=["anthropic_messages"])
    monkeypatch.setattr(litellm, "cache", cache)
    request: Final = {**_REQUEST, "stream": True}
    logging_obj: Final = _logging()
    logging_obj.llm_caching_handler = LLMCachingHandler(
        original_function=anthropic_messages, request_kwargs=dict(request), start_time=datetime.datetime.now()
    )
    provider_events: Final = [frame.decode() for frame in _PROVIDER_FRAMES]

    stream_writer(logging_obj, _stream_over(logging_obj, hold_back=True))
    fallback: Final = stream_writer(logging_obj, _stream_over(logging_obj, hold_back=False))
    assert isinstance(fallback, AnthropicMessagesStreamCacheWriter)
    assert [frame async for frame in fallback], "the fallback's stream served nothing"
    await store_stream(cache, {CACHED_STREAM_EVENTS_KEY: provider_events}, **request, litellm_logging_obj=logging_obj)
    await asyncio.gather(*_PENDING_CACHE_WRITES)

    cached: Final = await cache.async_get_cache(**request)
    assert isinstance(cached, dict), "the fallback's stream was served but never stored"
    assert list(cached[CACHED_STREAM_EVENTS_KEY]) == provider_events
