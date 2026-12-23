import asyncio
import datetime
import json
from collections.abc import AsyncIterator, Callable
from typing import Final

import pytest

import litellm
from litellm.caching.caching import Cache, SerializedResponse
from litellm.caching.caching_handler import _PENDING_CACHE_WRITES, LLMCachingHandler
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.anthropic.messages.native.response_cache import (
    AnthropicMessagesStreamCacheWriter,
    CachedAnthropicMessagesStreamIterator,
)
from litellm.rust_bridge.host.cache import (
    caching_handler,
    configured_cache,
    lookup,
    store_response,
    store_verbatim,
    stream_hit,
    wrap_stream,
)
from litellm.types.caching import CACHE_KEY_ENDPOINT_KWARG, CACHED_STREAM_EVENTS_KEY, LiteLLMCacheType
from litellm.types.utils import CallTypes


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
_MESSAGES_ENDPOINT: Final = {CACHE_KEY_ENDPOINT_KWARG: CallTypes.anthropic_messages}


async def _stored(response: dict[str, object], store: Callable[..., None] = store_response) -> object:
    cache: Final = Cache(type=LiteLLMCacheType.LOCAL)
    store(cache, response, **_REQUEST)
    await asyncio.gather(*_PENDING_CACHE_WRITES)
    return await cache.async_get_cache(**_REQUEST, **_MESSAGES_ENDPOINT)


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
    message: Final = {"id": "msg_5", "type": "message", "content": [{"type": "text", "text": "hi"}]}
    store_response(cache, message, **_REQUEST, **_MESSAGES_ENDPOINT)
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
    await cache.async_add_cache(
        SerializedResponse(response=message, model_prefix="databricks/"), **_REQUEST, **_MESSAGES_ENDPOINT
    )
    logging_obj: Final = _logging()

    assert await lookup(cache, anthropic_messages, **_REQUEST, litellm_logging_obj=logging_obj) == message
    assert logging_obj.cached_model_prefix == "databricks/"


def _answer(text: str) -> tuple[bytes, ...]:
    delta: Final = json.dumps(
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}}
    )
    return (f"event: content_block_delta\ndata: {delta}\n\n".encode(), b"event: message_stop\ndata: {}\n\n")


async def _streamed(events: tuple[bytes, ...]) -> AsyncIterator[bytes]:
    for event in events:
        yield event


@pytest.mark.asyncio
async def test_a_streamed_no_cache_answer_replaces_the_entry_later_requests_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache: Final = Cache(type=LiteLLMCacheType.LOCAL, supported_call_types=["anthropic_messages"])
    monkeypatch.setattr(litellm, "cache", cache)
    await cache.async_add_cache(
        {CACHED_STREAM_EVENTS_KEY: [event.decode() for event in _answer("old")]}, **_REQUEST, **_MESSAGES_ENDPOINT
    )
    fresh: Final = _answer("fresh")
    refresh: Final = wrap_stream(
        cache,
        anthropic_messages,
        _streamed(fresh),
        None,
        **_REQUEST,
        cache={"no-cache": True},
        litellm_logging_obj=_logging(),
    )
    assert isinstance(refresh, AnthropicMessagesStreamCacheWriter)
    assert [chunk async for chunk in refresh] == list(fresh)
    await asyncio.gather(*_PENDING_CACHE_WRITES)
    logging_obj: Final = _logging()

    assert await lookup(cache, anthropic_messages, **_REQUEST, litellm_logging_obj=logging_obj) is not None
    replay: Final = stream_hit(logging_obj)
    assert isinstance(replay, CachedAnthropicMessagesStreamIterator)
    assert [chunk async for chunk in replay] == list(fresh)


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True])
async def test_a_no_cache_answer_is_never_replaced_by_the_one_saved_before_cache_keys_were_sorted(
    monkeypatch: pytest.MonkeyPatch, streamed: bool
) -> None:
    cache: Final = Cache(type=LiteLLMCacheType.LOCAL, supported_call_types=["anthropic_messages"])
    monkeypatch.setattr(litellm, "cache", cache)
    sorted_key: Final = cache.get_cache_key(**_REQUEST, **_MESSAGES_ENDPOINT)
    saved_before_upgrade: Final = {"id": "msg_old", "content": [{"type": "text", "text": "old"}]}
    cache.add_cache(saved_before_upgrade, cache_key=cache.pre_sort_cache_key(sorted_key, _REQUEST))
    assert await lookup(cache, anthropic_messages, **_REQUEST, litellm_logging_obj=_logging()) == saved_before_upgrade
    refresh: Final = {**_REQUEST, "cache": {"no-cache": True}, "litellm_logging_obj": _logging()}

    if streamed:
        writer: Final = wrap_stream(cache, anthropic_messages, _streamed(_answer("fresh")), None, **refresh)
        assert isinstance(writer, AnthropicMessagesStreamCacheWriter)
        assert [chunk async for chunk in writer]
    else:
        store_response(cache, {"id": "msg_fresh", "content": [{"type": "text", "text": "fresh"}]}, **refresh)
    await asyncio.gather(*_PENDING_CACHE_WRITES)
    await asyncio.gather(*_PENDING_CACHE_WRITES)
    cache.cache.delete_cache(sorted_key)

    assert await lookup(cache, anthropic_messages, **_REQUEST, litellm_logging_obj=_logging()) is None
