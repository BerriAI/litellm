import asyncio
from collections.abc import AsyncIterator
from typing import Final

import pytest
from pydantic import TypeAdapter

import litellm
from litellm.caching.caching import Cache
from litellm.caching.caching_handler import (
    _PENDING_CACHE_WRITES,  # pyright: ignore[reportPrivateUsage]  # await the existing background cache writer before the next request
)
from tests.test_litellm_rust.messages.data import MESSAGES, MESSAGES_EVENTS, MESSAGES_RESPONSE, MESSAGES_TEXT
from tests.test_litellm_rust.support.callback_recorder import RecordingLogger, drain_logging
from tests.test_litellm_rust.support.recording_server import RecordingServer, ResponseSpec
from tests.test_litellm_rust.support.routing import assert_served_natively

MODEL: Final = "anthropic/claude-test"
STREAM: Final = ResponseSpec(body=None, events=MESSAGES_EVENTS)
_CHUNKS: Final = TypeAdapter(list[bytes])


async def cache_writes_settled() -> None:
    await asyncio.gather(*tuple(_PENDING_CACHE_WRITES))


@pytest.mark.asyncio
async def test_calls_with_positional_prompts_and_a_keyword_model_each_reach_the_wire_under_a_cache(
    server: RecordingServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "cache", Cache())
    server.expected_requests = 2
    prompts: Final = ([{"role": "user", "content": "alpha"}], [{"role": "user", "content": "bravo"}])

    for prompt in prompts:
        await litellm.anthropic_messages(16, prompt, model=MODEL, api_key="test-key", api_base=server.base_url)
        await cache_writes_settled()

    assert_served_natively(server, count=2)
    bodies: Final = tuple(request.body for request in server.requests)
    assert [body.get("messages") for body in bodies if isinstance(body, dict)] == list(prompts)


@pytest.mark.asyncio
async def test_a_positional_call_reads_the_cache_entry_its_keyword_twin_wrote(
    server: RecordingServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "cache", Cache())

    await litellm.anthropic_messages(
        max_tokens=16, messages=list(MESSAGES), model=MODEL, api_key="test-key", api_base=server.base_url
    )
    await cache_writes_settled()
    cached: Final = await litellm.anthropic_messages(
        16, list(MESSAGES), MODEL, api_key="test-key", api_base=server.base_url
    )

    assert_served_natively(server)
    assert isinstance(cached, dict)
    assert cached["id"] == MESSAGES_RESPONSE["id"]


@pytest.mark.asyncio
async def test_a_mixed_positional_call_reads_the_entry_the_sync_entrys_async_handoff_wrote(
    server: RecordingServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "cache", Cache())

    await litellm.anthropic_messages_handler(
        16, list(MESSAGES), model=MODEL, api_key="test-key", api_base=server.base_url, is_async=True
    )
    await cache_writes_settled()
    cached: Final = await litellm.anthropic_messages(
        16, list(MESSAGES), model=MODEL, api_key="test-key", api_base=server.base_url
    )

    assert_served_natively(server)
    assert isinstance(cached, dict)
    assert cached["id"] == MESSAGES_RESPONSE["id"]


@pytest.mark.asyncio
async def test_a_positional_stream_is_cached_once_and_its_repeat_replays_from_the_cache(
    server: RecordingServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache: Final = Cache()
    monkeypatch.setattr(litellm, "cache", cache)
    server.enqueue(STREAM)
    recorder: Final = RecordingLogger()
    args: Final = (16, list(MESSAGES), MODEL, None, None, True)

    stream: Final = await litellm.anthropic_messages(
        *args, api_key="test-key", api_base=server.base_url, callbacks=[recorder]
    )
    assert isinstance(stream, AsyncIterator)
    chunks: Final = [chunk async for chunk in stream]
    await recorder.wait_for_async("async_log_success_event")
    await drain_logging()
    await cache_writes_settled()
    repeat: Final = await litellm.anthropic_messages(*args, api_key="test-key", api_base=server.base_url)
    assert isinstance(repeat, AsyncIterator)
    replayed: Final = _CHUNKS.validate_python([chunk async for chunk in repeat])

    assert_served_natively(server)
    assert b"".join(chunks) == b"".join(STREAM.payloads())
    assert MESSAGES_TEXT.encode() in b"".join(replayed)
    assert recorder.names.count("async_log_success_event") == 1
    assert len(cache.cache.cache_dict) == 1
