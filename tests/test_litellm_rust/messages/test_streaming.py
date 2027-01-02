import asyncio
import dataclasses
import gc
import uuid
from collections.abc import AsyncIterator, Iterator, Mapping
from typing import Final, cast  # noqa: TID251  # narrows the untyped Messages entry to its stream shape

import httpx
import pytest
from pydantic import TypeAdapter

import litellm
from litellm.types.utils import ModelResponse, Usage
from tests.test_litellm_rust.messages.data import MESSAGES_EVENTS, MESSAGES_RESPONSE, call
from tests.test_litellm_rust.support.callback_recorder import HookEvent, RecordingLogger, drain_logging
from tests.test_litellm_rust.support.isolation import rebound
from tests.test_litellm_rust.support.recording_server import RecordingServer, ResponseSpec, relaxed
from tests.test_litellm_rust.support.routing import assert_served_natively

pytestmark = pytest.mark.requires_rust_extension

_OBJECT: Final = TypeAdapter(dict[str, object])

STREAM: Final = ResponseSpec(body=None, events=MESSAGES_EVENTS)
_STARTED: Final = {
    **MESSAGES_RESPONSE,
    "content": [],
    "stop_reason": None,
    "usage": {"input_tokens": 5, "output_tokens": 1},
}
_FINAL_USAGE_IN_LAST_DELTA: Final = ResponseSpec(
    body=None,
    events=(("message_start", {"type": "message_start", "message": _STARTED}), *MESSAGES_EVENTS[1:]),
    chunk_delay=0.2,
)


@pytest.fixture
def server(server: RecordingServer) -> Iterator[RecordingServer]:
    yield from relaxed(server)


_CACHED_START: Final = {
    "input_tokens": 621,
    "output_tokens": 1,
    "cache_creation_input_tokens": 300,
    "cache_read_input_tokens": 7000,
}


def _ending_on(final_usage: Mapping[str, object]) -> ResponseSpec:
    _, block_start, block_delta, block_stop, (_, delta), stop = MESSAGES_EVENTS
    message: Final = {**_STARTED, "usage": _CACHED_START}
    return ResponseSpec(
        body=None,
        events=(
            ("message_start", {"type": "message_start", "message": message}),
            block_start,
            block_delta,
            block_stop,
            ("message_delta", {**_OBJECT.validate_python(delta), "usage": final_usage}),
            stop,
        ),
    )


async def _streamed(server: RecordingServer, final_usage: Mapping[str, object]) -> None:
    server.enqueue(_ending_on(final_usage))
    stream: Final = cast(  # cast-ok: a streamed Messages answer yields SSE bytes
        AsyncIterator[bytes], await call(server, stream=True, litellm_call_id=str(uuid.uuid4()))
    )
    _ = [chunk async for chunk in stream]


def _usage(event: HookEvent) -> Usage:
    assert isinstance(event.response, ModelResponse)
    usage: Final = cast(object, getattr(event.response, "usage"))  # cast-ok: the logged response's usage, checked below
    assert isinstance(usage, Usage)
    return usage


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "final_usage",
    [
        pytest.param(
            {
                "input_tokens": None,
                "output_tokens": 20,
                "cache_creation_input_tokens": None,
                "cache_read_input_tokens": None,
            },
            id="null",
        ),
        pytest.param(
            {"input_tokens": 0, "output_tokens": 20, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0},
            id="zero",
        ),
        pytest.param(
            {
                "input_tokens": 621,
                "output_tokens": 20,
                "cache_creation_input_tokens": None,
                "cache_read_input_tokens": None,
            },
            id="input_restated_with_null_cache_counts",
        ),
        pytest.param({"input_tokens": 621, "output_tokens": 20, "cache_read_input_tokens": 0}, id="partly_restated"),
    ],
)
async def test_stream_logs_the_usage_it_is_billed_at_whatever_its_final_event_restates(
    server: RecordingServer, final_usage: Mapping[str, object]
) -> None:
    recorder: Final = RecordingLogger()
    with rebound(litellm, "callbacks", [recorder]):
        await _streamed(server, {**_CACHED_START, "output_tokens": 20})
        await _streamed(server, final_usage)
        restated_event, logged_event = await recorder.wait_for_async("async_log_success_event", count=2)
    restated: Final = _usage(restated_event)

    assert _usage(logged_event).model_dump(exclude_none=True) == restated.model_dump(exclude_none=True)
    assert restated.prompt_tokens_details is not None
    assert restated.prompt_tokens_details.cached_tokens == _CACHED_START["cache_read_input_tokens"]
    assert_served_natively(server, count=2)


@pytest.mark.asyncio
async def test_stream_relays_provider_events_and_logs_success_once_after_the_last_chunk(
    server: RecordingServer,
) -> None:
    server.enqueue(STREAM)
    recorder: Final = RecordingLogger()

    stream: Final = await call(server, stream=True, callbacks=[recorder])
    assert isinstance(stream, AsyncIterator)
    first: Final = await anext(stream)
    await drain_logging()
    assert "async_log_success_event" not in recorder.names
    rest: Final = [chunk async for chunk in stream]

    assert_served_natively(server)
    assert first + b"".join(rest) == b"".join(STREAM.payloads())
    success: Final = await recorder.wait_for_async("async_log_success_event")
    assert len(success) == 1
    assert isinstance(success[0].kwargs, dict)
    assert success[0].kwargs["completion_start_time"] is not None
    usage: Final = success[0].response.usage
    assert usage.prompt_tokens == MESSAGES_RESPONSE["usage"]["input_tokens"]
    assert usage.completion_tokens == MESSAGES_RESPONSE["usage"]["output_tokens"]
    assert "log_failure_event" not in recorder.names


@pytest.mark.asyncio
async def test_sync_stream_raises_like_python_before_sending(server: RecordingServer) -> None:
    recorder: Final = RecordingLogger()

    with pytest.raises(ValueError, match="anthropic_messages_handler is not implemented for sync calls"):
        await call(server, asynchronous=False, stream=True, callbacks=[recorder])

    assert not server.requests
    assert not recorder.names


@pytest.mark.asyncio
async def test_stream_closed_early_logs_success_once(server: RecordingServer) -> None:
    server.enqueue(STREAM)
    recorder: Final = RecordingLogger()

    stream: Final = await call(server, stream=True, callbacks=[recorder])
    assert isinstance(stream, AsyncIterator)
    await anext(stream)
    await stream.aclose()

    assert len(await recorder.wait_for_async("async_log_success_event")) == 1
    with pytest.raises(StopAsyncIteration):
        await anext(stream)


@pytest.mark.asyncio
async def test_stream_cancelled_while_waiting_on_the_provider_logs_success_for_what_it_read(
    server: RecordingServer,
) -> None:
    server.enqueue(ResponseSpec(body=None, events=MESSAGES_EVENTS, chunk_delay=1))
    recorder: Final = RecordingLogger()

    stream: Final = await call(server, stream=True, callbacks=[recorder])
    assert isinstance(stream, AsyncIterator)
    await anext(stream)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(anext(stream), timeout=0.2)

    success: Final = await recorder.wait_for_async("async_log_success_event")
    assert len(success) == 1
    assert success[0].response.usage.prompt_tokens == MESSAGES_RESPONSE["usage"]["input_tokens"]
    assert "log_failure_event" not in recorder.names


async def _read_through_message_stop_and_drop(server: RecordingServer, recorder: RecordingLogger) -> None:
    stream: Final = await call(server, stream=True, callbacks=[recorder])
    assert isinstance(stream, AsyncIterator)
    read: Final = bytearray()
    while b"event: message_stop" not in read:
        read.extend(await anext(stream))


@pytest.mark.asyncio
async def test_stream_dropped_after_its_last_event_logs_the_usage_the_caller_received(
    server: RecordingServer,
) -> None:
    server.enqueue(_FINAL_USAGE_IN_LAST_DELTA)
    recorder: Final = RecordingLogger()

    await _read_through_message_stop_and_drop(server, recorder)
    gc.collect()

    success: Final = await recorder.wait_for_async("async_log_success_event")
    assert len(success) == 1
    assert success[0].response.usage.completion_tokens == 4


@pytest.mark.asyncio
async def test_stream_read_late_still_yields_each_provider_event_as_its_own_chunk(server: RecordingServer) -> None:
    server.enqueue(_FINAL_USAGE_IN_LAST_DELTA)

    stream: Final = await call(server, stream=True)
    assert isinstance(stream, AsyncIterator)
    piping: Final = (await anext(stream), await anext(stream))
    await asyncio.sleep(1)
    rest: Final = [chunk async for chunk in stream]

    assert b"".join((*piping, *rest)) == b"".join(_FINAL_USAGE_IN_LAST_DELTA.payloads())
    assert len(rest) >= 3
    assert {chunk.count(b"event: ") for chunk in rest} == {1}


@pytest.mark.asyncio
async def test_stream_closed_after_its_final_usage_logs_that_usage_once(server: RecordingServer) -> None:
    server.enqueue(_FINAL_USAGE_IN_LAST_DELTA)
    recorder: Final = RecordingLogger()

    stream: Final = await call(server, stream=True, callbacks=[recorder])
    assert isinstance(stream, AsyncIterator)
    read: Final = bytearray()
    while b"event: message_delta" not in read:
        read.extend(await anext(stream))
    await stream.aclose()

    success: Final = await recorder.wait_for_async("async_log_success_event")
    assert len(success) == 1
    assert success[0].response.usage.completion_tokens == 4
    with pytest.raises(StopAsyncIteration):
        await anext(stream)


@pytest.mark.asyncio
async def test_stream_cut_while_piping_relays_what_arrived_then_raises_and_logs_one_failure(
    server: RecordingServer,
) -> None:
    cut: Final = dataclasses.replace(_FINAL_USAGE_IN_LAST_DELTA, cut_after=5)
    server.enqueue(cut)
    recorder: Final = RecordingLogger()

    stream: Final = await call(server, stream=True, callbacks=[recorder])
    assert isinstance(stream, AsyncIterator)
    read: Final = bytearray()
    with pytest.raises(httpx.ReadError):
        await _read_into(stream, read)

    assert bytes(read) == b"".join(cut.payloads()[:5])
    assert len(await recorder.wait_for_async("async_log_failure_event")) == 1
    assert "async_log_success_event" not in recorder.names


async def _read_into(stream: AsyncIterator[bytes], read: bytearray) -> None:
    async for chunk in stream:
        read.extend(chunk)


async def _streamed_pre_call_input(server: RecordingServer) -> object:
    server.enqueue(STREAM)
    recorder: Final = RecordingLogger()
    with rebound(litellm, "callbacks", [recorder]):
        stream: Final = await call(
            server, stream=True, system="Be brief", metadata={"user_id": "user-1"}, stop_sequences=["END"]
        )
        assert isinstance(stream, AsyncIterator)
        _ = [chunk async for chunk in stream]
    pre_call: Final = recorder.wait_for("log_pre_api_call")[0].kwargs
    assert isinstance(pre_call, dict)
    return pre_call["input"]


@pytest.mark.asyncio
async def test_stream_logs_the_request_body_as_input_in_the_python_handler_key_order(server: RecordingServer) -> None:
    logged: Final = await _streamed_pre_call_input(server)

    assert_served_natively(server)
    assert logged == [
        {
            "role": "user",
            "content": '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":64,"model":"claude-sonnet-5",'
            '"metadata":{"user_id":"user-1"},"stop_sequences":["END"],"stream":true,"system":"Be brief"}',
        }
    ]
