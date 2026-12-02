import asyncio
import datetime
import json
from collections.abc import AsyncIterator, Iterator
from types import MappingProxyType
from typing import Final

import httpx
import pytest

from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
from litellm.responses.streaming_iterator import ResponsesAPIStreamingIterator
from litellm.router_config import build_router_config
from litellm.router_python_host import python_host
from litellm.router_rust.core import RustCore
from litellm.router_rust.invoke.streaming import (
    _RECORDINGS,
    FallbackResponsesStreamWrapper,
    StreamAttempt,
    open_attempt_stream,
    wrap_anthropic_stream,
)
from litellm.router_rust.tokens_used import TokensUsed, tokens_used
from litellm.types.utils import Usage

_STARTED_AT: Final = datetime.datetime(2026, 1, 1)
_RESPONSES_MODEL: Final = "gpt-5.4-nano"


@pytest.fixture
def stream_attempt() -> Iterator[StreamAttempt]:
    core: Final = RustCore.build(build_router_config(MappingProxyType({"model_list": []})), python_host)
    yield StreamAttempt(
        core=core,
        op="anthropic_messages",
        request=MappingProxyType({"model": "claude"}),
        kwargs=MappingProxyType({"stream": True}),
        group="claude",
        order=None,
        depth=0,
        level=0,
        deployment_id=None,
        attempted_retries=0,
    )
    core.retire()


@pytest.mark.asyncio
async def test_a_deeply_nested_line_with_a_usage_key_does_not_end_the_messages_stream(stream_attempt: StreamAttempt):
    frames: Final = (
        b'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":7}}}\n\n',
        b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
        b'"delta":{"type":"text_delta","text":"hi"}}\n\n',
        b'event: message_delta\ndata: {"type":"message_delta","usage":' + b"[" * 100_000 + b"]" * 100_000 + b"}\n\n",
        b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
        b'"usage":{"output_tokens":5}}\n\n',
        b'event: message_stop\ndata: {"type":"message_stop"}\n\n',
    )

    async def upstream() -> AsyncIterator[bytes]:
        for frame in frames:
            yield frame

    relayed: Final = b"".join([chunk async for chunk in wrap_anthropic_stream(stream_attempt, upstream())])

    assert relayed == b"".join(frames)


def _logging_obj(model: str, call_type: str, call_id: str) -> Logging:
    return Logging(
        model=model,
        messages=[],
        stream=True,
        call_type=call_type,
        start_time=_STARTED_AT,
        litellm_call_id=call_id,
        function_id=call_id,
    )


def _capture_settlements(
    attempt: StreamAttempt, monkeypatch: pytest.MonkeyPatch
) -> asyncio.Queue[tuple[object, TokensUsed, bool]]:
    settlements: Final = asyncio.Queue[tuple[object, TokensUsed, bool]]()

    async def settle_io(reservation: object, used: TokensUsed, *, failed: bool = False) -> None:
        await settlements.put((reservation, used, failed))

    monkeypatch.setattr(attempt.core, "settle_io", settle_io)
    return settlements


async def _await_recordings_since(existing: frozenset[asyncio.Task[None]]) -> None:
    recordings: Final = tuple(_RECORDINGS.difference(existing))
    if recordings:
        _ = await asyncio.gather(*recordings)


def _responses_body() -> bytes:
    response: Final = {
        "id": "resp-stream-settlement",
        "object": "response",
        "created_at": 1,
        "model": _RESPONSES_MODEL,
        "output": [],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "metadata": {},
        "temperature": 1.0,
        "top_p": 1.0,
    }
    events: Final = (
        {
            "type": "response.created",
            "sequence_number": 0,
            "response": {**response, "status": "in_progress"},
        },
        {
            "type": "response.output_text.delta",
            "sequence_number": 1,
            "item_id": "msg-stream-settlement",
            "output_index": 0,
            "content_index": 0,
            "delta": "hello",
        },
        {
            "type": "response.completed",
            "sequence_number": 2,
            "response": {
                **response,
                "status": "completed",
                "usage": {"input_tokens": 7, "output_tokens": 3, "total_tokens": 10},
            },
        },
    )
    return b"".join(f"data: {json.dumps(event)}\n\n".encode() for event in events)


def _responses_source(call_id: str, body: bytes) -> ResponsesAPIStreamingIterator:
    logging_obj: Final = _logging_obj(_RESPONSES_MODEL, "aresponses", call_id)
    logging_obj.model_call_details["litellm_params"] = {"aresponses": True}
    return ResponsesAPIStreamingIterator(
        response=httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body),
        model=_RESPONSES_MODEL,
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=logging_obj,
        request_data={"model": _RESPONSES_MODEL, "input": "hello", "stream": True},
        custom_llm_provider="openai",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("branch", "expected_drain"),
    [
        pytest.param("primary", True, id="terminal-usage-drain"),
        pytest.param("partial", False, id="partial-primary-is-not-drained"),
        pytest.param("fallback", False, id="fallback-billing-source-is-not-drained"),
    ],
)
async def test_a_responses_disconnect_drain_settles_once_or_skips_partial_and_fallback(
    stream_attempt: StreamAttempt,
    monkeypatch: pytest.MonkeyPatch,
    branch: str,
    expected_drain: bool,
) -> None:
    stream_attempt.op = "aresponses"
    stream_attempt.request = MappingProxyType({"model": _RESPONSES_MODEL, "stream": True})
    stream_attempt.kwargs = MappingProxyType({"stream": True})
    stream_attempt.io_reservation = "responses-reservation"
    settlements: Final = _capture_settlements(stream_attempt, monkeypatch)
    source: Final = _responses_source("primary-responses-stream", _responses_body())
    reported: Final = await open_attempt_stream(stream_attempt, source)
    assert isinstance(reported, FallbackResponsesStreamWrapper)
    reported.outlive_consumer_until_settled()

    if branch == "partial":
        assert (await anext(source)).type == "response.created"
        assert (await anext(source)).type == "response.output_text.delta"
        reported.hold_primary_partial()
    elif branch == "fallback":
        _ = reported.adopt_fallback_headers(_responses_source("fallback-responses-stream", b""))

    existing: Final = frozenset(_RECORDINGS)
    drained: Final = await reported.settle_after_consumer_left(drain=True)
    await _await_recordings_since(existing)
    assert drained is expected_drain

    if expected_drain:
        assert source.completed_response is not None
        assert settlements.get_nowait() == (
            "responses-reservation",
            tokens_used(Usage(prompt_tokens=7, completion_tokens=3, total_tokens=10)),
            False,
        )
        existing_before_repeat: Final = frozenset(_RECORDINGS)
        assert await reported.settle_after_consumer_left(drain=True) is True
        await _await_recordings_since(existing_before_repeat)
        assert settlements.empty()
    else:
        assert source.completed_response is None
        assert settlements.empty()


@pytest.mark.asyncio
@pytest.mark.parametrize("fell_back", [False, True], ids=["primary", "fallback"])
async def test_disconnect_billing_charges_only_the_active_responses_attempt_once(
    stream_attempt: StreamAttempt, monkeypatch: pytest.MonkeyPatch, fell_back: bool
) -> None:
    from dataclasses import replace

    from litellm.proxy.common_request_processing import _bill_partial_streamed_spend_on_disconnect
    from litellm.router_rust.invoke.streaming import wrap_responses_stream
    from litellm.router_rust.tokens_used import reply_tokens

    settlements: Final = _capture_settlements(stream_attempt, monkeypatch)
    primary: Final = _responses_source("cut-primary", _responses_body())
    routed: Final = wrap_responses_stream(replace(stream_attempt, io_reservation="first"), primary)
    assert isinstance(routed, FallbackResponsesStreamWrapper)
    assert (await anext(primary)).type == "response.created"
    assert (await anext(primary)).type == "response.output_text.delta"
    active: Final = _responses_source("cut-fallback", _responses_body()) if fell_back else primary
    if fell_back:
        routed.hold_primary_partial()
        replacement: Final = wrap_responses_stream(replace(stream_attempt, io_reservation="second"), active)
        routed.adopt_fallback_headers(replacement)
        assert (await anext(active)).type == "response.created"
        assert (await anext(active)).type == "response.output_text.delta"
    partial_event: Final = active.partial_response_on_disconnect()
    assert partial_event is not None and partial_event.response.usage is not None
    assert partial_event.response.usage.output_tokens > 0

    request: Final = {"litellm_logging_obj": active.logging_obj}
    existing: Final = frozenset(_RECORDINGS)
    assert await _bill_partial_streamed_spend_on_disconnect(request, routed)
    assert await _bill_partial_streamed_spend_on_disconnect(request, routed)
    await _await_recordings_since(existing)

    assert settlements.qsize() == 1
    assert settlements.get_nowait() == ("second" if fell_back else "first", reply_tokens(partial_event.response), False)
