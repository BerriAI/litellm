import asyncio
import json
from contextlib import nullcontext as does_not_raise
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
from httpx import Request, Response
from pydantic import BaseModel, computed_field

from litellm.integrations.datadog.datadog import DataDogLogger
from litellm.litellm_core_utils.litellm_logging import create_dummy_standard_logging_payload
from litellm.llms.custom_httpx.http_handler import MaskedHTTPStatusError
from litellm.types.integrations.datadog import (
    DD_MAX_BATCH_SIZE,
    DD_MAX_PAYLOAD_SIZE_BYTES,
    DatadogPayload,
)


def _payloads(n, message=None):
    return [
        DatadogPayload(
            ddsource="litellm",
            ddtags="env:test",
            hostname="host",
            message=f"{message}{i}" if message else f'{{"event": {i}}}',
            service="svc",
            status="info",
        )
        for i in range(n)
    ]


def _raised_413():
    request = Request("POST", "https://example.com")
    response = Response(413, request=request, text="Payload Too Large")
    return MaskedHTTPStatusError(httpx.HTTPStatusError("413", request=request, response=response))


def _make_send(max_ok, delivered, *, raise_413=True):
    """Datadog double: 413 batches larger than max_ok, 202 (recording delivery) otherwise."""

    async def _send(data):
        request = Request("POST", "https://example.com")
        if len(data) > max_ok:
            if raise_413:
                raise _raised_413()
            return Response(413, request=request, text="Payload Too Large")
        delivered.extend(event["message"] for event in data)
        return Response(202, request=request, text="Accepted")

    return _send


@pytest.fixture
def datadog_env(monkeypatch):
    monkeypatch.setenv("DD_API_KEY", "test_api_key")
    monkeypatch.setenv("DD_SITE", "test.datadoghq.com")


@pytest.mark.asyncio
async def test_async_send_batch_keeps_events_appended_during_send(datadog_env):
    with patch("asyncio.create_task"):
        logger = DataDogLogger()

    logger.log_queue = [
        DatadogPayload(
            ddsource="litellm",
            ddtags="env:test",
            hostname="host",
            message=f'{{"event": {i}}}',
            service="svc",
            status="info",
        )
        for i in range(2)
    ]

    async def _mock_send(data):
        logger.log_queue.append(
            DatadogPayload(
                ddsource="litellm",
                ddtags="env:test",
                hostname="host",
                message='{"event": 2}',
                service="svc",
                status="info",
            )
        )
        return Response(202, request=Request("POST", "https://example.com"), text="Accepted")

    logger.async_send_compressed_data = AsyncMock(side_effect=_mock_send)

    await logger.async_send_batch()

    assert logger.async_send_compressed_data.await_count == 1
    sent_batch = logger.async_send_compressed_data.await_args.args[0]
    assert len(sent_batch) == 2
    assert len(logger.log_queue) == 1
    assert logger.log_queue[0]["message"] == '{"event": 2}'


@pytest.mark.asyncio
async def test_failure_hook_threshold_flush_uses_flush_queue(datadog_env):
    with patch("asyncio.create_task"):
        logger = DataDogLogger()

    logger.batch_size = 1
    logger.flush_queue = AsyncMock()

    await logger.async_post_call_failure_hook(
        request_data={},
        original_exception=Exception("boom"),
        user_api_key_dict=type("UserKey", (), {})(),
        traceback_str="trace",
    )

    logger.flush_queue.assert_awaited_once()


@pytest.mark.asyncio
async def test_413_splits_oversized_batch_and_delivers_every_event(datadog_env):
    """A raised 413 (the real httpx path) halves the batch until each piece is accepted."""
    with patch("asyncio.create_task"):
        logger = DataDogLogger()

    logger.log_queue = _payloads(4)
    delivered: list = []
    logger.async_send_compressed_data = AsyncMock(side_effect=_make_send(1, delivered))

    await logger.async_send_batch()

    assert sorted(delivered) == [f'{{"event": {i}}}' for i in range(4)]
    assert logger.log_queue == []


@pytest.mark.asyncio
async def test_413_does_not_requeue_oversized_batch(datadog_env):
    """Regression for the infinite 413 loop: an undeliverable batch must not be re-queued."""
    with patch("asyncio.create_task"):
        logger = DataDogLogger()

    logger.log_queue = _payloads(4)
    logger.async_send_compressed_data = AsyncMock(side_effect=_make_send(0, []))

    await logger.async_send_batch()
    await logger.async_send_batch()

    assert logger.log_queue == []


@pytest.mark.asyncio
async def test_413_drops_single_oversized_event(datadog_env):
    with patch("asyncio.create_task"):
        logger = DataDogLogger()

    logger.log_queue = _payloads(1)
    send = AsyncMock(side_effect=_make_send(0, []))
    logger.async_send_compressed_data = send

    await logger.async_send_batch()

    assert send.await_count == 1
    assert logger.log_queue == []


@pytest.mark.asyncio
async def test_413_returned_response_also_splits(datadog_env):
    """Defensive path: a 413 returned (not raised) is handled the same way."""
    with patch("asyncio.create_task"):
        logger = DataDogLogger()

    logger.log_queue = _payloads(4)
    delivered: list = []
    logger.async_send_compressed_data = AsyncMock(side_effect=_make_send(1, delivered, raise_413=False))

    await logger.async_send_batch()

    assert sorted(delivered) == [f'{{"event": {i}}}' for i in range(4)]
    assert logger.log_queue == []


def _make_recording_send(sent_batches, delivered):
    async def _send(data):
        sent_batches.append(list(data))
        delivered.extend(data)
        return Response(202, request=Request("POST", "https://example.com"), text="Accepted")

    return _send


@pytest.mark.asyncio
async def test_oversized_payload_splits_before_any_send(datadog_env):
    """Regression for LIT-4325: a batch above Datadog's uncompressed payload limit is
    split proactively, so the intake never has to reject it with a 413."""
    from litellm.litellm_core_utils.safe_json_dumps import safe_dumps

    with patch("asyncio.create_task"):
        logger = DataDogLogger()

    events = _payloads(3, message="x" * 3_000_000)
    logger.log_queue = list(events)
    sent_batches: list = []
    delivered: list = []
    logger.async_send_compressed_data = AsyncMock(side_effect=_make_recording_send(sent_batches, delivered))

    await logger.async_send_batch()

    assert delivered == events
    assert len(sent_batches) == 3
    assert all(len(safe_dumps(batch).encode("utf-8")) <= DD_MAX_PAYLOAD_SIZE_BYTES for batch in sent_batches)
    assert logger.log_queue == []


@pytest.mark.asyncio
async def test_batch_over_max_event_count_splits_before_any_send(datadog_env):
    """Datadog caps a payload at 1000 events; a queue that grew past that (e.g. after
    re-queues) must be sent in count-compliant chunks."""
    with patch("asyncio.create_task"):
        logger = DataDogLogger()

    events = _payloads(DD_MAX_BATCH_SIZE + 1)
    logger.log_queue = list(events)
    sent_batches: list = []
    delivered: list = []
    logger.async_send_compressed_data = AsyncMock(side_effect=_make_recording_send(sent_batches, delivered))

    await logger.async_send_batch()

    assert delivered == events
    assert all(len(batch) <= DD_MAX_BATCH_SIZE for batch in sent_batches)
    assert logger.log_queue == []


@pytest.mark.asyncio
async def test_single_event_above_payload_cap_is_still_sent(datadog_env):
    """A lone event over the byte cap cannot be split further; it must be sent once
    (Datadog decides), never looped on."""
    with patch("asyncio.create_task"):
        logger = DataDogLogger()

    logger.log_queue = _payloads(1, message="x" * (DD_MAX_PAYLOAD_SIZE_BYTES + 1))
    sent_batches: list = []
    delivered: list = []
    send = AsyncMock(side_effect=_make_recording_send(sent_batches, delivered))
    logger.async_send_compressed_data = send

    await asyncio.wait_for(logger.async_send_batch(), timeout=10)

    assert send.await_count == 1
    assert len(delivered) == 1
    assert logger.log_queue == []


@pytest.mark.asyncio
async def test_partial_delivery_then_transient_error_requeues_only_undelivered(
    datadog_env,
):
    """A transient error after a partial split delivery must not duplicate delivered events."""
    with patch("asyncio.create_task"):
        logger = DataDogLogger()

    logger.log_queue = _payloads(4)
    delivered: list = []

    async def _send(data):
        messages = [event["message"] for event in data]
        if len(data) > 2:
            raise _raised_413()
        if messages == ['{"event": 2}', '{"event": 3}']:
            raise RuntimeError("transient network error")
        delivered.extend(messages)
        return Response(202, request=Request("POST", "https://example.com"), text="Accepted")

    logger.async_send_compressed_data = AsyncMock(side_effect=_send)

    await logger.async_send_batch()

    assert delivered == ['{"event": 0}', '{"event": 1}']
    assert [event["message"] for event in logger.log_queue] == [
        '{"event": 2}',
        '{"event": 3}',
    ]


@pytest.mark.asyncio
async def test_unexpected_non_202_status_requeues(datadog_env):
    """A non-413, non-202 response is treated as undelivered and re-queued."""
    with patch("asyncio.create_task"):
        logger = DataDogLogger()

    logger.log_queue = _payloads(2)
    logger.async_send_compressed_data = AsyncMock(
        return_value=Response(200, request=Request("POST", "https://example.com"), text="OK")
    )

    await logger.async_send_batch()

    assert [event["message"] for event in logger.log_queue] == [
        '{"event": 0}',
        '{"event": 1}',
    ]


@pytest.mark.parametrize(
    "value, expected",
    [
        ("50", 50),
        ("1", 1),
        ("0", 1),
        ("-5", 1),
        (str(DD_MAX_BATCH_SIZE + 100), DD_MAX_BATCH_SIZE),
        ("not_an_int", DD_MAX_BATCH_SIZE),
    ],
)
def test_dd_batch_size_env_resolution(monkeypatch, value, expected):
    monkeypatch.setenv("DD_API_KEY", "test_api_key")
    monkeypatch.setenv("DD_SITE", "test.datadoghq.com")
    monkeypatch.setenv("DD_BATCH_SIZE", value)
    with patch("asyncio.create_task"):
        logger = DataDogLogger()
    assert logger.batch_size == expected


def test_dd_batch_size_defaults_to_max(monkeypatch):
    monkeypatch.setenv("DD_API_KEY", "test_api_key")
    monkeypatch.setenv("DD_SITE", "test.datadoghq.com")
    monkeypatch.delenv("DD_BATCH_SIZE", raising=False)
    with patch("asyncio.create_task"):
        logger = DataDogLogger()
    assert logger.batch_size == DD_MAX_BATCH_SIZE


@pytest.mark.asyncio
async def test_async_send_batch_handles_empty_queue(datadog_env):
    with patch("asyncio.create_task"):
        logger = DataDogLogger()

    logger.log_queue = []
    logger.async_send_compressed_data = AsyncMock()

    await logger.async_send_batch()

    logger.async_send_compressed_data.assert_not_awaited()


@pytest.mark.asyncio
async def test_async_send_batch_requeues_events_on_exception(datadog_env):
    with patch("asyncio.create_task"):
        logger = DataDogLogger()

    logger.log_queue = [
        DatadogPayload(
            ddsource="litellm",
            ddtags="env:test",
            hostname="host",
            message=f'{{"event": {i}}}',
            service="svc",
            status="info",
        )
        for i in range(2)
    ]

    logger.async_send_compressed_data = AsyncMock(side_effect=RuntimeError("boom"))

    await logger.async_send_batch()

    assert [event["message"] for event in logger.log_queue] == [
        '{"event": 0}',
        '{"event": 1}',
    ]


@pytest.mark.asyncio
async def test_log_async_event_threshold_flush_uses_flush_queue(datadog_env):
    with patch("asyncio.create_task"):
        logger = DataDogLogger()

    logger.batch_size = 1
    logger.flush_queue = AsyncMock()
    logger.create_datadog_logging_payload = Mock(
        return_value=DatadogPayload(
            ddsource="litellm",
            ddtags="env:test",
            hostname="host",
            message='{"event": 0}',
            service="svc",
            status="info",
        )
    )

    await logger._log_async_event(
        kwargs={},
        response_obj={},
        start_time=None,
        end_time=None,
    )

    logger.flush_queue.assert_awaited_once()


@pytest.mark.asyncio
async def test_flush_queue_updates_last_flush_time(datadog_env):
    with patch("asyncio.create_task"):
        logger = DataDogLogger()

    logger.log_queue = [
        DatadogPayload(
            ddsource="litellm",
            ddtags="env:test",
            hostname="host",
            message='{"event": 0}',
            service="svc",
            status="info",
        )
    ]
    logger.last_flush_time = 0

    async def _successful_send():
        logger.log_queue = []

    logger.async_send_batch = AsyncMock(side_effect=_successful_send)

    await logger.flush_queue()

    logger.async_send_batch.assert_awaited_once()
    assert logger.last_flush_time > 0


@pytest.mark.asyncio
async def test_flush_queue_does_not_update_last_flush_time_when_send_requeues(
    datadog_env,
):
    with patch("asyncio.create_task"):
        logger = DataDogLogger()

    logger.log_queue = [
        DatadogPayload(
            ddsource="litellm",
            ddtags="env:test",
            hostname="host",
            message='{"event": 0}',
            service="svc",
            status="info",
        )
    ]
    logger.last_flush_time = 123.0

    async def _requeue_batch():
        logger.log_queue = [
            DatadogPayload(
                ddsource="litellm",
                ddtags="env:test",
                hostname="host",
                message='{"event": 0}',
                service="svc",
                status="info",
            )
        ]

    logger.async_send_batch = AsyncMock(side_effect=_requeue_batch)

    await logger.flush_queue()

    logger.async_send_batch.assert_awaited_once()
    assert logger.last_flush_time == 123.0


@pytest.mark.asyncio
async def test_flush_queue_returns_without_lock(datadog_env):
    with patch("asyncio.create_task"):
        logger = DataDogLogger()

    logger.flush_lock = None
    logger.log_queue = [
        DatadogPayload(
            ddsource="litellm",
            ddtags="env:test",
            hostname="host",
            message='{"event": 0}',
            service="svc",
            status="info",
        )
    ]
    logger.async_send_batch = AsyncMock()

    await logger.flush_queue()

    logger.async_send_batch.assert_not_awaited()


class _RaisesWhileDumping(BaseModel):
    @computed_field
    @property
    def rendered(self) -> str:
        raise RuntimeError("this field cannot be rendered")


@pytest.mark.asyncio
async def test_event_whose_serialization_raises_is_dropped_alone(datadog_env):
    """safe_dumps hands pydantic models to model_dump, so serialization can raise any exception
    class. The intake-limit probe has to isolate that one event and drop it, not fail the whole
    batch back onto the queue where it would poison every later flush."""
    with patch("asyncio.create_task"):
        logger = DataDogLogger()

    logger.log_queue = _payloads(4)
    logger.log_queue[1]["message"] = _RaisesWhileDumping()
    delivered: list = []
    logger.async_send_compressed_data = AsyncMock(side_effect=_make_send(DD_MAX_BATCH_SIZE, delivered))

    await logger.async_send_batch()

    assert delivered == ['{"event": 0}', '{"event": 2}', '{"event": 3}']
    assert logger.log_queue == []


@pytest.mark.asyncio
async def test_cancellation_mid_split_requeues_only_the_undelivered_events(datadog_env):
    """A cancelled split must keep the pieces Datadog never accepted, without resending the piece
    it did, and must surface as a plain CancelledError so asyncio.wait_for still reads it as a
    timeout on Python 3.12."""
    with patch("asyncio.create_task"):
        logger = DataDogLogger()

    logger.log_queue = _payloads(4)
    attempts: list = []

    async def _send(data):
        if len(data) > 2:
            raise _raised_413()
        attempts.append([event["message"] for event in data])
        if len(attempts) > 1:
            raise asyncio.CancelledError
        return Response(202, request=Request("POST", "https://example.com"), text="Accepted")

    logger.async_send_compressed_data = AsyncMock(side_effect=_send)

    with pytest.raises(asyncio.CancelledError) as excinfo:
        await logger.async_send_batch()

    assert type(excinfo.value) is asyncio.CancelledError
    assert attempts == [['{"event": 0}', '{"event": 1}'], ['{"event": 2}', '{"event": 3}']]
    assert [event["message"] for event in logger.log_queue] == ['{"event": 2}', '{"event": 3}']


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [400, 403, 429, 500, 503])
async def test_raised_intake_error_preserves_datadog_requeue_behavior(datadog_env, status_code):
    """Datadog requeues every non-413 HTTP failure so a corrected key or endpoint can recover telemetry."""
    with patch("asyncio.create_task"):
        logger = DataDogLogger()

    logger.log_queue = _payloads(2)
    request = Request("POST", "https://example.com")
    response = Response(status_code, request=request, text="rejected")
    logger.async_send_compressed_data = AsyncMock(
        side_effect=MaskedHTTPStatusError(httpx.HTTPStatusError(str(status_code), request=request, response=response))
    )

    await logger.async_send_batch()

    assert [event["message"] for event in logger.log_queue] == ['{"event": 0}', '{"event": 1}']


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure, escapes",
    [
        (httpx.ConnectError("refused"), does_not_raise()),
        (asyncio.CancelledError(), pytest.raises(asyncio.CancelledError)),
    ],
    ids=["refused", "cancelled"],
)
async def test_failed_flush_keeps_only_the_newest_max_queue_size_events(datadog_env, failure, escapes):
    with patch("asyncio.create_task"):
        logger = DataDogLogger(max_queue_size=3)
    events = _payloads(4)
    logger.log_queue = events[:2]

    async def _late_events_then_fail(_batch):
        logger.log_queue.extend(events[2:])
        raise failure

    logger.async_send_compressed_data = _late_events_then_fail
    with escapes:
        await logger.flush_queue()

    assert logger.log_queue == events[1:]


@pytest.mark.asyncio
async def test_max_queue_size_drops_nothing_while_datadog_accepts(datadog_env):
    with patch("asyncio.create_task"):
        logger = DataDogLogger(max_queue_size=2)
    logger.async_send_compressed_data = AsyncMock(return_value=Response(202))
    ids = [f"event-{i}" for i in range(5)]

    for event_id in ids:
        payload = {**create_dummy_standard_logging_payload(), "id": event_id}
        await logger.async_log_success_event({"standard_logging_object": payload}, {}, None, None)
    await logger.flush_queue()

    (sent,) = logger.async_send_compressed_data.await_args.args
    assert [json.loads(event["message"])["id"] for event in sent] == ids
