import asyncio
import json
import logging
from collections.abc import Callable
from datetime import datetime, timezone
from functools import partial
from itertools import chain
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock

import httpx
import prometheus_client
import pytest
from fastapi import Request
from prometheus_client import CollectorRegistry, Counter

from litellm.integrations.lens import exporter as exporter_module
from litellm.integrations.lens.collection import CollectionMode
from litellm.integrations.lens.exporter import (
    MAX_BUFFER_EVENTS,
    MAX_EVENT_BYTES,
    ExportFailure,
    LensExporter,
    encode_record,
    lens_export_counters,
)
from litellm.integrations.lens.policy import (
    LENS_LOGGING_POLICY_PARAM,
    CollectionSnapshot,
    LensLoggingPolicy,
    collection_state,
    lens_export_allowed,
)
from litellm.integrations.lens.proxy.privacy_endpoints import add_lens_exclusion
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.pass_through_endpoints.pass_through_endpoints import HttpPassThroughEndpointHelpers
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from tests.unit.integrations.lens.collection_database import CollectionDatabase


@pytest.mark.asyncio
@pytest.mark.parametrize("failed", (False, True), ids=("success", "failure"))
@pytest.mark.parametrize(
    ("key_value", "team_value", "expected_count"),
    ((None, None, 1), (None, False, 0), (False, True, 0), (True, False, 1)),
    ids=("configured-default", "team-off", "key-off", "key-overrides-team"),
)
async def test_passthrough_request_records_obey_the_authenticated_lens_policy(
    failed: bool, key_value: bool | None, team_value: bool | None, expected_count: int
) -> None:
    at: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
    auth: Final = UserAPIKeyAuth(metadata={"lens_enabled": key_value}, team_metadata={"lens_enabled": team_value})
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "scheme": "http",
            "path": "/gemini/v1beta/models/test-model:generateContent",
            "query_string": b"",
            "headers": [],
            "server": ("gateway.test", 80),
        }
    )
    logging_obj: Final = Logging(
        model="test-model",
        messages=[],
        stream=False,
        call_type="pass_through_endpoint",
        start_time=at,
        litellm_call_id="passthrough-policy",
        function_id="passthrough-policy",
    )
    kwargs: Final = HttpPassThroughEndpointHelpers.init_kwargs_for_pass_through_endpoint(
        request=request,
        user_api_key_dict=auth,
        passthrough_logging_payload={},
        logging_obj=logging_obj,
        _parsed_body={
            "metadata": {
                "lens_enabled": True,
                "user_api_key_auth": {"metadata": {"lens_enabled": True}},
            }
        },
        litellm_call_id="passthrough-policy",
    )
    received: Final = asyncio.Queue[httpx.Request]()

    def accept(export_request: httpx.Request) -> httpx.Response:
        received.put_nowait(export_request)
        return httpx.Response(204)

    async with httpx.AsyncClient(base_url="http://lens", transport=httpx.MockTransport(accept)) as client:
        exporter: Final = LensExporter(client)
        exporter.start()
        callback: Final = exporter.async_log_failure_event if failed else exporter.async_log_success_event
        await callback(
            {
                **kwargs,
                "standard_logging_object": {
                    "id": "passthrough-policy",
                    "call_type": "pass_through_endpoint",
                    "status": "failure" if failed else "success",
                    "messages": [{"role": "user", "content": "passthrough request content"}],
                    "response": {"text": "passthrough response content"},
                },
            },
            None,
            at,
            at,
        )
        await exporter.aclose()

    assert received.qsize() == expected_count
    assert exporter.rows_written == expected_count
    assert exporter.rows_dropped == 0
    assert "user_api_key_auth" not in kwargs["litellm_params"]["metadata"]


@pytest.mark.asyncio
@pytest.mark.parametrize("failed", (False, True), ids=("success", "failure"))
@pytest.mark.parametrize(
    ("key_metadata", "team_metadata", "expected_count"),
    (
        pytest.param(None, None, 1, id="global-default"),
        pytest.param({}, {"lens_enabled": False}, 0, id="team-disabled"),
        pytest.param({"lens_enabled": None}, {"lens_enabled": False}, 0, id="key-inherits-disabled-team"),
        pytest.param({"lens_enabled": False}, {"lens_enabled": True}, 0, id="key-disabled"),
        pytest.param({"lens_enabled": True}, {"lens_enabled": False}, 1, id="key-overrides-disabled-team"),
    ),
)
async def test_lens_policy_controls_success_and_failure_exports(
    failed: bool,
    key_metadata: dict[str, object] | None,
    team_metadata: dict[str, object] | None,
    expected_count: int,
) -> None:
    requests: Final = asyncio.Queue[httpx.Request]()

    def accept(request: httpx.Request) -> httpx.Response:
        requests.put_nowait(request)
        return httpx.Response(204)

    auth: Final = UserAPIKeyAuth(metadata=key_metadata or {}, team_metadata=team_metadata)
    async with httpx.AsyncClient(base_url="http://lens", transport=httpx.MockTransport(accept)) as client:
        exporter: Final = LensExporter(client)
        exporter.start()
        callback: Final = exporter.async_log_failure_event if failed else exporter.async_log_success_event
        await callback(
            {
                "litellm_params": {
                    "metadata": {
                        "user_api_key_auth": auth,
                        "lens_enabled": True,
                        "user_api_key_metadata": {"lens_enabled": True},
                    }
                },
                "standard_logging_object": {"id": "policy-request", "status": "failure" if failed else "success"},
            },
            None,
            None,
            None,
        )
        await exporter.aclose()
    assert requests.qsize() == expected_count
    assert exporter.rows_written == expected_count
    assert exporter.rows_dropped == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("failed", (False, True), ids=("success-event", "failure-event"))
@pytest.mark.parametrize(
    ("tags", "expected"),
    (
        pytest.param((7,), ("7",), id="numeric"),
        pytest.param(("env:prod", 0, -7, 2.5, True, None), ("env:prod", "0", "-7", "2.5", "True", "None"), id="mixed"),
        pytest.param(("env:prod", "agent:research"), ("env:prod", "agent:research"), id="strings"),
    ),
)
async def test_request_tags_are_normalized_without_dropping_the_record(
    failed: bool, tags: tuple[object, ...], expected: tuple[str, ...]
) -> None:
    requests: Final = asyncio.Queue[httpx.Request]()

    def accept(request: httpx.Request) -> httpx.Response:
        requests.put_nowait(request)
        return httpx.Response(204)

    async with httpx.AsyncClient(base_url="http://lens", transport=httpx.MockTransport(accept)) as client:
        exporter: Final = LensExporter(client)
        exporter.start()
        callback: Final = exporter.async_log_failure_event if failed else exporter.async_log_success_event
        await callback(
            {
                "response_cost": 0.12,
                "standard_logging_object": {
                    "id": "tagged-request",
                    "status": "failure" if failed else "success",
                    "response_cost": 0.12,
                    "request_tags": list(tags),
                },
            },
            None,
            None,
            None,
        )
        await exporter.aclose()
    assert exporter.rows_written == 1
    assert exporter.rows_dropped == 0
    assert requests.qsize() == 1
    request: Final = requests.get_nowait()
    rows: Final = json.loads(request.content)
    assert request.url.path == "/internal/spend"
    assert len(rows) == 1
    assert rows[0]["request_id"] == "tagged-request"
    assert rows[0]["status"] == ("failure" if failed else "success")
    assert rows[0]["spend"] == 0.12
    assert rows[0]["request_tags"] == list(expected)


@pytest.mark.asyncio
async def test_request_export_ignores_unrelated_model_metadata_and_preserves_billing() -> None:
    received: Final = asyncio.Future[httpx.Request]()

    async def accept(request: httpx.Request) -> httpx.Response:
        received.set_result(request)
        return httpx.Response(204)

    async with httpx.AsyncClient(base_url="http://lens.test/prefix/", transport=httpx.MockTransport(accept)) as client:
        exporter: Final = LensExporter(client)
        exporter.start()
        await exporter.async_log_success_event(
            {
                "response_cost": 0.12,
                "standard_logging_object": {
                    "id": "response-test",
                    "status": "success",
                    "call_type": "acompletion",
                    "model": "test-model",
                    "response_cost": 0.12,
                    "model_map_information": {"model_map_value": {"extra_pricing_metadata": None}},
                    "metadata": {"user_api_key_hash": "hash-test", "user_api_key_team_id": "team-test"},
                    "messages": [{"role": "user", "content": "Check a refund"}],
                    "response": {"choices": [{"message": {"content": "Refund failed"}}]},
                },
            },
            None,
            None,
            None,
        )
        request: Final = await asyncio.wait_for(received, timeout=1)
        await exporter.aclose()
    rows: Final = json.loads(request.content)
    assert request.url.path == "/prefix/internal/spend"
    assert len(rows) == 1
    assert rows[0]["response_id"] == "response-test"
    assert rows[0]["spend"] == 0.12
    assert rows[0]["api_key"] == "hash-test"
    assert rows[0]["team_id"] == "team-test"
    assert (rows[0]["messages"], rows[0]["response"]) == ("", "")
    assert exporter.rows_written == 1
    assert exporter.rows_dropped == 0
    assert exporter.buffered_bytes == 0


@pytest.mark.asyncio
async def test_inflight_records_count_toward_the_queue_limit() -> None:
    started: Final = asyncio.Event()
    release: Final = asyncio.Event()

    async def blocked(request: httpx.Request) -> httpx.Response:
        started.set()
        await release.wait()
        return httpx.Response(204)

    async with httpx.AsyncClient(base_url="http://lens.test", transport=httpx.MockTransport(blocked)) as client:
        exporter: Final = LensExporter(client)
        for _ in range(MAX_BUFFER_EVENTS):
            assert exporter.enqueue(b"{}")
        exporter.start()
        await asyncio.wait_for(started.wait(), timeout=1)
        assert not exporter.enqueue(b"{}")
        assert exporter.buffered_events == MAX_BUFFER_EVENTS
        assert exporter.rows_dropped == 1
        release.set()
        await exporter.aclose()
        assert exporter.rows_written == MAX_BUFFER_EVENTS
        assert exporter.buffered_events == 0
        assert exporter.buffered_bytes == 0


@pytest.mark.parametrize(
    "value",
    ["a" * MAX_EVENT_BYTES, "界" * (MAX_EVENT_BYTES // 2), "\x01" * (MAX_EVENT_BYTES // 4)],
    ids=("oversized-ascii", "oversized-unicode", "escaped-json-expansion"),
)
def test_oversized_event_is_rejected_before_queueing(value: str) -> None:
    assert encode_record({"messages": value}) is ExportFailure.TOO_LARGE


@pytest.mark.asyncio
async def test_unavailable_privacy_drops_only_records_without_a_known_decision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    query: Final = AsyncMock(side_effect=([], [{"user_id": "excluded"}], OSError("writer unavailable")))
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.prisma_client", SimpleNamespace(writer_db=SimpleNamespace(query_raw=query))
    )
    requests: Final = asyncio.Queue[bytes]()

    def receive(request: httpx.Request) -> httpx.Response:
        requests.put_nowait(request.content)
        return httpx.Response(204)

    async with httpx.AsyncClient(base_url="https://lens.example", transport=httpx.MockTransport(receive)) as client:
        exporter: Final = LensExporter(client)
        assert await lens_export_allowed(LensLoggingPolicy(enabled=True, owner_id="allowed"))
        assert not await lens_export_allowed(LensLoggingPolicy(enabled=True, owner_id="excluded"))
        exporter.start()
        assert exporter.enqueue(b'{"id":1}', owner="owner")
        assert exporter.enqueue(b'{"id":2}')
        assert exporter.enqueue(b'{"id":3}', owner="allowed")
        assert exporter.enqueue(b'{"id":4}', owner="excluded")
        await exporter.aclose()
    assert (requests.get_nowait(), exporter.rows_dropped, exporter.rows_written) == (b'[{"id":2},{"id":3}]', 1, 2)


@pytest.mark.asyncio
async def test_spend_retry_respects_an_opt_out_committed_after_the_first_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    query: Final = AsyncMock(side_effect=([], [{"opted_out": False, "excluded": True}], [{"user_id": "owner"}]))
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.prisma_client", SimpleNamespace(writer_db=SimpleNamespace(query_raw=query))
    )
    requests: Final = asyncio.Queue[bytes]()

    def receive(request: httpx.Request) -> httpx.Response:
        requests.put_nowait(request.content)
        return httpx.Response(503 if requests.qsize() == 1 else 204)

    async def retry(_seconds: float) -> None:
        await add_lens_exclusion("owner")

    async with httpx.AsyncClient(base_url="https://lens.example", transport=httpx.MockTransport(receive)) as client:
        exporter: Final = LensExporter(client, sleep=retry)
        exporter.start()
        assert exporter.enqueue(b'{"id":1}', owner="owner")
        assert exporter.enqueue(b'{"id":2}', owner="other")
        await exporter.aclose()
    assert (requests.get_nowait(), requests.get_nowait(), exporter.rows_written) == (
        b'[{"id":1},{"id":2}]',
        b'[{"id":2}]',
        1,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("status", (429, 502, 503, 504, 0))
async def test_transient_failures_retry_the_same_batch_and_recover(status: int) -> None:
    requests: Final = asyncio.Queue[bytes]()
    waits: Final = asyncio.Queue[float]()

    async def retry_delay(seconds: float) -> None:
        waits.put_nowait(seconds)

    def respond(request: httpx.Request) -> httpx.Response:
        requests.put_nowait(request.content)
        if requests.qsize() == 3:
            return httpx.Response(204)
        if status == 0:
            raise httpx.ConnectError("private storage host", request=request)
        return httpx.Response(status)

    async with httpx.AsyncClient(base_url="http://lens", transport=httpx.MockTransport(respond)) as client:
        exporter: Final = LensExporter(client, sleep=retry_delay)
        assert exporter.enqueue(b'{"id":1}')
        exporter.start()
        await exporter.aclose()
    assert tuple(requests.get_nowait() for _ in range(3)) == (b'[{"id":1}]',) * 3
    assert tuple(waits.get_nowait() for _ in range(2)) == (1.0, 2.0)
    assert (exporter.rows_written, exporter.rows_dropped, exporter.buffered_bytes, exporter.buffered_events) == (
        1,
        0,
        0,
        0,
    )
    assert exporter.last_error == ""


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,attempts,reason", ((401, 1, "HTTP 401"), (500, 1, "HTTP 500"), (503, 3, "retry limit reached"))
)
async def test_failed_exports_are_counted_and_release_all_buffer_capacity(
    status: int, attempts: int, reason: str
) -> None:
    requests: Final = asyncio.Queue[bytes]()

    async def no_wait(_: float) -> None:
        return None

    def reject(request: httpx.Request) -> httpx.Response:
        requests.put_nowait(request.content)
        return httpx.Response(status, text="private credentials")

    async with httpx.AsyncClient(base_url="http://lens", transport=httpx.MockTransport(reject)) as client:
        exporter: Final = LensExporter(client, sleep=no_wait)
        assert exporter.enqueue(b"{}")
        exporter.start()
        exporter.start()
        await exporter.aclose()
    assert requests.qsize() == attempts
    assert (exporter.rows_written, exporter.rows_dropped, exporter.buffered_bytes, exporter.buffered_events) == (
        0,
        1,
        0,
        0,
    )
    assert exporter.last_error == reason
    assert not exporter.enqueue(b"{}")
    assert exporter.rows_dropped == 2


@pytest.mark.asyncio
async def test_cancelled_inflight_export_drops_the_batch_and_pending_records() -> None:
    started: Final = asyncio.Event()

    async def block(_: httpx.Request) -> httpx.Response:
        started.set()
        await asyncio.Future[None]()
        return httpx.Response(204)

    async with httpx.AsyncClient(base_url="http://lens", transport=httpx.MockTransport(block)) as client:
        exporter: Final = LensExporter(client)
        assert exporter.enqueue(b"{}")
        exporter.start()
        await started.wait()
        assert exporter.enqueue(b"{}")
        assert exporter.task is not None
        exporter.task.cancel()
        await exporter.aclose()
    assert (exporter.rows_written, exporter.rows_dropped, exporter.buffered_bytes, exporter.buffered_events) == (
        0,
        2,
        0,
        0,
    )


@pytest.mark.asyncio
async def test_byte_budget_rejects_large_queue_and_shutdown_without_start_discards_it() -> None:
    from litellm.integrations.lens.exporter import MAX_BUFFER_BYTES

    async with httpx.AsyncClient(base_url="http://lens") as client:
        exporter: Final = LensExporter(client)
        assert not exporter.enqueue(b"x" * (MAX_EVENT_BYTES + 1))
        for _ in range(MAX_BUFFER_BYTES // MAX_EVENT_BYTES):
            assert exporter.enqueue(b"x" * MAX_EVENT_BYTES)
        assert not exporter.enqueue(b"x")
        assert exporter.buffered_bytes == MAX_BUFFER_BYTES
        await exporter.aclose()
    assert exporter.rows_dropped == MAX_BUFFER_BYTES // MAX_EVENT_BYTES + 2
    assert (exporter.buffered_bytes, exporter.buffered_events) == (0, 0)


@pytest.mark.asyncio
async def test_batches_stay_bounded_without_losing_or_reordering_records() -> None:
    from litellm.integrations.lens.exporter import MAX_BATCH_BYTES

    bodies: Final = asyncio.Queue[bytes]()

    def accept(request: httpx.Request) -> httpx.Response:
        bodies.put_nowait(request.content)
        return httpx.Response(204)

    records: Final = tuple(encode_record({"id": index, "text": "x" * (MAX_EVENT_BYTES // 2)}) for index in range(10))
    async with httpx.AsyncClient(base_url="http://lens", transport=httpx.MockTransport(accept)) as client:
        exporter: Final = LensExporter(client)
        for record in records:
            assert isinstance(record, bytes)
            assert exporter.enqueue(record)
        exporter.start()
        await exporter.aclose()
    sent: Final = tuple(bodies.get_nowait() for _ in range(bodies.qsize()))
    assert len(sent) == 2
    assert all(len(body) <= MAX_BATCH_BYTES for body in sent)
    assert [row["id"] for row in chain.from_iterable(json.loads(body) for body in sent)] == list(range(10))
    assert exporter.rows_written == 10
    assert exporter.rows_dropped == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    (
        None,
        {"id": []},
        {"id": "x", "response_cost": float("nan")},
    ),
    ids=("missing", "invalid-id", "invalid-row-number"),
)
async def test_invalid_callback_data_never_interrupts_model_requests(payload: object) -> None:
    async with httpx.AsyncClient(base_url="http://lens") as client:
        exporter: Final = LensExporter(client)
        await exporter.async_log_failure_event({"standard_logging_object": payload}, None, None, None)
        await exporter.aclose()
    assert exporter.rows_written == 0
    assert exporter.buffered_bytes == 0
    assert exporter.rows_dropped == (0 if payload is None else 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "conversation",
    (
        {"messages": [{"role": "user", "content": "x" * MAX_EVENT_BYTES}], "response": {"id": "small"}},
        {"messages": [{"role": "user", "content": "\x01" * (MAX_EVENT_BYTES // 4)}], "response": {"id": "small"}},
        {"messages": [{"role": "user", "content": "hi"}], "response": {"text": "x" * MAX_EVENT_BYTES}},
        {"model_parameters": {"tools": [{"type": "function", "strict": False}] * (MAX_EVENT_BYTES // 64)}},
    ),
    ids=("long-conversation", "grows-past-the-budget-when-encoded", "long-response", "many-tool-definitions"),
)
async def test_a_request_with_unexported_content_over_the_budget_reaches_lens_with_its_cost(
    conversation: dict[str, object],
) -> None:
    received: Final = asyncio.Queue[httpx.Request]()

    def accept(request: httpx.Request) -> httpx.Response:
        received.put_nowait(request)
        return httpx.Response(204)

    async with httpx.AsyncClient(base_url="http://lens.test", transport=httpx.MockTransport(accept)) as client:
        exporter: Final = LensExporter(client)
        exporter.start()
        await exporter.async_log_success_event(
            {
                "response_cost": 0.42,
                "standard_logging_object": {
                    "id": "long-1",
                    "status": "success",
                    "response_cost": 0.42,
                    "prompt_tokens": 250000,
                    "metadata": {"user_api_key_hash": "hash-test"},
                    **conversation,
                },
            },
            None,
            None,
            None,
        )
        await exporter.aclose()
    requests: Final = tuple(received.get_nowait() for _ in range(received.qsize()))
    rows: Final = tuple(chain.from_iterable(json.loads(request.content) for request in requests))
    assert [(row["request_id"], row["spend"], row["prompt_tokens"], row["api_key"]) for row in rows] == [
        ("long-1", 0.42, 250000, "hash-test")
    ]
    assert (rows[0]["messages"], rows[0]["response"]) == ("", "")
    assert exporter.rows_dropped == 0


@pytest.mark.asyncio
async def test_a_request_too_large_without_its_conversation_is_dropped() -> None:
    sent: Final = asyncio.Queue[httpx.Request]()

    def accept(request: httpx.Request) -> httpx.Response:
        sent.put_nowait(request)
        return httpx.Response(204)

    async with httpx.AsyncClient(base_url="http://lens.test", transport=httpx.MockTransport(accept)) as client:
        exporter: Final = LensExporter(client)
        exporter.start()
        await exporter.async_log_success_event(
            {
                "standard_logging_object": {
                    "id": "huge-metadata",
                    "status": "success",
                    "metadata": {"note": "x" * MAX_EVENT_BYTES},
                    "messages": [{"role": "user", "content": "hi"}],
                }
            },
            None,
            None,
            None,
        )
        await exporter.aclose()
    assert sent.empty()
    assert exporter.rows_dropped == 1
    assert exporter.rows_written == 0


def test_serialization_rejects_recursive_payloads() -> None:
    cyclic: Final[dict[str, object]] = {}  # mutable-ok: deliberately constructs a cyclic callback payload
    cyclic["self"] = cyclic
    assert encode_record(cyclic) is ExportFailure.TOO_LARGE


@pytest.mark.parametrize("value", (float("nan"), object(), "\ud800"), ids=("nan", "unsupported", "surrogate"))
def test_serialization_returns_a_failure_for_invalid_payloads(value: object) -> None:
    assert encode_record({"value": value}) is ExportFailure.INVALID


async def _drained(exporter: LensExporter) -> None:
    while exporter.buffered_events:
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_written_and_dropped_rows_are_exported_as_prometheus_counters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry: Final = CollectorRegistry()
    # Exercise the real factory without sharing its cached collectors with other tests.
    monkeypatch.setattr(prometheus_client, "Counter", partial(Counter, registry=registry))
    monkeypatch.setattr(exporter_module, "lens_export_counters", lens_export_counters.__wrapped__)
    statuses: Final = iter((204, 500))

    def answer(request: httpx.Request) -> httpx.Response:
        return httpx.Response(next(statuses))

    async with httpx.AsyncClient(base_url="http://lens", transport=httpx.MockTransport(answer)) as client:
        exporter: Final = LensExporter(client)
        exporter.start()
        for request_id in ("accepted", "rejected"):
            await exporter.async_log_success_event(
                {"standard_logging_object": {"id": request_id, "response_cost": 0.1}}, None, None, None
            )
            await _drained(exporter)
        await exporter.aclose()
    assert (exporter.rows_written, exporter.rows_dropped) == (1, 1)
    assert registry.get_sample_value("litellm_lens_export_rows_written_total") == exporter.rows_written
    assert registry.get_sample_value("litellm_lens_export_rows_dropped_total") == exporter.rows_dropped


@pytest.mark.asyncio
async def test_a_rejecting_store_is_logged_as_an_error_naming_lens(caplog: pytest.LogCaptureFixture) -> None:
    def reject(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    with caplog.at_level(logging.ERROR, logger="LiteLLM Proxy"):
        async with httpx.AsyncClient(base_url="http://lens", transport=httpx.MockTransport(reject)) as client:
            exporter: Final = LensExporter(client)
            assert exporter.enqueue(b"{}")
            exporter.start()
            await exporter.aclose()
    failures: Final = [record.getMessage() for record in caplog.records if record.levelno == logging.ERROR]
    assert len(failures) == 1
    assert "lens" in failures[0] and "HTTP 500" in failures[0]


async def _no_wait(_seconds: float) -> None:
    return None


def _request_by(user_id: str, request_id: str) -> dict[str, object]:
    return {
        "litellm_params": {"metadata": {"user_api_key_auth": UserAPIKeyAuth(user_id=user_id, team_id="team")}},
        "standard_logging_object": {"id": request_id},
    }


async def _exported(records: list[dict[str, object]]) -> tuple[LensExporter, list[str]]:
    received: Final[list[str]] = []

    def accept(request: httpx.Request) -> httpx.Response:
        received.extend(row["request_id"] for row in json.loads(request.content))
        return httpx.Response(204)

    async with httpx.AsyncClient(base_url="http://lens", transport=httpx.MockTransport(accept)) as client:
        exporter: Final = LensExporter(client, sleep=_no_wait)
        exporter.start()
        for record in records:
            await exporter.async_log_success_event(record, None, None, None)
        await exporter.aclose()
    return exporter, received


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", (None, "everyone"), ids=("never-configured", "everyone"))
async def test_every_request_in_a_burst_reaches_lens_with_at_most_one_policy_read(
    mode: CollectionMode | None, collection_database: Callable[..., CollectionDatabase]
) -> None:
    database: Final = collection_database(mode)
    exporter, received = await _exported([_request_by(f"owner-{i % 7}", f"request-{i}") for i in range(200)])
    assert (len(received), exporter.rows_written, exporter.rows_dropped) == (200, 200, 0)
    assert database.decision_reads == (0 if mode is None else 1)


@pytest.mark.asyncio
async def test_a_configured_gateway_exports_only_the_scopes_its_rules_allow(
    collection_database: Callable[..., CollectionDatabase],
) -> None:
    collection_database("selected", enrolled={"user_setting": True}, **{"left-out": {"excluded": True}})
    exporter, received = await _exported(
        [_request_by("enrolled", "kept"), _request_by("someone-else", "default-off"), _request_by("left-out", "no")]
    )
    assert (received, exporter.rows_dropped) == (["kept"], 0)


@pytest.mark.asyncio
async def test_an_unreadable_collection_policy_drops_the_batch_and_counts_it(
    collection_database: Callable[..., CollectionDatabase],
) -> None:
    database: Final = collection_database("everyone")
    database.available = False
    exporter, received = await _exported([_request_by("owner", f"request-{i}") for i in range(3)])
    assert (received, exporter.rows_dropped, exporter.last_error) == ([], 3, "collection policy unavailable")


@pytest.mark.asyncio
async def test_a_request_that_started_while_collection_was_paused_is_not_exported_after_it_resumes(
    collection_database: Callable[..., CollectionDatabase],
) -> None:
    collection_database("everyone")
    started_paused: Final = UserAPIKeyAuth(user_id="owner")
    started_paused.record_lens_admission(CollectionSnapshot(paused=True, message_content=None))
    exporter, received = await _exported(
        [
            {
                "litellm_params": {"metadata": {"user_api_key_auth": started_paused}},
                "standard_logging_object": {"id": "started-while-paused"},
            },
            _request_by("owner", "started-after-resume"),
        ]
    )
    assert (received, exporter.rows_dropped) == (["started-after-resume"], 0)


@pytest.mark.asyncio
async def test_a_call_whose_server_policy_is_off_stays_off_on_a_configured_gateway(
    collection_database: Callable[..., CollectionDatabase],
) -> None:
    collection_database("everyone")
    exporter, received = await _exported(
        [
            {
                "litellm_params": {LENS_LOGGING_POLICY_PARAM: LensLoggingPolicy(enabled=False)},
                "standard_logging_object": {"id": "server-disabled"},
            }
        ]
    )
    assert (received, exporter.buffered_events) == ([], 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "capture", "captured_at_start", "error_text"),
    (
        ("everyone", False, None, ""),
        ("everyone", True, None, "provider rejected: please summarize my medical history"),
        ("everyone", True, True, "provider rejected: please summarize my medical history"),
        ("everyone", True, False, ""),
        (None, False, None, "provider rejected: please summarize my medical history"),
    ),
    ids=("capture-off", "capture-on", "on-since-start", "turned-on-while-running", "never-configured"),
)
async def test_provider_error_text_reaches_lens_only_when_message_capture_allows_it(
    mode: CollectionMode | None,
    capture: bool,
    captured_at_start: bool | None,
    error_text: str,
    collection_database: Callable[..., CollectionDatabase],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.database_url_configured", False)
    collection_database(mode).message_content = capture
    received: Final[list[dict[str, object]]] = []

    def accept(request: httpx.Request) -> httpx.Response:
        received.extend(json.loads(request.content))
        return httpx.Response(204)

    caller: Final = UserAPIKeyAuth(user_id="owner", team_id="team")
    if captured_at_start is not None:
        caller.record_lens_admission(CollectionSnapshot(paused=False, message_content=captured_at_start))
    failed: Final[dict[str, object]] = {"litellm_params": {"metadata": {"user_api_key_auth": caller}}}
    failed["standard_logging_object"] = {
        "id": "failed-request",
        "status": "failure",
        "error_str": "provider rejected: please summarize my medical history",
    }
    async with httpx.AsyncClient(base_url="http://lens", transport=httpx.MockTransport(accept)) as client:
        exporter: Final = LensExporter(client, sleep=_no_wait, captures_messages=lambda stored: stored is True)
        exporter.start()
        await exporter.async_log_failure_event(failed, None, None, None)
        await exporter.aclose()
    assert [(row["request_id"], row["status"], row["error_str"]) for row in received] == [
        ("failed-request", "failure", error_text)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("captured_at_start", (False, None), ids=("off-at-start", "off-when-sent"))
async def test_error_text_is_removed_when_request_metadata_carries_an_empty_error_field_of_its_own(
    captured_at_start: bool | None,
    collection_database: Callable[..., CollectionDatabase],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.database_url_configured", False)
    collection_database("everyone").message_content = False
    received: Final[list[dict[str, object]]] = []

    def accept(request: httpx.Request) -> httpx.Response:
        received.extend(json.loads(request.content))
        return httpx.Response(204)

    caller: Final = UserAPIKeyAuth(user_id="owner", team_id="team")
    if captured_at_start is not None:
        caller.record_lens_admission(CollectionSnapshot(paused=False, message_content=captured_at_start))
    failed: Final[dict[str, object]] = {"litellm_params": {"metadata": {"user_api_key_auth": caller}}}
    failed["standard_logging_object"] = {
        "id": "failed-request",
        "status": "failure",
        "error_str": "provider rejected: please summarize my medical history",
        "metadata": {"team_alias": {"error_str": ""}},
    }
    async with httpx.AsyncClient(base_url="http://lens", transport=httpx.MockTransport(accept)) as client:
        exporter: Final = LensExporter(client, sleep=_no_wait, captures_messages=lambda stored: stored is True)
        exporter.start()
        await exporter.async_log_failure_event(failed, None, None, None)
        await exporter.aclose()
    assert [(row["request_id"], row["team_alias"], row["error_str"]) for row in received] == [
        ("failed-request", {"error_str": ""}, "")
    ]


_TOOL_CALL: Final = {"name": "lookup", "mcp_server_name": "records"}
_SEARCH: Final = {"vector_store_id": "vs_1", "custom_llm_provider": "openai"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "capture", "captured_at_start", "tool_call", "searches"),
    (
        ("everyone", False, False, _TOOL_CALL, [_SEARCH]),
        ("everyone", False, None, _TOOL_CALL, [_SEARCH]),
        (
            "everyone",
            True,
            True,
            {**_TOOL_CALL, "arguments": {"patient": "Ada"}, "result": {"diagnosis": "private"}},
            [{**_SEARCH, "query": "Ada's diagnosis", "vector_store_search_response": {"data": [{"score": 0.9}]}}],
        ),
        (
            None,
            False,
            None,
            {**_TOOL_CALL, "arguments": {"patient": "Ada"}, "result": {"diagnosis": "private"}},
            [{**_SEARCH, "query": "Ada's diagnosis", "vector_store_search_response": {"data": [{"score": 0.9}]}}],
        ),
    ),
    ids=("off-at-start", "off-when-sent", "capture-on", "never-configured"),
)
async def test_tool_arguments_results_and_searches_reach_lens_only_when_message_capture_allows_it(
    mode: CollectionMode | None,
    capture: bool,
    captured_at_start: bool | None,
    tool_call: dict[str, object],
    searches: list[dict[str, object]],
    collection_database: Callable[..., CollectionDatabase],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.database_url_configured", False)
    collection_database(mode).message_content = capture
    received: Final[list[dict[str, str]]] = []

    def accept(request: httpx.Request) -> httpx.Response:
        received.extend(json.loads(request.content))
        return httpx.Response(204)

    caller: Final = UserAPIKeyAuth(user_id="owner", team_id="team")
    if captured_at_start is not None:
        caller.record_lens_admission(CollectionSnapshot(paused=False, message_content=captured_at_start))
    called: Final[dict[str, object]] = {"litellm_params": {"metadata": {"user_api_key_auth": caller, "project": "x"}}}
    called["standard_logging_object"] = {
        "id": "tool-call",
        "call_type": "call_mcp_tool",
        "metadata": {
            "user_api_key_alias": "records-agent",
            "mcp_tool_call_metadata": {
                **_TOOL_CALL,
                "arguments": {"patient": "Ada"},
                "result": {"diagnosis": "private"},
            },
            "vector_store_request_metadata": [
                {**_SEARCH, "query": "Ada's diagnosis", "vector_store_search_response": {"data": [{"score": 0.9}]}}
            ],
        },
    }
    async with httpx.AsyncClient(base_url="http://lens", transport=httpx.MockTransport(accept)) as client:
        exporter: Final = LensExporter(client, sleep=_no_wait, captures_messages=lambda stored: stored is True)
        exporter.start()
        await exporter.async_log_success_event(called, None, None, None)
        await exporter.aclose()
    assert [row["request_id"] for row in received] == ["tool-call"]
    metadata: Final = json.loads(received[0]["metadata"])
    assert (
        metadata["mcp_tool_call_metadata"],
        metadata["vector_store_request_metadata"],
        metadata["user_api_key_alias"],
        metadata["project"],
    ) == (tool_call, searches, "records-agent", "x")
    assert exporter.buffered_bytes == 0


@pytest.mark.asyncio
async def test_a_record_queued_before_the_first_mode_is_saved_obeys_the_capture_setting_it_is_sent_under(
    collection_database: Callable[..., CollectionDatabase], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.database_url_configured", False)
    database: Final = collection_database(None)
    received: Final[list[dict[str, object]]] = []

    def accept(request: httpx.Request) -> httpx.Response:
        received.extend(json.loads(request.content))
        return httpx.Response(204)

    failed: Final = _request_by("owner", "queued-before-activation")
    failed["standard_logging_object"] = {
        "id": "queued-before-activation",
        "status": "failure",
        "error_str": "provider rejected: please summarize my medical history",
    }
    async with httpx.AsyncClient(base_url="http://lens", transport=httpx.MockTransport(accept)) as client:
        exporter: Final = LensExporter(client, sleep=_no_wait, captures_messages=lambda stored: stored is True)
        await exporter.async_log_failure_event(failed, None, None, None)
        database.mode, database.message_content = "everyone", False
        state: Final = collection_state()
        assert state is not None
        state.apply(database.settings())
        exporter.start()
        await exporter.aclose()
    assert [(row["request_id"], row["error_str"]) for row in received] == [("queued-before-activation", "")]
    assert exporter.buffered_bytes == 0
