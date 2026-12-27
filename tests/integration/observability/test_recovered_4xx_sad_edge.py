"""Sad-path and edge-case integration tests for recovered 4xx reporting in OpenAI and shared HTTP chat retries."""

from __future__ import annotations

import threading
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import httpx2 as httpx
import pytest
from integration._support.client import Gateway, eventually, gateway_from_environment
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, wire_server
from integration.observability._recovered_4xx_support import (
    AZURE_AI_DROP_MODEL,
    AZURE_AI_STRICT_MODEL,
    OPENAI_DROP_MODEL,
    OPENAI_STRICT_MODEL,
    GenericApiCollector,
    ProbeCollector,
    Recovered4xxUpstream,
    write_recovered_4xx_config,
)

pytestmark: Final = pytest.mark.timeout(240)


class _ControllableSink:
    """Generic API sink whose HTTP status code can be switched per test."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._status = 200
        self._served: list[tuple[int, str]] = []

    def set_status(self, status: int) -> None:
        with self._lock:
            self._status = status

    def statuses_for(self, needle: str) -> list[int]:
        with self._lock:
            return [status for status, body in self._served if needle in body]

    def __call__(self, request: Request) -> Reply:
        with self._lock:
            status: Final = self._status
            self._served.append((status, request.body.decode("utf-8", errors="replace")))
        if status >= 400:
            return Reply(status=status, body=f'{{"error":"sink-{status}"}}'.encode())
        return Reply(status=200)


@dataclass(frozen=True)
class _SadEdgeRig:
    proxy: Gateway
    upstream: Recovered4xxUpstream
    probe: ProbeCollector
    generic: GenericApiCollector
    generic_controller: _ControllableSink


@pytest.fixture(scope="module")
def sad_edge_rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_SadEdgeRig]:
    tmp_path: Final = tmp_path_factory.mktemp("recovered-4xx-sad-edge")
    upstream: Final = Recovered4xxUpstream()
    generic_controller: Final = _ControllableSink()
    with (
        wire_server(upstream) as provider,
        wire_server(lambda request: Reply()) as probe_sink,
        wire_server(generic_controller) as generic_sink,
        gateway_from_environment() as rig,
    ):
        config: Final = write_recovered_4xx_config(tmp_path / "recovered-4xx-sad.yaml", provider.url)
        with owned_proxy(
            rig,
            tmp_path,
            {
                "RECOVERED_4XX_PROBE_URL": probe_sink.url,
                "GENERIC_LOGGER_ENDPOINT": generic_sink.url,
                "STORE_MODEL_IN_DB": "False",
            },
            config=config,
            workers=2,
        ) as proxy:
            yield _SadEdgeRig(
                proxy=proxy,
                upstream=upstream,
                probe=ProbeCollector(probe_sink),
                generic=GenericApiCollector(generic_sink),
                generic_controller=generic_controller,
            )


def test_openai_422_without_drop_params_does_not_retry_and_reports_failure(
    tmp_path: Path,
) -> None:
    upstream: Final = Recovered4xxUpstream()
    marker: Final = f"s1-strict-422-{uuid.uuid4().hex}"
    with (
        wire_server(upstream) as provider,
        wire_server(lambda request: Reply()) as probe_sink,
        gateway_from_environment() as rig,
    ):
        config: Final = write_recovered_4xx_config(
            tmp_path / "strict-422.yaml",
            provider.url,
            include_generic_api=False,
            drop_params=False,
        )
        with owned_proxy(
            rig,
            tmp_path,
            {"RECOVERED_4XX_PROBE_URL": probe_sink.url, "STORE_MODEL_IN_DB": "False"},
            config=config,
            workers=2,
        ) as proxy:
            probe: Final = ProbeCollector(probe_sink)
            response: Final = proxy.request(
                "POST",
                "/v1/chat/completions",
                {
                    "model": OPENAI_STRICT_MODEL,
                    "messages": [{"role": "user", "content": marker}],
                    "seed": 42,
                },
            )
            assert response.status_code == 422, response.text
            assert "x-litellm-recovered-provider-errors" not in response.headers, dict(response.headers)
            attempts: Final = upstream.requests_for(marker)
            assert len(attempts) == 1, attempts
            call_id: Final = response.headers.get("x-litellm-call-id")
            if call_id:
                failure_event: Final = probe.wait_for_event(call_id, "async_failure")
                assert failure_event["standard_recovered"] in (None, []), failure_event


@pytest.mark.parametrize("model", [OPENAI_DROP_MODEL, AZURE_AI_DROP_MODEL], ids=["openai", "azure_ai"])
def test_double_422_exhausts_retry_and_returns_error_without_crash(
    sad_edge_rig: _SadEdgeRig,
    model: str,
) -> None:
    marker: Final = f"s2-double-422-{model}-{uuid.uuid4().hex}"
    response: Final = sad_edge_rig.proxy.request(
        "POST",
        "/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": marker}],
            "seed": 42,
        },
    )
    assert response.status_code == 422, response.text
    attempts: Final = sad_edge_rig.upstream.requests_for(marker)
    assert len(attempts) == 2, attempts
    assert "seed" in attempts[0] and "seed" not in attempts[1]
    assert sad_edge_rig.proxy.client.get("/health/liveliness").status_code == 200


@pytest.mark.parametrize("model", [OPENAI_DROP_MODEL, AZURE_AI_DROP_MODEL], ids=["openai", "azure_ai"])
@pytest.mark.parametrize(
    ("marker_tag", "expected_status"),
    [("fail-400", 400), ("fail-401", 401), ("fail-500", 500)],
    ids=["400", "401", "500"],
)
def test_unrecoverable_provider_errors_do_not_retry_or_emit_recovered_header(
    sad_edge_rig: _SadEdgeRig,
    model: str,
    marker_tag: str,
    expected_status: int,
) -> None:
    marker: Final = f"s3-{marker_tag}-{model}-{uuid.uuid4().hex}"
    response: Final = sad_edge_rig.proxy.request(
        "POST",
        "/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": marker}],
        },
    )
    assert response.status_code == expected_status, response.text
    assert "x-litellm-recovered-provider-errors" not in response.headers, dict(response.headers)
    attempts: Final = sad_edge_rig.upstream.requests_for(marker)
    assert len(attempts) == 1, attempts


def test_unauthenticated_request_returns_401_without_touching_upstream(
    sad_edge_rig: _SadEdgeRig,
) -> None:
    marker: Final = f"s4-unauth-{uuid.uuid4().hex}"
    response: Final = sad_edge_rig.proxy.request(
        "POST",
        "/v1/chat/completions",
        {
            "model": OPENAI_DROP_MODEL,
            "messages": [{"role": "user", "content": marker}],
            "seed": 42,
        },
        key=f"invalid-virtual-key-{uuid.uuid4().hex}",
    )
    assert response.status_code == 401, response.text
    assert "x-litellm-recovered-provider-errors" not in response.headers, dict(response.headers)
    assert sad_edge_rig.upstream.requests_for(marker) == []
    assert sad_edge_rig.proxy.client.get("/health/liveliness").status_code == 200


@pytest.mark.parametrize("sink_status", [403, 404], ids=["sink_403", "sink_404"])
def test_callback_sink_403_and_404_do_not_break_caller_or_recovered_header(
    sad_edge_rig: _SadEdgeRig,
    sink_status: int,
) -> None:
    sad_edge_rig.generic_controller.set_status(sink_status)
    try:
        marker: Final = f"s5-sink-{sink_status}-{uuid.uuid4().hex}"
        response: Final = sad_edge_rig.proxy.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": OPENAI_DROP_MODEL,
                "messages": [{"role": "user", "content": marker}],
                "seed": 42,
            },
        )
        assert response.status_code == 200, response.text
        assert response.headers.get("x-litellm-recovered-provider-errors") == "1", dict(response.headers)
        assert f"ok:{marker}" in response.text, response.text
        call_id: Final = response.headers["x-litellm-call-id"]
        served_statuses: Final = eventually(
            lambda: sad_edge_rig.generic_controller.statuses_for(call_id),
            lambda statuses: sink_status in statuses,
            seconds=30.0,
        )
        assert sink_status in served_statuses, served_statuses

        unrelated_marker: Final = f"s5-unrelated-{sink_status}-{uuid.uuid4().hex}"
        unrelated: Final = sad_edge_rig.proxy.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": AZURE_AI_DROP_MODEL,
                "messages": [{"role": "user", "content": unrelated_marker}],
            },
        )
        assert unrelated.status_code == 200, unrelated.text
        assert "x-litellm-recovered-provider-errors" not in unrelated.headers, dict(unrelated.headers)
        unrelated_call_id: Final = unrelated.headers["x-litellm-call-id"]
        unrelated_statuses: Final = eventually(
            lambda: sad_edge_rig.generic_controller.statuses_for(unrelated_call_id),
            lambda statuses: sink_status in statuses,
            seconds=30.0,
        )
        assert sink_status in unrelated_statuses, unrelated_statuses
    finally:
        sad_edge_rig.generic_controller.set_status(200)


def test_malformed_non_json_and_oversized_422_bodies_record_bounded_recovered_errors(
    sad_edge_rig: _SadEdgeRig,
) -> None:
    malformed_marker: Final = f"s6-malformed-422-{uuid.uuid4().hex}"
    malformed_resp: Final = sad_edge_rig.proxy.request(
        "POST",
        "/v1/chat/completions",
        {
            "model": AZURE_AI_STRICT_MODEL,
            "messages": [{"role": "user", "content": malformed_marker}],
            "seed": 42,
        },
    )
    assert malformed_resp.status_code == 200, malformed_resp.text
    assert malformed_resp.headers.get("x-litellm-recovered-provider-errors") == "1", dict(malformed_resp.headers)
    malformed_call_id: Final = malformed_resp.headers["x-litellm-call-id"]
    malformed_event: Final = sad_edge_rig.probe.wait_for_event(malformed_call_id, "async_success")
    malformed_records: Final = malformed_event["standard_recovered"]
    assert isinstance(malformed_records, list) and len(malformed_records) == 1, malformed_records
    assert malformed_records[0]["trigger"] == "extra_params_drop", malformed_records[0]

    oversized_marker: Final = f"s6-oversized-422-{uuid.uuid4().hex}"
    oversized_resp: Final = sad_edge_rig.proxy.request(
        "POST",
        "/v1/chat/completions",
        {
            "model": OPENAI_DROP_MODEL,
            "messages": [{"role": "user", "content": oversized_marker}],
            "seed": 42,
        },
    )
    assert oversized_resp.status_code == 200, oversized_resp.text
    assert oversized_resp.headers.get("x-litellm-recovered-provider-errors") == "1", dict(oversized_resp.headers)
    oversized_call_id: Final = oversized_resp.headers["x-litellm-call-id"]
    oversized_event: Final = sad_edge_rig.probe.wait_for_event(oversized_call_id, "async_success")
    oversized_records: Final = oversized_event["standard_recovered"]
    assert isinstance(oversized_records, list) and len(oversized_records) == 1, oversized_records
    error_message: Final = oversized_records[0].get("error_message")
    assert isinstance(error_message, str) and 0 < len(error_message) <= 1000, len(str(error_message))

    raw_non_json_marker: Final = f"s6-raw-non-json-422-{uuid.uuid4().hex}"
    raw_non_json_resp: Final = sad_edge_rig.proxy.request(
        "POST",
        "/v1/chat/completions",
        {
            "model": OPENAI_DROP_MODEL,
            "messages": [{"role": "user", "content": raw_non_json_marker}],
            "seed": 42,
        },
    )
    assert raw_non_json_resp.status_code == 422, raw_non_json_resp.text
    assert "plain-text non-json 422 error body without json envelope" in raw_non_json_resp.text, raw_non_json_resp.text
    assert len(sad_edge_rig.upstream.requests_for(raw_non_json_marker)) >= 1
    assert sad_edge_rig.proxy.client.get("/health/liveliness").status_code == 200


@pytest.mark.parametrize("model", [OPENAI_DROP_MODEL, AZURE_AI_DROP_MODEL], ids=["openai", "azure_ai"])
def test_message_redaction_header_redacts_recovered_error_message_and_preserves_metadata(
    sad_edge_rig: _SadEdgeRig,
    model: str,
) -> None:
    marker: Final = f"e1-redact-{model}-{uuid.uuid4().hex}"
    response: Final = sad_edge_rig.proxy.request(
        "POST",
        "/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": marker}],
            "seed": 42,
        },
        headers={"x-litellm-enable-message-redaction": "true"},
    )
    assert response.status_code == 200, response.text
    assert response.headers.get("x-litellm-recovered-provider-errors") == "1", dict(response.headers)
    call_id: Final = response.headers["x-litellm-call-id"]
    probe_event: Final = sad_edge_rig.probe.wait_for_event(call_id, "async_success")
    records: Final = probe_event["standard_recovered"]
    assert isinstance(records, list) and len(records) == 1, records
    entry: Final = records[0]
    assert entry["status_code"] == 422, entry
    assert entry["trigger"] == "unprocessable_entity_param_drop", entry
    assert entry["error_message"] == "redacted-by-litellm", entry


def test_concurrent_mixed_and_repeated_requests_isolate_recovered_errors_without_leakage(
    sad_edge_rig: _SadEdgeRig,
) -> None:
    token: Final = uuid.uuid4().hex
    specs: Final = (
        ("repeat_a", OPENAI_DROP_MODEL, f"e2-repeat-{token}", 42, 200, True),
        ("repeat_b", OPENAI_DROP_MODEL, f"e2-repeat-{token}", 42, 200, True),
        ("clean_openai", OPENAI_DROP_MODEL, f"e2-clean-openai-{token}", None, 200, False),
        ("clean_azure", AZURE_AI_DROP_MODEL, f"e2-clean-azure-{token}", None, 200, False),
        ("azure_recover", AZURE_AI_DROP_MODEL, f"e2-azure-recover-{token}", 42, 200, True),
        ("hard_400", OPENAI_DROP_MODEL, f"e2-fail-400-{token}", None, 400, False),
    )

    def _call(spec: tuple[str, str, str, int | None, int, bool]) -> tuple[str, httpx.Response]:
        name, model, marker, seed, _, _ = spec
        body: dict[str, object] = {
            "model": model,
            "messages": [{"role": "user", "content": marker}],
        }
        if seed is not None:
            body["seed"] = seed
        return name, sad_edge_rig.proxy.request("POST", "/v1/chat/completions", body)

    with ThreadPoolExecutor(max_workers=len(specs)) as pool:
        results: Final = dict(pool.map(_call, specs))

    call_ids: Final[set[str]] = set()
    for name, _, _, _, expected_status, expect_recovered in specs:
        resp = results[name]
        assert resp.status_code == expected_status, f"{name}: {resp.text}"
        call_id = resp.headers.get("x-litellm-call-id")
        if expect_recovered:
            assert resp.headers.get("x-litellm-recovered-provider-errors") == "1", f"{name}: {dict(resp.headers)}"
            assert call_id is not None
            call_ids.add(call_id)
            event = sad_edge_rig.probe.wait_for_event(call_id, "async_success")
            recs = event["standard_recovered"]
            assert isinstance(recs, list) and len(recs) == 1, f"{name}: {recs}"
        else:
            assert "x-litellm-recovered-provider-errors" not in resp.headers, f"{name}: {dict(resp.headers)}"
            if expected_status == 200:
                assert call_id is not None
                call_ids.add(call_id)
                event = sad_edge_rig.probe.wait_for_event(call_id, "async_success")
                assert event["standard_recovered"] in (None, []), f"{name}: {event}"

    assert len(call_ids) == 5, call_ids


def test_azure_ai_combined_triggers_in_single_422_record_both_triggers(
    sad_edge_rig: _SadEdgeRig,
) -> None:
    marker: Final = f"e3-combined-{uuid.uuid4().hex}"
    response: Final = sad_edge_rig.proxy.request(
        "POST",
        "/v1/chat/completions",
        {
            "model": AZURE_AI_STRICT_MODEL,
            "messages": [
                {"role": "user", "content": "call tool"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_combo_1",
                            "index": 0,
                            "type": "function",
                            "function": {"name": "lookup", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_combo_1", "content": "ok"},
                {"role": "user", "content": marker},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}},
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
    )
    assert response.status_code == 200, response.text
    assert response.headers.get("x-litellm-recovered-provider-errors") == "1", dict(response.headers)
    call_id: Final = response.headers["x-litellm-call-id"]
    probe_event: Final = sad_edge_rig.probe.wait_for_event(call_id, "async_success")
    records: Final = probe_event["standard_recovered"]
    assert isinstance(records, list) and len(records) == 1, records
    assert records[0]["trigger"] == "tool_call_index_strip,tool_extra_fields_drop", records[0]


@pytest.mark.parametrize("stream", [False, True], ids=["non_stream", "stream"])
def test_openai_422_retry_invokes_pre_call_hook_only_once(
    sad_edge_rig: _SadEdgeRig,
    stream: bool,
) -> None:
    marker: Final = f"e4-single-precall-{stream}-{uuid.uuid4().hex}"
    response: Final = sad_edge_rig.proxy.request(
        "POST",
        "/v1/chat/completions",
        {
            "model": OPENAI_DROP_MODEL,
            "messages": [{"role": "user", "content": marker}],
            "seed": 42,
            "stream": stream,
        },
    )
    assert response.status_code == 200, response.text
    assert response.headers.get("x-litellm-recovered-provider-errors") == "1", dict(response.headers)
    call_id: Final = response.headers["x-litellm-call-id"]
    sad_edge_rig.probe.wait_for_event(call_id, "async_success")

    attempts: Final = sad_edge_rig.upstream.requests_for(marker)
    assert len(attempts) == 2, attempts

    events_for_call: Final = eventually(
        lambda: sad_edge_rig.probe.for_call(call_id),
        lambda items: any(item.get("event") == "async_success" for item in items),
        seconds=15,
    )
    pre_calls: Final = [item for item in events_for_call if item.get("event") == "pre_call"]
    successes: Final = [item for item in events_for_call if item.get("event") == "async_success"]
    assert len(pre_calls) == 1, pre_calls
    assert len(successes) == 1, successes
