"""Happy-path integration tests for recovered 4xx reporting in OpenAI and shared HTTP (Azure AI) chat retries."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Final

import anthropic
import httpx2 as httpx
import openai
import pytest
from integration._support.client import Gateway, gateway_from_environment
from integration._support.process import owned_proxy
from integration._support.wire import Reply, wire_server
from integration.observability._recovered_4xx_support import (
    AZURE_AI_DROP_MODEL,
    AZURE_AI_STRICT_MODEL,
    OPENAI_DROP_MODEL,
    GenericApiCollector,
    ProbeCollector,
    Recovered4xxUpstream,
    write_recovered_4xx_config,
)

pytestmark: Final = pytest.mark.timeout(240)


@dataclass(frozen=True)
class _RecoveredRig:
    proxy: Gateway
    upstream: Recovered4xxUpstream
    probe: ProbeCollector
    generic: GenericApiCollector


@pytest.fixture(scope="module")
def recovered_rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_RecoveredRig]:
    tmp_path: Final = tmp_path_factory.mktemp("recovered-4xx-reporting")
    upstream: Final = Recovered4xxUpstream()
    with (
        wire_server(upstream) as provider,
        wire_server(lambda request: Reply()) as probe_sink,
        wire_server(lambda request: Reply()) as generic_sink,
        gateway_from_environment() as rig,
    ):
        config: Final = write_recovered_4xx_config(tmp_path / "recovered-4xx.yaml", provider.url)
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
            yield _RecoveredRig(
                proxy=proxy,
                upstream=upstream,
                probe=ProbeCollector(probe_sink),
                generic=GenericApiCollector(generic_sink),
            )


@pytest.fixture(scope="module")
def strict_recovered_rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_RecoveredRig]:
    tmp_path: Final = tmp_path_factory.mktemp("recovered-4xx-reporting-strict")
    upstream: Final = Recovered4xxUpstream()
    with (
        wire_server(upstream) as provider,
        wire_server(lambda request: Reply()) as probe_sink,
        wire_server(lambda request: Reply()) as generic_sink,
        gateway_from_environment() as rig,
    ):
        config: Final = write_recovered_4xx_config(
            tmp_path / "recovered-4xx-strict.yaml",
            provider.url,
            drop_params=False,
        )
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
            yield _RecoveredRig(
                proxy=proxy,
                upstream=upstream,
                probe=ProbeCollector(probe_sink),
                generic=GenericApiCollector(generic_sink),
            )


def _assert_recovered_record(
    records: object,
    *,
    expected_status: int,
    expected_trigger: str,
) -> None:
    assert isinstance(records, list) and len(records) == 1, f"expected 1 recovered error, got {records!r}"
    entry: Final = records[0]
    assert isinstance(entry, dict), entry
    assert entry["attempt"] == 1, entry
    assert entry["status_code"] == expected_status, entry
    assert entry["trigger"] == expected_trigger, entry
    assert isinstance(entry.get("error_message"), str) and entry["error_message"], entry


def test_openai_sync_sdk_422_recovery_reports_header_callback_and_original_request(
    recovered_rig: _RecoveredRig,
) -> None:
    marker: Final = f"h1-openai-sync-{uuid.uuid4().hex}"
    client: Final = openai.OpenAI(
        base_url=f"{str(recovered_rig.proxy.client.base_url).rstrip("/")}/v1",
        api_key=recovered_rig.proxy.key,
    )
    raw: Final = client.chat.completions.with_raw_response.create(
        model=OPENAI_DROP_MODEL,
        messages=[{"role": "user", "content": marker}],
        seed=42,
    )
    assert raw.status_code == 200, raw.text
    assert raw.headers.get("x-litellm-recovered-provider-errors") == "1", dict(raw.headers)
    call_id: Final = raw.headers["x-litellm-call-id"]
    parsed: Final = raw.parse()
    assert parsed.choices[0].message.content == f"ok:{marker}"

    attempts: Final = recovered_rig.upstream.requests_for(marker)
    assert len(attempts) == 2, attempts
    assert attempts[0].get("seed") == 42, attempts[0]
    assert "seed" not in attempts[1], attempts[1]

    probe_event: Final = recovered_rig.probe.wait_for_event(call_id, "async_success")
    _assert_recovered_record(
        probe_event["standard_recovered"],
        expected_status=422,
        expected_trigger="unprocessable_entity_param_drop",
    )
    optional_params: Final = probe_event["optional_params"]
    assert isinstance(optional_params, dict) and optional_params.get("seed") == 42, optional_params
    retried_body: Final = probe_event["retried_request_body"]
    assert isinstance(retried_body, dict) and "seed" not in retried_body, retried_body

    generic_event: Final = recovered_rig.generic.wait_for_call(call_id)
    _assert_recovered_record(
        generic_event.get("recovered_provider_errors"),
        expected_status=422,
        expected_trigger="unprocessable_entity_param_drop",
    )


def test_openai_async_sdk_422_recovery_reports_header_and_callback(
    recovered_rig: _RecoveredRig,
) -> None:
    marker: Final = f"h2-openai-async-{uuid.uuid4().hex}"

    async def _run() -> tuple[int, dict[str, str], str | None]:
        async with openai.AsyncOpenAI(
            base_url=f"{str(recovered_rig.proxy.client.base_url).rstrip("/")}/v1",
            api_key=recovered_rig.proxy.key,
        ) as client:
            raw = await client.chat.completions.with_raw_response.create(
                model=OPENAI_DROP_MODEL,
                messages=[{"role": "user", "content": marker}],
                seed=42,
            )
            parsed = raw.parse()
            return raw.status_code, dict(raw.headers), parsed.choices[0].message.content

    status_code, headers, content = asyncio.run(_run())
    assert status_code == 200
    assert headers.get("x-litellm-recovered-provider-errors") == "1", headers
    assert content == f"ok:{marker}"
    call_id: Final = headers["x-litellm-call-id"]

    attempts: Final = recovered_rig.upstream.requests_for(marker)
    assert len(attempts) == 2, attempts
    assert "seed" in attempts[0] and "seed" not in attempts[1]

    probe_event: Final = recovered_rig.probe.wait_for_event(call_id, "async_success")
    _assert_recovered_record(
        probe_event["standard_recovered"],
        expected_status=422,
        expected_trigger="unprocessable_entity_param_drop",
    )
    generic_event: Final = recovered_rig.generic.wait_for_call(call_id)
    _assert_recovered_record(
        generic_event.get("recovered_provider_errors"),
        expected_status=422,
        expected_trigger="unprocessable_entity_param_drop",
    )


def test_openai_streaming_sync_and_async_sdk_422_recovery_report_header_and_callback(
    recovered_rig: _RecoveredRig,
) -> None:
    sync_marker: Final = f"h3-openai-stream-sync-{uuid.uuid4().hex}"
    client: Final = openai.OpenAI(
        base_url=f"{str(recovered_rig.proxy.client.base_url).rstrip("/")}/v1",
        api_key=recovered_rig.proxy.key,
    )
    with client.chat.completions.with_streaming_response.create(
        model=OPENAI_DROP_MODEL,
        messages=[{"role": "user", "content": sync_marker}],
        seed=42,
        stream=True,
    ) as stream_resp:
        assert stream_resp.status_code == 200
        assert stream_resp.headers.get("x-litellm-recovered-provider-errors") == "1", dict(stream_resp.headers)
        sync_call_id: Final = stream_resp.headers["x-litellm-call-id"]
        sync_body: Final = stream_resp.read().decode()
    assert f"ok:{sync_marker}" in sync_body, sync_body

    sync_attempts: Final = recovered_rig.upstream.requests_for(sync_marker)
    assert len(sync_attempts) == 2, sync_attempts
    assert "seed" in sync_attempts[0] and "seed" not in sync_attempts[1]
    sync_probe: Final = recovered_rig.probe.wait_for_event(sync_call_id, "async_success")
    _assert_recovered_record(
        sync_probe["standard_recovered"],
        expected_status=422,
        expected_trigger="unprocessable_entity_param_drop",
    )

    async_marker: Final = f"h4-openai-stream-async-{uuid.uuid4().hex}"

    async def _run_async_stream() -> tuple[int, dict[str, str], str]:
        async with openai.AsyncOpenAI(
            base_url=f"{str(recovered_rig.proxy.client.base_url).rstrip("/")}/v1",
            api_key=recovered_rig.proxy.key,
        ) as async_client:
            async with async_client.chat.completions.with_streaming_response.create(
                model=OPENAI_DROP_MODEL,
                messages=[{"role": "user", "content": async_marker}],
                seed=42,
                stream=True,
            ) as resp:
                raw_bytes = await resp.read()
                return resp.status_code, dict(resp.headers), raw_bytes.decode()

    status_code, headers, async_body = asyncio.run(_run_async_stream())
    assert status_code == 200
    assert headers.get("x-litellm-recovered-provider-errors") == "1", headers
    assert f"ok:{async_marker}" in async_body, async_body
    async_call_id: Final = headers["x-litellm-call-id"]

    async_attempts: Final = recovered_rig.upstream.requests_for(async_marker)
    assert len(async_attempts) == 2, async_attempts
    async_probe: Final = recovered_rig.probe.wait_for_event(async_call_id, "async_success")
    _assert_recovered_record(
        async_probe["standard_recovered"],
        expected_status=422,
        expected_trigger="unprocessable_entity_param_drop",
    )


@pytest.mark.parametrize("stream", [False, True], ids=["non_stream", "stream"])
def test_azure_ai_422_param_drop_recovery_reports_header_callback_and_original_request(
    recovered_rig: _RecoveredRig,
    stream: bool,
) -> None:
    marker: Final = f"h5-azure-param-drop-{stream}-{uuid.uuid4().hex}"
    response: Final = recovered_rig.proxy.request(
        "POST",
        "/v1/chat/completions",
        {
            "model": AZURE_AI_DROP_MODEL,
            "messages": [{"role": "user", "content": marker}],
            "seed": 42,
            "stream": stream,
        },
    )
    assert response.status_code == 200, response.text
    assert response.headers.get("x-litellm-recovered-provider-errors") == "1", dict(response.headers)
    assert f"ok:{marker}" in response.text, response.text
    call_id: Final = response.headers["x-litellm-call-id"]

    attempts: Final = recovered_rig.upstream.requests_for(marker)
    assert len(attempts) == 2, attempts
    assert attempts[0].get("seed") == 42, attempts[0]
    assert "seed" not in attempts[1], attempts[1]

    probe_event: Final = recovered_rig.probe.wait_for_event(call_id, "async_success")
    _assert_recovered_record(
        probe_event["standard_recovered"],
        expected_status=422,
        expected_trigger="unprocessable_entity_param_drop",
    )
    optional_params: Final = probe_event["optional_params"]
    assert isinstance(optional_params, dict) and optional_params.get("seed") == 42, optional_params
    retried_body: Final = probe_event["retried_request_body"]
    assert isinstance(retried_body, dict) and "seed" not in retried_body, retried_body

    generic_event: Final = recovered_rig.generic.wait_for_call(call_id)
    _assert_recovered_record(
        generic_event.get("recovered_provider_errors"),
        expected_status=422,
        expected_trigger="unprocessable_entity_param_drop",
    )


def test_azure_ai_tool_extra_fields_drop_recovery_without_drop_params(
    strict_recovered_rig: _RecoveredRig,
) -> None:
    marker: Final = f"h7-azure-tool-extra-{uuid.uuid4().hex}"
    response: Final = strict_recovered_rig.proxy.request(
        "POST",
        "/v1/chat/completions",
        {
            "model": AZURE_AI_STRICT_MODEL,
            "messages": [{"role": "user", "content": marker}],
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}},
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
    )
    assert response.status_code == 200, response.text
    assert response.headers.get("x-litellm-recovered-provider-errors") == "1", dict(response.headers)
    call_id: Final = response.headers["x-litellm-call-id"]

    attempts: Final = strict_recovered_rig.upstream.requests_for(marker)
    assert len(attempts) == 2, attempts
    tools_first: Final = attempts[0].get("tools")
    tools_second: Final = attempts[1].get("tools")
    assert isinstance(tools_first, list) and "cache_control" in tools_first[0], tools_first
    assert isinstance(tools_second, list) and "cache_control" not in tools_second[0], tools_second

    probe_event: Final = strict_recovered_rig.probe.wait_for_event(call_id, "async_success")
    _assert_recovered_record(
        probe_event["standard_recovered"],
        expected_status=422,
        expected_trigger="tool_extra_fields_drop",
    )
    optional_params: Final = probe_event["optional_params"]
    assert isinstance(optional_params, dict), optional_params
    original_tools: Final = optional_params.get("tools")
    assert isinstance(original_tools, list) and "cache_control" in original_tools[0], original_tools


def test_azure_ai_extra_params_drop_recovery_without_drop_params(
    strict_recovered_rig: _RecoveredRig,
) -> None:
    marker: Final = f"h8-azure-extra-params-{uuid.uuid4().hex}"
    response: Final = strict_recovered_rig.proxy.request(
        "POST",
        "/v1/chat/completions",
        {
            "model": AZURE_AI_STRICT_MODEL,
            "messages": [{"role": "user", "content": marker}],
            "frequency_penalty": 0.5,
        },
    )
    assert response.status_code == 200, response.text
    assert response.headers.get("x-litellm-recovered-provider-errors") == "1", dict(response.headers)
    call_id: Final = response.headers["x-litellm-call-id"]

    attempts: Final = strict_recovered_rig.upstream.requests_for(marker)
    assert len(attempts) == 2, attempts
    assert attempts[0].get("frequency_penalty") == 0.5, attempts[0]
    assert "frequency_penalty" not in attempts[1], attempts[1]

    probe_event: Final = strict_recovered_rig.probe.wait_for_event(call_id, "async_success")
    _assert_recovered_record(
        probe_event["standard_recovered"],
        expected_status=422,
        expected_trigger="extra_params_drop",
    )


def test_azure_ai_tool_call_index_strip_recovery(
    strict_recovered_rig: _RecoveredRig,
) -> None:
    marker: Final = f"h9-azure-tool-index-{uuid.uuid4().hex}"
    response: Final = strict_recovered_rig.proxy.request(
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
                            "id": "call_1",
                            "index": 0,
                            "type": "function",
                            "function": {"name": "lookup", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "result"},
                {"role": "user", "content": marker},
            ],
        },
    )
    assert response.status_code == 200, response.text
    assert response.headers.get("x-litellm-recovered-provider-errors") == "1", dict(response.headers)
    call_id: Final = response.headers["x-litellm-call-id"]

    attempts: Final = strict_recovered_rig.upstream.requests_for(marker)
    assert len(attempts) == 2, attempts
    probe_event: Final = strict_recovered_rig.probe.wait_for_event(call_id, "async_success")
    _assert_recovered_record(
        probe_event["standard_recovered"],
        expected_status=422,
        expected_trigger="tool_call_index_strip",
    )


@pytest.mark.parametrize("stream", [False, True], ids=["non_stream", "stream"])
def test_messages_endpoint_chat_bridge_reports_recovered_422(
    recovered_rig: _RecoveredRig,
    stream: bool,
) -> None:
    marker: Final = f"h10-messages-bridge-{stream}-{uuid.uuid4().hex}"
    if not stream:
        client: Final = anthropic.Anthropic(
            base_url=str(recovered_rig.proxy.client.base_url).rstrip("/"),
            api_key=recovered_rig.proxy.key,
        )
        raw: Final = client.messages.with_raw_response.create(
            model=AZURE_AI_DROP_MODEL,
            max_tokens=32,
            messages=[{"role": "user", "content": marker}],
            extra_body={"seed": 42},
        )
        assert raw.status_code == 200, raw.text
        call_id: Final = raw.headers["x-litellm-call-id"]
        parsed: Final = raw.parse()
        assert any(getattr(block, "text", "") == f"ok:{marker}" for block in parsed.content), parsed.content
    else:
        with httpx.Client(base_url=str(recovered_rig.proxy.client.base_url).rstrip("/"), trust_env=False, timeout=60.0) as http_client:
            with http_client.stream(
                "POST",
                "/v1/messages",
                headers={
                    "x-api-key": recovered_rig.proxy.key,
                    "anthropic-version": "2023-06-01",
                },
                json={
                    "model": AZURE_AI_DROP_MODEL,
                    "max_tokens": 32,
                    "messages": [{"role": "user", "content": marker}],
                    "seed": 42,
                    "stream": True,
                },
            ) as resp:
                assert resp.status_code == 200, resp.read().decode()
                call_id = resp.headers["x-litellm-call-id"]
                body_text: Final = resp.read().decode()
                assert f"ok:{marker}" in body_text, body_text

    attempts: Final = recovered_rig.upstream.requests_for(marker)
    assert len(attempts) == 2, attempts
    probe_event: Final = recovered_rig.probe.wait_for_event(call_id, "async_success")
    _assert_recovered_record(
        probe_event["standard_recovered"],
        expected_status=422,
        expected_trigger="unprocessable_entity_param_drop",
    )


@pytest.mark.parametrize("stream", [False, True], ids=["non_stream", "stream"])
def test_responses_endpoint_chat_bridge_reports_recovered_422(
    recovered_rig: _RecoveredRig,
    stream: bool,
) -> None:
    marker: Final = f"h11-responses-bridge-{stream}-{uuid.uuid4().hex}"
    response: Final = recovered_rig.proxy.request(
        "POST",
        "/v1/responses",
        {
            "model": AZURE_AI_DROP_MODEL,
            "input": marker,
            "seed": 42,
            "stream": stream,
        },
    )
    assert response.status_code == 200, response.text
    assert f"ok:{marker}" in response.text, response.text
    call_id: Final = response.headers["x-litellm-call-id"]

    attempts: Final = recovered_rig.upstream.requests_for(marker)
    assert len(attempts) == 2, attempts
    probe_event: Final = recovered_rig.probe.wait_for_event(call_id, "async_success")
    _assert_recovered_record(
        probe_event["standard_recovered"],
        expected_status=422,
        expected_trigger="unprocessable_entity_param_drop",
    )


@pytest.mark.parametrize("model", [OPENAI_DROP_MODEL, AZURE_AI_DROP_MODEL], ids=["openai", "azure_ai"])
@pytest.mark.parametrize("stream", [False, True], ids=["non_stream", "stream"])
def test_control_clean_200_emits_no_recovered_error_header_or_record(
    recovered_rig: _RecoveredRig,
    model: str,
    stream: bool,
) -> None:
    marker: Final = f"h12-control-{model}-{stream}-{uuid.uuid4().hex}"
    response: Final = recovered_rig.proxy.request(
        "POST",
        "/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": marker}],
            "stream": stream,
        },
    )
    assert response.status_code == 200, response.text
    assert "x-litellm-recovered-provider-errors" not in response.headers, dict(response.headers)
    assert f"ok:{marker}" in response.text, response.text
    call_id: Final = response.headers["x-litellm-call-id"]

    attempts: Final = recovered_rig.upstream.requests_for(marker)
    assert len(attempts) == 1, attempts
    probe_event: Final = recovered_rig.probe.wait_for_event(call_id, "async_success")
    assert probe_event["standard_recovered"] in (None, []), probe_event
    assert probe_event["details_recovered"] in (None, []), probe_event
