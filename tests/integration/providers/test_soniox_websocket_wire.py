import asyncio
import hashlib
import json
import os
from collections.abc import Awaitable, Callable
from datetime import datetime
from pathlib import Path
from threading import Event
from time import monotonic
from typing import Final
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
import pytest
from integration._support.client import (
    Gateway,
    delete_key_if_present,
    eventually,
    gateway_from_environment,
    string_value,
)
from integration._support.database import write_rows
from integration._support.openai_wire import chat_reply
from integration._support.process import graceful_stop_seconds, owned_proxy, private_state
from integration._support.redis_process import owned_redis
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue, TypeAdapter
from websockets.asyncio.client import connect
from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosedError, InvalidStatus

MODEL: Final = "soniox/stt-rt-v5"
AUDIO: Final = b"\x00\xfb\x00\xfc"
FINALIZE: Final = '{ "type": "finalize" }'
KEEPALIVE: Final = '{ "type": "keepalive" }'
TRANSCRIPT: Final = '{ "tokens": [{"text": "hello", "is_final": true}], "total_audio_proc_ms": 2500 }'
FINISHED: Final = '{"finished":true,"total_audio_proc_ms":2500}'
PROVIDER_KEY: Final = "<Soniox API key>"
PEER_ADDRESS: Final = TypeAdapter(tuple[str, int])
JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
IDLE_SECONDS: Final = 0.3
TERMINAL_CLOSE_DELAY: Final = 1.0
LOCAL_COST_MAP: Final = Path(__file__).resolve().parents[3] / "litellm" / "model_prices_and_context_window_backup.json"
PROXY_CONFIG: Final = Path(__file__).resolve().parents[1] / "proxy_config.yaml"
CUSTOMER_ORGANIZATIONS: Final = "/management/v1/customer_organizations"
CUSTOMER_TEAMS: Final = "/management/v1/customer_teams"
CUSTOMER_MEMBERS: Final = "/management/v1/customer_members"
pytestmark: Final = pytest.mark.timeout(2 * graceful_stop_seconds() + 120)


@pytest.mark.parametrize(
    ("end_of_stream", "terminal", "close_code", "expected_status", "root_path", "drop_transport"),
    [
        pytest.param("", FINISHED, 1000, "success", "/langfuse", False, id="empty_text_under_root_path"),
        pytest.param(b"", FINISHED, 1000, "success", "", False, id="empty_binary"),
        pytest.param(
            "",
            '{"error_code":503,"error_message":"Service unavailable","total_audio_proc_ms":2500}',
            1000,
            "failure",
            "",
            False,
            id="provider_error_after_audio",
        ),
        pytest.param("", None, 1011, "failure", "", False, id="provider_closes_abnormally"),
        pytest.param("", FINISHED, 1000, "success", "", True, id="transport_drops_after_finished"),
        pytest.param(None, None, 1000, "success", "", False, id="client_disconnect"),
    ],
)
async def test_soniox_relays_native_frames_and_charges_the_virtual_key(
    tmp_path: Path,
    end_of_stream: str | bytes | None,
    terminal: str | None,
    close_code: int,
    expected_status: str,
    root_path: str,
    drop_transport: bool,
) -> None:
    pricing: Final = JSON_OBJECT.validate_json(LOCAL_COST_MAP.read_bytes())[MODEL]
    assert isinstance(pricing, dict)
    rate: Final = pricing["input_cost_per_second"]
    assert isinstance(rate, (float, int)) and rate > 0
    calls: Final = asyncio.Queue[
        tuple[str, str | None, str | None, str | bytes, str | bytes, str | bytes, str | bytes, str | bytes | None]
    ]()
    config: Final = {"model": "stt-rt-v5", "audio_format": "auto", "api_key": "<client value>"}

    async def soniox(upstream: ServerConnection) -> None:
        assert upstream.request is not None
        setup: Final = await upstream.recv()
        audio: Final = await upstream.recv()
        finalize: Final = await upstream.recv()
        await upstream.send(TRANSCRIPT)
        await upstream.send(AUDIO)
        keepalive: Final = await upstream.recv()
        empty: Final = None if end_of_stream is None else await upstream.recv()
        calls.put_nowait(
            (
                upstream.request.path,
                upstream.request.headers.get("Authorization"),
                upstream.request.headers.get("api-key"),
                setup,
                audio,
                finalize,
                keepalive,
                empty,
            )
        )
        if end_of_stream is None:
            await upstream.wait_closed()
        elif terminal is None:
            await upstream.close(code=close_code, reason="Service unavailable")
        else:
            await upstream.send(terminal)
            await asyncio.sleep(TERMINAL_CLOSE_DELAY)
            if drop_transport:
                upstream.transport.abort()

    async with serve(soniox, "127.0.0.1", 0) as peer:
        _, port = PEER_ADDRESS.validate_python(next(iter(peer.sockets)).getsockname())
        provider_env: Final = {
            "SONIOX_API_KEY": PROVIDER_KEY,
            "SONIOX_REALTIME_API_BASE": f"ws://127.0.0.1:{port}/transcribe-websocket",
            "ws_proxy": "http://127.0.0.1:1",
            "no_proxy": "example.invalid",
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            "SERVER_ROOT_PATHS": root_path,
        }
        proxy_config: Final = tmp_path / "proxy.yaml"
        proxy_config.write_text(
            PROXY_CONFIG.read_text().replace(
                "general_settings:\n",
                "general_settings:\n"
                "  pass_through_endpoints:\n"
                "    - path: /soniox\n"
                "      target: http://127.0.0.1:1\n"
                "      auth: false\n",
            )
        )
        with (
            gateway_from_environment() as base,
            owned_proxy(base, tmp_path, provider_env, config=proxy_config) as proxy,
            proxy.scenario() as scenario,
        ):
            scenario.model(name=MODEL, model=MODEL, api_key=None, api_base=None)
            other: Final = scenario.model()
            restricted: Final = scenario.key(models=[other])
            aliased: Final = scenario.key(models=[other], aliases={MODEL: other})
            route_denied: Final = scenario.key(models=[MODEL], metadata={"denied_passthrough_routes": ["/soniox"]})
            customer_id: Final = f"soniox-wire-{uuid4().hex}"
            customer: Final = proxy.request(
                "POST",
                CUSTOMER_ORGANIZATIONS,
                {"customer_org_id": customer_id, "budget": {"allowed_models": [other]}},
            )
            assert customer.status_code == 201, customer.text
            scenario.cleanups.callback(
                proxy.request, "DELETE", f"{CUSTOMER_ORGANIZATIONS}/{customer_id}", params={"cascade": "true"}
            )
            customer_bound: Final = scenario.key(models=[MODEL], metadata={"customer_org_id": customer_id})
            budget_limit: Final = IDLE_SECONDS * rate / 2
            budgets: Final[dict[str, JsonValue]] = (
                {"model_max_budget": {MODEL: {"max_budget": budget_limit, "budget_duration": "1d"}}}
                if expected_status == "failure"
                else {"max_budget": budget_limit}
            )
            key: Final = scenario.key(models=[MODEL], metadata={"tags": ["soniox-wire"]}, **budgets)
            endpoint: Final = f"ws://{urlsplit(str(proxy.client.base_url)).netloc}{root_path}/soniox"
            form_headers: Final = {"Content-Type": "application/x-www-form-urlencoded; charset=utf-8"}
            session_id: Final = f"soniox-wire-{uuid4().hex}"
            headers: Final = {
                "Authorization": f"Bearer {key}",
                "x-litellm-trace-id": session_id,
                **form_headers,
            }

            with pytest.raises(InvalidStatus) as invalid:
                async with connect(endpoint, additional_headers={"Authorization": "Bearer invalid-test-key"}):
                    pytest.fail("An unauthenticated client upgraded the Soniox socket")
            assert invalid.value.response.status_code in (401, 403)

            for denied_key in (restricted, aliased, route_denied, customer_bound):
                with pytest.raises(InvalidStatus) as denied:
                    async with connect(endpoint, additional_headers={"api-key": denied_key, **form_headers}):
                        pytest.fail("A key without Soniox access upgraded the socket")
                assert denied.value.response.status_code == 403

            async with asyncio.timeout(15), connect(endpoint, additional_headers=headers) as client:
                start: Final = monotonic()
                await client.send(json.dumps(config))
                await client.send(AUDIO)
                await client.send(FINALIZE)
                assert await client.recv() == TRANSCRIPT
                assert await client.recv() == AUDIO
                await asyncio.sleep(IDLE_SECONDS)
                await client.send(KEEPALIVE)
                if end_of_stream is None:
                    await client.close()
                else:
                    await client.send(end_of_stream)
                    if terminal is not None:
                        assert await client.recv() == terminal
                    await client.wait_closed()
                assert client.close_code == close_code
            elapsed: Final = monotonic() - start

            path, bearer, api_key, setup, audio, finalize, keepalive, empty = await asyncio.wait_for(
                calls.get(), timeout=5
            )
            assert (path, bearer, api_key) == ("/transcribe-websocket", None, None)
            assert JSON_OBJECT.validate_json(setup) == {**config, "api_key": PROVIDER_KEY}
            assert (audio, finalize, keepalive, empty) == (AUDIO, FINALIZE, KEEPALIVE, end_of_stream)
            key_hash: Final = hashlib.sha256(key.encode()).hexdigest()
            (row,) = eventually(
                lambda: proxy.rows(
                    "SELECT model, custom_llm_provider, spend, request_tags, status, session_id "
                    'FROM "LiteLLM_SpendLogs" WHERE api_key = %s',
                    (key_hash,),
                ),
                bool,
                seconds=70,
            )
            assert (row["model"], row["custom_llm_provider"]) == (MODEL, "soniox")
            assert row["status"] == expected_status, row
            assert row["session_id"] == session_id, row
            spend: Final = row["spend"]
            assert isinstance(spend, (int, float)), row
            assert IDLE_SECONDS * rate <= spend <= (elapsed + 0.5) * rate, row
            if terminal is not None:
                assert spend / rate <= elapsed - TERMINAL_CLOSE_DELAY / 2, row
            tags: Final = row["request_tags"]
            assert isinstance(tags, list) and "soniox-wire" in tags
            eventually(
                lambda: proxy.rows('SELECT spend FROM "LiteLLM_VerificationToken" WHERE token = %s', (key_hash,)),
                lambda rows: bool(rows) and rows[0]["spend"] == pytest.approx(spend),
                seconds=70,
            )
            with pytest.raises(InvalidStatus) as exhausted:
                async with connect(endpoint, additional_headers=headers):
                    pytest.fail("An over-budget key upgraded the socket")
            assert exhausted.value.response.status_code == 403
            assert calls.empty()


async def test_soniox_applies_configured_key_tag_rpm_before_connecting_upstream(tmp_path: Path) -> None:
    accepted: Final = asyncio.Queue[str | bytes]()

    async def soniox(upstream: ServerConnection) -> None:
        accepted.put_nowait(await upstream.recv())
        await upstream.send(FINISHED)

    async with serve(soniox, "127.0.0.1", 0) as peer:
        _, port = PEER_ADDRESS.validate_python(next(iter(peer.sockets)).getsockname())
        provider_env: Final = {
            "SONIOX_API_KEY": PROVIDER_KEY,
            "SONIOX_REALTIME_API_BASE": f"ws://127.0.0.1:{port}/transcribe-websocket",
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        }
        with (
            gateway_from_environment() as base,
            owned_proxy(base, tmp_path, provider_env) as proxy,
            proxy.scenario() as scenario,
        ):
            scenario.model(name=MODEL, model=MODEL, api_key=None, api_base=None)
            key: Final = scenario.key(
                models=[MODEL], metadata={"tags": ["soniox-rpm"], "tag_rpm_limit": {"soniox-rpm": 1}}
            )
            endpoint: Final = f"ws://{urlsplit(str(proxy.client.base_url)).netloc}/soniox"
            headers: Final = {"Authorization": f"Bearer {key}"}
            setup: Final = '{"model":"stt-rt-v5"}'
            async with asyncio.timeout(15):
                async with connect(endpoint, subprotocols=[f"openai-insecure-api-key.{key}"]) as first:
                    await first.send(setup)
                    assert await first.recv() == FINISHED
                with pytest.raises(InvalidStatus) as refused:
                    async with connect(endpoint, additional_headers=headers):
                        pytest.fail("A rate-limited key upgraded the socket")
                assert refused.value.response.status_code == 429
            assert accepted.qsize() == 1

            def chat(request: Request) -> Reply:
                assert request.target == "/v1/chat/completions"
                return chat_reply("chatcmpl-session", "gpt-4o-mini", "hello", stream=False)

            with wire_server(chat) as chat_peer:
                chat_model: Final = scenario.model(api_base=f"{chat_peer.url}/v1")
                await check_shared_session_iterations(proxy, endpoint, chat_model, setup)
            assert accepted.qsize() == 2

            iteration_key: Final = scenario.key(models=[MODEL], metadata={"max_iterations": 1})
            other_iteration_key: Final = scenario.key(models=[MODEL], metadata={"max_iterations": 1})
            iteration_headers: Final = {
                "Authorization": f"Bearer {iteration_key}",
                "x-litellm-trace-id": f"soniox-wire-{uuid4().hex}",
            }
            async with asyncio.timeout(15):
                async with connect(endpoint, additional_headers=iteration_headers) as first_iteration:
                    await first_iteration.send(setup)
                    assert await first_iteration.recv() == FINISHED
                with pytest.raises(InvalidStatus) as exhausted_session:
                    async with connect(endpoint, additional_headers=iteration_headers):
                        pytest.fail("A session past its iteration limit upgraded the socket")
                assert exhausted_session.value.response.status_code == 429
                other_headers: Final = {**iteration_headers, "Authorization": f"Bearer {other_iteration_key}"}
                async with connect(endpoint, additional_headers=other_headers) as other_session:
                    await other_session.send(setup)
                    assert await other_session.recv() == FINISHED
            assert accepted.qsize() == 4

            single_connection_key: Final = scenario.key(models=[MODEL], max_parallel_requests=1)
            single_connection_headers: Final = {"Authorization": f"Bearer {single_connection_key}"}
            async with asyncio.timeout(15), connect(endpoint, additional_headers=single_connection_headers) as waiting:
                with pytest.raises(InvalidStatus) as full:
                    async with connect(endpoint, additional_headers=single_connection_headers):
                        pytest.fail("A second socket opened while the first was waiting for setup")
                assert full.value.response.status_code == 429
                await waiting.send('{"model":"stt-rt-v5","context":{"terms":["example"]}}')
                await waiting.wait_closed()
                assert waiting.close_code == 1008
            assert accepted.qsize() == 4
            async with asyncio.timeout(15), connect(endpoint, additional_headers=single_connection_headers) as capped:
                await capped.send(setup)
                assert await capped.recv() == FINISHED
            assert accepted.qsize() == 5


async def check_shared_session_iterations(proxy: Gateway, endpoint: str, chat_model: str, setup: str) -> None:
    with proxy.scenario() as scenario:
        key: Final = scenario.key(models=[MODEL, chat_model], metadata={"max_iterations": 1})
        http_first: Final = {"Authorization": f"Bearer {key}", "x-litellm-trace-id": uuid4().hex}
        socket_first: Final = {**http_first, "x-litellm-trace-id": uuid4().hex}
        request: Final = {"model": chat_model, "messages": [{"role": "user", "content": "hello"}]}
        async with asyncio.timeout(15), httpx.AsyncClient(base_url=str(proxy.client.base_url)) as client:
            accepted: Final = await client.post("/v1/chat/completions", json=request, headers=http_first)
            assert accepted.status_code == 200, accepted.text
            with pytest.raises(InvalidStatus) as exhausted:
                async with connect(endpoint, additional_headers=http_first):
                    pytest.fail("The trace used its single iteration over HTTP")
            assert exhausted.value.response.status_code == 429

            async with connect(endpoint, additional_headers=socket_first) as socket:
                await socket.send(setup)
                assert await socket.recv() == FINISHED
            refused: Final = await client.post("/v1/chat/completions", json=request, headers=socket_first)
            assert refused.status_code == 429, refused.text


@pytest.mark.parametrize("legacy_key", [False, True], ids=["assigned_key_id", "legacy_key_without_id"])
async def test_soniox_and_http_share_recorded_session_spend(tmp_path: Path, legacy_key: bool) -> None:
    async def soniox(upstream: ServerConnection) -> None:
        await upstream.recv()
        await upstream.recv()
        await upstream.send(FINISHED)

    def chat(request: Request) -> Reply:
        assert request.target == "/v1/chat/completions"
        return chat_reply(f"chatcmpl-{uuid4().hex}", "gpt-4o-mini", "hello", stream=False)

    async with serve(soniox, "127.0.0.1", 0) as peer:
        _, port = PEER_ADDRESS.validate_python(next(iter(peer.sockets)).getsockname())
        provider_env: Final = {
            "SONIOX_API_KEY": PROVIDER_KEY,
            "SONIOX_REALTIME_API_BASE": f"ws://127.0.0.1:{port}/transcribe-websocket",
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        }
        with (
            gateway_from_environment() as base,
            wire_server(chat) as chat_peer,
            owned_proxy(base, tmp_path, provider_env) as proxy,
            proxy.scenario() as scenario,
        ):
            scenario.model(name=MODEL, model=MODEL, api_key=None, api_base=None)
            chat_model: Final = scenario.model(api_base=f"{chat_peer.url}/v1", input_cost_per_token=0.001)
            session_budget: Final = 0.000001
            agent: Final = proxy.post(
                "/v1/agents",
                {
                    "agent_name": f"session-spend-{uuid4().hex}",
                    "litellm_params": {"max_budget_per_session": session_budget},
                },
            )
            agent_id: Final = string_value(agent["agent_id"])
            scenario.cleanups.callback(proxy.request, "DELETE", f"/v1/agents/{agent_id}")
            key: Final = string_value(
                proxy.post("/key/generate", {"models": [MODEL, chat_model], "agent_id": agent_id})["key"]
            )
            scenario.cleanups.callback(delete_key_if_present, proxy, key)
            key_hash: Final = hashlib.sha256(key.encode()).hexdigest()
            if legacy_key:
                write_rows(
                    'UPDATE "LiteLLM_VerificationToken" SET key_id = NULL WHERE token = %s',
                    (key_hash,),
                    database_url=proxy.database_url,
                )
            identity_query: Final = 'SELECT key_id FROM "LiteLLM_VerificationToken" WHERE token = %s'
            original_key_id: Final = proxy.rows(identity_query, (key_hash,))[0]["key_id"]
            assert (original_key_id is None) is legacy_key
            other: Final = scenario.key(models=[MODEL, chat_model], agent_id=agent_id)
            endpoint: Final = f"ws://{urlsplit(str(proxy.client.base_url)).netloc}/soniox"
            first_trace: Final = uuid4().hex
            next_trace: Final = uuid4().hex
            request: Final = {"model": chat_model, "messages": [{"role": "user", "content": "hello"}]}
            http_first: Final = {"Authorization": f"Bearer {key}", "x-litellm-trace-id": first_trace}
            socket_first: Final = {**http_first, "x-litellm-trace-id": next_trace}
            async with httpx.AsyncClient(base_url=str(proxy.client.base_url)) as client:
                accepted: Final = await client.post("/v1/chat/completions", json=request, headers=http_first)
                assert accepted.status_code == 200, accepted.text
                await wait_for_recorded_session_spend(proxy, first_trace, session_budget)
                with pytest.raises(InvalidStatus) as exhausted:
                    async with connect(endpoint, additional_headers=http_first):
                        pytest.fail("The HTTP charge should cover the session budget")
                assert exhausted.value.response.status_code == 429

                async with connect(endpoint, additional_headers=socket_first) as socket:
                    await socket.send('{"model":"stt-rt-v5"}')
                    await asyncio.sleep(IDLE_SECONDS)
                    await socket.send(KEEPALIVE)
                    assert await socket.recv() == FINISHED
                await wait_for_recorded_session_spend(proxy, next_trace, session_budget)
                refused: Final = await client.post("/v1/chat/completions", json=request, headers=socket_first)
                assert refused.status_code == 429, refused.text
                other_headers: Final = {**socket_first, "Authorization": f"Bearer {other}"}
                independent: Final = await client.post("/v1/chat/completions", json=request, headers=other_headers)
                assert independent.status_code == 200, independent.text
                rotated: Final = string_value(proxy.post("/key/regenerate", {"key": key, "grace_period": "0s"})["key"])
                scenario.cleanups.callback(scenario.delete_key, rotated)
                rotated_key_id: Final = proxy.rows(identity_query, (hashlib.sha256(rotated.encode()).hexdigest(),))[0][
                    "key_id"
                ]
                assert isinstance(rotated_key_id, str)
                assert original_key_id in (None, rotated_key_id)
                rotated_headers: Final = {**socket_first, "Authorization": f"Bearer {rotated}"}
                after_rotation: Final = await client.post("/v1/chat/completions", json=request, headers=rotated_headers)
                assert after_rotation.status_code == 429, after_rotation.text


async def wait_for_recorded_session_spend(proxy: Gateway, trace: str, budget: float) -> None:
    def spent() -> bool:
        rows: Final = proxy.rows('SELECT spend FROM "LiteLLM_SpendLogs" WHERE session_id = %s', (trace,))
        return any(isinstance(row["spend"], (int, float)) and row["spend"] >= budget for row in rows)

    assert await asyncio.to_thread(eventually, spent, bool, seconds=70)


async def test_soniox_rejects_a_router_provider_budget_it_cannot_account_for(tmp_path: Path) -> None:
    proxy_config: Final = tmp_path / "proxy.yaml"
    proxy_config.write_text(
        PROXY_CONFIG.read_text().replace(
            "router_settings:\n",
            "router_settings:\n  provider_budget_config:\n    soniox:\n      max_budget: 1.0\n      budget_duration: 1d\n",
        )
    )
    provider_env: Final = {
        "SONIOX_API_KEY": PROVIDER_KEY,
        "SONIOX_REALTIME_API_BASE": "ws://127.0.0.1:9/transcribe-websocket",
    }
    with (
        gateway_from_environment() as base,
        owned_proxy(base, tmp_path, provider_env, config=proxy_config) as proxy,
        proxy.scenario() as scenario,
    ):
        scenario.model(name=MODEL, model=MODEL)
        key: Final = scenario.key(models=[MODEL])
        endpoint: Final = f"ws://{urlsplit(str(proxy.client.base_url)).netloc}/soniox"
        with pytest.raises(InvalidStatus) as refused:
            async with connect(endpoint, additional_headers={"Authorization": f"Bearer {key}"}):
                pytest.fail("Soniox upgraded a socket with an untracked provider budget")
        assert refused.value.response.status_code == 403


async def test_soniox_legacy_global_limit_counts_each_admitted_socket_once(tmp_path: Path) -> None:
    async def soniox(upstream: ServerConnection) -> None:
        setup: Final = await upstream.recv()
        assert isinstance(setup, str)
        if JSON_OBJECT.validate_json(setup).get("client_reference_id") in ("frame-limit", "key-expiry"):
            await upstream.send(TRANSCRIPT)
            async for _ in upstream:
                await upstream.send("Unexpected oversized frame")
            return
        await upstream.send(FINISHED)

    proxy_config: Final = tmp_path / "proxy.yaml"
    proxy_config.write_text(
        PROXY_CONFIG.read_text().replace(
            "general_settings:\n",
            "general_settings:\n  global_max_parallel_requests: 1\n  max_request_size_mb: 1\n",
        )
    )
    async with serve(soniox, "127.0.0.1", 0, max_size=2 * 1024 * 1024) as peer:
        _, port = PEER_ADDRESS.validate_python(next(iter(peer.sockets)).getsockname())
        provider_env: Final = {
            "SONIOX_API_KEY": PROVIDER_KEY,
            "SONIOX_REALTIME_API_BASE": f"ws://127.0.0.1:{port}/transcribe-websocket",
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            "LEGACY_MULTI_INSTANCE_RATE_LIMITING": "true",
        }
        with (
            gateway_from_environment() as base,
            owned_proxy(base, tmp_path, provider_env, config=proxy_config) as proxy,
            proxy.scenario() as scenario,
        ):
            endpoint: Final = f"ws://{urlsplit(str(proxy.client.base_url)).netloc}/soniox"
            blocked_model_id: Final = uuid4().hex
            proxy.post(
                "/model/new",
                {
                    "model_name": MODEL,
                    "litellm_params": {"model": MODEL},
                    "model_info": {"id": blocked_model_id},
                    "blocked": True,
                },
            )
            scenario.cleanups.callback(scenario.delete_model, blocked_model_id)
            first_key: Final = scenario.key(models=[MODEL])
            second_key: Final = scenario.key(models=[MODEL])
            first_headers: Final = {"Authorization": f"Bearer {first_key}"}
            second_headers: Final = {"Authorization": f"Bearer {second_key}"}
            with pytest.raises(InvalidStatus) as blocked:
                async with connect(endpoint, additional_headers=first_headers):
                    pytest.fail("A blocked Soniox deployment accepted a new socket")
            assert blocked.value.response.status_code == 403
            owner: Final = scenario.team(models=[MODEL], require_trace_id=True)
            team_model_id: Final = uuid4().hex
            proxy.post(
                "/model/new",
                {
                    "model_name": MODEL,
                    "litellm_params": {"model": MODEL},
                    "model_info": {"id": team_model_id, "team_id": owner},
                },
            )
            team_key: Final = scenario.key(models=[MODEL], team_id=owner)
            with pytest.raises(InvalidStatus) as team_only:
                async with connect(
                    endpoint, additional_headers={"Authorization": f"Bearer {team_key}", "x-litellm-trace-id": "wire"}
                ):
                    pytest.fail("A team deployment enabled the proxy-wide Soniox credential")
            assert team_only.value.response.status_code == 403
            window_model_id: Final = uuid4().hex
            proxy.post(
                "/model/new",
                {
                    "model_name": MODEL,
                    "litellm_params": {"model": MODEL},
                    "model_info": {
                        "id": window_model_id,
                        "access_windows": [
                            {"start": "00:00", "end": "12:00", "timezone": "UTC", "team_ids": [owner]},
                            {"start": "12:00", "end": "00:00", "timezone": "UTC", "team_ids": [owner]},
                        ],
                    },
                },
            )
            with pytest.raises(InvalidStatus) as reserved:
                async with connect(endpoint, additional_headers=first_headers):
                    pytest.fail("A key outside the reserving team opened a Soniox socket")
            assert reserved.value.response.status_code == 403
            scenario.model(
                name=MODEL,
                model_info={
                    "access_groups": ["soniox-native"],
                    "enforce_supported_endpoints": True,
                    "supported_endpoints": ["/soniox"],
                },
                model=MODEL,
                api_base=provider_env["SONIOX_REALTIME_API_BASE"],
                api_key="oidc/env/SONIOX_API_KEY",
                region_name="us",
            )
            scenario.model(
                name=MODEL,
                model_info={"access_groups": ["soniox-other-backend"]},
                model="openai/gpt-4o-mini",
            )
            other_backend_key: Final = scenario.key(models=["soniox-other-backend"])
            soniox_group_key: Final = scenario.key(models=["soniox-native"])
            with pytest.raises(InvalidStatus) as wrong_group:
                async with connect(endpoint, additional_headers={"Authorization": f"Bearer {other_backend_key}"}):
                    pytest.fail("A key granted only the other backend's access group opened a Soniox socket")
            assert wrong_group.value.response.status_code == 403
            tag_routed_key: Final = scenario.key(
                models=[MODEL], metadata={"tags": ["&region:eu"]}, router_settings={"enable_tag_filtering": True}
            )
            with pytest.raises(InvalidStatus) as tag_routed:
                async with connect(endpoint, additional_headers={"Authorization": f"Bearer {tag_routed_key}"}):
                    pytest.fail("A key with router tag filtering upgraded the fixed Soniox route")
            assert tag_routed.value.response.status_code == 403
            eu_customer: Final = uuid4().hex
            us_customer: Final = uuid4().hex
            for customer, region in ((eu_customer, "eu"), (us_customer, "us")):
                proxy.post("/customer/new", {"user_id": customer, "allowed_model_region": region})
                scenario.cleanups.callback(proxy.post, "/customer/delete", {"user_ids": [customer]})
            with pytest.raises(InvalidStatus) as wrong_region:
                async with connect(
                    endpoint, additional_headers={**first_headers, "x-litellm-end-user-id": eu_customer}
                ):
                    pytest.fail("An EU-restricted end user upgraded a socket to a US deployment")
            assert wrong_region.value.response.status_code == 403
            for overrides, info in (
                ({"api_base": f"ws://127.0.0.1:{port}/regional-transcription"}, {}),
                ({"api_key": "<deployment credential>"}, {}),
                ({"api_key": "oidc/env/MISSING_SONIOX_CREDENTIAL"}, {}),
                ({"max_budget": 1.0, "budget_duration": "1d"}, {}),
                ({"max_parallel_requests": 1}, {}),
                ({"max_parallel_requests": 0}, {}),
                ({"rpd": 1}, {}),
                ({"tpd": 1000}, {}),
                ({}, {"rpm": 1}),
                ({"itpm": 1000}, {}),
                ({}, {"otpm": 1000}),
            ):
                conflicting_id = uuid4().hex
                proxy.post(
                    "/model/new",
                    {
                        "model_name": MODEL,
                        "litellm_params": {"model": MODEL, **overrides},
                        "model_info": {"id": conflicting_id, **info},
                    },
                )
                try:
                    with pytest.raises(InvalidStatus) as conflicting_upstream:
                        async with connect(endpoint, additional_headers=first_headers):
                            pytest.fail(f"Soniox accepted a deployment with unsupported settings {overrides}, {info}")
                    assert conflicting_upstream.value.response.status_code == 403
                finally:
                    scenario.delete_model(conflicting_id)
            endpoint_restricted: Final = uuid4().hex
            proxy.post(
                "/model/new",
                {
                    "model_name": MODEL,
                    "litellm_params": {
                        "model": MODEL,
                        "api_base": provider_env["SONIOX_REALTIME_API_BASE"],
                        "api_key": "oidc/env/SONIOX_API_KEY",
                    },
                    "model_info": {
                        "id": endpoint_restricted,
                        "access_groups": ["soniox-http-only"],
                        "enforce_supported_endpoints": True,
                        "supported_endpoints": ["/v1/audio/transcriptions"],
                    },
                },
            )
            endpoint_key: Final = scenario.key(models=["soniox-http-only"])
            try:
                with pytest.raises(InvalidStatus) as wrong_endpoint:
                    async with connect(endpoint, additional_headers={"Authorization": f"Bearer {endpoint_key}"}):
                        pytest.fail("A deployment for HTTP transcriptions admitted a native Soniox socket")
                assert wrong_endpoint.value.response.status_code == 403
            finally:
                scenario.delete_model(endpoint_restricted)
            with pytest.raises(InvalidStatus) as missing_trace:
                async with connect(endpoint, additional_headers={"Authorization": f"Bearer {team_key}"}):
                    pytest.fail("A key for a team that requires trace IDs upgraded without a trace")
            assert missing_trace.value.response.status_code == 403
            oversized: Final = json.dumps(
                {"model": "stt-rt-v5", "client_reference_id": "é" * 600_000}, ensure_ascii=False
            )
            async with asyncio.timeout(20):
                for setup, close_code in (("invalid", 1008), (oversized, 1009), ('{"model":"stt-rt-v5"}', 1000)):
                    async with connect(endpoint, additional_headers=first_headers) as waiting:
                        with pytest.raises(InvalidStatus) as refused:
                            async with connect(endpoint, additional_headers=second_headers):
                                pytest.fail("A second key upgraded at the global limit")
                        assert refused.value.response.status_code == 429
                        await waiting.send(setup)
                        if close_code == 1000:
                            assert await waiting.recv() == FINISHED
                        await waiting.wait_closed()
                        assert waiting.close_code == close_code
                for frame in ("é" * 600_000, b"\x00" * (1024 * 1024 + 1)):
                    async with connect(endpoint, additional_headers=first_headers) as active:
                        await active.send('{"model":"stt-rt-v5","client_reference_id":"frame-limit"}')
                        assert await active.recv() == TRANSCRIPT
                        await active.send(frame)
                        with pytest.raises(ConnectionClosedError):
                            await active.recv()
                        assert active.close_code == 1009
                expiring_key: Final = scenario.key(models=[MODEL], duration="3s")
                async with connect(
                    endpoint, additional_headers={"Authorization": f"Bearer {expiring_key}"}
                ) as expiring:
                    await asyncio.sleep(3)
                    await expiring.send('{"model":"stt-rt-v5"}')
                    await expiring.wait_closed()
                    assert (expiring.close_code, expiring.close_reason) == (
                        1008,
                        "Virtual key expired before Soniox setup",
                    )
                active_key: Final = scenario.key(models=[MODEL], duration="3s")
                async with connect(
                    endpoint, additional_headers={"Authorization": f"Bearer {active_key}"}
                ) as active:
                    await active.send('{"model":"stt-rt-v5","client_reference_id":"key-expiry"}')
                    assert await active.recv() == TRANSCRIPT
                    await asyncio.wait_for(active.wait_closed(), timeout=5)
                    assert (active.close_code, active.close_reason) == (1000, "Maximum session duration reached")
                async with connect(
                    endpoint,
                    additional_headers={
                        "Authorization": f"Bearer {soniox_group_key}",
                        "x-litellm-end-user-id": us_customer,
                    },
                ) as recovered:
                    await recovered.send('{"model":"stt-rt-v5"}')
                    assert await recovered.recv() == FINISHED

            organization: Final = uuid4().hex
            first_team: Final = uuid4().hex
            team: Final = uuid4().hex
            member: Final = uuid4().hex
            for collection, data, identifier in (
                (
                    CUSTOMER_ORGANIZATIONS,
                    {
                        "customer_org_id": organization,
                        "default_budgets": [{"name": "member-default", "max_budget": 1}],
                        "default_budget_template": "member-default",
                    },
                    organization,
                ),
                (CUSTOMER_TEAMS, {"customer_team_id": first_team, "parent_org_id": organization}, first_team),
                (CUSTOMER_TEAMS, {"customer_team_id": team, "parent_org_id": organization}, team),
                (CUSTOMER_MEMBERS, {"customer_member_id": member, "parent_team_ids": [first_team, team]}, member),
            ):
                response = proxy.request("POST", collection, data)
                assert response.status_code == 201, response.text
                scenario.cleanups.callback(proxy.request, "DELETE", f"{collection}/{identifier}")
            bound_key: Final = scenario.key(
                models=[MODEL],
                metadata={"customer_org_id": organization, "customer_member_id": member},
            )
            bound_headers: Final = {"Authorization": f"Bearer {bound_key}"}
            with pytest.raises(InvalidStatus) as conflicting:
                async with connect(
                    endpoint, additional_headers={**bound_headers, "x-litellm-customer-member-id": uuid4().hex}
                ):
                    pytest.fail("A conflicting customer member upgraded the Soniox socket")
            assert conflicting.value.response.status_code == 403
            with pytest.raises(InvalidStatus) as unrelated_team:
                async with connect(
                    endpoint, additional_headers={**bound_headers, "x-litellm-customer-team-id": uuid4().hex}
                ):
                    pytest.fail("A team outside the member's memberships upgraded the Soniox socket")
            assert unrelated_team.value.response.status_code == 403

            async with connect(
                endpoint, additional_headers={**bound_headers, "x-litellm-customer-team-id": team}
            ) as admitted:
                await admitted.send('{"model":"stt-rt-v5"}')
                assert await admitted.recv() == FINISHED
            key_hash: Final = hashlib.sha256(bound_key.encode()).hexdigest()
            (row,) = eventually(
                lambda: proxy.rows(
                    "SELECT metadata->>'user_api_key_customer_org_id' AS org, "
                    "metadata->>'user_api_key_customer_team_id' AS team, "
                    "metadata->>'user_api_key_customer_member_id' AS member "
                    'FROM "LiteLLM_SpendLogs" WHERE api_key = %s AND model = %s AND status = %s',
                    (key_hash, MODEL, "success"),
                ),
                bool,
                seconds=70,
            )
            assert (row["org"], row["team"], row["member"]) == (organization, team, member)

            scenario.delete_model(team_model_id)
            scenario.delete_model(window_model_id)
            async with connect(
                endpoint, additional_headers={"Authorization": f"Bearer {team_key}", "x-litellm-trace-id": "wire"}
            ) as traced:
                await traced.send('{"model":"stt-rt-v5"}')
                assert await traced.recv() == FINISHED


async def test_legacy_deepgram_socket_shares_the_key_parallel_limit_with_http(tmp_path: Path) -> None:
    metadata: Final = '{"type":"Metadata","duration":0}'

    async def deepgram(upstream: ServerConnection) -> None:
        await upstream.send(metadata)
        await upstream.wait_closed()

    def chat(request: Request) -> Reply:
        assert request.target == "/v1/chat/completions"
        return chat_reply("chatcmpl-legacy-cap", "gpt-4o-mini", "hello", stream=False)

    async with serve(deepgram, "127.0.0.1", 0) as peer:
        _, port = PEER_ADDRESS.validate_python(next(iter(peer.sockets)).getsockname())
        with gateway_from_environment() as base, wire_server(chat) as chat_peer:
            overrides: Final = {
                "DEEPGRAM_API_KEY": "local-wire-fixture",
                "DEEPGRAM_API_BASE": f"http://127.0.0.1:{port}/v1",
                "LEGACY_MULTI_INSTANCE_RATE_LIMITING": "true",
                "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            }
            with owned_proxy(base, tmp_path, overrides) as proxy, proxy.scenario() as scenario:
                model: Final = scenario.model(api_base=f"{chat_peer.url}/v1")
                headers: Final = {"Authorization": f"Bearer {scenario.key(max_parallel_requests=1)}"}
                endpoint: Final = f"ws://{urlsplit(str(proxy.client.base_url)).netloc}/deepgram/v1/listen"
                request: Final = {"model": model, "messages": [{"role": "user", "content": "hello"}]}
                async with httpx.AsyncClient(base_url=str(proxy.client.base_url), headers=headers) as client:
                    async with connect(endpoint, additional_headers=headers) as socket:
                        assert await socket.recv() == metadata
                        refused: Final = await client.post("/v1/chat/completions", json=request)
                        assert refused.status_code == 429, refused.text
                    async with asyncio.timeout(10):
                        while True:
                            recovered = await client.post("/v1/chat/completions", json=request)
                            if recovered.status_code != 429:
                                break
                            await asyncio.sleep(0.05)
                    assert recovered.status_code == 200, recovered.text


def test_legacy_capped_http_still_serves_when_redis_times_out(gateway: Gateway, tmp_path: Path) -> None:
    def chat(request: Request) -> Reply:
        assert request.target == "/v1/chat/completions"
        return chat_reply("chatcmpl-redis-timeout", "gpt-4o-mini", "hello", stream=False)

    with (
        private_state(tmp_path, os.environ) as isolated,
        owned_redis(tmp_path) as redis,
        wire_server(chat) as peer,
    ):
        overrides: Final = {
            **isolated.environment,
            "REDIS_HOST": redis.host,
            "REDIS_PORT": str(redis.port),
            "REDIS_SOCKET_TIMEOUT": "0.1",
            "LEGACY_MULTI_INSTANCE_RATE_LIMITING": "true",
        }
        with owned_proxy(gateway, tmp_path, overrides) as proxy, proxy.scenario() as scenario:
            model: Final = scenario.model(api_base=f"{peer.url}/v1")
            key: Final = scenario.key(models=[model], max_parallel_requests=1)
            request: Final = {"model": model, "messages": [{"role": "user", "content": "hello"}]}
            with redis.paused():
                during_timeout: Final = proxy.client.post(
                    "/v1/chat/completions",
                    json=request,
                    headers={"Authorization": f"Bearer {key}"},
                    timeout=45,
                )
            assert during_timeout.status_code == 200, during_timeout.text


async def test_soniox_legacy_key_slot_counts_on_another_worker_after_minute_rollover(tmp_path: Path) -> None:
    async def soniox(upstream: ServerConnection) -> None:
        await upstream.recv()
        await upstream.send(TRANSCRIPT)
        await upstream.wait_closed()

    chat_model: Final = "legacy-cap-chat"
    chat_started: Final = Event()
    finish_chat: Final = Event()

    def chat(request: Request) -> Reply:
        assert request.target.endswith("/chat/completions")
        chat_started.set()
        assert finish_chat.wait(timeout=12), "Timed out holding the upstream chat request"
        return chat_reply("chatcmpl-legacy-cap", "gpt-4o-mini", "hello", stream=False)

    with wire_server(chat) as chat_peer:
        config: Final = tmp_path / "soniox-shared.yaml"
        config.write_text(
            PROXY_CONFIG.read_text().replace(
                "model_list:\n",
                f"model_list:\n  - model_name: {MODEL}\n    litellm_params:\n      model: {MODEL}\n"
                f"  - model_name: {chat_model}\n    litellm_params:\n      model: openai/gpt-4o-mini\n"
                f"      api_base: {chat_peer.url}/v1\n      api_key: scripted-chat\n",
                1,
            )
        )
        await _verify_soniox_legacy_shared_slot(tmp_path, config, soniox, chat_model, chat_started, finish_chat)


async def _verify_soniox_legacy_shared_slot(
    tmp_path: Path,
    config: Path,
    soniox: Callable[[ServerConnection], Awaitable[None]],
    chat_model: str,
    chat_started: Event,
    finish_chat: Event,
) -> None:
    async with serve(soniox, "127.0.0.1", 0) as peer:
        _, port = PEER_ADDRESS.validate_python(next(iter(peer.sockets)).getsockname())
        with gateway_from_environment() as base, private_state(tmp_path, os.environ) as shared:
            overrides: Final = {
                **shared.environment,
                "SONIOX_API_KEY": PROVIDER_KEY,
                "SONIOX_REALTIME_API_BASE": f"ws://127.0.0.1:{port}/transcribe-websocket",
                "LEGACY_MULTI_INSTANCE_RATE_LIMITING": "true",
                "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            }
            (tmp_path / "first").mkdir()
            (tmp_path / "second").mkdir()
            with (
                owned_proxy(base, tmp_path / "first", overrides, config=config) as first,
                owned_proxy(base, tmp_path / "second", overrides, config=config) as second,
                first.scenario() as scenario,
            ):
                key: Final = scenario.key(models=[MODEL, chat_model], max_parallel_requests=1)
                headers: Final = {"Authorization": f"Bearer {key}"}
                first_endpoint: Final = f"ws://{urlsplit(str(first.client.base_url)).netloc}/soniox"
                second_endpoint: Final = f"ws://{urlsplit(str(second.client.base_url)).netloc}/soniox"
                chat_body: Final = {"model": chat_model, "messages": [{"role": "user", "content": "hello"}]}
                async with (
                    httpx.AsyncClient(base_url=str(first.client.base_url), headers=headers) as chat_client,
                    connect(second_endpoint, additional_headers=headers) as initial,
                ):
                    await initial.send('{"model":"stt-rt-v5"}')
                    assert await initial.recv() == TRANSCRIPT
                    refused_chat: Final = await chat_client.post("/v1/chat/completions", json=chat_body)
                    assert refused_chat.status_code == 429, refused_chat.text

                async with httpx.AsyncClient(
                    base_url=str(first.client.base_url), headers=headers, timeout=15
                ) as chat_client:
                    async with asyncio.timeout(10):
                        while True:
                            pending_chat = asyncio.create_task(chat_client.post("/v1/chat/completions", json=chat_body))
                            while not (pending_chat.done() or chat_started.is_set()):
                                await asyncio.sleep(0.05)
                            if chat_started.is_set():
                                break
                            rejected: Final = pending_chat.result()
                            assert rejected.status_code == 429, rejected.text
                    try:
                        with pytest.raises(InvalidStatus) as refused_socket:
                            async with connect(second_endpoint, additional_headers=headers):
                                pytest.fail("Soniox upgraded while a chat request held the key's only slot")
                        assert refused_socket.value.response.status_code == 429
                        async with httpx.AsyncClient(
                            base_url=str(second.client.base_url), headers=headers
                        ) as contender:
                            refused_http: Final = await contender.post("/v1/chat/completions", json=chat_body)
                            assert refused_http.status_code == 429, refused_http.text
                    finally:
                        finish_chat.set()
                        success: Final = await pending_chat
                    assert success.status_code == 200, success.text
                async with asyncio.timeout(10):
                    while True:
                        try:
                            active = await connect(first_endpoint, additional_headers=headers)
                            break
                        except InvalidStatus as draining:
                            if draining.response.status_code != 429:
                                raise
                            await asyncio.sleep(0.05)
                try:
                    await active.send('{"model":"stt-rt-v5"}')
                    assert await active.recv() == TRANSCRIPT
                    admitted: Final = datetime.now()
                    await asyncio.sleep(61 - admitted.second - admitted.microsecond / 1_000_000)
                    with pytest.raises(InvalidStatus) as refused:
                        async with connect(second_endpoint, additional_headers=headers):
                            pytest.fail("A second proxy admitted the same key while its first socket was open")
                    assert refused.value.response.status_code == 429
                finally:
                    await active.close()
                async with asyncio.timeout(10):
                    while True:
                        try:
                            async with connect(second_endpoint, additional_headers=headers) as recovered:
                                await recovered.send('{"model":"stt-rt-v5"}')
                                assert await recovered.recv() == TRANSCRIPT
                                break
                        except InvalidStatus as draining:
                            if draining.response.status_code != 429:
                                raise
                            await asyncio.sleep(0.05)
