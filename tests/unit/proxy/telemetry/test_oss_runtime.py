import asyncio
import json
from typing import Final

import httpx
import pytest

from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy.telemetry.oss_runtime import (
    GatewayFeatureSnapshot,
    OssTelemetryRuntime,
    OssUsageCallback,
    collect_gateway_feature_snapshot,
)


def _capturing_client(captured: list[dict[str, object]]) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(202, json={"accepted": True})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_collect_gateway_feature_snapshot_sanitizes_custom_models_and_guardrails() -> None:
    snapshot = collect_gateway_feature_snapshot(
        has_db=True,
        general_settings={"store_model_in_db": True, "master_key": "placeholder-not-a-secret"},
        router_settings={"routing_strategy": "latency-based-routing", "redis_host": "localhost"},
        litellm_settings={"cache_params": {"type": "redis"}},
        model_list=[
            {"litellm_params": {"model": "gpt-4o"}},
            {"litellm_params": {"model": "openai/gpt-4o"}},
            {"litellm_params": {"model": "openai/my-private-ft-model"}},
            {"litellm_params": {"model": "acme-internal/gpt-4o"}},
        ],
        known_models={"gpt-4o": {}},
        callbacks=[
            "otel_v2",
            "my_custom_callback",
            OssUsageCallback(on_model_usage=lambda _p, _m: None, on_cache_hit=lambda: None),
        ],
        guardrail_names=["presidio", "my_secret_guardrail"],
        mcp_transports=["http", "sse"],
        has_a2a_agents=True,
        env={"LITELLM_RUST_FIRST": "true"},
    )
    props: Final = snapshot.to_properties()
    assert props["has_db"] is True
    assert props["has_redis"] is True
    assert props["rust_router_enabled"] is True
    assert props["has_virtual_keys"] is True
    assert props["has_teams"] is False
    assert props["has_budgets"] is False
    assert props["routing_strategy"] == "latency-based-routing"
    assert props["cache_backend"] == "redis"
    assert props["configured_providers"] == ["custom", "openai"]
    assert props["configured_models"] == ["custom", "gpt-4o", "openai/gpt-4o"]
    assert props["guardrail_types"] == ["custom", "presidio"]
    assert props["callback_types"] == ["custom", "otel_v2"]
    assert props["mcp_server_count"] == 2
    assert props["mcp_transports"] == ["http", "sse"]
    assert props["has_a2a_agents"] is True


@pytest.mark.asyncio
async def test_oss_runtime_never_sends_when_enterprise_is_enabled() -> None:
    captured: list[dict[str, object]] = []
    client = _capturing_client(captured)
    runtime = OssTelemetryRuntime()
    try:
        await runtime.start(
            litellm_version="1.115.0",
            is_enterprise=lambda: True,
            db=lambda: None,
            snapshot_provider=GatewayFeatureSnapshot,
            http_client=lambda: client,
            env={
                "LITELLM_TELEMETRY": "true",
                "LITELLM_OSS_TELEMETRY_ENDPOINT": "https://events.example.com/v1/events",
            },
            interval_seconds=3600.0,
        )
        runtime.record_request("/chat/completions", handled_by_rust=False)
        await runtime.stop()
    finally:
        await client.aclose()

    assert runtime.active is False
    assert captured == []


@pytest.mark.asyncio
async def test_oss_runtime_defaults_off_when_consent_is_unset() -> None:
    captured: list[dict[str, object]] = []
    client = _capturing_client(captured)
    runtime = OssTelemetryRuntime()
    try:
        await runtime.start(
            litellm_version="1.115.0",
            is_enterprise=lambda: False,
            db=lambda: None,
            snapshot_provider=GatewayFeatureSnapshot,
            http_client=lambda: client,
            env={"LITELLM_OSS_TELEMETRY_ENDPOINT": "https://events.example.com/v1/events"},
            interval_seconds=3600.0,
        )
        runtime.record_request("/chat/completions", handled_by_rust=False)
        await runtime.stop()
    finally:
        await client.aclose()

    assert runtime.active is False
    assert captured == []


class _FakeConfigDatabase:
    def __init__(self) -> None:
        self.rows: dict[str, object] = {}

    async def execute_raw(self, query: str, *args: object) -> int:
        param_name = str(args[0])
        if "ON CONFLICT (param_name) DO NOTHING" in query:
            self.rows.setdefault(param_name, args[1])
            return 1
        self.rows[param_name] = json.loads(str(args[1]))
        return 1

    async def query_raw(self, query: str, *args: object) -> list[dict[str, object]]:
        param_name = str(args[0])
        if param_name not in self.rows:
            return []
        if "AS value" in query:
            return [{"value": str(self.rows[param_name])}]
        return [{"param_value": self.rows[param_name]}]


@pytest.mark.asyncio
async def test_oss_runtime_login_consent_prompt_and_live_toggle() -> None:
    captured: Final[list[dict[str, object]]] = []
    client: Final = _capturing_client(captured)
    db: Final = _FakeConfigDatabase()
    runtime: Final = OssTelemetryRuntime()
    try:
        await runtime.start(
            litellm_version="1.115.0",
            is_enterprise=lambda: False,
            db=lambda: db,
            snapshot_provider=GatewayFeatureSnapshot,
            http_client=lambda: client,
            env={"LITELLM_OSS_TELEMETRY_ENDPOINT": "https://events.example.com/v1/events"},
            interval_seconds=3600.0,
        )
        assert runtime.active is False
        assert await runtime.should_prompt_login_consent() is True
        assert await runtime.consent_status() == (False, None, False)

        # Persisting opt-in starts runtime live and permanently suppresses login prompt
        assert await runtime.set_consent(True) is True
        assert runtime.active is True
        assert await runtime.should_prompt_login_consent() is False
        assert await runtime.consent_status() == (True, True, False)
        assert len(captured) == 1
        assert captured[0]["event"] == "deployment_heartbeat"

        # Persisting opt-out stops runtime live and keeps login prompt suppressed
        assert await runtime.set_consent(False) is False
        assert runtime.active is False
        assert await runtime.should_prompt_login_consent() is False
        assert await runtime.consent_status() == (False, False, False)

        # Another worker flipping DB consent to False deactivates this worker on next heartbeat
        assert await runtime.set_consent(True) is True
        count_before = len(captured)
        db.rows["oss_telemetry_consent"] = {"enabled": False}
        await runtime.send_heartbeat()
        assert runtime.active is False
        assert len(captured) == count_before
    finally:
        await runtime.stop()
        await client.aclose()


@pytest.mark.asyncio
async def test_oss_runtime_prompt_hidden_when_enterprise_or_env_locked() -> None:
    db: Final = _FakeConfigDatabase()
    ent_runtime: Final = OssTelemetryRuntime()
    await ent_runtime.start(
        litellm_version="1.115.0",
        is_enterprise=lambda: True,
        db=lambda: db,
        snapshot_provider=GatewayFeatureSnapshot,
        env={},
        interval_seconds=3600.0,
    )
    assert await ent_runtime.should_prompt_login_consent() is False
    assert await ent_runtime.consent_status() == (False, None, True)

    dnt_runtime: Final = OssTelemetryRuntime()
    await dnt_runtime.start(
        litellm_version="1.115.0",
        is_enterprise=lambda: False,
        db=lambda: db,
        snapshot_provider=GatewayFeatureSnapshot,
        env={"DO_NOT_TRACK": "1"},
        interval_seconds=3600.0,
    )
    assert await dnt_runtime.should_prompt_login_consent() is False
    assert await dnt_runtime.consent_status() == (False, None, True)


@pytest.mark.asyncio
async def test_oss_runtime_sends_heartbeat_and_first_request_milestone_once() -> None:
    captured: list[dict[str, object]] = []
    client = _capturing_client(captured)
    runtime = OssTelemetryRuntime()
    try:
        await runtime.start(
            litellm_version="1.115.0",
            is_enterprise=lambda: False,
            db=lambda: None,
            snapshot_provider=lambda: GatewayFeatureSnapshot(has_db=False, rust_router_enabled=True),
            http_client=lambda: client,
            env={
                "LITELLM_TELEMETRY": "true",
                "LITELLM_OSS_TELEMETRY_ENDPOINT": "https://events.example.com/v1/events",
            },
            interval_seconds=3600.0,
        )
        runtime.record_request("/chat/completions", handled_by_rust=True)
        runtime.record_request("/v1/responses", handled_by_rust=False)
        await asyncio.sleep(0)
        await runtime.send_heartbeat()
        await runtime.stop()
    finally:
        await client.aclose()

    events = [item["event"] for item in captured]
    assert events == ["deployment_heartbeat", "feature_milestone", "deployment_heartbeat"]
    assert captured[1]["properties"] == {"milestone": "first_request_served"}

    second_heartbeat = captured[2]["properties"]
    assert isinstance(second_heartbeat, dict)
    assert second_heartbeat["volume_bucket"] == "1-100"
    assert second_heartbeat["endpoint_volume_buckets"] == {
        "/chat/completions": "1-100",
        "/v1/responses": "1-100",
    }
    assert isinstance(second_heartbeat["window_seconds"], int)
    assert second_heartbeat["rust_router_enabled"] is True
    used = second_heartbeat["used_in_last_24h"]
    assert isinstance(used, dict)
    assert used["requests"] is True
    assert used["rust"] is True
    assert used["endpoints"] == ["/chat/completions", "/v1/responses"]


@pytest.mark.asyncio
async def test_oss_runtime_usage_callback_records_provider_model_and_cache() -> None:
    captured: Final[list[dict[str, object]]] = []
    registered: Final[list[CustomLogger]] = []
    client: Final = _capturing_client(captured)
    runtime: Final = OssTelemetryRuntime()
    try:
        await runtime.start(
            litellm_version="1.115.0",
            is_enterprise=lambda: False,
            db=lambda: None,
            snapshot_provider=lambda: GatewayFeatureSnapshot(callback_types=("otel_v2",)),
            http_client=lambda: client,
            env={
                "LITELLM_TELEMETRY": "true",
                "LITELLM_OSS_TELEMETRY_ENDPOINT": "https://events.example.com/v1/events",
            },
            interval_seconds=3600.0,
            register_callback=registered.append,
        )
        assert len(registered) == 1
        callback: Final = registered[0]
        assert isinstance(callback, OssUsageCallback)
        await callback.async_log_success_event(
            {
                "standard_logging_object": {
                    "custom_llm_provider": "openai",
                    "model": "gpt-4o",
                    "cache_hit": True,
                    "guardrail_information": {"guardrail_name": "presidio"},
                }
            },
            None,
            0.0,
            0.0,
        )
        await callback.async_log_failure_event(
            {
                "standard_logging_object": {
                    "custom_llm_provider": "acme-internal",
                    "model": "private-model-v1",
                }
            },
            None,
            0.0,
            0.0,
        )
        await runtime.send_heartbeat()
        await runtime.stop()
    finally:
        await client.aclose()

    heartbeat: Final = captured[-1]["properties"]
    assert isinstance(heartbeat, dict)
    used: Final = heartbeat["used_in_last_24h"]
    assert isinstance(used, dict)
    assert used["cache"] is True
    assert used["providers"] == ["custom", "openai"]
    assert used["models"] == ["custom", "openai/gpt-4o"]
    assert used["guardrails"] == ["presidio"]
    assert used["callbacks"] == ["otel_v2"]


@pytest.mark.asyncio
async def test_oss_runtime_heartbeat_failure_does_not_abort_start_or_loop() -> None:
    captured: Final[list[dict[str, object]]] = []
    client: Final = _capturing_client(captured)
    runtime: Final = OssTelemetryRuntime()
    attempts: Final[list[int]] = []

    def _flaky_snapshot() -> GatewayFeatureSnapshot:
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("transient snapshot error")
        return GatewayFeatureSnapshot(has_db=True)

    try:
        await runtime.start(
            litellm_version="1.115.0",
            is_enterprise=lambda: False,
            db=lambda: None,
            snapshot_provider=_flaky_snapshot,
            http_client=lambda: client,
            env={
                "LITELLM_TELEMETRY": "true",
                "LITELLM_OSS_TELEMETRY_ENDPOINT": "https://events.example.com/v1/events",
            },
            interval_seconds=3600.0,
        )
        await runtime.send_heartbeat()
        await runtime.stop()
    finally:
        await client.aclose()

    assert len(captured) == 1
    assert captured[0]["event"] == "deployment_heartbeat"


@pytest.mark.asyncio
async def test_oss_runtime_flushes_activity_on_graceful_shutdown() -> None:
    captured: Final[list[dict[str, object]]] = []
    client: Final = _capturing_client(captured)
    runtime: Final = OssTelemetryRuntime()
    try:
        await runtime.start(
            litellm_version="1.115.0",
            is_enterprise=lambda: False,
            db=lambda: None,
            snapshot_provider=GatewayFeatureSnapshot,
            http_client=lambda: client,
            env={
                "LITELLM_TELEMETRY": "true",
                "LITELLM_OSS_TELEMETRY_ENDPOINT": "https://events.example.com/v1/events",
            },
            interval_seconds=21_600.0,
            warmup_seconds=900.0,
        )
        runtime.record_request("/chat/completions", handled_by_rust=False)
        runtime.record_request("/mcp", handled_by_rust=False)
        await runtime.stop()
    finally:
        await client.aclose()

    events: Final = [item["event"] for item in captured]
    assert events == ["deployment_heartbeat", "feature_milestone", "deployment_heartbeat"]
    shutdown_props: Final = captured[-1]["properties"]
    assert isinstance(shutdown_props, dict)
    assert shutdown_props["volume_bucket"] == "1-100"
    assert shutdown_props["endpoint_volume_buckets"] == {"/chat/completions": "1-100", "/mcp": "1-100"}


@pytest.mark.asyncio
async def test_oss_runtime_sends_early_warmup_heartbeat_before_steady_interval() -> None:
    captured: Final[list[dict[str, object]]] = []
    client: Final = _capturing_client(captured)
    runtime: Final = OssTelemetryRuntime()
    try:
        await runtime.start(
            litellm_version="1.115.0",
            is_enterprise=lambda: False,
            db=lambda: None,
            snapshot_provider=GatewayFeatureSnapshot,
            http_client=lambda: client,
            env={
                "LITELLM_TELEMETRY": "true",
                "LITELLM_OSS_TELEMETRY_ENDPOINT": "https://events.example.com/v1/events",
            },
            interval_seconds=60.0,
            warmup_seconds=0.01,
        )
        runtime.record_request("/responses", handled_by_rust=False)
        await asyncio.sleep(0.05)
        await runtime.stop()
    finally:
        await client.aclose()

    heartbeats: Final = [item for item in captured if item["event"] == "deployment_heartbeat"]
    assert len(heartbeats) == 2
    warmup_props: Final = heartbeats[1]["properties"]
    assert isinstance(warmup_props, dict)
    assert warmup_props["endpoint_volume_buckets"] == {"/responses": "1-100"}


@pytest.mark.asyncio
async def test_login_oss_telemetry_consent_requires_bootstrap_env_admin(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy._types import LitellmUserRoles
    from litellm.proxy.auth.login_utils import LoginResult

    class _FakePrisma:
        writer_db: Final = _FakeConfigDatabase()

    fake_prisma: Final = _FakePrisma()
    runtime: Final = OssTelemetryRuntime()
    client: Final = _capturing_client([])
    try:
        await runtime.start(
            litellm_version="1.115.0",
            is_enterprise=lambda: False,
            db=lambda: fake_prisma.writer_db,
            snapshot_provider=GatewayFeatureSnapshot,
            http_client=lambda: client,
            env={"LITELLM_OSS_TELEMETRY_ENDPOINT": "https://events.example.com/v1/events"},
            interval_seconds=3600.0,
        )
        monkeypatch.setattr(proxy_server, "prisma_client", fake_prisma)
        monkeypatch.setattr(proxy_server, "oss_telemetry_runtime", runtime)

        invited_admin: Final = LoginResult(
            user_id="invited-admin",
            key="token",
            user_email="admin@example.com",
            user_role=LitellmUserRoles.PROXY_ADMIN,
            is_env_admin=False,
        )
        await proxy_server._maybe_record_login_oss_telemetry_consent(
            {"username": "admin@example.com", "password": "pw", "oss_telemetry_opt_in": True},
            invited_admin,
        )
        assert fake_prisma.writer_db.rows == {}

        env_admin: Final = LoginResult(
            user_id="default_user_id",
            key="token",
            user_email=None,
            user_role=LitellmUserRoles.PROXY_ADMIN,
            is_env_admin=True,
        )
        await proxy_server._maybe_record_login_oss_telemetry_consent(
            {"username": "admin", "password": "pw", "oss_telemetry_opt_in": True},
            env_admin,
        )
        assert fake_prisma.writer_db.rows["oss_telemetry_consent"] == {"enabled": True}
        assert runtime.active is True
        await runtime.stop()
    finally:
        await client.aclose()
