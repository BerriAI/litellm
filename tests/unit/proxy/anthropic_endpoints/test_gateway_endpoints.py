"""
Tests for the Claude Code gateway protocol (anthropic_endpoints/gateway_endpoints.py).

Covers the OAuth device-flow surface (RFC 8414 discovery, RFC 8628 device
authorization + token, the rotating refresh grant, RFC 7009 revocation), managed
settings, OTLP ingestion and relay, and the enable flag.
"""

import asyncio
import secrets
import gzip
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import respx
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceRequest
from opentelemetry.proto.common.v1.common_pb2 import AnyValue, KeyValue
from opentelemetry.proto.logs.v1.logs_pb2 import LogRecord, ResourceLogs, ScopeLogs
from opentelemetry.proto.resource.v1.resource_pb2 import Resource
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from litellm.caching.dual_cache import DualCache
from litellm.proxy._types import (
    CLI_SSO_AUTO_ENROLL,
    CLI_SSO_DEFAULT_TEAM_ID,
    ClaudeCodeGatewaySettings,
    ClaudeCodeGatewayTelemetryDestination,
    LiteLLM_UserTable,
    ProxyException,
    UserAPIKeyAuth,
)
from litellm.proxy.anthropic_endpoints import gateway_endpoints
from litellm.proxy.anthropic_endpoints.gateway_telemetry import OtlpRelay
from litellm.proxy.auth.auth_checks import ExperimentalUIJWTToken
from litellm.proxy.management_endpoints.ui_sso import (
    _get_cli_sso_flow_cache_key,
    _hash_cli_sso_secret,
    _set_cli_sso_flow,
)
from litellm.proxy.mcp_server.gateway_dcr_flow import (
    MintedProxyCredential,
    ProxyCredentialMintFailure,
)
from litellm.proxy.mcp_server.outbound_credentials.session_credentials import (
    SessionRefreshOpened,
    open_session_refresh_bearer,
    session_keys_from_master_key,
)
from litellm.proxy.mcp_server.outbound_credentials.session_token import (
    SESSION_REFRESH_PREFIX,
    MintedSessionToken,
    SessionPrincipal,
    mint_session_refresh_token,
)
from litellm.proxy.middleware.prometheus_auth_middleware import PrometheusAuthMiddleware

_COLLECTOR_AUTH: Final = " ".join(("Bearer", secrets.token_hex(8)))
_GATEWAY_SESSION_AUTH: Final = " ".join(("Bearer", secrets.token_hex(8)))
_DEVICE_CODE_GRANT: Final = "urn:ietf:params:oauth:grant-type:device_code"
_MASTER_KEY: Final = "sk-master-key"
_TOKEN_URL: Final = "/claude_code_gateway/oauth/token"
_REVOKE_URL: Final = "/claude_code_gateway/oauth/revoke"
_SHARED_LOGIN_ID: Final = "cli-shared-login-code"
_SHARED_POLL_SECRET: Final = "shared-poll-secret"
_SHARED_DEVICE_CODE: Final = f"{_SHARED_LOGIN_ID}.{_SHARED_POLL_SECRET}"
_MINT: Final = "litellm.proxy.auth.auth_checks.ExperimentalUIJWTToken.get_cli_jwt_auth_token"
_PROTOBUF_BODY: Final = b"\x0a\x05hello\x12\x03{{{"
_COMPLETED_SESSION: Final = MappingProxyType(
    {
        "user_id": "user-123",
        "user_role": "internal_user",
        "models": ["claude-sonnet-4-5"],
        "teams": ["team-a"],
        "team_details": [
            {
                "team_id": "team-a",
                "team_alias": "Team A",
                "team_models": ["claude-sonnet-4-5"],
                "team_model_aliases": None,
            }
        ],
    }
)


class _SharedRedisFake:
    """A Redis double with a configured namespace, prefixing every key its wrapper methods touch the
    way ``RedisCache`` does, while its raw client answers only the exact key it is asked for."""

    namespace: Final = "qa"

    def __init__(self) -> None:
        self.values: Mapping[str, object] = MappingProxyType({})
        self.counters: Mapping[str, float] = MappingProxyType({})

    def check_and_fix_namespace(self, key: str) -> str:
        return key if key.startswith(f"{self.namespace}:") else f"{self.namespace}:{key}"

    def set_cache(self, key: str, value: object, **kwargs: object) -> None:
        self.values = MappingProxyType({**self.values, self.check_and_fix_namespace(key): value})

    def get_cache(self, key: str, **kwargs: object) -> object:
        return self.values.get(self.check_and_fix_namespace(key))

    def delete_cache(self, key: str) -> None:
        gone: Final = self.check_and_fix_namespace(key)
        self.values = MappingProxyType({name: value for name, value in self.values.items() if name != gone})

    async def async_delete_cache(self, key: str) -> None:
        self.delete_cache(key)

    async def async_increment(self, key: str, value: float, **kwargs: object) -> float:
        namespaced: Final = self.check_and_fix_namespace(key)
        incremented: Final = self.counters.get(namespaced, 0) + value
        self.counters = MappingProxyType({**self.counters, namespaced: incremented})
        return incremented

    async def async_get_cache(self, key: str, **kwargs: object) -> object:
        return self.values.get(self.check_and_fix_namespace(key))

    def init_async_client(self) -> "_SharedRedisClientFake":
        return _SharedRedisClientFake(self)


class _SharedRedisClientFake:
    def __init__(self, store: _SharedRedisFake) -> None:
        self._store = store

    async def get(self, key: str) -> object:
        return self._store.counters.get(key, self._store.values.get(key))


def _replica(redis: _SharedRedisFake) -> DualCache:
    return DualCache(redis_cache=redis, default_in_memory_ttl=600)  # pyright: ignore[reportArgumentType]  # duck-typed Redis double


class _Minter:
    def __init__(self, failure: ProxyCredentialMintFailure | None = None) -> None:
        self.failure: Final = failure
        self.calls: tuple[tuple[str, str | None], ...] = ()

    async def __call__(self, user_id: str, team_id: str | None) -> MintedProxyCredential | ProxyCredentialMintFailure:
        self.calls = (*self.calls, (user_id, team_id))
        if self.failure is not None:
            return self.failure
        return MintedProxyCredential(key=f"sk-cli-{user_id}", expires_in=7200, user_id=user_id, team_id=team_id)


class _BodyReads:
    def __init__(self) -> None:
        self.count = 0

    def around(self, app: ASGIApp) -> ASGIApp:
        async def counting_app(scope: Scope, receive: Receive, send: Send) -> None:
            async def counted_receive() -> Message:
                self.count += 1
                return await receive()

            await app(scope, counted_receive if scope["type"] == "http" else receive, send)

        return counting_app


def _real_auth_proxy_attrs() -> Mapping[str, object]:
    proxy_logging_obj: Final = MagicMock()
    proxy_logging_obj.internal_usage_cache.dual_cache = AsyncMock()
    proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
    return MappingProxyType(
        {
            "prisma_client": None,
            "proxy_logging_obj": proxy_logging_obj,
            "llm_router": None,
            "llm_model_list": [],
            "user_custom_auth": None,
            "litellm_proxy_admin_name": "admin",
            "open_telemetry_logger": None,
            "model_max_budget_limiter": MagicMock(),
        }
    )


@contextmanager
def _gateway_env(
    *,
    enabled: bool = True,
    managed_settings: Mapping[str, object] | None = None,
    cache: DualCache | None = None,
    claim_cache: DualCache | None = None,
    minter: _Minter | None = None,
    real_auth: bool = False,
    extra_settings: Mapping[str, object] = MappingProxyType({}),
    caller: UserAPIKeyAuth | None = None,
    relay: OtlpRelay | None = None,
    body_reads: _BodyReads | None = None,
) -> Iterator[tuple[TestClient, DualCache]]:
    general_settings: Final = {
        "enable_claude_code_gateway": enabled,
        **({} if managed_settings is None else {"claude_code_gateway_managed_settings": dict(managed_settings)}),
        **extra_settings,
    }
    session_cache: Final = cache or DualCache(default_in_memory_ttl=600)

    app: Final = FastAPI()
    app.add_middleware(PrometheusAuthMiddleware)
    app.include_router(gateway_endpoints.router)
    app.dependency_overrides[gateway_endpoints._proxy_credential_minter] = lambda: minter or _Minter()
    if relay is not None:
        app.dependency_overrides[gateway_endpoints._otlp_relay] = lambda: relay

    async def _fake_auth() -> object:
        return object() if caller is None else caller

    with ExitStack() as stack:
        stack.enter_context(
            patch(  # test-quality-ok: the gateway reads this proxy_server module global and has no injection seam
                "litellm.proxy.proxy_server.general_settings", general_settings
            )
        )
        stack.enter_context(
            patch(  # test-quality-ok: the CLI SSO flow cache is this proxy_server module global shared with ui_sso
                "litellm.proxy.proxy_server.cli_sso_session_cache", session_cache
            )
        )
        stack.enter_context(
            patch(  # test-quality-ok: the refresh token is signed under this proxy_server module global
                "litellm.proxy.proxy_server.master_key", _MASTER_KEY
            )
        )
        stack.enter_context(
            patch(  # test-quality-ok: the single-use record lives in this proxy_server module global
                "litellm.proxy.proxy_server.user_api_key_cache", claim_cache or DualCache()
            )
        )
        stack.enter_context(
            patch(  # test-quality-ok: the single-use guard prefers this proxy_server module global when set
                "litellm.proxy.proxy_server.redis_usage_cache", None
            )
        )
        if real_auth:
            for name, value in _real_auth_proxy_attrs().items():
                stack.enter_context(patch(f"litellm.proxy.proxy_server.{name}", value))
        else:
            app.dependency_overrides[gateway_endpoints.user_api_key_auth] = _fake_auth
        with TestClient(app if body_reads is None else body_reads.around(app)) as client:
            yield client, session_cache


def _start_device_flow(client: TestClient) -> str:
    return client.post("/claude_code_gateway/oauth/device_authorization").json()["device_code"]


def _request_token(client: TestClient, device_code: str) -> httpx.Response:
    return client.post(_TOKEN_URL, data={"grant_type": _DEVICE_CODE_GRANT, "device_code": device_code})


def _refresh(client: TestClient, refresh_token: str) -> httpx.Response:
    return client.post(_TOKEN_URL, data={"grant_type": "refresh_token", "refresh_token": refresh_token})


def _revoke(client: TestClient, token: str, hint: str | None = None) -> httpx.Response:
    return client.post(_REVOKE_URL, data={"token": token, **({} if hint is None else {"token_type_hint": hint})})


def _signed_in(client: TestClient, cache: DualCache) -> Mapping[str, object]:
    device_code: Final = _start_device_flow(client)
    _complete_flow(cache, device_code)
    with patch(_MINT, return_value="sk-litellm-session-token"):
        resp: Final = _request_token(client, device_code)
    assert resp.status_code == 200
    return MappingProxyType(resp.json())


def _opened_refresh(refresh_token: str, client_id: str = gateway_endpoints.CLAUDE_CODE_CLIENT_ID) -> SessionPrincipal:
    opened: Final = open_session_refresh_bearer(
        refresh_token,
        session_keys_from_master_key(_MASTER_KEY),
        datetime.now(timezone.utc),
        expected_client_id=client_id,
    )
    assert isinstance(opened, SessionRefreshOpened)
    return opened.principal


def _foreign_refresh_token(principal: SessionPrincipal) -> str:
    minted: Final = mint_session_refresh_token(
        principal, session_keys_from_master_key(_MASTER_KEY), datetime.now(timezone.utc)
    )
    assert isinstance(minted, MintedSessionToken)
    return minted.token.get_secret_value()


def _completed_flow(session_data: Mapping[str, object] = _COMPLETED_SESSION) -> dict[str, object]:
    return {
        "poll_secret_hash": _hash_cli_sso_secret(_SHARED_POLL_SECRET),
        "user_code_hash": "unused",
        "sso_complete": True,
        "user_code_verified": True,
        "session_data": dict(session_data),
    }


def _login_id(device_code: str) -> str:
    return device_code.partition(".")[0]


def _request_token_after_browser_choice(
    client: TestClient, cache: DualCache, chosen_team_id: str | None
) -> httpx.Response:
    device_code: Final = _start_device_flow(client)
    _complete_flow(
        cache,
        device_code,
        session_data={
            **_COMPLETED_SESSION,
            "teams": ["team-a", "team-b"],
            "team_details": [
                *_COMPLETED_SESSION["team_details"],
                {
                    "team_id": "team-b",
                    "team_alias": "Team B",
                    "team_models": ["claude-opus-4-5"],
                    "team_model_aliases": None,
                },
            ],
        },
    )
    flow_key: Final = _get_cli_sso_flow_cache_key(_login_id(device_code))
    flow: Final = cache.get_cache(key=flow_key)
    cache.set_cache(key=flow_key, value={**flow, "chosen_team_id": chosen_team_id}, ttl=600)
    return _request_token(client, device_code)


def _complete_flow(cache: DualCache, device_code: str, session_data: Mapping[str, object] = _COMPLETED_SESSION) -> None:
    key: Final = _get_cli_sso_flow_cache_key(_login_id(device_code))
    flow: Final = cache.get_cache(key=key)
    assert isinstance(flow, dict)
    completed: Final = {**flow, **_completed_flow(session_data), "poll_secret_hash": flow["poll_secret_hash"]}
    cache.set_cache(key=key, value=completed, ttl=600)


def test_discovery_shape():
    with _gateway_env() as (client, _):
        resp = client.get("/claude_code_gateway/.well-known/oauth-authorization-server")
    assert resp.status_code == 200
    body = resp.json()
    assert body["device_authorization_endpoint"].endswith("/claude_code_gateway/oauth/device_authorization")
    assert body["token_endpoint"].endswith("/claude_code_gateway/oauth/token")
    assert body["revocation_endpoint"].endswith("/claude_code_gateway/oauth/revoke")
    assert body["grant_types_supported"] == [
        "urn:ietf:params:oauth:grant-type:device_code",
        "refresh_token",
    ]
    # authorization_endpoint is intentionally absent (device flow only).
    assert "authorization_endpoint" not in body
    # Every endpoint must be same-origin with the issuer, or Claude Code ignores it.
    assert body["device_authorization_endpoint"].startswith(body["issuer"])
    assert body["token_endpoint"].startswith(body["issuer"])
    assert body["revocation_endpoint"].startswith(body["issuer"])


def test_discovery_404_when_disabled():
    with _gateway_env(enabled=False) as (client, _):
        resp = client.get("/claude_code_gateway/.well-known/oauth-authorization-server")
    assert resp.status_code == 404


def test_device_authorization_returns_rfc8628_shape_and_persists_flow():
    with _gateway_env() as (client, cache):
        resp = client.post("/claude_code_gateway/oauth/device_authorization")
        assert resp.status_code == 200
        body = resp.json()
        device_code = body["device_code"]
        login_id, separator, poll_secret = device_code.partition(".")
        assert login_id.startswith("cli-")
        assert separator == "."
        assert len(poll_secret) >= 32
        assert body["user_code"]
        assert body["expires_in"] == 600
        assert body["interval"] == 5
        assert "verification_uri_complete" not in body
        assert body["verification_uri"].endswith(f"/sso/key/generate?source=litellm-cli&key={login_id}")
        assert poll_secret not in body["verification_uri"]
        stored = cache.get_cache(key=_get_cli_sso_flow_cache_key(login_id))
        assert isinstance(stored, dict)
        assert stored["sso_complete"] is False
        assert stored["poll_secret_hash"] == _hash_cli_sso_secret(poll_secret)
        assert cache.get_cache(key=_get_cli_sso_flow_cache_key(device_code)) is None


@pytest.mark.parametrize("opted_in", [True, False])
def test_verification_uri_complete_carries_the_user_code_only_when_the_operator_opts_in(opted_in: bool):
    with _gateway_env(extra_settings={"allow_cli_sso_verification_uri_complete": opted_in}) as (client, _):
        body = client.post("/claude_code_gateway/oauth/device_authorization").json()
    login_id = _login_id(body["device_code"])
    if not opted_in:
        assert "verification_uri_complete" not in body
        return
    assert body["verification_uri_complete"].endswith(
        f"/sso/key/generate?source=litellm-cli&key={login_id}&user_code={body['user_code']}"
    )
    assert "user_code=" not in body["verification_uri"]


def test_token_authorization_pending_before_browser_completes():
    with _gateway_env() as (client, _):
        resp = _request_token(client, _start_device_flow(client))
    assert resp.status_code == 400
    assert resp.json()["error"] == "authorization_pending"


@pytest.mark.parametrize("tamper", ["login_id_only", "wrong_secret"])
def test_token_refuses_the_browser_login_id_without_the_client_secret(tamper: str):
    with _gateway_env() as (client, cache):
        device_code = _start_device_flow(client)
        _complete_flow(cache, device_code)
        login_id = _login_id(device_code)
        presented = login_id if tamper == "login_id_only" else f"{login_id}.not-the-secret"
        with patch(_MINT, return_value="sk-session") as mint:
            resp = _request_token(client, presented)
            assert resp.status_code == 400
            assert resp.json()["error"] == "expired_token"
            mint.assert_not_called()
            with_secret = _request_token(client, device_code)
    assert with_secret.status_code == 200


def test_token_success_mints_bearer_and_is_single_use():
    with _gateway_env() as (client, cache):
        device_code = _start_device_flow(client)
        _complete_flow(cache, device_code)

        with patch(_MINT, return_value="sk-litellm-session-token") as mint:
            resp = _request_token(client, device_code)
            assert resp.status_code == 200
            assert resp.headers["cache-control"] == "no-store"
            body = resp.json()
            assert body["access_token"] == "sk-litellm-session-token"
            assert body["token_type"] == "Bearer"
            assert body["expires_in"] > 0
            assert body["refresh_token"].startswith(SESSION_REFRESH_PREFIX)
            principal = _opened_refresh(body["refresh_token"])
            assert principal.user_id == "user-123"
            assert principal.team_id == "team-a"
            assert principal.audience == "proxy_api"

            called_user = mint.call_args.kwargs["user_info"]
            assert called_user.user_id == "user-123"
            assert mint.call_args.kwargs["team_id"] == "team-a"
            assert mint.call_args.kwargs["team_alias"] == "Team A"
            assert mint.call_args.kwargs["team_models"] == ("claude-sonnet-4-5",)

            # Single-use: the flow is deleted, so a replay returns expired_token.
            replay = _request_token(client, device_code)
    assert replay.status_code == 400
    assert replay.json()["error"] == "expired_token"


@pytest.mark.parametrize(
    ("chosen_team_id", "minted_team_id", "minted_alias"),
    [("team-b", "team-b", "Team B"), (None, "team-a", "Team A")],
    ids=["chosen_in_browser", "no_choice_recorded"],
)
def test_token_mints_for_the_team_chosen_in_the_browser(
    chosen_team_id: str | None, minted_team_id: str, minted_alias: str
):
    with _gateway_env() as (client, cache):
        resp: Final = _request_token_after_browser_choice(client, cache, chosen_team_id)
        session: Final = ExperimentalUIJWTToken.get_key_object_from_ui_hash_key(resp.json()["access_token"])
    assert resp.status_code == 200
    assert session is not None
    assert (session.team_id, session.team_alias) == (minted_team_id, minted_alias)
    assert _opened_refresh(resp.json()["refresh_token"]).team_id == minted_team_id


@pytest.mark.parametrize(
    ("default_team_id", "chosen_team_id"),
    [("team-a", None), ("team-a", "team-other"), ("missing-team", "missing-team")],
    ids=["missing-choice", "different-choice", "unresolved-team"],
)
def test_device_grant_rejects_an_unverified_default_team(default_team_id: str, chosen_team_id: str | None) -> None:
    with _gateway_env() as (client, cache):
        device_code: Final = _start_device_flow(client)
        _complete_flow(cache, device_code)
        key: Final = _get_cli_sso_flow_cache_key(_login_id(device_code))
        flow: Final = cache.get_cache(key=key)
        assert isinstance(flow, dict)
        cache.set_cache(
            key=key, value={**flow, CLI_SSO_DEFAULT_TEAM_ID: default_team_id, "chosen_team_id": chosen_team_id}, ttl=600
        )
        response: Final = _request_token(client, device_code)
    assert response.status_code == 400, response.text
    assert response.json() == {
        "error": "invalid_grant",
        "error_description": (
            f"Ask your administrator for access to team {default_team_id} to sign in with the Claude gateway."
        ),
    }


@pytest.mark.parametrize("auto_enroll", [False, True])
def test_device_authorization_stamps_the_configured_team_and_enrollment_policy(auto_enroll: bool) -> None:
    from litellm.proxy.proxy_server import proxy_config

    settings: Final = ClaudeCodeGatewaySettings(default_team_id="company-team", auto_enroll=auto_enroll)
    with _gateway_env() as (client, cache), patch.object(proxy_config, "claude_code_gateway", settings):
        device_code: Final = _start_device_flow(client)
        flow: Final = cache.get_cache(key=_get_cli_sso_flow_cache_key(_login_id(device_code)))

    assert isinstance(flow, dict)
    assert flow[CLI_SSO_DEFAULT_TEAM_ID] == "company-team"
    assert flow[CLI_SSO_AUTO_ENROLL] is auto_enroll


def test_configured_gateway_returns_oauth_503_when_the_membership_writer_is_unreachable() -> None:
    from litellm.proxy import proxy_server

    prisma: Final = MagicMock()
    lookup: Final = AsyncMock(side_effect=ConnectionError("writer unreachable"))
    prisma.writer_db.litellm_usertable.find_unique = lookup
    with _gateway_env() as (client, cache):
        with (
            patch.object(
                proxy_server.proxy_config, "claude_code_gateway", ClaudeCodeGatewaySettings(default_team_id="team-a")
            ),
            patch.object(proxy_server, "prisma_client", prisma),
        ):
            device_code: Final = _start_device_flow(client)
            _complete_flow(cache, device_code)
            key: Final = _get_cli_sso_flow_cache_key(_login_id(device_code))
            flow: Final = cache.get_cache(key=key)
            assert isinstance(flow, dict)
            cache.set_cache(key=key, value={**flow, "chosen_team_id": "team-a"}, ttl=600)
            response: Final = _request_token(client, device_code)

    lookup.assert_awaited_once_with(where={"user_id": "user-123"})
    assert response.status_code == 503, response.text
    assert response.json() == {"error": "temporarily_unavailable"}


def test_configured_gateway_rejects_an_unstamped_device_grant() -> None:
    from litellm.proxy.proxy_server import proxy_config

    with _gateway_env() as (client, cache):
        device_code: Final = _start_device_flow(client)
        _complete_flow(cache, device_code)
        with patch.object(
            proxy_config, "claude_code_gateway", ClaudeCodeGatewaySettings(default_team_id="company-team")
        ):
            response: Final = _request_token(client, device_code)

    assert response.status_code == 400, response.text
    assert response.json() == {"error": "invalid_grant", "error_description": "Start a new Claude gateway sign-in"}


def test_token_refuses_a_browser_choice_that_is_no_longer_one_of_the_session_teams():
    with _gateway_env() as (client, cache):
        resp: Final = _request_token_after_browser_choice(client, cache, "team-gone")
    assert resp.status_code == 400
    assert resp.json() == {
        "error": "invalid_grant",
        "error_description": "The team picked at sign-in is no longer one of your teams; sign in again",
    }


def test_token_teamless_user_mints_without_a_team():
    with _gateway_env() as (client, cache):
        device_code = _start_device_flow(client)
        _complete_flow(cache, device_code, session_data={**_COMPLETED_SESSION, "teams": [], "team_details": []})
        with patch(_MINT, return_value="sk-litellm-session-token") as mint:
            resp = _request_token(client, device_code)
    assert resp.status_code == 200
    assert mint.call_args.kwargs["team_id"] is None
    assert mint.call_args.kwargs["team_models"] == ()


@pytest.mark.parametrize(
    "session_data",
    [
        {"user_role": "internal_user"},
        {**_COMPLETED_SESSION, "user_role": None},
        {**_COMPLETED_SESSION, "user_role": "not-a-role"},
    ],
    ids=["missing_user_id", "no_role", "unknown_role"],
)
def test_token_malformed_session_is_invalid_grant_and_does_not_consume_the_login(session_data: Mapping[str, object]):
    with _gateway_env() as (client, cache):
        device_code = _start_device_flow(client)
        _complete_flow(cache, device_code, session_data=session_data)
        with patch(_MINT) as mint:
            resp = _request_token(client, device_code)
            again = _request_token(client, device_code)
    assert resp.status_code == 400
    assert resp.json()["error"] == "invalid_grant"
    assert again.json()["error"] == "invalid_grant"
    mint.assert_not_called()


def test_token_mint_failure_leaves_the_login_unconsumed():
    with _gateway_env() as (client, cache):
        device_code = _start_device_flow(client)
        _complete_flow(cache, device_code)
        with patch(_MINT, side_effect=RuntimeError("signing key unavailable")), pytest.raises(RuntimeError):
            _request_token(client, device_code)
        with patch(_MINT, return_value="sk-session"):
            retry = _request_token(client, device_code)
    assert retry.status_code == 200
    assert retry.json()["access_token"] == "sk-session"


def test_token_refresh_mint_failure_leaves_the_login_unconsumed():
    oversized_user: Final = {**_COMPLETED_SESSION, "user_id": "u" * 5000}
    with _gateway_env() as (client, cache):
        device_code = _start_device_flow(client)
        _complete_flow(cache, device_code, session_data=oversized_user)
        with patch(_MINT, return_value="sk-session"):
            failed = _request_token(client, device_code)
        _complete_flow(cache, device_code)
        with patch(_MINT, return_value="sk-session"):
            retry = _request_token(client, device_code)
    assert failed.status_code == 500
    assert failed.json()["error"] == "server_error"
    assert retry.status_code == 200
    assert retry.json()["refresh_token"].startswith(SESSION_REFRESH_PREFIX)


def test_token_unknown_team_grants_is_invalid_grant():
    with _gateway_env() as (client, cache):
        device_code = _start_device_flow(client)
        _complete_flow(cache, device_code, session_data={**_COMPLETED_SESSION, "team_details": []})
        with patch(_MINT) as mint:
            resp = _request_token(client, device_code)
    assert resp.status_code == 400
    assert resp.json()["error"] == "invalid_grant"
    mint.assert_not_called()


def test_token_mints_on_a_replica_that_did_not_start_the_login():
    redis: Final = _SharedRedisFake()
    _set_cli_sso_flow(login_id=_SHARED_LOGIN_ID, cache=_replica(redis), flow=_completed_flow())

    with _gateway_env(cache=_replica(redis)) as (client, _), patch(_MINT, return_value="sk-session") as mint:
        resp = _request_token(client, _SHARED_DEVICE_CODE)
    assert resp.status_code == 200
    assert resp.json()["access_token"] == "sk-session"
    assert mint.call_args.kwargs["team_id"] == "team-a"
    assert mint.call_args.kwargs["user_info"].user_role == "internal_user"


def test_token_refuses_a_device_code_another_replica_already_claimed():
    redis: Final = _SharedRedisFake()
    replica_a: Final = _replica(redis)
    _set_cli_sso_flow(login_id=_SHARED_LOGIN_ID, cache=replica_a, flow=_completed_flow())
    assert asyncio.run(gateway_endpoints._claim_device_code(_SHARED_LOGIN_ID, replica_a)) is True

    with _gateway_env(cache=_replica(redis)) as (client, _), patch(_MINT, return_value="sk-session"):
        resp = _request_token(client, _SHARED_DEVICE_CODE)
    assert resp.status_code == 400
    assert resp.json() == {"error": "expired_token"}


def test_token_unknown_device_code_is_expired_token():
    with _gateway_env() as (client, _):
        resp = _request_token(client, "cli-does-not-exist")
    assert resp.status_code == 400
    assert resp.json()["error"] == "expired_token"


def test_token_signs_in_without_a_refresh_token_when_session_signing_is_unusable():
    """An ``mcp_session_token_signing`` block whose key reference does not resolve must not turn the device
    sign-in that worked before refresh tokens existed into a 500: the login still answers the session token
    and consumes the device code, only the refresh token is left out, and the refresh grant stays fail-closed."""
    unusable_signing: Final = {"algorithm": "RS256", "kid": "rotated", "private_key": "os.environ/LITELLM_TEST_NO_PEM"}
    with _gateway_env(extra_settings={"mcp_session_token_signing": unusable_signing}) as (client, cache):
        device_code = _start_device_flow(client)
        _complete_flow(cache, device_code)
        with patch(_MINT, return_value="sk-litellm-session-token"):
            resp = _request_token(client, device_code)
        assert resp.status_code == 200
        assert resp.headers["cache-control"] == "no-store"
        body = resp.json()
        assert body["access_token"] == "sk-litellm-session-token"
        assert body["token_type"] == "Bearer"
        assert body["expires_in"] > 0
        assert "refresh_token" not in body
        replay = _request_token(client, device_code)
        assert replay.status_code == 400
        assert replay.json()["error"] == "expired_token"
        principal = SessionPrincipal(
            user_id="user-123",
            client_id=gateway_endpoints.CLAUDE_CODE_CLIENT_ID,
            audience="proxy_api",
            team_id="team-a",
        )
        refused = _refresh(client, _foreign_refresh_token(principal))
    assert refused.status_code == 500
    assert refused.json()["error"] == "server_error"


def test_refresh_grant_mints_a_new_bearer_and_rotates_the_refresh_token():
    """Claude Code refreshes with grant_type and refresh_token alone, no client_id: the gateway
    re-mints the session JWT from the live user row for the team the login picked, hands back a
    fresh refresh token, and the presented one is dead from then on (rotation). The mint runs
    before the single-use claim on every presentation, a replay included, so a transient mint
    failure never burns a still-valid token; the chain itself keeps rotating until a replay."""
    minter: Final = _Minter()
    with _gateway_env(minter=minter) as (client, cache):
        signed_in = _signed_in(client, cache)
        refreshed = _refresh(client, str(signed_in["refresh_token"]))
        assert refreshed.status_code == 200
        assert refreshed.headers["cache-control"] == "no-store"
        rotated = refreshed.json()
        assert minter.calls == (("user-123", "team-a"),)
        assert rotated["access_token"] == "sk-cli-user-123"
        assert rotated["token_type"] == "Bearer"
        assert rotated["expires_in"] == 7200
        assert rotated["refresh_token"] != signed_in["refresh_token"]
        assert _opened_refresh(rotated["refresh_token"]).team_id == "team-a"

        chained = _refresh(client, rotated["refresh_token"])
        assert chained.status_code == 200
        assert chained.json()["refresh_token"] != rotated["refresh_token"]

        replayed = _refresh(client, str(signed_in["refresh_token"]))
    assert replayed.status_code == 400
    assert replayed.json()["error"] == "invalid_grant"
    assert "already used" in replayed.json()["error_description"]
    assert "access_token" not in replayed.json()
    assert minter.calls == (("user-123", "team-a"),) * 3


def test_refresh_grant_replay_is_refused_on_a_replica_that_did_not_serve_the_rotation():
    redis: Final = _SharedRedisFake()
    minter: Final = _Minter()
    with _gateway_env(claim_cache=_replica(redis), minter=minter) as (client, cache):
        refresh_token = str(_signed_in(client, cache)["refresh_token"])
        assert _refresh(client, refresh_token).status_code == 200
    with _gateway_env(claim_cache=_replica(redis), minter=minter) as (client, _):
        replayed = _refresh(client, refresh_token)
    assert replayed.status_code == 400
    assert replayed.json()["error"] == "invalid_grant"
    assert len(minter.calls) == 2


def test_refresh_grant_replay_refuses_only_itself_so_a_second_terminal_recovers_into_a_live_chain():
    """Claude Code renews from its in-memory copy of the credential, so a second terminal on the
    same machine presents the refresh token the first one already rotated and then recovers from
    the shared credential file. The replay is refused as already used and nothing else happens:
    the rotation the first terminal saved keeps renewing, as does its own rotation after it, so
    neither terminal is signed out. Only a sign-out ends the chain."""
    minter: Final = _Minter()
    with _gateway_env(minter=minter) as (client, cache):
        first = str(_signed_in(client, cache)["refresh_token"])
        rotated = str(_refresh(client, first).json()["refresh_token"])
        replayed = _refresh(client, first)
        assert replayed.status_code == 400
        assert replayed.json()["error"] == "invalid_grant"
        assert "already used" in replayed.json()["error_description"]

        renewed = _refresh(client, rotated)
        assert renewed.status_code == 200
        assert "access_token" in renewed.json()
        renewed_again = _refresh(client, str(renewed.json()["refresh_token"]))
        assert renewed_again.status_code == 200
        assert len(minter.calls) == 4


@pytest.mark.parametrize(
    "principal",
    [
        SessionPrincipal(user_id="user-123", client_id="llm_dcrc_other", audience="proxy_api", team_id="team-a"),
        SessionPrincipal(user_id="user-123", client_id=gateway_endpoints.CLAUDE_CODE_CLIENT_ID, team_id="team-a"),
    ],
    ids=["dcr_client", "identity_only_audience"],
)
def test_refresh_grant_refuses_a_token_minted_for_another_client_or_audience(principal: SessionPrincipal):
    minter: Final = _Minter()
    with _gateway_env(minter=minter) as (client, _):
        resp = _refresh(client, _foreign_refresh_token(principal))
    assert resp.status_code == 400
    assert resp.json()["error"] == "invalid_grant"
    assert minter.calls == ()


@pytest.mark.parametrize("refresh_token", ["", "not-a-refresh-token"])
def test_refresh_grant_without_a_usable_token_mints_nothing(refresh_token: str):
    minter: Final = _Minter()
    with _gateway_env(minter=minter) as (client, _):
        resp = _refresh(client, refresh_token)
    assert resp.status_code == 400
    assert resp.json()["error"] == ("invalid_request" if refresh_token == "" else "invalid_grant")
    assert minter.calls == ()


@pytest.mark.parametrize(
    "failure, status, error",
    [
        ("no_active_key", 400, "invalid_grant"),
        ("not_a_member", 400, "invalid_grant"),
        ("unavailable", 503, "temporarily_unavailable"),
    ],
)
def test_refresh_grant_mint_refusal_leaves_the_refresh_token_usable(
    failure: ProxyCredentialMintFailure, status: int, error: str
):
    """A deactivated user, a lost team membership, or a DB outage refuses the renewal without
    burning the presented token, so a transient outage never forces a re-login."""
    claim_cache: Final = DualCache()
    with _gateway_env(claim_cache=claim_cache, minter=_Minter(failure)) as (client, cache):
        refresh_token = str(_signed_in(client, cache)["refresh_token"])
        refused = _refresh(client, refresh_token)
    assert refused.status_code == status
    assert refused.json()["error"] == error
    assert "refresh_token" not in refused.json()
    with _gateway_env(claim_cache=claim_cache, minter=_Minter()) as (client, _):
        recovered = _refresh(client, refresh_token)
    assert recovered.status_code == 200


def test_revoke_burns_the_refresh_token_and_answers_200_for_every_other_token():
    """Claude Code's /logout posts the session JWT and then the refresh token with a hint, each as
    a form, and tolerates nothing but a 2xx: the refresh token is dead afterwards, while the
    stateless JWT, an already-dead token, and garbage all answer 200 (RFC 7009 section 2.2)."""
    minter: Final = _Minter()
    with _gateway_env(minter=minter) as (client, cache):
        signed_in = _signed_in(client, cache)
        jwt_revoked = _revoke(client, str(signed_in["access_token"]))
        assert jwt_revoked.status_code == 200
        assert jwt_revoked.json() == {}
        assert jwt_revoked.headers["cache-control"] == "no-store"
        assert _refresh(client, str(signed_in["refresh_token"])).status_code == 200

        rotated = _refresh(client, str(signed_in["refresh_token"]))
        assert rotated.status_code == 400
        fresh = str(_signed_in(client, cache)["refresh_token"])
        revoked = _revoke(client, fresh, hint="refresh_token")
        assert revoked.status_code == 200
        refused = _refresh(client, fresh)
        assert refused.status_code == 400
        assert refused.json()["error"] == "invalid_grant"
        assert _revoke(client, fresh, hint="refresh_token").status_code == 200
        assert _revoke(client, "nonsense").status_code == 200
        missing = client.post(_REVOKE_URL, data={"token_type_hint": "refresh_token"})
    assert missing.status_code == 400
    assert missing.json()["error"] == "invalid_request"
    assert len(minter.calls) == 2


def test_revoke_from_another_client_leaves_the_refresh_token_usable():
    foreign: Final = SessionPrincipal(
        user_id="user-123", client_id="llm_dcrc_other", audience="proxy_api", team_id="team-a"
    )
    with _gateway_env() as (client, cache):
        own = str(_signed_in(client, cache)["refresh_token"])
        assert _revoke(client, _foreign_refresh_token(foreign)).status_code == 200
        assert _refresh(client, own).status_code == 200


def test_revoke_ends_the_rotation_chain_of_the_presented_token():
    """``/logout`` posts the refresh token Claude Code holds. When a copy of that token already
    rotated it, the copy's live descendant must die with the sign-out (RFC 7009 section 2.1 revokes
    the grant, not one token), instead of the single-use record only confirming what the copy did."""
    with _gateway_env(minter=_Minter()) as (client, cache):
        stored = str(_signed_in(client, cache)["refresh_token"])
        copied_and_rotated = str(_refresh(client, stored).json()["refresh_token"])
        assert _revoke(client, stored).status_code == 200
        refused = _refresh(client, copied_and_rotated)
    assert refused.status_code == 400
    assert refused.json()["error"] == "invalid_grant"
    assert "revoked" in refused.json()["error_description"]


def test_revoke_on_one_replica_ends_the_chain_on_another_through_a_namespaced_redis():
    """The sign-out's revocation marker is written through the cache wrapper, which prefixes the key
    with the configured ``redis_namespace``; the replica serving the next renewal must look for the
    marker under that same prefix, or the revoked chain keeps renewing everywhere but where it signed
    out."""
    redis: Final = _SharedRedisFake()
    minter: Final = _Minter()
    with _gateway_env(claim_cache=_replica(redis), minter=minter) as (client, cache):
        stored = str(_signed_in(client, cache)["refresh_token"])
        copied_and_rotated = str(_refresh(client, stored).json()["refresh_token"])
        assert _revoke(client, stored).status_code == 200
    with _gateway_env(claim_cache=_replica(redis), minter=minter) as (client, _):
        refused = _refresh(client, copied_and_rotated)
    assert refused.status_code == 400
    assert refused.json()["error"] == "invalid_grant"
    assert "revoked" in refused.json()["error_description"]
    assert len(minter.calls) == 1


def test_revoke_404_when_gateway_disabled():
    with _gateway_env(enabled=False) as (client, _):
        resp = _revoke(client, "anything")
    assert resp.status_code == 404


def test_unsupported_grant_type():
    with _gateway_env() as (client, _):
        resp = client.post("/claude_code_gateway/oauth/token", data={"grant_type": "password"})
    assert resp.status_code == 400
    assert resp.json()["error"] == "unsupported_grant_type"


def test_managed_settings_404_when_unset():
    with _gateway_env() as (client, _):
        resp = client.get("/claude_code_gateway/managed/settings")
    assert resp.status_code == 404


def test_managed_settings_returns_client_envelope_and_304_on_cached_checksum():
    settings = {"permissions": {"defaultMode": "acceptEdits"}, "env": {"FOO": "bar"}}
    with _gateway_env(managed_settings=settings) as (client, _):
        resp = client.get("/claude_code_gateway/managed/settings")
        assert resp.status_code == 200
        body = resp.json()
        assert body["settings"] == settings
        checksum = body["checksum"]
        assert checksum.startswith("sha256:")
        assert body["uuid"] == checksum
        assert resp.headers["ETag"] == f'"{checksum}"'

        not_modified = client.get("/claude_code_gateway/managed/settings", headers={"If-None-Match": f'"{checksum}"'})
        assert not_modified.status_code == 304
        assert not_modified.headers["ETag"] == f'"{checksum}"'

        stale = client.get("/claude_code_gateway/managed/settings", headers={"If-None-Match": '"sha256:stale"'})
    assert stale.status_code == 200
    assert stale.json()["checksum"] == checksum


def test_managed_settings_checksum_tracks_policy_content():
    with _gateway_env(managed_settings={"env": {"FOO": "bar"}}) as (client, _):
        first = client.get("/claude_code_gateway/managed/settings").json()["checksum"]
    with _gateway_env(managed_settings={"env": {"FOO": "baz"}}) as (client, _):
        second = client.get("/claude_code_gateway/managed/settings").json()["checksum"]
    assert first != second


def test_managed_settings_404_when_gateway_disabled():
    with _gateway_env(enabled=False, managed_settings={"env": {}}) as (client, _):
        resp = client.get("/claude_code_gateway/managed/settings")
    assert resp.status_code == 404


@pytest.mark.parametrize("signal", ["metrics", "logs", "traces"])
def test_otlp_endpoints_accept_and_return_200(signal: str):
    with _gateway_env() as (client, _):
        resp = client.post(f"/claude_code_gateway/v1/{signal}", content=b"\x00\x01binary-otlp")
    assert resp.status_code == 200


@pytest.mark.parametrize("signal", ["metrics", "logs", "traces"])
def test_otlp_endpoints_404_when_disabled(signal: str):
    with _gateway_env(enabled=False) as (client, _):
        resp = client.post(f"/claude_code_gateway/v1/{signal}", content=b"payload")
    assert resp.status_code == 404


@pytest.mark.parametrize("signal", ["metrics", "logs", "traces"])
def test_otlp_protobuf_body_is_accepted_through_real_auth(signal: str):
    with _gateway_env(real_auth=True) as (client, _):
        resp = client.post(
            f"/claude_code_gateway/v1/{signal}",
            content=_PROTOBUF_BODY,
            headers={"Authorization": f"Bearer {_MASTER_KEY}", "Content-Type": "application/x-protobuf"},
        )
    assert resp.status_code == 200


def test_otlp_without_a_bearer_is_rejected_by_real_auth():
    with _gateway_env(real_auth=True) as (client, _), pytest.raises(ProxyException) as exc_info:
        client.post(
            "/claude_code_gateway/v1/metrics",
            content=_PROTOBUF_BODY,
            headers={"Content-Type": "application/x-protobuf"},
        )
    assert exc_info.value.code == "401"


_OTLP_SIGNALS: Final = ("metrics", "logs", "traces")
_SIGNED_IN_CALLER: Final = UserAPIKeyAuth(user_id="user-123", team_id="team-a")
_TELEMETRY_CONFIG: Final = """
general_settings:
  enable_claude_code_gateway: true
  claude_code_gateway:
    telemetry:
      forward_to:
        - url: https://otel-collector.internal.example.com/
          headers:
            Authorization: os.environ/LITELLM_TEST_OTLP_COLLECTOR_AUTH
          logs: true
        - url: https://metrics.internal.example.com
        - url: http://audit.internal.example.com:4318
          logs: true
          metrics: false
"""


def _telemetry_settings() -> ClaudeCodeGatewaySettings:
    loaded: Final = yaml.safe_load(_TELEMETRY_CONFIG)
    return ClaudeCodeGatewaySettings.model_validate(loaded["general_settings"]["claude_code_gateway"])


def _attribute(key: str, value: str) -> KeyValue:
    return KeyValue(key=key, value=AnyValue(string_value=value))


def _tool_decision_export(*attributes: KeyValue) -> ExportLogsServiceRequest:
    return ExportLogsServiceRequest(
        resource_logs=[
            ResourceLogs(
                resource=Resource(attributes=[_attribute("service.name", "claude-code"), *attributes]),
                scope_logs=[
                    ScopeLogs(
                        log_records=[
                            LogRecord(
                                time_unix_nano=1_700_000_000_000_000_000,
                                body=AnyValue(string_value="claude_code.tool_decision"),
                                attributes=[_attribute("decision", "accept"), *attributes],
                            )
                        ]
                    )
                ],
            )
        ]
    )


_GATEWAY_IDENTITY: Final = (
    _attribute("user.id", "user-123"),
    _attribute("user.email", "dev@example.com"),
    _attribute("user.groups", "team-a,team-b"),
)


class _Collectors:
    def __init__(self, failing: Mapping[str, Exception] = MappingProxyType({})) -> None:
        self.failing: Final = failing
        self.received: Mapping[str, tuple[bytes, Mapping[str, str]]] = MappingProxyType({})

    async def __call__(self, url: str, body: bytes, headers: Mapping[str, str]) -> int:
        self.received = MappingProxyType({**self.received, url: (body, MappingProxyType(dict(headers)))})
        failure: Final = self.failing.get(url)
        if failure is not None:
            raise failure
        return 200


class _Users:
    def __init__(self) -> None:
        self.looked_up: tuple[str, ...] = ()

    async def __call__(self, user_id: str) -> LiteLLM_UserTable | None:
        self.looked_up = (*self.looked_up, user_id)
        return LiteLLM_UserTable(user_id=user_id, user_email="dev@example.com", teams=["team-a", "team-b"])


def _relay(
    collectors: _Collectors,
    users: _Users,
    destinations: tuple[ClaudeCodeGatewayTelemetryDestination, ...] | None = None,
    max_decompressed_bytes: int = 1024 * 1024,
) -> OtlpRelay:
    return OtlpRelay(
        destinations=_telemetry_settings().telemetry.forward_to if destinations is None else destinations,
        lookup_user=users,
        post=collectors,
        max_decompressed_bytes=max_decompressed_bytes,
    )


@pytest.mark.parametrize("signal", _OTLP_SIGNALS)
def test_otlp_without_a_destination_for_the_signal_reads_no_body_and_looks_up_no_user(signal: str):
    collectors: Final = _Collectors()
    users: Final = _Users()
    body_reads: Final = _BodyReads()
    every_other_signal: Final = ClaudeCodeGatewayTelemetryDestination(
        url="https://collector.example.com",
        metrics=signal != "metrics",
        logs=signal != "logs",
        traces=signal != "traces",
    )
    relay: Final = _relay(collectors, users, (every_other_signal,))
    with _gateway_env(caller=_SIGNED_IN_CALLER, relay=relay, body_reads=body_reads) as (client, _):
        resp = client.post(
            f"/claude_code_gateway/v1/{signal}",
            content=_tool_decision_export().SerializeToString(),
            headers={"Content-Type": "application/x-protobuf"},
        )
    assert resp.status_code == 200
    assert resp.content == b""
    assert body_reads.count == 0
    assert users.looked_up == ()
    assert collectors.received == {}


@pytest.mark.parametrize("signal", _OTLP_SIGNALS)
def test_otlp_with_no_telemetry_configured_reads_no_body(signal: str):
    body_reads: Final = _BodyReads()
    with _gateway_env(caller=_SIGNED_IN_CALLER, body_reads=body_reads) as (client, _):
        resp = client.post(
            f"/claude_code_gateway/v1/{signal}",
            content=_PROTOBUF_BODY,
            headers={"Content-Type": "application/x-protobuf"},
        )
    assert resp.status_code == 200
    assert resp.content == b""
    assert body_reads.count == 0


def test_a_protobuf_logs_export_reaches_only_the_logs_destinations_stamped_with_the_signed_in_user(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("LITELLM_TEST_OTLP_COLLECTOR_AUTH", _COLLECTOR_AUTH)
    collectors: Final = _Collectors()
    users: Final = _Users()
    with _gateway_env(caller=_SIGNED_IN_CALLER, relay=_relay(collectors, users)) as (client, _):
        resp = client.post(
            "/claude_code_gateway/v1/logs",
            content=_tool_decision_export(_attribute("user.id", "anonymous-installation-hash")).SerializeToString(),
            headers={"Content-Type": "application/x-protobuf", "Authorization": _GATEWAY_SESSION_AUTH},
        )

    assert resp.status_code == 200
    assert resp.content == b""
    assert users.looked_up == ("user-123",)
    assert set(collectors.received) == {
        "https://otel-collector.internal.example.com/v1/logs",
        "http://audit.internal.example.com:4318/v1/logs",
    }
    body, headers = collectors.received["https://otel-collector.internal.example.com/v1/logs"]
    assert headers == {"Authorization": _COLLECTOR_AUTH, "Content-Type": "application/x-protobuf"}
    assert collectors.received["http://audit.internal.example.com:4318/v1/logs"] == (
        body,
        {"Content-Type": "application/x-protobuf"},
    )
    assert ExportLogsServiceRequest.FromString(body) == _tool_decision_export(*_GATEWAY_IDENTITY)


def test_a_failing_destination_still_answers_200_and_the_other_destination_gets_its_copy(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("LITELLM_TEST_OTLP_COLLECTOR_AUTH", _COLLECTOR_AUTH)
    collectors: Final = _Collectors(
        {"https://otel-collector.internal.example.com/v1/logs": httpx.ConnectError("connection refused")}
    )
    with _gateway_env(caller=_SIGNED_IN_CALLER, relay=_relay(collectors, _Users())) as (client, _):
        resp = client.post(
            "/claude_code_gateway/v1/logs",
            content=gzip.compress(_tool_decision_export().SerializeToString()),
            headers={"Content-Type": "application/x-protobuf", "Content-Encoding": "gzip"},
        )

    assert resp.status_code == 200
    assert set(collectors.received) == {
        "https://otel-collector.internal.example.com/v1/logs",
        "http://audit.internal.example.com:4318/v1/logs",
    }
    body, headers = collectors.received["http://audit.internal.example.com:4318/v1/logs"]
    assert headers == {"Content-Type": "application/x-protobuf", "Content-Encoding": "gzip"}
    assert ExportLogsServiceRequest.FromString(gzip.decompress(body)) == _tool_decision_export(*_GATEWAY_IDENTITY)


@pytest.mark.parametrize(
    ("content", "headers"),
    [
        pytest.param(b"\xff\xff\xff", {"Content-Type": "application/x-protobuf"}, id="malformed_protobuf"),
        pytest.param(
            b"payload",
            {"Content-Type": "application/x-protobuf", "Content-Encoding": "br"},
            id="unsupported_encoding",
        ),
        pytest.param(
            gzip.compress(b"\x00" * 4096),
            {"Content-Type": "application/x-protobuf", "Content-Encoding": "gzip"},
            id="over_cap_gzip",
        ),
    ],
)
def test_an_export_the_gateway_cannot_read_is_dropped_and_still_answers_200(
    content: bytes, headers: Mapping[str, str], caplog: pytest.LogCaptureFixture
):
    collectors: Final = _Collectors()
    relay: Final = _relay(collectors, _Users(), max_decompressed_bytes=1024)
    with _gateway_env(caller=_SIGNED_IN_CALLER, relay=relay) as (client, _):
        resp = client.post("/claude_code_gateway/v1/logs", content=content, headers=dict(headers))

    assert resp.status_code == 200
    assert resp.content == b""
    assert collectors.received == {}
    assert any(
        record.levelname == "WARNING" and record.getMessage().startswith("Claude Code gateway dropped a logs export")
        for record in caplog.records
    )


def test_the_configured_destinations_receive_the_export_through_the_shared_http_client(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
):
    import litellm
    from litellm.proxy import proxy_server

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setenv("LITELLM_TEST_OTLP_COLLECTOR_AUTH", _COLLECTOR_AUTH)
    collector: Final = respx_mock.post("https://otel-collector.internal.example.com/v1/logs").respond(200)
    audit: Final = respx_mock.post("http://audit.internal.example.com:4318/v1/logs").respond(503)
    with (
        _gateway_env(caller=UserAPIKeyAuth(user_id="user-without-a-row", team_id="team-a")) as (client, _),
        patch.object(proxy_server.proxy_config, "claude_code_gateway", _telemetry_settings()),
    ):
        resp = client.post(
            "/claude_code_gateway/v1/logs",
            content=_tool_decision_export().SerializeToString(),
            headers={"Content-Type": "application/x-protobuf"},
        )

    assert resp.status_code == 200
    assert audit.call_count == 1
    forwarded: Final = collector.calls.last.request
    assert forwarded.headers["authorization"] == _COLLECTOR_AUTH
    assert forwarded.headers["content-type"] == "application/x-protobuf"
    assert ExportLogsServiceRequest.FromString(forwarded.content) == _tool_decision_export(
        _attribute("user.id", "user-without-a-row"), _attribute("user.groups", "team-a")
    )


def test_messages_gated_by_enable_flag():
    with _gateway_env(enabled=False) as (client, _):
        resp = client.post("/claude_code_gateway/v1/messages", json={"model": "claude-sonnet-4-5", "messages": []})
    assert resp.status_code == 404


@pytest.mark.parametrize("headers", [{}, {"anthropic-version": "2023-06-01"}])
def test_gateway_model_discovery_preserves_grants_and_format(
    monkeypatch: pytest.MonkeyPatch, headers: dict[str, str]
) -> None:
    from litellm import Router
    from litellm.proxy import proxy_server
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth

    model_router: Final = Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {"model": f"openai/{name}", "api_key": "local-placeholder"},
            }
            for name in ("discovery-example", "restricted-example")
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", model_router)
    monkeypatch.setattr(proxy_server, "llm_model_list", model_router.model_list)
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "user_model", None)
    monkeypatch.setattr(proxy_server, "general_settings", {"enable_claude_code_gateway": True})
    caller: Final = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        models=["discovery-example"],
    )
    app: Final = FastAPI()
    app.include_router(proxy_server.router)
    app.include_router(gateway_endpoints.router)
    app.dependency_overrides[gateway_endpoints.user_api_key_auth] = lambda: caller
    with TestClient(app) as client:
        standard: Final = client.get("/v1/models", headers=headers)
        gateway: Final = client.get("/claude_code_gateway/v1/models", headers=headers)
        assert standard.status_code == 200, standard.text
        assert gateway.status_code == 200, gateway.text
        assert gateway.json() == standard.json()
        assert [model["id"] for model in gateway.json()["data"]] == ["discovery-example"]
        invalid_scope: Final = client.get("/claude_code_gateway/v1/models?scope=invalid", headers=headers)
        assert invalid_scope.status_code == 400


def test_gateway_model_discovery_requires_authentication() -> None:
    with _gateway_env(real_auth=True) as (client, _), pytest.raises(ProxyException) as exc_info:
        client.get("/claude_code_gateway/v1/models")
    assert exc_info.value.code == "401"


@pytest.mark.parametrize("settings", [{}, {"enable_claude_code_gateway": False}])
def test_gateway_model_discovery_disabled(monkeypatch: pytest.MonkeyPatch, settings: dict[str, bool]) -> None:
    from litellm.proxy import proxy_server

    with _gateway_env(real_auth=True) as (client, _):
        monkeypatch.setattr(proxy_server, "general_settings", settings)
        response: Final = client.get(
            "/claude_code_gateway/v1/models", headers={"Authorization": f"Bearer {_MASTER_KEY}"}
        )
        assert response.status_code == 404, response.text


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["/models", "/v1/models", "/claude_code_gateway/v1/models"])
async def test_gateway_model_discovery_preserves_route_exemptions(monkeypatch: pytest.MonkeyPatch, route: str) -> None:
    from litellm_enterprise.proxy.auth.route_checks import EnterpriseRouteChecks

    import litellm
    from litellm.proxy._types import LiteLLM_TeamTable, UserAPIKeyAuth
    from litellm.proxy.auth.auth_checks import common_checks
    from litellm.proxy.auth.route_checks import RouteChecks

    monkeypatch.setattr(litellm, "max_budget", 1.0)
    result: Final = await common_checks(
        request_body={},
        team_object=LiteLLM_TeamTable(team_id="test-team", spend=150.0, max_budget=100.0),
        user_object=None,
        end_user_object=None,
        global_proxy_spend=2.0,
        general_settings={},
        route=route,
        llm_router=None,
        proxy_logging_obj=MagicMock(),
        valid_token=UserAPIKeyAuth(team_id="test-team"),
        request=MagicMock(),
    )
    assert result is True
    assert RouteChecks.is_unbilled_route(route)
    assert RouteChecks.is_llm_api_route(route)
    monkeypatch.setenv("DISABLE_LLM_API_ENDPOINTS", "true")
    monkeypatch.setenv("DISABLE_ADMIN_ENDPOINTS", "true")
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    EnterpriseRouteChecks.should_call_route(route)
