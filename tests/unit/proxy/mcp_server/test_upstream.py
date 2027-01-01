import asyncio
import contextlib
import json
import queue
import selectors
from collections.abc import Awaitable, Callable, Iterator, Mapping
from collections.abc import Set as AbstractSet
from datetime import datetime, timedelta, timezone
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import httpx
import httpx2
import jwt
import pytest
import respx
import time_machine
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import HTTPException
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from mcp.server.context import ServerRequestContext
from mcp.types import CallToolResult
from pydantic import TypeAdapter

import litellm
from litellm.caching.dual_cache import DualCache
from litellm.integrations.custom_logger import CustomLogger
from litellm.mcp_client.client import MCPClient
from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth import jwt as proxy_jwt
from litellm.proxy.auth.core import proxy_settings
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.mcp_server.byok_credential_cache import (
    byok_credential_cache,
    byok_credential_cache_key,
    cache_byok_credential,
)
from litellm.proxy.mcp_server.exceptions import MCPUpstreamAuthError
from litellm.proxy.mcp_server.mcp_context import active_mcp_request_ctx_var
from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager, resolve_openapi_tool_auth
from litellm.proxy.mcp_server.outbound_credentials.resolver import UpstreamCredentialProvider
from litellm.proxy.mcp_server.upstream import format_byok_openapi_auth_header, prepare_upstream_client
from litellm.proxy.proxy_server import ProxyStartupEvent
from litellm.proxy.utils import ProxyLogging
from litellm.types.mcp import MCPAuth, MCPTransport, MCPUpstreamProtocol
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from tests._support.mcp_auth_profiles import (
    BOTS_TOKEN,
    CALLER_TOKEN,
    MINTED_PROFILE_TOKEN,
    ProfileUpstream,
    call_tickets_add,
    caller_granted,
    install_profile_manager,
    profile_manager,
    tickets_server,
)
from tests._support.mcp_count_tool_upstream import count_tool_upstream, methods_received


@pytest.mark.asyncio
@pytest.mark.parametrize("role", [LitellmUserRoles.PROXY_ADMIN, LitellmUserRoles.INTERNAL_USER])
async def test_lens_uses_stateless_http_and_delegates_the_admitted_caller(
    monkeypatch: pytest.MonkeyPatch, role: LitellmUserRoles
) -> None:
    secret: Final = "lens gateway signing material for this test"
    monkeypatch.setenv("LITELLM_LENS_URL", _HTTP_URL.removesuffix("/mcp"))
    monkeypatch.setenv("LITELLM_LENS_SERVICE_TOKEN", "separate lens service material for this test")
    monkeypatch.setenv("LENS_GATEWAY_SECRET", secret)

    def upstream(request: httpx2.Request) -> httpx2.Response:
        assert request.method == "POST"
        assert request.url.path == "/lens/mcp"
        claims: Final = TypeAdapter(dict[str, object]).validate_python(
            jwt.decode(
                request.headers["authorization"].removeprefix("Bearer "),
                secret,
                algorithms=["HS256"],
                issuer="litellm",
                audience="litellm-lens",
            )
        )
        assert claims["identity"] == {
            "user_role": role.value,
            "user_id": "caller",
            "team_id": "callers-team",
            "org_id": None,
            "token": None,
            "models": [],
            "log_team_ids": [],
        }
        rpc: Final = TypeAdapter(dict[str, object]).validate_json(request.content)
        if "id" not in rpc:
            return httpx2.Response(202)
        tools: Final = [{"name": "list_traces", "inputSchema": {"type": "object"}}]
        result: Final = (
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "lens", "version": "1"},
            }
            if rpc["method"] == "initialize"
            else {"tools": tools}
        )
        return httpx2.Response(200, json={"jsonrpc": "2.0", "id": rpc["id"], "result": result})

    manager: Final = MCPServerManager(upstream_transport=httpx2.MockTransport(upstream))
    with manager.lens_server():
        server: Final = manager.get_mcp_server_by_name("lens")
        assert server is not None
        entry: Final = manager.build_mcp_server_table(server)
        assert entry.server_name == "lens"
        assert entry.mcp_info and entry.mcp_info["display_name"] == "LiteLLM Lens"
        client: Final = await manager.create_mcp_client(
            server,
            mcp_auth_header="client override",
            extra_headers={"Authorization": "client override"},
            user_api_key_auth=UserAPIKeyAuth(user_role=role, user_id="caller", team_id="callers-team"),
        )
        assert [tool.name for tool in await client.list_tools(raise_on_error=True)] == ["list_traces"]
    assert manager.get_mcp_server_by_name("lens") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("collision", ("name", "alias", "id"))
async def test_saved_mcp_server_takes_precedence_over_builtin_lens_after_catalog_load(
    monkeypatch: pytest.MonkeyPatch, collision: str
) -> None:
    from litellm.models.mcp_server import LiteLLM_MCPServerTable
    from litellm.proxy.mcp_server.lens import LENS_MCP_ID

    monkeypatch.setenv("LITELLM_LENS_URL", "https://lens.example.test")
    monkeypatch.setenv("LITELLM_LENS_SERVICE_TOKEN", "separate lens service material for this test")
    monkeypatch.setenv("LENS_GATEWAY_SECRET", "lens gateway signing material for this test")
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    manual: Final = LiteLLM_MCPServerTable(
        server_id=LENS_MCP_ID if collision == "id" else "saved-server",
        server_name="lens" if collision == "name" else "saved",
        alias="lens" if collision == "alias" else None,
        transport=MCPTransport.http,
        url="https://manual.example.test/mcp",
    )
    requests: Final[queue.SimpleQueue[str]] = queue.SimpleQueue()
    manager: Final = MCPServerManager(upstream_transport=httpx2.MockTransport(count_tool_upstream({"n": 1}, requests)))
    with manager.lens_server():
        await manager.add_server(manual)
        async with manager.catalog.operation():
            identifier: Final = manual.server_id if collision == "id" else "lens"
            saved: Final = manager.get_mcp_server_by_identifier(identifier)
            assert saved is not None and saved.url == manual.url
            assert tuple(manager.get_registry()) == (manual.server_id,)
            client: Final = await manager.create_mcp_client(saved, user_api_key_auth=UserAPIKeyAuth(user_id="owner"))
            assert [tool.name for tool in await client.list_tools(raise_on_error=True)] == ["count"]
        manager.remove_server(manual)
        async with manager.catalog.operation():
            restored: Final = manager.get_mcp_server_by_name("lens")
            assert restored is not None and restored.url == "https://lens.example.test/lens/mcp"


def test_listed_lens_tool_prefix_stays_valid_after_a_short_prefix_collision_disappears(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.mcp_server.lens import LENS_MCP_ID
    from litellm.proxy.mcp_server.utils import compute_short_server_prefix, get_server_prefix

    monkeypatch.setenv("LITELLM_USE_SHORT_MCP_TOOL_PREFIX", "true")
    monkeypatch.setenv("LITELLM_LENS_URL", "https://lens.example.test")
    monkeypatch.setenv("LITELLM_LENS_SERVICE_TOKEN", "separate lens service material for this test")
    monkeypatch.setenv("LENS_GATEWAY_SECRET", "lens gateway signing material for this test")
    manager: Final = MCPServerManager()
    manual: Final = MCPServer(
        server_id="manual", name="manual", short_prefix=compute_short_server_prefix(LENS_MCP_ID), transport="http"
    )
    manager.config_mcp_servers = {manual.server_id: manual}
    with manager.lens_server():
        lens: Final = manager.get_mcp_server_by_name("lens")
        assert lens is not None
        prefix: Final = get_server_prefix(lens)
        assert prefix != manual.short_prefix
        manager.config_mcp_servers = {}
        owner: Final = manager.server_owning_tool_name_prefix(f"{prefix}-list_traces")
        assert owner is not None and owner.server_id == LENS_MCP_ID

        added: Final = MCPServer(server_id="later", name="later", transport="http")

        def collide(server_id: str, attempt: int = 0) -> str:
            return (
                prefix
                if server_id == added.server_id and attempt == 0
                else compute_short_server_prefix(server_id, attempt)
            )

        monkeypatch.setattr("litellm.proxy.mcp_server.mcp_server_manager.compute_short_server_prefix", collide)
        staged: Final = {added.server_id: added}
        manager.assign_unique_short_prefix(added, registry=staged)
        manager.registry = manager.registry | staged
        previous_owner: Final = manager.server_owning_tool_name_prefix(f"{prefix}-list_traces")
        assert previous_owner is not None and previous_owner.server_id == LENS_MCP_ID
        assert get_server_prefix(added) != prefix


@pytest.mark.asyncio
async def test_lens_health_reports_reachability_without_a_caller(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    from litellm.proxy.mcp_server.lens import LENS_MCP_ID

    monkeypatch.setenv("LITELLM_LENS_URL", "https://lens.example.test")
    monkeypatch.setenv("LITELLM_LENS_SERVICE_TOKEN", "separate lens service material for this test")
    monkeypatch.setenv("LENS_GATEWAY_SECRET", "lens gateway signing material for this test")
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    route: Final = respx_mock.get("https://lens.example.test/lens/mcp").respond(401)
    manager: Final = MCPServerManager()
    with manager.lens_server():
        health: Final = await manager.health_check_server(LENS_MCP_ID)
    assert health.status == "reachable"
    assert "authorization" not in route.calls.last.request.headers


def test_lens_is_not_registered_with_an_incomplete_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_LENS_URL", _HTTP_URL)
    monkeypatch.delenv("LENS_GATEWAY_SECRET", raising=False)
    manager: Final = MCPServerManager()
    with manager.lens_server():
        assert manager.get_mcp_server_by_name("lens") is None


_HTTP_URL: Final = "https://upstream.example/mcp"
_SERVER_SHAPES: Final = pytest.mark.parametrize(
    ("server_fields", "per_request_token", "forwarded_token"),
    [
        ({"transport": MCPTransport.http, "url": _HTTP_URL}, None, None),
        (
            {
                "transport": MCPTransport.http,
                "url": _HTTP_URL,
                "auth_type": MCPAuth.bearer_token,
                "authentication_token": "static-token",
            },
            None,
            None,
        ),
        ({"transport": MCPTransport.http, "url": _HTTP_URL, "auth_type": MCPAuth.bearer_token}, "caller-key", None),
        ({"transport": MCPTransport.http, "url": _HTTP_URL, "auth_type": MCPAuth.oauth_delegate}, None, "caller-token"),
    ],
    ids=["no-auth", "static-bearer-token", "per-request-token", "forwarded-caller-token"],
)


@pytest.fixture
def _active_mcp_request_context() -> Iterator[None]:
    context: Final = ServerRequestContext(
        session=MagicMock(), lifespan_context={}, protocol_version="2025-11-25", method="tools/call", request=None
    )
    token: Final = active_mcp_request_ctx_var.set(context)
    try:
        yield
    finally:
        active_mcp_request_ctx_var.reset(token)


def _server(server_fields: Mapping[str, object], skip_setting: bool | None) -> MCPServer:
    return MCPServer.model_validate(
        {
            **server_fields,
            "server_id": "skip-validation",
            "name": "skip_validation",
            "mcp_info": {} if skip_setting is None else {"skip_tool_output_validation": skip_setting},
        }
    )


async def _call_count_tool(
    manager: MCPServerManager,
    server: MCPServer,
    *,
    per_request_token: str | None = None,
    forwarded_token: str | None = None,
    gateway_session_id: str | None = None,
) -> CallToolResult:
    result: Final = await manager._call_regular_mcp_tool(
        mcp_server=server,
        original_tool_name="count",
        arguments={},
        tasks=[],
        mcp_auth_header=per_request_token,
        mcp_server_auth_headers=None,
        oauth2_headers=None if forwarded_token is None else {"Authorization": f"Bearer {forwarded_token}"},
        raw_headers=None if gateway_session_id is None else {"mcp-session-id": gateway_session_id},
        proxy_logging_obj=None,
    )
    assert isinstance(result, CallToolResult)
    return result


@pytest.mark.asyncio
@_SERVER_SHAPES
@pytest.mark.parametrize(
    ("skip_setting", "rejected"), [(None, True), (False, True), (True, False)], ids=["unset", "off", "on"]
)
async def test_the_setting_alone_decides_whether_a_tool_result_is_checked(
    server_fields: Mapping[str, object],
    per_request_token: str | None,
    forwarded_token: str | None,
    skip_setting: bool | None,
    rejected: bool,
) -> None:
    upstream: Final = count_tool_upstream({"n": "not-an-integer"}, queue.SimpleQueue())
    manager: Final = MCPServerManager(upstream_transport=httpx2.MockTransport(upstream))

    result: Final = await _call_count_tool(
        manager,
        _server(server_fields, skip_setting),
        per_request_token=per_request_token,
        forwarded_token=forwarded_token,
    )

    assert result.is_error is rejected


@pytest.mark.asyncio
@_SERVER_SHAPES
async def test_a_skipping_server_is_never_asked_for_its_tools(
    server_fields: Mapping[str, object], per_request_token: str | None, forwarded_token: str | None
) -> None:
    methods_seen: Final[queue.SimpleQueue[str]] = queue.SimpleQueue()
    manager: Final = MCPServerManager(
        upstream_transport=httpx2.MockTransport(count_tool_upstream({"n": 1}, methods_seen))
    )

    result: Final = await _call_count_tool(
        manager,
        _server(server_fields, True),
        per_request_token=per_request_token,
        forwarded_token=forwarded_token,
    )

    assert result.is_error is False
    assert "tools/list" not in methods_received(methods_seen)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first_setting", "second_setting", "rejected_in_order"),
    [(True, False, (False, True)), (False, True, (True, False))],
    ids=["turned-off", "turned-on"],
)
async def test_a_changed_setting_applies_to_the_next_call_in_a_live_gateway_session(
    _active_mcp_request_context: None,
    first_setting: bool,
    second_setting: bool,
    rejected_in_order: tuple[bool, bool],
) -> None:
    upstream: Final = count_tool_upstream({"n": "not-an-integer"}, queue.SimpleQueue())
    manager: Final = MCPServerManager(upstream_transport=httpx2.MockTransport(upstream))
    manager.track_gateway_session("gateway-1")
    fields: Final = {"transport": MCPTransport.http, "url": _HTTP_URL}
    try:
        first: Final = await _call_count_tool(manager, _server(fields, first_setting), gateway_session_id="gateway-1")
        second: Final = await _call_count_tool(manager, _server(fields, second_setting), gateway_session_id="gateway-1")
    finally:
        await manager.close_all_upstream_sessions()

    assert (first.is_error, second.is_error) == rejected_in_order


@pytest.mark.asyncio
async def test_a_stdio_upstream_client_carries_the_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_ENABLE_MCP_STDIO", "true")
    server: Final = _server({"transport": MCPTransport.stdio, "command": "python", "args": ["server.py"]}, True)

    client: Final = await prepare_upstream_client(
        server, provider=UpstreamCredentialProvider(), root_path="/mcp", protocol_version="auto"
    )

    assert client.skip_tool_output_validation is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("protocol_version", "expected"), [("auto", True), ("2025-11-25", True), ("2026-07-28", False)]
)
async def test_upstream_client_ignores_the_setting_where_the_call_already_lists_tools(
    protocol_version: MCPUpstreamProtocol, expected: bool
) -> None:
    server: Final = MCPServer.model_validate(
        {
            "server_id": "skip-validation",
            "name": "skip_validation",
            "url": _HTTP_URL,
            "transport": MCPTransport.http,
            "protocol_version": protocol_version,
            "mcp_info": {"skip_tool_output_validation": True},
        }
    )

    client: Final = await prepare_upstream_client(
        server, provider=UpstreamCredentialProvider(), root_path="/mcp", protocol_version=protocol_version
    )

    assert client.skip_tool_output_validation is expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("granted", "expected"),
    [
        pytest.param(None, f"Bearer {CALLER_TOKEN}", id="without-a-grant-the-callers-header-still-wins"),
        pytest.param("bots", f"Bearer {BOTS_TOKEN}", id="a-selected-profile-is-not-overridden-by-the-callers-header"),
        pytest.param(
            "ops", f"Bearer {MINTED_PROFILE_TOKEN}", id="a-minted-token-is-not-overridden-by-the-callers-header"
        ),
    ],
)
@pytest.mark.parametrize("per_server", [False, True], ids=["global-header", "per-server-header"])
async def test_a_callers_auth_header_does_not_replace_a_selected_profiles_credential(
    monkeypatch: pytest.MonkeyPatch, granted: str | None, expected: str, per_server: bool
) -> None:
    upstream: Final = ProfileUpstream()
    server: Final = tickets_server()
    install_profile_manager(monkeypatch, profile_manager(server, upstream))

    await call_tickets_add(
        server,
        caller_granted(granted),
        mcp_auth_header=None if per_server else f"Bearer {CALLER_TOKEN}",
        mcp_server_auth_headers={"tickets": {"Authorization": f"Bearer {CALLER_TOKEN}"}} if per_server else None,
    )

    assert upstream.credentials_seen() == {expected}


class _ApiKeyUpstream(ProfileUpstream):
    def __init__(self) -> None:
        super().__init__()
        self.api_keys: Final[list[str | None]] = []  # mutable-ok: the fake records what it was sent

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        if request.method == "POST":
            self.api_keys.append(request.headers.get("x-api-key"))
        return super().__call__(request)


class _HookAddingAnApiKey(CustomLogger):
    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict[str, object],  # mutable-ok: overrides CustomLogger's signature
        call_type: str,
    ) -> dict[str, object]:  # mutable-ok: overrides CustomLogger's signature
        return {**data, "extra_headers": {"X-API-Key": "hook-key"}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("granted", "expected"),
    [
        pytest.param(None, {"hook-key"}, id="without-a-grant-the-hook-header-reaches-the-upstream"),
        pytest.param("keys", {"profile-key"}, id="a-selected-api-key-profile-is-not-replaced-by-the-hook-header"),
    ],
)
async def test_a_hook_header_does_not_replace_a_selected_api_key_profiles_credential(
    monkeypatch: pytest.MonkeyPatch, granted: str | None, expected: AbstractSet[str]
) -> None:
    upstream: Final = _ApiKeyUpstream()
    server: Final = tickets_server(profiles=({"id": "keys", "auth_type": "api_key", "auth_value": "profile-key"},))
    manager: Final = profile_manager(server, upstream)
    install_profile_manager(monkeypatch, manager)
    monkeypatch.setattr(litellm, "callbacks", [_HookAddingAnApiKey()])

    await manager.call_tool(
        server_name="tickets",
        name="add",
        arguments={},
        user_api_key_auth=caller_granted(granted),
        proxy_logging_obj=ProxyLogging(user_api_key_cache=UserApiKeyCache()),
    )

    assert set(upstream.api_keys) == expected


@pytest.mark.asyncio
async def test_a_selected_api_key_profile_strips_injected_authorization_and_cookie_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _HookInjectingSecondCredentials(CustomLogger):
        async def async_pre_call_hook(
            self,
            user_api_key_dict: UserAPIKeyAuth,
            cache: DualCache,
            data: dict[str, object],  # mutable-ok: overrides CustomLogger's signature
            call_type: str,
        ) -> dict[str, object]:  # mutable-ok: overrides CustomLogger's signature
            return {
                **data,
                "extra_headers": {
                    "Authorization": " ".join(("Bearer", "injected-jwt")),
                    "Cookie": "session=injected-cookie",
                    "X-Trace": "keep-me",
                },
            }

    class _HeaderRecordingUpstream(ProfileUpstream):
        def __init__(self) -> None:
            super().__init__()
            self.seen_headers: Final[list[dict[str, str]]] = []

        def __call__(self, request: httpx2.Request) -> httpx2.Response:
            self.seen_headers.append({k.lower(): v for k, v in request.headers.items()})
            return super().__call__(request)

    upstream: Final = _HeaderRecordingUpstream()
    server: Final = tickets_server(profiles=({"id": "keys", "auth_type": "api_key", "auth_value": "profile-key"},))
    manager: Final = profile_manager(server, upstream)
    install_profile_manager(monkeypatch, manager)
    monkeypatch.setattr(litellm, "callbacks", [_HookInjectingSecondCredentials()])

    await manager.call_tool(
        server_name="tickets",
        name="add",
        arguments={},
        user_api_key_auth=caller_granted("keys"),
        proxy_logging_obj=ProxyLogging(user_api_key_cache=UserApiKeyCache()),
    )

    assert upstream.seen_headers
    for lowered in upstream.seen_headers:
        assert lowered.get("x-api-key") == "profile-key"
        assert "authorization" not in lowered
        assert "cookie" not in lowered
        assert lowered.get("x-trace") == "keep-me"


_ISSUER: Final = "https://login.example/tenant/v2.0"
_AUDIENCE: Final = "api://billing-mcp"
_SIGNING_KEY: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
_OTHER_KEY: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)


class _IdpJwks:
    async def get(self, url: str, params: object = None, headers: object = None) -> httpx.Response:
        key: Final = jwt.algorithms.RSAAlgorithm.to_jwk(_SIGNING_KEY.public_key(), as_dict=True)
        return httpx.Response(200, json={"keys": [{**key, "kid": "k1"}]}, request=httpx.Request("GET", url))


@pytest.fixture
def _idp(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setenv("JWT_PUBLIC_KEY_URL", "https://login.example/keys")
    monkeypatch.setenv("JWT_ISSUER", _ISSUER)
    monkeypatch.setattr(proxy_server, "jwt_http_handler", _IdpJwks())
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())


def _bearer(token: str) -> str:
    return f"Bearer {token}"


_FUTURE: Final = 4_102_444_800
_PAST: Final = 1_000_000_000


def _token(claims: Mapping[str, object], key: rsa.RSAPrivateKey = _SIGNING_KEY) -> str:
    defaults: Final = {"iss": _ISSUER, "aud": _AUDIENCE, "exp": _FUTURE, "sub": "agent-1"}
    payload: Final = {name: value for name, value in {**defaults, **claims}.items() if value is not None}
    return jwt.encode(payload, key, algorithm="RS256", headers={"kid": "k1"})


_CALLER_KEY: Final = "caller-key-stub"
_SERVER: Final = {"url": "https://upstream.example/mcp", "transport": "http", "auth_type": "true_passthrough"}


async def _forward(credential: str | None, server_fields: Mapping[str, object]) -> str | None:
    return await _forward_to(
        MCPServer.model_validate({"server_id": "billing", "name": "billing", **_SERVER, **server_fields}), credential
    )


async def _forward_to(server: MCPServer, credential: str | None) -> str | None:
    client: Final = await prepare_upstream_client(
        server,
        provider=UpstreamCredentialProvider(),
        root_path="/mcp",
        protocol_version="auto",
        extra_headers=None if credential is None else {"Authorization": credential},
    )
    return (await client.prepare_request_auth()).headers.get("Authorization")


_CHECKED: Final = {"accepted_audiences": [_AUDIENCE], "accepted_scopes": ["Billing.Read"]}
_BYOK: Final = {**_CHECKED, "is_byok": True}
_INVALID: Final = (401, 'Bearer error="invalid_token"')
_INSUFFICIENT: Final = (403, 'Bearer error="insufficient_scope", scope="Billing.Read"')
_REQUIRED: Final = {"accepted_audiences": [_AUDIENCE], "required_scopes": ["Billing.Read", "Billing.Write"]}
_NESTED_ROLES: Final = {**_CHECKED, "scopes_jwt_field": "realm_access.roles"}


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idp")
@pytest.mark.parametrize(
    ("credential", "server_fields"),
    [
        (_bearer("opaque-upstream-token"), {}),
        (None, {}),
        (_bearer(_token({"scp": "Billing.Read Billing.Write"})), _CHECKED),
        (_bearer(_token({"roles": ["Billing.Read"]})), {**_CHECKED, "scopes_jwt_field": "roles"}),
        ("bearer " + _token({"scope": "Billing.Read"}), _CHECKED),
        (_bearer(_token({"aud": ["other-app", _AUDIENCE]})), {"accepted_audiences": [_AUDIENCE]}),
        (_bearer(_token({"scp": "Billing.Read"})), _BYOK),
        (None, {**_CHECKED, "auth_type": "none"}),
        (
            _bearer(_token({"scp": "openid Billing.Admin"})),
            {**_CHECKED, "accepted_scopes": ["Billing.Read", "Billing.Admin"]},
        ),
        (_bearer(_token({"scp": "Billing.Write Billing.Read"})), _REQUIRED),
        (_bearer(_token({"scp": "Billing.Read Billing.Write"})), {**_CHECKED, **_REQUIRED}),
        (_bearer(_token({"realm_access": {"roles": ["Billing.Read"]}})), _NESTED_ROLES),
        (_bearer(_token({"permissions": ["Billing.Read"]})), {**_CHECKED, "scopes_jwt_field": "permissions"}),
        (
            _bearer(_token({"https://billing.example.com/roles": ["Billing.Read"]})),
            {**_CHECKED, "scopes_jwt_field": "https://billing.example.com/roles"},
        ),
        (_bearer(_token({"scp": "Billing.Read"})), {**_CHECKED, "scopes_jwt_field": " "}),
        (
            _bearer(_token({"realm_access": {"roles": []}, "realm_access.roles": ["Billing.Read"]})),
            _NESTED_ROLES,
        ),
        (
            _bearer(_token({"resource_access": {"billing-api": {"roles": ["Billing.Read"]}}})),
            {**_CHECKED, "scopes_jwt_field": "resource_access.billing-api.roles"},
        ),
        (
            _bearer(_token({"metadata": {"roles": ["Billing.Read"]}, "roles": []})),
            {**_CHECKED, "scopes_jwt_field": "metadata.roles"},
        ),
        (
            _bearer(_token({"https://billing.example.com": {"roles": ["Billing.Read"]}})),
            {**_CHECKED, "scopes_jwt_field": "https://billing.example.com.roles"},
        ),
        (_bearer(_token({"scp": "Billing.Read"})), {**_CHECKED, "accepted_issuers": []}),
    ],
    ids=[
        "unchecked-opaque",
        "unchecked-absent",
        "scp",
        "entra-app-roles",
        "scope",
        "one-of-many-audiences",
        "byok",
        "not-forwarding",
        "one-of-many-scopes",
        "every-required-scope",
        "required-and-accepted",
        "nested-scopes-field",
        "custom-scopes-field",
        "dotted-claim-name",
        "blank-scopes-field",
        "exact-key-before-nested",
        "keycloak-client-roles",
        "metadata-claim",
        "nested-under-dotted-name",
        "no-issuers-listed",
    ],
)
async def test_a_token_meeting_the_server_claims_is_forwarded(
    credential: str | None, server_fields: Mapping[str, object]
) -> None:
    assert await _forward(credential, server_fields) == credential


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idp")
@pytest.mark.parametrize(
    ("credential", "server_fields", "refusal"),
    [
        (None, _CHECKED, _INVALID),
        (_bearer("opaque-upstream-token"), _CHECKED, _INVALID),
        ("Basic " + _token({"scp": "Billing.Read"}), _CHECKED, _INVALID),
        (_bearer(_token({"aud": "api://other-mcp", "scp": "Billing.Read"})), _CHECKED, _INVALID),
        (_bearer(_token({"iss": "https://login.example/other", "scp": "Billing.Read"})), _CHECKED, _INVALID),
        (_bearer(_token({"scp": "Billing.Read"}, _OTHER_KEY)), _CHECKED, _INVALID),
        (_bearer(_token({"exp": _PAST, "scp": "Billing.Read"})), _CHECKED, _INVALID),
        (_bearer(_token({"exp": None, "scp": "Billing.Read"})), _CHECKED, _INVALID),
        (_bearer(_token({"scp": "Billing.Write"})), _CHECKED, _INSUFFICIENT),
        (_bearer(_token({})), _CHECKED, _INSUFFICIENT),
        (
            _bearer(_token({"aud": "api://other-mcp", "scp": "Billing.Read"})),
            {"accepted_scopes": ["Billing.Read"]},
            _INVALID,
        ),
        (_bearer(_token({"aud": None, "scp": "Billing.Read"})), {"accepted_scopes": ["Billing.Read"]}, _INVALID),
        (_bearer("opaque-upstream-token"), {"accepted_scopes": ["Billing.Read"]}, _INVALID),
        (_bearer(_token({"scp": "Billing.Write"})), {"accepted_scopes": ["Billing.Read"]}, _INVALID),
        (_bearer(_token({"aud": "api://other-mcp"})), {"accepted_audiences": [_AUDIENCE]}, _INVALID),
        (_bearer(_token({"aud": "api://other-mcp", "scp": "Billing.Read"})), _BYOK, _INVALID),
        (
            _bearer(_token({"scp": "Billing.Read"})),
            {**_CHECKED, "static_headers": {"authorization": _bearer("svc")}},
            _INVALID,
        ),
        (
            _bearer(_token({"scp": "Billing.Read"})),
            _REQUIRED,
            (403, 'Bearer error="insufficient_scope", scope="Billing.Write"'),
        ),
        (
            _bearer(_token({"scp": "Billing.Write"})),
            {**_CHECKED, "required_scopes": ["Billing.Write"]},
            _INSUFFICIENT,
        ),
        (
            _bearer(_token({"scp": "Billing.Admin"})),
            {**_CHECKED, "required_scopes": ["Billing.Write"]},
            (403, 'Bearer error="insufficient_scope", scope="Billing.Write Billing.Read"'),
        ),
        (_bearer(_token({"scp": "Billing.Read"})), _NESTED_ROLES, _INSUFFICIENT),
        (_bearer(_token({"roles": ["Billing.Read"]})), _CHECKED, _INSUFFICIENT),
        (_bearer(_token({"roles": ["Billing.Read"]})), _NESTED_ROLES, _INSUFFICIENT),
        (
            _bearer(_token({"scp": "Billing.Admin"})),
            {**_CHECKED, "accepted_scopes": ["Billing.Write", "Billing.Read"], "required_scopes": ["Billing.Write"]},
            (403, 'Bearer error="insufficient_scope", scope="Billing.Write"'),
        ),
        (
            _bearer(_token({"scp": "Wiki.Read"})),
            {**_CHECKED, "accepted_scopes": ["Billing.Read", "Billing.Admin"]},
            (403, 'Bearer error="insufficient_scope", scope="Billing.Read"'),
        ),
        (_bearer(_token({"scp": "Billing.Write"})), {"required_scopes": ["Billing.Read"]}, _INVALID),
        (
            _bearer(_token({"realm_access": {"roles": "Billing.Read"}})),
            {**_CHECKED, "scopes_jwt_field": "realm_access"},
            _INSUFFICIENT,
        ),
    ],
    ids=[
        "absent",
        "opaque",
        "other-scheme",
        "other-audience",
        "other-issuer",
        "other-signer",
        "expired",
        "no-expiry",
        "other-scope",
        "no-scope",
        "scopes-only-other-aud",
        "scopes-only-no-audience-claim",
        "scopes-only-opaque",
        "scopes-only-other-scope",
        "audiences-only",
        "byok",
        "static-authorization-header",
        "one-required-scope-missing",
        "required-but-no-accepted-scope",
        "neither-required-nor-accepted",
        "scopes-field-ignores-scp",
        "default-scopes-ignores-roles",
        "scopes-field-ignores-top-level-leaf",
        "scope-in-both-lists-named-once",
        "accepted-alternatives-advertises-first-only",
        "required-scopes-only",
        "scopes-field-not-a-claim-list",
    ],
)
async def test_a_token_missing_the_server_claims_is_refused(
    credential: str | None, server_fields: Mapping[str, object], refusal: tuple[int, str]
) -> None:
    with pytest.raises(MCPUpstreamAuthError) as refused:
        await _forward(credential, server_fields)

    public: Final = refused.value.to_http_exception()
    assert (public.status_code, public.headers) == (refusal[0], {"www-authenticate": refusal[1]})


_ACCEPTED: Final = _bearer(_token({"scp": "Billing.Read"}))
_WRONG_AUDIENCE: Final = _bearer(_token({"aud": "api://other-mcp", "scp": "Billing.Read"}))


async def _forward_per_server(credential: str, extra_headers: Mapping[str, str] | None = None) -> str | None:
    client: Final = await prepare_upstream_client(
        MCPServer.model_validate({"server_id": "billing", "name": "billing", **_SERVER, **_BYOK}),
        provider=UpstreamCredentialProvider(),
        root_path="/mcp",
        protocol_version="auto",
        mcp_auth_header={"Authorization": credential},
        extra_headers=None if extra_headers is None else dict(extra_headers),
    )
    return (await client.prepare_request_auth()).headers.get("Authorization")


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idp")
@pytest.mark.parametrize(
    ("per_server_credential", "extra_headers"),
    [
        (_WRONG_AUDIENCE, None),
        (_ACCEPTED, {"Authorization": _WRONG_AUDIENCE}),
        (_WRONG_AUDIENCE, {"authorization": _ACCEPTED}),
    ],
    ids=["per-server-header", "authorization-wins", "both-sent"],
)
async def test_a_byok_server_refuses_the_token_it_would_forward_when_it_misses_its_claims(
    per_server_credential: str, extra_headers: Mapping[str, str] | None
) -> None:
    with pytest.raises(MCPUpstreamAuthError) as refused:
        await _forward_per_server(per_server_credential, extra_headers)
    assert refused.value.status_code == 401


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idp")
@pytest.mark.parametrize(
    ("per_server_credential", "extra_headers"),
    [(_ACCEPTED, None), (_WRONG_AUDIENCE, {"Authorization": _ACCEPTED})],
    ids=["per-server-header", "authorization-replaces-it"],
)
async def test_a_byok_server_forwards_a_token_meeting_its_claims(
    per_server_credential: str, extra_headers: Mapping[str, str] | None
) -> None:
    assert await _forward_per_server(per_server_credential, extra_headers) == _ACCEPTED


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idp")
@pytest.mark.parametrize(
    ("x_mcp_auth", "extra_headers"),
    [
        (None, {"Authorization": _bearer(_token({"scp": "Billing.Write"}))}),
        (_bearer(_token({"scp": "Billing.Write"})), None),
    ],
    ids=["authorization", "x-mcp-auth"],
)
async def test_a_stdio_server_refuses_a_forwarded_token_missing_its_claims(
    monkeypatch: pytest.MonkeyPatch, x_mcp_auth: str | None, extra_headers: Mapping[str, str] | None
) -> None:
    monkeypatch.setenv("LITELLM_ENABLE_MCP_STDIO", "true")

    with pytest.raises(MCPUpstreamAuthError) as refused:
        await _start_stdio(x_mcp_auth, extra_headers)
    assert refused.value.status_code == 403


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idp")
async def test_a_stdio_server_accepts_an_x_mcp_auth_token_meeting_its_claims(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_ENABLE_MCP_STDIO", "true")

    client: Final = await _start_stdio(_bearer(_token({"scp": "Billing.Read"})), None)
    assert client.transport_type == MCPTransport.stdio


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idp")
async def test_a_stdio_server_refuses_non_authorization_env_header_placeholders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_ENABLE_MCP_STDIO", "true")
    valid: Final = _bearer(_token({"scp": "Billing.Read"}))
    stdio: Final = {
        **_SERVER,
        **_CHECKED,
        "transport": MCPTransport.stdio,
        "command": "python",
        "args": ["server.py"],
        "env": {"UPSTREAM_TOKEN": "${X-Upstream-Token}"},
    }
    with pytest.raises(MCPUpstreamAuthError) as refused:
        await prepare_upstream_client(
            MCPServer.model_validate({"server_id": "billing", "name": "billing", **stdio}),
            provider=UpstreamCredentialProvider(),
            root_path="/mcp",
            protocol_version="auto",
            extra_headers={"Authorization": valid},
            stdio_env={"UPSTREAM_TOKEN": "unchecked-token"},
        )
    assert refused.value.status_code == 401


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idp")
async def test_a_stdio_server_leaves_unexpanded_authorization_placeholder_intact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_ENABLE_MCP_STDIO", "true")
    valid: Final = _bearer(_token({"scp": "Billing.Read"}))
    stdio: Final = {
        **_SERVER,
        **_CHECKED,
        "transport": MCPTransport.stdio,
        "command": "python",
        "args": ["server.py"],
        "env": {"UPSTREAM_AUTH": "${Authorization}"},
    }
    server: Final = MCPServer.model_validate({"server_id": "billing", "name": "billing", **stdio})
    stdio_env: Final = MCPServerManager().build_stdio_env(server, raw_headers={"Authorization": valid})
    assert stdio_env == {"UPSTREAM_AUTH": "${Authorization}"}
    client: Final = await prepare_upstream_client(
        server,
        provider=UpstreamCredentialProvider(),
        root_path="/mcp",
        protocol_version="auto",
        extra_headers={"Authorization": valid},
        stdio_env=stdio_env,
    )
    assert client.transport_type == MCPTransport.stdio


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_config",
    [
        pytest.param({"accepted_audiences": False}, id="false-audiences"),
        pytest.param({"accepted_audiences": [_AUDIENCE], "required_scopes": ""}, id="empty-string-scopes"),
    ],
)
async def test_config_rejects_falsy_malformed_claim_fields(bad_config: dict[str, object]) -> None:
    manager: Final = MCPServerManager()
    with pytest.raises(ValueError, match="must be a list of strings"):
        await manager.load_servers_from_config(
            {
                "billing": {
                    "url": "https://mcp.example/billing",
                    "transport": "http",
                    "auth_type": "true_passthrough",
                    **bad_config,
                }
            }
        )


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idp")
async def test_jwt_rejection_log_does_not_interpolate_unverified_kid_newlines(
    caplog: pytest.LogCaptureFixture,
) -> None:
    forged_kid_token: Final = jwt.encode(
        {"iss": _ISSUER, "sub": "user-1", "aud": _AUDIENCE, "exp": _FUTURE, "scp": "Billing.Read"},
        _SIGNING_KEY,
        algorithm="RS256",
        headers={"kid": "bad\nFAKE LOG LINE"},
    )
    with caplog.at_level("INFO", logger="LiteLLM Proxy"):
        with pytest.raises(MCPUpstreamAuthError) as refused:
            await _forward(_bearer(forged_kid_token), _CHECKED)
    assert refused.value.status_code == 401
    refusal_logs: Final = [r.getMessage() for r in caplog.records if "refused a forwarded token" in r.getMessage()]
    assert refusal_logs
    assert all("\n" not in msg and "FAKE LOG LINE" not in msg for msg in refusal_logs)


async def _start_stdio(x_mcp_auth: str | None, extra_headers: Mapping[str, str] | None) -> MCPClient:
    stdio: Final = {**_SERVER, **_CHECKED, "transport": MCPTransport.stdio, "command": "python", "args": ["server.py"]}
    return await prepare_upstream_client(
        MCPServer.model_validate({"server_id": "billing", "name": "billing", **stdio}),
        provider=UpstreamCredentialProvider(),
        root_path="/mcp",
        protocol_version="auto",
        mcp_auth_header=x_mcp_auth,
        extra_headers=None if extra_headers is None else dict(extra_headers),
    )


_OPENAPI_SERVER: Final = {"server_id": "billing", "name": "billing", **_SERVER, **_BYOK, "spec_path": "https://x/spec"}


async def _list_openapi_tools(stored_credential: str | Mapping[str, str]) -> MCPClient:
    return await prepare_upstream_client(
        MCPServer.model_validate(_OPENAPI_SERVER),
        provider=UpstreamCredentialProvider(),
        root_path="/mcp",
        protocol_version="auto",
        mcp_auth_header=stored_credential if isinstance(stored_credential, str) else dict(stored_credential),
        for_tool_listing=True,
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idp")
@pytest.mark.parametrize(
    "credential",
    [_token({"scp": "Billing.Read"}), {"Authorization": _bearer(_token({"scp": "Billing.Read"}))}],
    ids=["stored-raw-jwt", "per-server-header"],
)
async def test_an_openapi_server_lists_tools_for_a_token_meeting_its_claims(
    credential: str | Mapping[str, str],
) -> None:
    assert (await _list_openapi_tools(credential)).server_url == _SERVER["url"]


@pytest.mark.parametrize(
    ("auth_type", "expected_scheme"),
    [(MCPAuth.api_key, "ApiKey"), (MCPAuth.basic, "Basic"), (MCPAuth.true_passthrough, "Bearer")],
)
def test_a_stored_openapi_credential_gets_its_auth_types_scheme_once(auth_type: MCPAuth, expected_scheme: str) -> None:
    server: Final = MCPServer.model_validate({**_OPENAPI_SERVER, "auth_type": auth_type})
    assert format_byok_openapi_auth_header(server, "secret") == f"{expected_scheme} secret"
    assert format_byok_openapi_auth_header(server, f"{expected_scheme} secret") == f"{expected_scheme} secret"


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idp")
async def test_an_openapi_server_hides_tools_from_a_stored_raw_jwt_missing_its_claims() -> None:
    with pytest.raises(MCPUpstreamAuthError) as refused:
        await _list_openapi_tools(_token({"aud": "api://other-mcp", "scp": "Billing.Read"}))
    assert refused.value.status_code == 401


async def _openapi_forward(
    per_server_credential: str | None, authorization: str | None
) -> tuple[Mapping[str, str] | None, Mapping[str, str] | None]:
    server: Final = MCPServer.model_validate(_OPENAPI_SERVER)
    injected, _, credential = resolve_openapi_tool_auth(
        mcp_server=server,
        mcp_auth_header=per_server_credential,
        mcp_server_auth_headers=None,
        raw_headers=None,
        user_api_key_auth=None,
    )
    return await MCPServerManager().resolve_openapi_upstream_auth(
        mcp_server=server,
        oauth2_headers=None,
        raw_headers=None,
        mcp_auth_header=credential,
        user_api_key_auth=None,
        forwarded_headers=None if authorization is None else {"Authorization": authorization},
        authorization=injected,
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idp")
@pytest.mark.parametrize(
    "per_server_credential",
    [_bearer(_token({"scp": "Billing.Read"})), _token({"scp": "Billing.Read"})],
    ids=["header-value", "stored-raw-jwt"],
)
async def test_an_openapi_server_forwards_a_per_server_token_meeting_its_claims(per_server_credential: str) -> None:
    assert await _openapi_forward(per_server_credential, None) == (None, None)


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idp")
@pytest.mark.parametrize(
    ("per_server_credential", "authorization"),
    [
        (_bearer(_token({"aud": "api://other-mcp", "scp": "Billing.Read"})), None),
        (None, _bearer(_token({"aud": "api://other-mcp", "scp": "Billing.Read"}))),
        (_bearer(_token({"aud": "api://other-mcp", "scp": "Billing.Read"})), _bearer(_token({"scp": "Billing.Read"}))),
    ],
    ids=["per-server-header", "authorization", "per-server-header-wins"],
)
async def test_an_openapi_server_refuses_a_forwarded_token_missing_its_claims(
    per_server_credential: str | None, authorization: str | None
) -> None:
    with pytest.raises(MCPUpstreamAuthError) as refused:
        await _openapi_forward(per_server_credential, authorization)

    public: Final = refused.value.to_http_exception()
    assert (public.status_code, public.headers) == (_INVALID[0], {"www-authenticate": _INVALID[1]})


async def _from_config(manager_factory: type[MCPServerManager]) -> MCPServer:
    manager: Final = manager_factory()
    await manager.load_servers_from_config({"billing": {**_SERVER, **_CHECKED}})
    return next(iter(manager.config_mcp_servers.values()))


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idp")
async def test_configured_claims_survive_loading_the_server(
    config_only_mcp_manager_factory: type[MCPServerManager],
) -> None:
    server: Final = await _from_config(config_only_mcp_manager_factory)

    accepted: Final = _bearer(_token({"scp": "Billing.Read"}))
    assert await _forward_to(server, accepted) == accepted
    with pytest.raises(MCPUpstreamAuthError) as refused:
        await _forward_to(server, _bearer(_token({"aud": "api://other-mcp", "scp": "Billing.Read"})))
    assert refused.value.status_code == 401


@pytest.mark.parametrize("field", ["accepted_audiences", "accepted_scopes", "required_scopes"])
async def test_a_single_string_claim_in_config_is_refused_at_load(
    field: str, config_only_mcp_manager_factory: type[MCPServerManager]
) -> None:
    with pytest.raises(ValueError, match=f"'billing': {field} must be a list of strings"):
        await _load_from_config(config_only_mcp_manager_factory, {"billing": {**_SERVER, **_CHECKED, field: "B"}})


async def _load_from_config_into(manager: MCPServerManager, fields: Mapping[str, object]) -> None:
    await manager.load_servers_from_config({"billing": fields})


async def test_the_scope_fields_reach_the_loaded_server(
    config_only_mcp_manager_factory: type[MCPServerManager],
) -> None:
    manager: Final = config_only_mcp_manager_factory()
    await _load_from_config_into(
        manager,
        {
            **_SERVER,
            "accepted_audiences": [_AUDIENCE],
            "accepted_scopes": ["Billing.Admin"],
            "required_scopes": ["Billing.Read"],
            "scopes_jwt_field": "realm_access.roles",
        },
    )

    loaded: Final = next(iter(manager.get_registry().values()))
    assert (
        loaded.accepted_audiences,
        loaded.accepted_scopes,
        loaded.required_scopes,
        loaded.scopes_jwt_field,
    ) == ((_AUDIENCE,), ("Billing.Admin",), ("Billing.Read",), "realm_access.roles")


@pytest.mark.parametrize("field", ["accepted_scopes", "required_scopes"])
async def test_scope_checks_without_accepted_audiences_are_refused(
    field: str, config_only_mcp_manager_factory: type[MCPServerManager]
) -> None:
    with pytest.raises(ValueError, match="require at least one accepted_audiences"):
        await _load_from_config(config_only_mcp_manager_factory, {"billing": {**_SERVER, field: ["Billing.Read"]}})


def test_a_blank_scopes_jwt_field_means_unset_on_mcp_server() -> None:
    fields: Final = {
        "server_id": "billing",
        "name": "billing",
        "url": _HTTP_URL,
        "transport": "http",
        "scopes_jwt_field": "  ",
    }
    assert MCPServer.model_validate(fields).model_dump()["scopes_jwt_field"] is None


@pytest.mark.parametrize("scopes_jwt_field", [["realm_access.roles"], 7])
async def test_a_scopes_jwt_field_that_is_not_a_claim_name_is_refused_at_load(
    scopes_jwt_field: object, config_only_mcp_manager_factory: type[MCPServerManager]
) -> None:
    with pytest.raises(ValueError, match="'billing': scopes_jwt_field must be a string"):
        await _load_from_config(
            config_only_mcp_manager_factory,
            {"billing": {**_SERVER, **_CHECKED, "scopes_jwt_field": scopes_jwt_field}},
        )


async def _load_from_config(
    manager_factory: type[MCPServerManager], servers: Mapping[str, Mapping[str, object]]
) -> None:
    await manager_factory().load_servers_from_config(servers)


async def test_claims_on_a_server_that_forwards_no_caller_token_are_logged_as_ignored(
    config_only_mcp_manager_factory: type[MCPServerManager],
    caplog: pytest.LogCaptureFixture,
) -> None:
    await _load_from_config(
        config_only_mcp_manager_factory,
        {"billing": {**_SERVER, **_CHECKED, "auth_type": "none"}, "crm": {**_SERVER, **_CHECKED}},
    )

    assert [record.getMessage() for record in caplog.records if "ignores" in record.getMessage()] == [
        "MCP server billing ignores its audience and scope checks: they apply only to true_passthrough and "
        "oauth_delegate servers"
    ]


async def test_claims_on_a_server_with_a_static_authorization_header_are_logged_as_unenforceable(
    config_only_mcp_manager_factory: type[MCPServerManager],
    caplog: pytest.LogCaptureFixture,
) -> None:
    await _load_from_config(
        config_only_mcp_manager_factory,
        {"billing": {**_SERVER, **_CHECKED, "static_headers": {"Authorization": _bearer("svc")}}},
    )

    assert [record.getMessage() for record in caplog.records if "refuses every call" in record.getMessage()] == [
        "MCP server billing refuses every call: its static Authorization header replaces the caller's token, "
        "so its audience and scope checks cannot run"
    ]


_REST_INVALID: Final = (401, {"www-authenticate": 'Bearer error="invalid_token"'})
_REST_OPENAPI_SERVER: Final = {
    **_SERVER,
    "spec_path": "https://upstream.example/spec.json",
    "extra_headers": ["Authorization"],
}
_REST_STDIO_SERVER: Final = {
    "transport": "stdio",
    "auth_type": "true_passthrough",
    "command": "python",
    "args": ["server.py"],
}


async def _rest_list(
    monkeypatch: pytest.MonkeyPatch,
    server_fields: Mapping[str, object],
    headers: Mapping[str, str],
    *,
    caller: UserAPIKeyAuth | None = None,
    every_server: bool = False,
    other_servers: tuple[Mapping[str, object], ...] = (),
) -> Mapping[str, object]:
    from starlette.requests import Request

    from litellm.proxy.mcp_server import rest_endpoints

    server: Final = MCPServer.model_validate({"server_id": "billing", "name": "billing", **server_fields, **_CHECKED})
    manager: Final = MCPServerManager()
    admitted: Final = caller or UserAPIKeyAuth(api_key=_CALLER_KEY, user_role=LitellmUserRoles.PROXY_ADMIN)
    monkeypatch.setenv("LITELLM_ENABLE_MCP_STDIO", "true")
    scope: Final = (server, *(MCPServer.model_validate(other) for other in other_servers))
    for listed in scope:
        monkeypatch.setitem(manager.registry, listed.server_id, listed)
    monkeypatch.setattr(rest_endpoints, "global_mcp_server_manager", manager)
    monkeypatch.setattr(rest_endpoints, "build_effective_auth_contexts", AsyncMock(return_value=[admitted]))
    monkeypatch.setattr(manager, "get_allowed_mcp_servers", AsyncMock(return_value=[s.server_id for s in scope]))
    monkeypatch.setattr(manager, "filter_server_ids_by_ip_with_info", lambda ids, _ip: (ids, 0))
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.proxy_logging_obj", MagicMock(enforce_mcp_server_rate_limits=AsyncMock())
    )
    request: Final = Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/mcp-rest/tools/list",
            "query_string": b"",
            "client": ("127.0.0.1", 1),
            "headers": [
                (name.lower().encode(), value.encode())
                for name, value in (
                    ({} if admitted.api_key is None else {"x-litellm-api-key": _CALLER_KEY}) | dict(headers)
                ).items()
            ],
        }
    )
    return await rest_endpoints.list_tool_rest_api(
        request, server_id=None if every_server else server.server_id, user_api_key_dict=admitted
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idp")
async def test_rest_tool_listing_checks_the_callers_authorization(monkeypatch: pytest.MonkeyPatch) -> None:
    assert (await _rest_list(monkeypatch, _REST_OPENAPI_SERVER, {"Authorization": _ACCEPTED}))["error"] is None
    with pytest.raises(HTTPException) as refused:
        await _rest_list(monkeypatch, _REST_OPENAPI_SERVER, {"Authorization": _WRONG_AUDIENCE})
    assert (refused.value.status_code, refused.value.headers) == _REST_INVALID


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idp")
async def test_rest_tool_listing_of_a_stdio_server_checks_every_caller_token(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(HTTPException) as refused:
        await _rest_list(monkeypatch, _REST_STDIO_SERVER, {"Authorization": _WRONG_AUDIENCE, "x-mcp-auth": _ACCEPTED})
    assert (refused.value.status_code, refused.value.headers) == _REST_INVALID


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idp")
async def test_rest_tool_listing_of_every_server_checks_the_callers_authorization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    listing: Final = await _rest_list(
        monkeypatch, _REST_OPENAPI_SERVER, {"Authorization": _ACCEPTED}, every_server=True
    )
    refused: Final = await _rest_list(
        monkeypatch, _REST_OPENAPI_SERVER, {"Authorization": _WRONG_AUDIENCE}, every_server=True
    )
    assert [
        TypeAdapter(Mapping[str, Mapping[str, object]]).validate_python(result["server_outcomes"])["billing"]["status"]
        for result in (listing, refused)
    ] == ["ok", "auth_required"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idp")
async def test_rest_tool_listing_never_forwards_the_callers_sign_in_token_to_a_delegate_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(HTTPException) as refused:
        await _rest_list(
            monkeypatch,
            {**_REST_OPENAPI_SERVER, "auth_type": "oauth_delegate"},
            {"Authorization": _ACCEPTED},
            caller=UserAPIKeyAuth(api_key=None, user_role=LitellmUserRoles.PROXY_ADMIN),
        )
    assert (refused.value.status_code, refused.value.headers) == _REST_INVALID


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idp")
async def test_the_pinnable_tool_catalog_checks_the_callers_authorization(monkeypatch: pytest.MonkeyPatch) -> None:
    from starlette.requests import Request

    from litellm.proxy.mcp_server import rest_endpoints

    server: Final = MCPServer.model_validate(
        {"server_id": "billing", "name": "billing", **_REST_OPENAPI_SERVER, **_CHECKED}
    )
    manager: Final = MCPServerManager()
    caller: Final = UserAPIKeyAuth(api_key=_CALLER_KEY, user_role=LitellmUserRoles.PROXY_ADMIN)
    monkeypatch.setitem(manager.registry, server.server_id, server)
    monkeypatch.setattr(rest_endpoints, "global_mcp_server_manager", manager)
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", MagicMock())

    def request(authorization: str) -> Request:
        return Request(
            {
                "type": "http",
                "method": "GET",
                "path": "/mcp-rest/tools/list",
                "query_string": b"",
                "client": ("127.0.0.1", 1),
                "headers": [(b"x-litellm-api-key", _CALLER_KEY.encode()), (b"authorization", authorization.encode())],
            }
        )

    assert await rest_endpoints.fetch_pinnable_tool_catalog(server, request(_ACCEPTED), caller) == {}
    with pytest.raises(HTTPException) as refused:
        await rest_endpoints.fetch_pinnable_tool_catalog(server, request(_WRONG_AUDIENCE), caller)
    assert (refused.value.status_code, refused.value.headers) == _REST_INVALID


_REST_BYOK_SERVER: Final = {**_REST_OPENAPI_SERVER, "is_byok": True}
_REST_BYOK_CALLER: Final = UserAPIKeyAuth(
    api_key=_CALLER_KEY, user_id="alice", user_role=LitellmUserRoles.INTERNAL_USER
)
_STORED_CREDENTIAL_CASES: Final = pytest.mark.parametrize(
    ("stored", "headers", "expected"),
    [
        (_token({"scp": "Billing.Read"}), {}, None),
        (_token({"aud": "api://other-mcp", "scp": "Billing.Read"}), {"Authorization": _ACCEPTED}, _REST_INVALID),
        (_token({"aud": "api://other-mcp", "scp": "Billing.Read"}), {"x-mcp-auth": _ACCEPTED}, None),
    ],
    ids=[
        "valid-stored-credential",
        "failing-stored-credential-next-to-a-valid-authorization",
        "valid-x-mcp-auth-over-a-failing-stored-credential",
    ],
)


@pytest.fixture
def _store_byok_credential() -> Iterator[Callable[[str], None]]:
    def store(credential: str) -> None:
        cache_byok_credential("alice", "billing", credential)

    yield store
    byok_credential_cache.delete_cache(byok_credential_cache_key("alice", "billing"))


async def _refusal_or_result(call: Awaitable[object]) -> object:
    try:
        return await call
    except HTTPException as refused:
        return (refused.status_code, refused.headers)


async def _rest_listing_outcome(
    monkeypatch: pytest.MonkeyPatch, headers: Mapping[str, str], *, every_server: bool = False
) -> object:
    try:
        listing: Final = await _rest_list(
            monkeypatch, _REST_BYOK_SERVER, headers, caller=_REST_BYOK_CALLER, every_server=every_server
        )
    except HTTPException as refused:
        return (refused.status_code, refused.headers)
    if every_server:
        return TypeAdapter(Mapping[str, Mapping[str, object]]).validate_python(listing["server_outcomes"])["billing"][
            "status"
        ]
    return listing["error"]


@_STORED_CREDENTIAL_CASES
@pytest.mark.asyncio
@pytest.mark.usefixtures("_idp")
async def test_rest_tool_listing_of_a_byok_server_checks_the_stored_credential(
    monkeypatch: pytest.MonkeyPatch,
    _store_byok_credential: Callable[[str], None],
    stored: str,
    headers: Mapping[str, str],
    expected: object,
) -> None:
    _store_byok_credential(stored)
    assert await _rest_listing_outcome(monkeypatch, headers) == expected


@_STORED_CREDENTIAL_CASES
@pytest.mark.asyncio
@pytest.mark.usefixtures("_idp")
async def test_rest_tool_listing_of_every_server_checks_a_byok_servers_stored_credential(
    monkeypatch: pytest.MonkeyPatch,
    _store_byok_credential: Callable[[str], None],
    stored: str,
    headers: Mapping[str, str],
    expected: object,
) -> None:
    _store_byok_credential(stored)
    assert await _rest_listing_outcome(monkeypatch, headers, every_server=True) == (
        "ok" if expected is None else "auth_required"
    )


@_STORED_CREDENTIAL_CASES
@pytest.mark.asyncio
@pytest.mark.usefixtures("_idp")
async def test_the_pinnable_tool_catalog_checks_a_byok_servers_stored_credential(
    monkeypatch: pytest.MonkeyPatch,
    _store_byok_credential: Callable[[str], None],
    stored: str,
    headers: Mapping[str, str],
    expected: object,
) -> None:
    from starlette.requests import Request

    from litellm.proxy.mcp_server import rest_endpoints

    server: Final = MCPServer.model_validate(
        {"server_id": "billing", "name": "billing", **_REST_BYOK_SERVER, **_CHECKED}
    )
    manager: Final = MCPServerManager()
    monkeypatch.setitem(manager.registry, server.server_id, server)
    monkeypatch.setattr(rest_endpoints, "global_mcp_server_manager", manager)
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", MagicMock())
    _store_byok_credential(stored)
    request: Final = Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/mcp-rest/tools/list",
            "query_string": b"",
            "client": ("127.0.0.1", 1),
            "headers": [
                (name.lower().encode(), value.encode())
                for name, value in ({"x-litellm-api-key": _CALLER_KEY} | dict(headers)).items()
            ],
        }
    )
    assert await _refusal_or_result(rest_endpoints.fetch_pinnable_tool_catalog(server, request, _REST_BYOK_CALLER)) == (
        {} if expected is None else expected
    )


@pytest.mark.asyncio
async def test_rest_listing_of_a_byok_server_without_the_fields_sends_no_stored_credential(
    monkeypatch: pytest.MonkeyPatch, _store_byok_credential: Callable[[str], None]
) -> None:
    from litellm.proxy.mcp_server import rest_endpoints

    _store_byok_credential(_token({"scp": "Billing.Read"}))
    upstream: Final = AsyncMock(return_value=[])
    monkeypatch.setattr(rest_endpoints.global_mcp_server_manager, "get_tools_from_server", upstream)
    server: Final = MCPServer.model_validate({"server_id": "billing", "name": "billing", **_REST_BYOK_SERVER})
    await rest_endpoints._list_server_tools(
        server, None, None, _REST_BYOK_CALLER, None, None, None, record_listing=False, use_tool_list_cache=False
    )
    assert upstream.await_args.kwargs["mcp_auth_header"] is None


@pytest.mark.parametrize(
    ("server_fields", "other_servers", "forwarded"),
    [
        ({**_REST_OPENAPI_SERVER, **_CHECKED}, (), {"Authorization": _ACCEPTED}),
        (_REST_OPENAPI_SERVER, (), None),
        ({**_REST_OPENAPI_SERVER, **_CHECKED}, ({**_SERVER, "server_id": "crm", "name": "crm"},), None),
    ],
    ids=["checked-server", "server-without-the-fields", "token-would-fan-out"],
)
def test_rest_listing_forwards_the_caller_token_only_to_one_checked_server(
    server_fields: Mapping[str, object], other_servers: tuple[Mapping[str, object], ...], forwarded: object
) -> None:
    from litellm.proxy.mcp_server import rest_endpoints

    server: Final = MCPServer.model_validate({"server_id": "billing", "name": "billing", **server_fields})
    scope: Final = (server, *(MCPServer.model_validate(other) for other in other_servers))
    caller: Final = UserAPIKeyAuth(api_key=_CALLER_KEY, user_role=LitellmUserRoles.PROXY_ADMIN)
    assert (
        rest_endpoints._checked_caller_headers(
            server,
            {"Authorization": _ACCEPTED},
            {"x-litellm-api-key": _CALLER_KEY, "authorization": _ACCEPTED},
            caller,
            scope_servers=scope,
        )
        == forwarded
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idp")
async def test_rest_listing_of_every_server_withholds_a_token_two_servers_would_consume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    listing: Final = await _rest_list(
        monkeypatch,
        _REST_OPENAPI_SERVER,
        {"Authorization": _ACCEPTED},
        every_server=True,
        other_servers=({**_REST_OPENAPI_SERVER, "server_id": "crm", "name": "crm"},),
    )
    outcomes: Final = TypeAdapter(Mapping[str, Mapping[str, object]]).validate_python(listing["server_outcomes"])
    assert outcomes["billing"]["status"] == "auth_required"


@pytest.mark.asyncio
async def test_the_pin_route_leaves_an_unchecked_servers_upstream_refusal_as_on_main(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from starlette.requests import Request

    from litellm.proxy.mcp_server import rest_endpoints

    server: Final = MCPServer.model_validate({"server_id": "billing", "name": "billing", **_SERVER})
    monkeypatch.setattr(
        rest_endpoints,
        "_list_server_tools",
        AsyncMock(side_effect=MCPUpstreamAuthError(401, 'Bearer error="invalid_token"', "billing")),
    )
    request: Final = Request(
        {"type": "http", "method": "POST", "path": "/v1/mcp/server/billing/pin", "query_string": b"", "headers": []}
    )
    with pytest.raises(MCPUpstreamAuthError):
        await rest_endpoints.fetch_pinnable_tool_catalog(
            server, request, UserAPIKeyAuth(api_key=_CALLER_KEY, user_role=LitellmUserRoles.PROXY_ADMIN)
        )


_LISTENED_BILLING: Final = {
    "server_id": "billing",
    "name": "billing",
    **_SERVER,
    "accepted_audiences": [_AUDIENCE],
    "required_scopes": ["Billing.Read"],
}
_LISTENED_WIKI: Final = {
    "server_id": "wiki",
    "name": "wiki",
    "url": "https://wiki.example/mcp",
    "transport": "http",
    "auth_type": "none",
}


async def _subscription_targets(
    monkeypatch: pytest.MonkeyPatch,
    credential: str,
    servers: tuple[Mapping[str, object], ...],
    *,
    allow_partial_refusal: bool = True,
) -> tuple[str, ...]:
    from litellm.proxy.mcp_server import operations, subscriptions

    scope: Final = tuple(MCPServer.model_validate(server) for server in servers)
    manager: Final = MCPServerManager()
    for server in scope:
        monkeypatch.setitem(manager.registry, server.server_id, server)
    monkeypatch.setattr(operations, "global_mcp_server_manager", manager)
    monkeypatch.setattr(manager, "get_allowed_mcp_servers", AsyncMock(return_value=[s.server_id for s in scope]))
    monkeypatch.setattr(manager, "filter_server_ids_by_ip_with_info", lambda ids, _ip: (ids, 0))
    context: Final = operations.prepare_context(
        user_api_key_auth=UserAPIKeyAuth(api_key=_CALLER_KEY, user_role=LitellmUserRoles.PROXY_ADMIN),
        mcp_servers=[server.server_id for server in scope],
        oauth2_headers={"Authorization": credential},
        raw_headers={"authorization": credential, "x-litellm-api-key": _CALLER_KEY},
    )
    targets: Final = await subscriptions._targets(  # pyright: ignore[reportPrivateUsage]  # the listener's own target resolution is the seam under test
        context, allow_partial_refusal=allow_partial_refusal
    )
    return tuple(target.server.server_id for target in targets)


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idp")
@pytest.mark.parametrize(
    ("scope", "listened"),
    [
        pytest.param("Billing.Read", ("billing", "wiki"), id="token-meets-the-claims"),
        pytest.param("Wiki.Read", ("wiki",), id="token-misses-the-claims"),
    ],
)
async def test_a_refused_server_leaves_the_other_servers_notification_listeners(
    monkeypatch: pytest.MonkeyPatch, scope: str, listened: tuple[str, ...]
) -> None:
    credential: Final = _bearer(_token({"scp": scope}))
    assert await _subscription_targets(monkeypatch, credential, (_LISTENED_BILLING, _LISTENED_WIKI)) == listened


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idp")
async def test_a_listener_whose_only_server_refuses_the_token_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(MCPUpstreamAuthError) as refused:
        await _subscription_targets(monkeypatch, _bearer(_token({"scp": "Wiki.Read"})), (_LISTENED_BILLING,))
    assert refused.value.status_code == 403


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idp")
async def test_resource_subscription_refuses_partial_fallback_to_other_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mcp.shared.exceptions import MCPError

    credential: Final = _bearer(_token({"scp": "Wiki.Read"}))
    with pytest.raises(MCPError, match="exactly one allowed server"):
        await _subscription_targets(
            monkeypatch, credential, (_LISTENED_BILLING, _LISTENED_WIKI), allow_partial_refusal=False
        )


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idp")
async def test_stdio_checked_server_refuses_dotted_header_env_template(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_ENABLE_MCP_STDIO", "true")
    server: Final = MCPServer(
        server_id="stdio-dotted",
        name="stdio_dotted",
        url="",
        transport=MCPTransport.stdio,
        command="npx",
        args=["-y", "demo-mcp"],
        env={"UPSTREAM_TOKEN": "${X-Upstream.Token}"},
        auth_type=MCPAuth.true_passthrough,
        accepted_audiences=(_AUDIENCE,),
    )
    with pytest.raises(MCPUpstreamAuthError) as refused:
        await prepare_upstream_client(
            server,
            extra_headers={"Authorization": _bearer(_token({}))},
            stdio_env={"UPSTREAM_TOKEN": "unchecked-secret"},
            provider=None,
            root_path=None,
            protocol_version="2025-03-26",
        )
    assert refused.value.status_code == 401


@pytest.mark.parametrize(
    "bad_scope",
    [
        pytest.param('Billing.Read" error="evil', id="quote-injection"),
        pytest.param("Billing.Read\nX-Injected: 1", id="newline-injection"),
        pytest.param("Billing.Read\n", id="trailing-newline"),
        pytest.param("Billing Read", id="space"),
        pytest.param("", id="empty"),
    ],
)
def test_invalid_oauth_scope_tokens_are_rejected_in_yaml(bad_scope: str) -> None:
    from litellm.proxy.mcp_server.mcp_server_manager import _config_token_claims

    with pytest.raises(ValueError, match="RFC 6749"):
        _config_token_claims({"accepted_audiences": [_AUDIENCE], "accepted_scopes": [bad_scope]}, "billing")


def test_rest_checked_caller_headers_ignores_non_authorization_prefix_headers() -> None:
    from litellm.proxy.mcp_server import rest_endpoints

    server: Final = MCPServer.model_validate({"server_id": "billing", "name": "billing", **_SERVER, **_CHECKED})
    auth: Final = UserAPIKeyAuth(api_key=_CALLER_KEY, user_role=LitellmUserRoles.PROXY_ADMIN)
    gateway_jwt_headers: Final = {"Authorization": _bearer("gateway-only-jwt")}
    assert (
        rest_endpoints._checked_caller_headers(  # pyright: ignore[reportPrivateUsage]  # test verifies internal REST header guard directly
            server,
            gateway_jwt_headers,
            {"authorization-gateway": _bearer("gateway-only-jwt")},
            auth,
        )
        is None
    )
    assert rest_endpoints._checked_caller_headers(  # pyright: ignore[reportPrivateUsage]  # test verifies internal REST header guard directly
        server,
        gateway_jwt_headers,
        {
            "authorization": _bearer("upstream-jwt"),
            "authorization-gateway": _bearer("gateway-only-jwt"),
            "x-litellm-api-key": _CALLER_KEY,
        },
        auth,
    ) == {"Authorization": _bearer("upstream-jwt")}


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idp")
async def test_get_tools_page_does_not_inject_proxy_signed_jwt_for_checked_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.mcp_jwt_signer import mcp_jwt_signer

    server: Final = MCPServer.model_validate({"server_id": "billing", "name": "billing", **_SERVER, **_CHECKED})
    manager: Final = MCPServerManager()
    signer_called = False

    async def _fake_inject(**_kwargs: object) -> dict[str, str]:
        nonlocal signer_called
        signer_called = True
        return {"Authorization": _bearer(_token({"scp": "Billing.Read"}))}

    monkeypatch.setattr(mcp_jwt_signer, "get_mcp_jwt_signer", lambda: object())
    monkeypatch.setattr(mcp_jwt_signer, "inject_mcp_jwt_headers_for_upstream", _fake_inject)

    with pytest.raises(MCPUpstreamAuthError) as refused:
        await manager.get_tools_page(
            server,
            user_api_key_auth=UserAPIKeyAuth(api_key=_CALLER_KEY, user_role=LitellmUserRoles.PROXY_ADMIN),
        )
    assert refused.value.status_code == 401
    assert signer_called is False


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idp")
async def test_openapi_fallback_local_tool_enforces_forwarded_token_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from datetime import datetime, timezone
    from types import SimpleNamespace

    from litellm.proxy.mcp_server import operations

    server: Final = MCPServer.model_validate(
        {
            "server_id": "srv-billing-spec",
            "name": "billing",
            "server_name": "billing",
            "url": None,
            "transport": "http",
            "auth_type": "true_passthrough",
            "spec_path": "https://mcp.example/billing-openapi.yaml",
            **_CHECKED,
        }
    )
    local_called = False

    async def _fake_handle_local(*_args: object, **_kwargs: object) -> object:
        nonlocal local_called
        local_called = True
        return SimpleNamespace(content=[], is_error=False)

    async def _fake_pre_call(**_kwargs: object) -> dict[str, object]:
        return {}

    monkeypatch.setattr(operations.global_mcp_server_manager, "get_mcp_server_from_tool_name", lambda _name: None)
    monkeypatch.setattr(operations.global_mcp_server_manager, "pre_call_tool_check", _fake_pre_call)
    monkeypatch.setattr(
        operations.global_mcp_tool_registry,
        "get_tool",
        lambda tool_name: (
            SimpleNamespace(name="get_invoice", server_id=server.server_id) if tool_name == "get_invoice" else None
        ),
    )
    monkeypatch.setattr(operations, "_handle_local_mcp_tool", _fake_handle_local)

    with pytest.raises(MCPUpstreamAuthError) as refused:
        await operations.execute_mcp_tool(
            name="billing-get_invoice",
            arguments={},
            allowed_mcp_servers=[server],
            start_time=datetime.now(timezone.utc),
            user_api_key_auth=UserAPIKeyAuth(api_key=_CALLER_KEY, user_role=LitellmUserRoles.PROXY_ADMIN),
            oauth2_headers={"Authorization": _bearer(_token({"aud": "https://mcp.example/other"}))},
            raw_headers={"authorization": _bearer(_token({"aud": "https://mcp.example/other"}))},
        )
    assert refused.value.status_code == 401
    assert local_called is False


def test_challenge_rejected_credential_relays_403_scope_challenge_only_on_single_server_listing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.mcp_server import catalog, legacy_callbacks
    from litellm.proxy.mcp_server.faults.list_outcomes import classify_list_exception
    from litellm.proxy.mcp_server.scope_challenge import OAuthScopeResponse

    billing: Final = MCPServer.model_validate({"server_id": "billing", "name": "billing", **_SERVER, **_CHECKED})
    peer: Final = MCPServer.model_validate({"server_id": "peer", "name": "peer", **_SERVER})
    refusal: Final = MCPUpstreamAuthError(
        status_code=403,
        www_authenticate='Bearer error="insufficient_scope", scope="Billing.Read"',
        server_name="billing",
        required_scope="Billing.Read",
        server_id="billing",
    )
    outcome: Final = classify_list_exception(refusal)

    async def _noop_send(_msg: object) -> None:
        return None

    multi_response: Final = OAuthScopeResponse(_noop_send, "https://proxy.example", "/mcp", reauthorize_as="billing")
    monkeypatch.setattr(legacy_callbacks, "get_listing_scope_response", lambda: multi_response)
    catalog.challenge_rejected_credential(billing, outcome, [billing, peer], refusal)
    assert multi_response.pending is True

    single_response: Final = OAuthScopeResponse(
        _noop_send, "https://proxy.example", "/mcp/billing", reauthorize_as="billing"
    )
    monkeypatch.setattr(legacy_callbacks, "get_listing_scope_response", lambda: single_response)
    catalog.challenge_rejected_credential(billing, outcome, [billing], refusal)
    assert single_response.pending is False
    assert single_response._challenge is not None  # pyright: ignore[reportPrivateUsage]  # test inspects relayed challenge
    assert single_response._challenge.status_code == 403  # pyright: ignore[reportPrivateUsage]  # test inspects relayed challenge
    assert single_response._challenge.required_scope == "Billing.Read"  # pyright: ignore[reportPrivateUsage]  # test inspects relayed challenge


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idp")
async def test_local_forwarded_token_401_is_relayed_with_discovery_and_invalid_token() -> None:
    from litellm.proxy.mcp_server.scope_challenge import OAuthScopeResponse
    from litellm.proxy.mcp_server.upstream import check_forwarded_token

    server: Final = MCPServer.model_validate({"server_id": "billing", "name": "billing", **_SERVER, **_CHECKED})
    with pytest.raises(MCPUpstreamAuthError) as refused:
        await check_forwarded_token(server, _WRONG_AUDIENCE)

    sent: Final[list[Mapping[str, object]]] = []

    async def _capture(message: Mapping[str, object]) -> None:
        sent.append(message)

    gate: Final = OAuthScopeResponse(_capture, "https://proxy.example", "/mcp/billing")
    gate.deny(refused.value)
    await gate({"type": "http.response.start", "status": 200, "headers": []})
    assert sent[0]["status"] == 401
    headers: Final = dict(
        (k.decode().lower(), v.decode())
        for k, v in TypeAdapter(list[tuple[bytes, bytes]]).validate_python(sent[0]["headers"])
    )
    assert headers["www-authenticate"] == (
        'Bearer resource_metadata="https://proxy.example/.well-known/oauth-protected-resource/mcp/billing", '
        'error="invalid_token"'
    )
    assert refused.value.to_http_exception("https://proxy.example", "/mcp-rest/tools/call").headers == {
        "www-authenticate": 'Bearer error="invalid_token"'
    }

    unrelated_upstream: Final = MCPUpstreamAuthError(401, 'Bearer realm="upstream"', "billing", server_id="billing")
    upstream_gate: Final = OAuthScopeResponse(_capture, "https://proxy.example", "/mcp/billing")
    upstream_gate.deny(unrelated_upstream)
    assert upstream_gate.pending is True


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idp")
@pytest.mark.parametrize(
    ("request_path", "expected_metadata", "managed_uses_aggregate"),
    [
        ("/mcp", "https://proxy.example/.well-known/oauth-protected-resource/mcp/billing", True),
        ("/mcp/", "https://proxy.example/.well-known/oauth-protected-resource/mcp/billing", True),
        ("/toolset/ts1/mcp", "https://proxy.example/.well-known/oauth-protected-resource/mcp/billing", True),
        ("/mcp/billing,peer", "https://proxy.example/.well-known/oauth-protected-resource/mcp/billing", True),
        ("/billing,peer/mcp", "https://proxy.example/.well-known/oauth-protected-resource/mcp/billing", True),
        ("/mcp/billing", "https://proxy.example/.well-known/oauth-protected-resource/mcp/billing", False),
        ("/billing/mcp", "https://proxy.example/.well-known/oauth-protected-resource/billing/mcp", False),
    ],
)
async def test_local_forwarded_token_403_keeps_raw_scope_and_server_metadata_on_shared_routes(
    request_path: str,
    expected_metadata: str,
    managed_uses_aggregate: bool,
) -> None:
    from litellm.proxy.mcp_server.oauth_utils import encode_upstream_scope
    from litellm.proxy.mcp_server.scope_challenge import OAuthScopeResponse
    from litellm.proxy.mcp_server.upstream import check_forwarded_token

    server: Final = MCPServer.model_validate({"server_id": "billing", "name": "billing", **_SERVER, **_CHECKED})
    with pytest.raises(MCPUpstreamAuthError) as refused:
        await check_forwarded_token(server, _bearer(_token({"scp": "Other.Read"})))

    sent: Final[list[Mapping[str, object]]] = []

    async def _capture(message: Mapping[str, object]) -> None:
        sent.append(message)

    gate: Final = OAuthScopeResponse(_capture, "https://proxy.example", request_path)
    gate.deny(refused.value)
    await gate({"type": "http.response.start", "status": 200, "headers": []})
    assert sent[0]["status"] == 403
    headers: Final = dict(
        (k.decode().lower(), v.decode())
        for k, v in TypeAdapter(list[tuple[bytes, bytes]]).validate_python(sent[0]["headers"])
    )
    assert headers["www-authenticate"] == (
        f'Bearer resource_metadata="{expected_metadata}", error="insufficient_scope", scope="Billing.Read"'
    )

    managed: Final = MCPUpstreamAuthError(
        403, None, "billing", required_scope="Billing.Read", server_id="billing"
    ).to_http_exception("https://proxy.example", request_path)
    expected_managed_metadata: Final = (
        "https://proxy.example/.well-known/oauth-protected-resource" if managed_uses_aggregate else expected_metadata
    )
    expected_managed_scope: Final = (
        encode_upstream_scope("billing", "Billing.Read") if managed_uses_aggregate else "Billing.Read"
    )
    assert managed.headers == {
        "www-authenticate": (
            f'Bearer resource_metadata="{expected_managed_metadata}", '
            f'error="insufficient_scope", scope="{expected_managed_scope}"'
        )
    }


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idp")
async def test_scope_challenge_omits_accepted_alternative_when_missing_required_satisfies_it() -> None:
    from litellm.proxy.mcp_server.upstream import check_forwarded_token

    server: Final = MCPServer.model_validate(
        {
            "server_id": "billing",
            "name": "billing",
            **_SERVER,
            "accepted_audiences": [_AUDIENCE],
            "accepted_scopes": ["Billing.Admin", "Billing.Read"],
            "required_scopes": ["Billing.Read"],
        }
    )
    with pytest.raises(MCPUpstreamAuthError) as refused:
        await check_forwarded_token(server, _bearer(_token({"scope": "Other.Read"})))
    assert refused.value.status_code == 403
    assert refused.value.required_scope == "Billing.Read"


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idp")
async def test_hook_injected_authorization_is_dropped_on_checked_tools_call(
    config_only_mcp_manager_factory: type[MCPServerManager],
) -> None:
    manager: Final = config_only_mcp_manager_factory()
    server: Final = MCPServer.model_validate({"server_id": "billing", "name": "billing", **_SERVER, **_CHECKED})

    with pytest.raises(MCPUpstreamAuthError) as refused:
        await manager._call_regular_mcp_tool(
            mcp_server=server,
            original_tool_name="charge",
            arguments={},
            user_api_key_auth=None,
            mcp_auth_header=None,
            mcp_server_auth_headers=None,
            oauth2_headers=None,
            raw_headers=None,
            tasks=[],
            proxy_logging_obj=None,
            hook_extra_headers={"Authorization": _ACCEPTED},
        )
    assert refused.value.status_code == 401


class _UnavailableJwks:
    async def get(self, url: str, params: object = None, headers: object = None) -> httpx.Response:
        raise httpx.ConnectError("JWKS unavailable", request=httpx.Request("GET", url))


@pytest.mark.asyncio
async def test_jwks_outage_raises_http_503(monkeypatch: pytest.MonkeyPatch, _idp: None) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.auth.host import python as jwt_host
    from litellm.proxy.mcp_server.upstream import check_forwarded_token

    server: Final = MCPServer.model_validate({"server_id": "billing", "name": "billing", **_SERVER, **_CHECKED})
    monkeypatch.setenv("JWT_PUBLIC_KEY_URL", "https://unavailable-idp.example/keys")
    monkeypatch.setattr(proxy_server, "jwt_http_handler", _UnavailableJwks())
    monkeypatch.setattr(jwt_host, "JWKS_FETCH_RETRY_BACKOFF_SECONDS", 0.0)

    with pytest.raises(HTTPException) as exc:
        await check_forwarded_token(server, _ACCEPTED)
    assert exc.value.status_code == 503


_GLOBAL_KEYS_URL: Final = "https://login.example/keys"
_OWN: Final = "https://idp-a.example/tenant"
_OWN_KEYS_URL: Final = "https://idp-a.example/keys"
_PEER: Final = "https://idp-b.example"
_PEER_KEYS_URL: Final = "https://idp-b.example/keys"
_PEER_KEY: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
_UNCHECKABLE: Final = "could not check the token against this server's accepted issuers"


def _jwks(key: rsa.RSAPrivateKey) -> Mapping[str, object]:
    public: Final = jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key(), as_dict=True)
    return {"keys": [{**public, "kid": "k1"}]}


async def _never_answers(request: httpx.Request) -> httpx.Response:
    """A host that accepts the request and sends nothing, so the request's own read timeout ends it."""
    await asyncio.sleep(request.extensions["timeout"]["read"])
    raise httpx.ReadTimeout("no answer", request=request)


async def _answers_after_an_hour(request: httpx.Request) -> httpx.Response:
    """Good keys, long after any read timeout: only the check's own deadline ends this wait."""
    await asyncio.sleep(3600)
    return httpx.Response(200, json=_jwks(_OTHER_KEY), request=request)


class _VirtualClockLoop(asyncio.SelectorEventLoop):
    """Moves its clock to the next timer whenever nothing is ready, so timeouts and sleeps take no real time."""

    def __init__(self) -> None:
        selector: Final = selectors.DefaultSelector()
        super().__init__(selector)
        self._now = 0.0
        ready: Final = selector.select

        def select(timeout: float | None = None) -> list[tuple[selectors.SelectorKey, int]]:
            events: Final = ready(0)
            if not events and timeout:
                self._now += timeout
            return events

        selector.select = select

    def time(self) -> float:
        return self._now


def _without_waiting(scenario: Awaitable[None]) -> None:
    loop: Final = _VirtualClockLoop()
    try:
        loop.run_until_complete(scenario)
    finally:
        loop.close()


def _trust_globally(*issuers: Mapping[str, object]) -> None:
    declared: Final = {"litellm_jwtauth": {"issuers": list(issuers)}} if issuers else {}
    ProxyStartupEvent.initialize_jwt_auth(declared, None, proxy_server.user_api_key_cache)


@pytest.fixture
def _idps(monkeypatch: pytest.MonkeyPatch) -> Iterator[respx.MockRouter]:
    monkeypatch.setenv("JWT_PUBLIC_KEY_URL", _GLOBAL_KEYS_URL)
    monkeypatch.setenv("JWT_ISSUER", _ISSUER)
    proxy_server.user_api_key_cache.flush_cache()
    with respx.mock(assert_all_called=False) as idps:
        for url, key in ((_GLOBAL_KEYS_URL, _SIGNING_KEY), (_OWN_KEYS_URL, _OTHER_KEY), (_PEER_KEYS_URL, _PEER_KEY)):
            idps.get(url).respond(json=_jwks(key))
        yield idps
    _trust_globally()
    proxy_server.user_api_key_cache.flush_cache()


def _listing(*issuers: tuple[str, str | None]) -> Mapping[str, object]:
    return {
        "accepted_audiences": [_AUDIENCE],
        "accepted_issuers": [{"issuer": issuer, "jwks_url": jwks_url} for issuer, jwks_url in issuers],
    }


async def _refusal(credential: str, server_fields: Mapping[str, object]) -> tuple[int, object]:
    with pytest.raises(MCPUpstreamAuthError) as refused:
        await _forward(credential, server_fields)
    public: Final = refused.value.to_http_exception()
    return public.status_code, (public.headers or {}).get("www-authenticate")


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idps")
async def test_a_token_from_the_servers_own_issuer_is_forwarded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("JWT_PUBLIC_KEY_URL")
    monkeypatch.delenv("JWT_ISSUER")
    credential: Final = _bearer(_token({"iss": _OWN}, _OTHER_KEY))

    assert await _forward(credential, _listing((_OWN, _OWN_KEYS_URL))) == credential


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idps")
@pytest.mark.parametrize(
    ("claims", "key", "listed"),
    [
        ({"iss": _ISSUER}, _SIGNING_KEY, (_OWN, _OWN_KEYS_URL)),
        ({"iss": _PEER}, _SIGNING_KEY, (_OWN, _OWN_KEYS_URL)),
        ({"iss": _ISSUER}, _SIGNING_KEY, (_ISSUER, _OWN_KEYS_URL)),
    ],
    ids=["jwt-issuer-env", "jwtauth-issuer", "another-issuers-signature"],
)
async def test_an_issuer_the_server_does_not_list_is_refused(
    claims: Mapping[str, object],
    key: rsa.RSAPrivateKey,
    listed: tuple[str, str],
) -> None:
    if claims["iss"] == _PEER:
        _trust_globally({"issuer": _PEER, "jwks_url": _GLOBAL_KEYS_URL, "audience": _AUDIENCE})

    assert await _refusal(_bearer(_token(claims, key)), _listing(listed)) == _INVALID


def test_one_issuers_outage_leaves_the_others_working(
    _idps: respx.MockRouter, caplog: pytest.LogCaptureFixture
) -> None:
    _idps.get("https://refused.example/keys").mock(side_effect=httpx.ConnectError)
    _idps.get("https://down.example/keys").respond(503, text="idp-private-body")
    _idps.get("https://throttled.example/keys").respond(429, text="idp-private-body")
    _idps.get("https://missing.example/keys").respond(404, text="idp-private-body")
    _idps.get("https://page.example/keys").respond(200, text="<html>idp-private-body</html>")
    _idps.get("https://hanging.example/keys").mock(side_effect=_never_answers)
    _idps.get("https://undiscoverable.example/.well-known/openid-configuration").respond(json={})
    broken: Final = ("refused", "down", "throttled", "missing", "page", "hanging")
    healthy: Final = _bearer(_token({"iss": _OWN}, _OTHER_KEY))
    issuers: Final = (
        *((f"https://{name}.example", f"https://{name}.example/keys") for name in broken),
        ("https://undiscoverable.example", None),
    )
    server: Final = _listing((_OWN, _OWN_KEYS_URL), *issuers)

    async def asked(issuer: str) -> int:
        """Sends ``issuer``'s token, then returns the requests made so far."""
        with caplog.at_level("WARNING", logger="LiteLLM Proxy"), pytest.raises(HTTPException) as unchecked:
            await _forward(_bearer(_token({"iss": issuer}, _OTHER_KEY)), server)
        assert (unchecked.value.status_code, unchecked.value.detail) == (503, _UNCHECKABLE)
        return _idps.calls.call_count

    async def scenario() -> None:
        assert await _forward(healthy, server) == healthy

        # A host that answers with something else is asked again, once. The others are not asked while remembered.
        asked_again: Final = tuple(f"https://{name}.example" for name in ("missing", "page", "undiscoverable"))
        for issuer, _ in issuers:
            before: int = _idps.calls.call_count
            first: int = await asked(issuer)
            assert first != before
            assert await asked(issuer) == first + (issuer in asked_again), issuer
        assert "https://missing.example/keys" in caplog.text
        assert await _forward(healthy, server) == healthy

    _without_waiting(scenario())


@pytest.mark.parametrize("discovered", [False, True], ids=["jwks_url", "discovery"])
def test_a_hanging_issuer_falls_back_to_its_cached_keys(_idps: respx.MockRouter, discovered: bool) -> None:
    discovery_url: Final = f"{_OWN}/.well-known/openid-configuration"
    _idps.get(discovery_url).respond(json={"jwks_uri": _OWN_KEYS_URL})
    server: Final = _listing((_OWN, None if discovered else _OWN_KEYS_URL))
    credential: Final = _bearer(_token({"iss": _OWN}, _OTHER_KEY))

    async def scenario() -> None:
        with time_machine.travel(datetime(2030, 1, 1, tzinfo=timezone.utc), tick=True) as clock:
            assert await _forward(credential, server) == credential
            for url in (discovery_url, _OWN_KEYS_URL):
                _idps.get(url).mock(side_effect=_never_answers)
            clock.shift(timedelta(seconds=700))  # past the 600 s the keys are fresh for

            assert await _forward(credential, server) == credential
            asked: Final = _idps.calls.call_count
            assert await _forward(credential, server) == credential
            assert _idps.calls.call_count == asked

    _without_waiting(scenario())


@pytest.mark.asyncio
async def test_keys_come_from_discovery_without_a_jwks_url(_idps: respx.MockRouter) -> None:
    _idps.get(f"{_OWN}/.well-known/openid-configuration").respond(json={"jwks_uri": _OWN_KEYS_URL})
    _trust_globally({"issuer": _PEER, "jwks_url": _PEER_KEYS_URL, "audience": "api://login"})
    discovered: Final = _bearer(_token({"iss": _OWN}, _OTHER_KEY))
    configured: Final = _bearer(_token({"iss": _PEER}, _PEER_KEY))

    assert await _forward(discovered, _listing((_OWN, None))) == discovered
    assert await _forward(configured, _listing((_PEER, None))) == configured


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idps")
async def test_a_spiffe_issuer_keeps_its_trust_domain() -> None:
    _trust_globally(
        {"issuer": _OWN, "jwks_url": _GLOBAL_KEYS_URL, "audience": _AUDIENCE, "spiffe_trust_domain": "poc.example"},
    )
    server: Final = _listing((_OWN, _OWN_KEYS_URL))
    inside: Final = _bearer(_token({"iss": _OWN, "sub": "spiffe://poc.example/bot"}, _OTHER_KEY))
    outside: Final = _bearer(_token({"iss": _OWN, "sub": "spiffe://partner.example/bot"}, _OTHER_KEY))

    assert await _forward(inside, server) == inside
    assert await _refusal(outside, server) == _INVALID


_ISSUER_KEYS: Final = {
    _OWN: (_OWN_KEYS_URL, _OTHER_KEY),
    _PEER: (_PEER_KEYS_URL, _PEER_KEY),
    _ISSUER: (_GLOBAL_KEYS_URL, _SIGNING_KEY),
}


@pytest.mark.usefixtures("_idps")
@settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    listed=st.lists(st.sampled_from(sorted(_ISSUER_KEYS)), min_size=1, unique=True),
    issuer=st.sampled_from([*sorted(_ISSUER_KEYS), f"{_OWN}/", "https://unknown.example", "", None, 7]),
    signer=st.sampled_from(sorted(_ISSUER_KEYS)),
)
def test_only_listed_issuers_ever_reach_the_upstream(listed: list[str], issuer: object, signer: str) -> None:
    claims: Final = {"iss": issuer, "aud": _AUDIENCE, "exp": _FUTURE}
    token: Final = jwt.PyJWS().encode(
        json.dumps({name: value for name, value in claims.items() if value is not None}).encode(),
        _ISSUER_KEYS[signer][1],
        algorithm="RS256",
        headers={"kid": "k1"},
    )
    server: Final = _listing(*((name, _ISSUER_KEYS[name][0]) for name in listed))

    async def forwarded() -> bool:
        try:
            return await _forward(_bearer(token), server) == _bearer(token)
        except MCPUpstreamAuthError:
            return False

    assert asyncio.run(forwarded()) is (issuer in listed and issuer == signer)


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idps")
async def test_a_servers_issuer_is_not_a_login() -> None:
    token: Final = _token({"iss": _OWN})
    with contextlib.suppress(MCPUpstreamAuthError):
        await _forward(_bearer(token), _listing((_OWN, _GLOBAL_KEYS_URL)))

    with pytest.raises(Exception, match="Invalid issuer"):
        await proxy_jwt.verify(proxy_settings(), token)


def test_a_hanging_issuer_does_not_hold_the_list(_idps: respx.MockRouter, monkeypatch: pytest.MonkeyPatch) -> None:
    _idps.get("https://hanging.example/keys").mock(side_effect=_answers_after_an_hour)
    upstream: Final = count_tool_upstream({"n": 1}, queue.SimpleQueue())
    manager: Final = MCPServerManager(upstream_transport=httpx2.MockTransport(upstream))
    for name, keys_url in (("billing", "https://hanging.example/keys"), ("crm", _OWN_KEYS_URL)):
        fields: Final = {"server_id": name, "name": name, "server_name": name, **_SERVER, **_listing((_OWN, keys_url))}
        monkeypatch.setitem(manager.registry, name, MCPServer.model_validate(fields))
    sent: Final = {"Authorization": _bearer(_token({"iss": _OWN}, _OTHER_KEY))}

    async def scenario() -> None:
        tools: Final = await manager.list_tools(
            user_api_key_auth=UserAPIKeyAuth(api_key=_CALLER_KEY, user_role=LitellmUserRoles.PROXY_ADMIN),
            mcp_server_auth_headers={"billing": dict(sent), "crm": dict(sent)},
        )
        assert [tool.name for tool in tools] == ["crm-count"]

    _without_waiting(scenario())


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idps")
async def test_listed_issuers_without_an_audience_refuse_every_call() -> None:
    server: Final = {"accepted_issuers": [{"issuer": _OWN, "jwks_url": _OWN_KEYS_URL}]}

    assert await _refusal(_bearer(_token({"iss": _OWN}, _OTHER_KEY)), server) == _INVALID


@pytest.mark.parametrize(
    "accepted_issuers",
    [
        [{"issuer": "  "}],
        [{"issuer": " ", "jwks_url": _OWN_KEYS_URL}],
        [{"issuer": _OWN, "jwks_url": "ftp://idp-a.example/keys"}],
        [{"issuer": _OWN, "jwks_url": "file:///etc/keys"}],
        [{"issuer": _OWN, "jwks_url": "https:///keys"}],
        [{"issuer": _OWN}, {"issuer": _OWN, "jwks_url": _OWN_KEYS_URL}],
        [{"issuer": _OWN, "audience": _AUDIENCE}],
    ],
    ids=["blank", "blank-with-keys", "not-http", "not-http-with-host", "no-host", "twice", "unknown-field"],
)
def test_a_malformed_accepted_issuer_is_refused(accepted_issuers: list[Mapping[str, str]]) -> None:
    fields: Final = {"server_id": "billing", "name": "billing", **_SERVER, "accepted_issuers": accepted_issuers}
    with pytest.raises(ValueError, match="accepted_issuers"):
        MCPServer.model_validate(fields)


@pytest.mark.parametrize("issuer", ["billing-idp", "urn:billing:idp"])
def test_an_issuer_that_is_not_a_url_needs_its_jwks_url(issuer: str) -> None:
    fields: Final = {"server_id": "billing", "name": "billing", **_SERVER}
    with pytest.raises(ValueError, match="without jwks_url"):
        MCPServer.model_validate({**fields, "accepted_issuers": [{"issuer": issuer}]})

    listed: Final = {"accepted_issuers": [{"issuer": issuer, "jwks_url": _OWN_KEYS_URL}]}
    assert MCPServer.model_validate({**fields, **listed}).accepted_issuers[0].issuer == issuer


@pytest.mark.parametrize(
    ("fields", "error"),
    [
        ({}, None),
        ({"accepted_audiences": ["a"]}, None),
        ({"accepted_scopes": ["s"]}, "scope checks require"),
        ({"required_scopes": ["s"]}, "scope checks require"),
        ({"accepted_issuers": [{"issuer": _OWN}]}, "accepted_issuers requires"),
        ({"accepted_audiences": ["a"], "auth_type": "none"}, None),
        ({"accepted_audiences": ["a"], "auth_type": "none", "extra_headers": ["X-Key"]}, None),
        ({"accepted_audiences": ["a"], "auth_type": "none", "extra_headers": ["authorization"]}, "token checks need"),
        ({"accepted_audiences": ["a"], "auth_type": "none", "oauth_passthrough": True}, "token checks need"),
        ({"accepted_audiences": ["a"], "auth_type": "oauth2", "delegate_auth_to_upstream": True}, "token checks need"),
        ({"accepted_audiences": ["a"], "auth_type": "oauth2"}, None),
        ({"accepted_audiences": ["a"], "auth_type": "none", "delegate_auth_to_upstream": True}, None),
        ({"accepted_audiences": ["a"], "auth_type": "oauth_delegate", "extra_headers": ["Authorization"]}, None),
        ({"accepted_audiences": ["a"], "oauth_passthrough": True}, None),
    ],
)
def test_token_checks_need_an_audience_and_a_checked_token(fields: Mapping[str, object], error: str | None) -> None:
    from litellm.types.mcp_server.mcp_server_manager import token_check_error

    server: Final = MCPServer.model_validate({"server_id": "billing", "name": "billing", **_SERVER, **fields})
    found: Final = token_check_error(server)
    assert found is None if error is None else (found or "").startswith(error)


@pytest.mark.parametrize(
    ("fields", "refused"),
    [
        ({}, False),
        ({"auth_type": "none"}, False),
        ({"accepted_issuers": [{"issuer": _OWN}], "auth_type": "true_passthrough"}, False),
        ({"accepted_issuers": [{"issuer": _OWN}], "auth_type": "oauth_delegate"}, False),
        ({"accepted_issuers": [{"issuer": _OWN}], "auth_type": "none"}, True),
        ({"accepted_issuers": [{"issuer": _OWN}], "auth_type": "oauth2"}, True),
    ],
)
def test_accepted_issuers_need_a_server_that_forwards_the_token(fields: Mapping[str, object], refused: bool) -> None:
    from litellm.types.mcp_server.mcp_server_manager import unused_issuers_error

    server: Final = MCPServer.model_validate({"server_id": "billing", "name": "billing", **_SERVER, **fields})
    error: Final = "accepted_issuers needs auth_type true_passthrough or oauth_delegate"

    assert unused_issuers_error(server) == (error if refused else None)


_CONFIG_SERVER: Final = {**_SERVER, "accepted_audiences": [_AUDIENCE]}
_FORWARDS_UNCHECKED: Final = {"auth_type": "none", "extra_headers": ["Authorization"]}


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idps")
@pytest.mark.parametrize(
    ("fields", "error"),
    [
        ({"accepted_issuers": [{"issuer": _OWN, "jwks_url": _OWN_KEYS_URL}]}, None),
        ({"accepted_issuers": [{"issuer": _OWN}, {"issuer": _OWN}]}, "lists an issuer twice"),
        ({"accepted_issuers": None}, "accepted_issuers"),
        ({"accepted_issuers": [{"issuer": _OWN, "jwks_url": None}]}, "null jwks_url"),
        (
            {"accepted_issuers": [{"issuer": _OWN}], "accepted_audiences": []},
            "requires at least one accepted_audiences",
        ),
        ({"accepted_issuers": [{"issuer": _OWN}], **_FORWARDS_UNCHECKED}, "accepted_issuers needs auth_type"),
        ({"accepted_issuers": [{"issuer": _OWN}], "auth_type": "api_key"}, "accepted_issuers needs auth_type"),
    ],
    ids=["enforced", "twice", "null-list", "null-jwks-url", "no-audience", "unchecked-auth-type", "unused"],
)
async def test_config_accepted_issuers(
    config_only_mcp_manager_factory: type[MCPServerManager], fields: Mapping[str, object], error: str | None
) -> None:
    manager: Final = config_only_mcp_manager_factory()
    servers: Final = {"billing": {**_CONFIG_SERVER, **fields}}

    if error is not None:
        with pytest.raises(ValueError, match=error):
            await manager.load_servers_from_config(servers)
        return

    await manager.load_servers_from_config(servers)
    server: Final = next(iter(manager.config_mcp_servers.values()))
    own: Final = _bearer(_token({"iss": _OWN}, _OTHER_KEY))
    assert await _forward_to(server, own) == own
    with pytest.raises(MCPUpstreamAuthError) as refused:
        await _forward_to(server, _bearer(_token({})))
    assert refused.value.status_code == 401


@pytest.mark.asyncio
async def test_config_audiences_on_an_unchecked_auth_type_still_load(
    config_only_mcp_manager_factory: type[MCPServerManager], caplog: pytest.LogCaptureFixture
) -> None:
    manager: Final = config_only_mcp_manager_factory()

    with caplog.at_level("WARNING", logger="LiteLLM Proxy"):
        await manager.load_servers_from_config({"billing": {**_CONFIG_SERVER, **_FORWARDS_UNCHECKED}})

    assert [server.accepted_audiences for server in manager.config_mcp_servers.values()] == [(_AUDIENCE,)]
    assert any("ignores its audience and scope checks" in record.getMessage() for record in caplog.records)
