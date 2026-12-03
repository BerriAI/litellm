import queue
from collections.abc import Awaitable, Callable, Iterator, Mapping
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import httpx
import httpx2
import jwt
import pytest
import respx
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import HTTPException
from mcp.server.context import ServerRequestContext
from mcp.types import CallToolResult
from pydantic import BaseModel, TypeAdapter

from litellm.mcp_client.client import MCPClient
from litellm.models.mcp_server import LiteLLM_MCPServerTable
from litellm.proxy._types import LitellmUserRoles, NewMCPServerRequest, UpdateMCPServerRequest, UserAPIKeyAuth
from litellm.proxy.mcp_server.byok_credential_cache import (
    byok_credential_cache,
    byok_credential_cache_key,
    cache_byok_credential,
)
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.mcp_server.exceptions import MCPUpstreamAuthError
from litellm.proxy.mcp_server.mcp_context import active_mcp_request_ctx_var
from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager, resolve_openapi_tool_auth
from litellm.proxy.mcp_server.outbound_credentials.resolver import UpstreamCredentialProvider
from litellm.proxy.mcp_server.upstream import format_byok_openapi_auth_header, prepare_upstream_client
from litellm.types.mcp import MCPAuth, MCPTransport, MCPUpstreamProtocol
from litellm.types.mcp_server.mcp_server_manager import MCPServer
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
        (_bearer(_token({"roles": ["Billing.Read"]})), _CHECKED),
        ("bearer " + _token({"scope": "Billing.Read"}), _CHECKED),
        (_bearer(_token({"aud": ["other-app", _AUDIENCE]})), {"accepted_audiences": [_AUDIENCE]}),
        (_bearer(_token({"scp": "Billing.Read"})), _BYOK),
        (None, {**_CHECKED, "auth_type": "none"}),
        (_bearer(_token({"aud": "api://other-mcp", "scp": "Billing.Read"})), {"accepted_scopes": ["Billing.Read"]}),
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
        "scopes-only",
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
        (_bearer(_token({"aud": None, "scp": "Billing.Read"})), {"accepted_scopes": ["Billing.Read"]}, _INVALID),
        (_bearer("opaque-upstream-token"), {"accepted_scopes": ["Billing.Read"]}, _INVALID),
        (_bearer(_token({"scp": "Billing.Write"})), {"accepted_scopes": ["Billing.Read"]}, _INSUFFICIENT),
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
        (_bearer(_token({"roles": ["Billing.Read"]})), _NESTED_ROLES, _INSUFFICIENT),
        (
            _bearer(_token({"scp": "Billing.Admin"})),
            {**_CHECKED, "accepted_scopes": ["Billing.Write", "Billing.Read"], "required_scopes": ["Billing.Write"]},
            (403, 'Bearer error="insufficient_scope", scope="Billing.Write Billing.Read"'),
        ),
        (_bearer(_token({"scp": "Billing.Write"})), {"required_scopes": ["Billing.Read"]}, _INSUFFICIENT),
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
        "scopes-field-ignores-top-level-leaf",
        "scope-in-both-lists-named-once",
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


async def _from_stored_row(manager_factory: type[MCPServerManager]) -> MCPServer:
    return await manager_factory().build_mcp_server_from_table(
        LiteLLM_MCPServerTable(server_id="billing", alias="billing", **_SERVER, **_CHECKED)
    )


async def _from_listed_row(manager_factory: type[MCPServerManager]) -> MCPServer:
    manager: Final = manager_factory()
    listed: Final = manager.build_mcp_server_table(await _from_config(manager_factory))
    return await manager.build_mcp_server_from_table(listed)


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idp")
@pytest.mark.parametrize(
    "load", [_from_config, _from_stored_row, _from_listed_row], ids=["config-yaml", "stored-row", "listed-row"]
)
async def test_configured_claims_survive_loading_the_server(
    load: Callable[[type[MCPServerManager]], Awaitable[MCPServer]],
    config_only_mcp_manager_factory: type[MCPServerManager],
) -> None:
    server: Final = await load(config_only_mcp_manager_factory)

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


async def _load_from_stored_row_into(manager: MCPServerManager, fields: Mapping[str, object]) -> None:
    await manager.add_server(LiteLLM_MCPServerTable(server_id="billing", alias="billing", **fields))


@pytest.mark.parametrize(
    "load", [_load_from_config_into, _load_from_stored_row_into], ids=["config-yaml", "stored-row"]
)
async def test_the_scope_fields_reach_the_loaded_server(
    load: Callable[[MCPServerManager, Mapping[str, object]], Awaitable[None]],
    config_only_mcp_manager_factory: type[MCPServerManager],
) -> None:
    manager: Final = config_only_mcp_manager_factory()
    await load(
        manager,
        {
            **_SERVER,
            "accepted_scopes": ["Billing.Admin"],
            "required_scopes": ["Billing.Read"],
            "scopes_jwt_field": "realm_access.roles",
        },
    )

    loaded: Final = next(iter(manager.get_registry().values()))
    shown: Final = manager.build_mcp_server_table(loaded)
    assert [
        (server.accepted_scopes, server.required_scopes, server.scopes_jwt_field) for server in (loaded, shown)
    ] == [(("Billing.Admin",), ("Billing.Read",), "realm_access.roles")] * 2


@pytest.mark.parametrize(
    "model", [MCPServer, LiteLLM_MCPServerTable, NewMCPServerRequest, UpdateMCPServerRequest], ids=lambda m: m.__name__
)
def test_a_blank_scopes_jwt_field_means_unset_on_every_model(model: type[BaseModel]) -> None:
    fields: Final = {
        "server_id": "billing",
        "name": "billing",
        "url": _HTTP_URL,
        "transport": "http",
        "scopes_jwt_field": "  ",
    }
    assert model.model_validate(fields).model_dump()["scopes_jwt_field"] is None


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


async def _load_from_stored_rows(
    manager_factory: type[MCPServerManager], servers: Mapping[str, Mapping[str, object]]
) -> None:
    manager: Final = manager_factory()
    for name, fields in servers.items():
        await manager.build_mcp_server_from_table(LiteLLM_MCPServerTable(server_id=name, alias=name, **fields))


@pytest.mark.parametrize("load", [_load_from_config, _load_from_stored_rows], ids=["config-yaml", "stored-row"])
async def test_claims_on_a_server_that_forwards_no_caller_token_are_logged_as_ignored(
    load: Callable[[type[MCPServerManager], Mapping[str, Mapping[str, object]]], Awaitable[None]],
    config_only_mcp_manager_factory: type[MCPServerManager],
    caplog: pytest.LogCaptureFixture,
) -> None:
    await load(
        config_only_mcp_manager_factory,
        {"billing": {**_SERVER, **_CHECKED, "auth_type": "none"}, "crm": {**_SERVER, **_CHECKED}},
    )

    assert [record.getMessage() for record in caplog.records if "ignores" in record.getMessage()] == [
        "MCP server billing ignores its audience and scope checks: they apply only to true_passthrough and "
        "oauth_delegate servers"
    ]


@pytest.mark.parametrize("load", [_load_from_config, _load_from_stored_rows], ids=["config-yaml", "stored-row"])
async def test_claims_on_a_server_with_a_static_authorization_header_are_logged_as_unenforceable(
    load: Callable[[type[MCPServerManager], Mapping[str, Mapping[str, object]]], Awaitable[None]],
    config_only_mcp_manager_factory: type[MCPServerManager],
    caplog: pytest.LogCaptureFixture,
) -> None:
    await load(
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
    admitted: Final = caller or UserAPIKeyAuth(api_key="sk-caller", user_role=LitellmUserRoles.PROXY_ADMIN)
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
                    ({} if admitted.api_key is None else {"x-litellm-api-key": "sk-caller"}) | dict(headers)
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
    caller: Final = UserAPIKeyAuth(api_key="sk-caller", user_role=LitellmUserRoles.PROXY_ADMIN)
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
                "headers": [(b"x-litellm-api-key", b"sk-caller"), (b"authorization", authorization.encode())],
            }
        )

    assert await rest_endpoints.fetch_pinnable_tool_catalog(server, request(_ACCEPTED), caller) == {}
    with pytest.raises(HTTPException) as refused:
        await rest_endpoints.fetch_pinnable_tool_catalog(server, request(_WRONG_AUDIENCE), caller)
    assert (refused.value.status_code, refused.value.headers) == _REST_INVALID


_REST_BYOK_SERVER: Final = {**_REST_OPENAPI_SERVER, "is_byok": True}
_REST_BYOK_CALLER: Final = UserAPIKeyAuth(api_key="sk-caller", user_id="alice", user_role=LitellmUserRoles.INTERNAL_USER)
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

    server: Final = MCPServer.model_validate({"server_id": "billing", "name": "billing", **_REST_BYOK_SERVER, **_CHECKED})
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
                for name, value in ({"x-litellm-api-key": "sk-caller"} | dict(headers)).items()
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
    caller: Final = UserAPIKeyAuth(api_key="sk-caller", user_role=LitellmUserRoles.PROXY_ADMIN)
    assert (
        rest_endpoints._checked_caller_headers(
            server,
            {"Authorization": _ACCEPTED},
            {"x-litellm-api-key": "sk-caller", "authorization": _ACCEPTED},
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
@pytest.mark.usefixtures("_idp")
@pytest.mark.parametrize(
    ("authorization", "reached"), [(_ACCEPTED, True), (_WRONG_AUDIENCE, False)], ids=["accepted", "wrong-audience"]
)
async def test_the_server_preview_runs_the_submitted_checks(authorization: str, reached: bool) -> None:
    from litellm.proxy._types import NewMCPServerRequest as PreviewRequest
    from litellm.proxy.mcp_server import rest_endpoints

    async def operation(client: MCPClient) -> Mapping[str, object]:
        return {"status": "ok"}

    result: Final = await rest_endpoints._execute_with_mcp_client(
        PreviewRequest.model_validate({"server_name": "billing", **_SERVER, **_CHECKED}),
        operation,
        oauth2_headers={"Authorization": authorization},
    )
    assert (result.get("status") == "ok") is reached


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
            server, request, UserAPIKeyAuth(api_key="sk-caller", user_role=LitellmUserRoles.PROXY_ADMIN)
        )
