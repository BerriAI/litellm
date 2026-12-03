import queue
from collections.abc import Awaitable, Callable, Iterator, Mapping
from typing import Final
from unittest.mock import MagicMock

import httpx
import httpx2
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from mcp.server.context import ServerRequestContext
from mcp.types import CallToolResult

from litellm.models.mcp_server import LiteLLM_MCPServerTable
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.mcp_server.exceptions import MCPUpstreamAuthError
from litellm.proxy.mcp_server.mcp_context import active_mcp_request_ctx_var
from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager
from litellm.proxy.mcp_server.outbound_credentials.resolver import UpstreamCredentialProvider
from litellm.proxy.mcp_server.upstream import prepare_upstream_client
from litellm.types.mcp import MCPAuth, MCPTransport, MCPUpstreamProtocol
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from tests._support.mcp_count_tool_upstream import count_tool_upstream, methods_received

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
            {**_CHECKED, "static_headers": {"authorization": "Bearer svc"}},
            _INVALID,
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


async def _forward_per_server(credential: str, authorization: str | None = None) -> str | None:
    client: Final = await prepare_upstream_client(
        MCPServer.model_validate({"server_id": "billing", "name": "billing", **_SERVER, **_BYOK}),
        provider=UpstreamCredentialProvider(),
        root_path="/mcp",
        protocol_version="auto",
        mcp_auth_header={"Authorization": credential},
        extra_headers=None if authorization is None else {"Authorization": authorization},
    )
    return (await client.prepare_request_auth()).headers.get("Authorization")


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idp")
@pytest.mark.parametrize(
    ("per_server_credential", "authorization"),
    [(_WRONG_AUDIENCE, None), (_ACCEPTED, _WRONG_AUDIENCE)],
    ids=["per-server-header", "authorization-wins"],
)
async def test_a_byok_server_refuses_the_token_it_would_forward_when_it_misses_its_claims(
    per_server_credential: str, authorization: str | None
) -> None:
    with pytest.raises(MCPUpstreamAuthError) as refused:
        await _forward_per_server(per_server_credential, authorization)
    assert refused.value.status_code == 401


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idp")
async def test_a_byok_server_forwards_a_per_server_token_meeting_its_claims() -> None:
    assert await _forward_per_server(_ACCEPTED) == _ACCEPTED


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idp")
async def test_a_stdio_server_refuses_a_forwarded_token_missing_its_claims(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_ENABLE_MCP_STDIO", "true")
    stdio: Final = {**_SERVER, **_CHECKED, "transport": MCPTransport.stdio, "command": "python", "args": ["server.py"]}
    server: Final = MCPServer.model_validate({"server_id": "billing", "name": "billing", **stdio})

    with pytest.raises(MCPUpstreamAuthError) as refused:
        await prepare_upstream_client(
            server,
            provider=UpstreamCredentialProvider(),
            root_path="/mcp",
            protocol_version="auto",
            extra_headers={"Authorization": _bearer(_token({"scp": "Billing.Write"}))},
        )
    assert refused.value.status_code == 403


_OPENAPI_SERVER: Final = {"server_id": "billing", "name": "billing", **_SERVER, **_BYOK, "spec_path": "https://x/spec"}


async def _openapi_forward(
    per_server_credential: str | None, authorization: str | None
) -> tuple[Mapping[str, str] | None, Mapping[str, str] | None]:
    return await MCPServerManager().resolve_openapi_upstream_auth(
        mcp_server=MCPServer.model_validate(_OPENAPI_SERVER),
        oauth2_headers=None,
        raw_headers=None,
        mcp_auth_header=per_server_credential,
        user_api_key_auth=None,
        forwarded_headers=None if authorization is None else {"Authorization": authorization},
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("_idp")
async def test_an_openapi_server_forwards_a_per_server_token_meeting_its_claims() -> None:
    assert await _openapi_forward(_bearer(_token({"scp": "Billing.Read"})), None) == (None, None)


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


@pytest.mark.asyncio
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
        "MCP server billing ignores accepted_audiences and accepted_scopes: only true_passthrough and "
        "oauth_delegate servers forward the caller's JWT, and other credentials have no audience or scopes"
    ]


@pytest.mark.parametrize("load", [_load_from_config, _load_from_stored_rows], ids=["config-yaml", "stored-row"])
async def test_claims_on_a_server_with_a_static_authorization_header_are_logged_as_unenforceable(
    load: Callable[[type[MCPServerManager], Mapping[str, Mapping[str, object]]], Awaitable[None]],
    config_only_mcp_manager_factory: type[MCPServerManager],
    caplog: pytest.LogCaptureFixture,
) -> None:
    await load(
        config_only_mcp_manager_factory,
        {"billing": {**_SERVER, **_CHECKED, "static_headers": {"Authorization": "Bearer svc"}}},
    )

    assert [record.getMessage() for record in caplog.records if "refuses every call" in record.getMessage()] == [
        "MCP server billing refuses every call: its static Authorization header replaces the caller's token, "
        "so accepted_audiences and accepted_scopes cannot check it"
    ]
