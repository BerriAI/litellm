import queue
from collections.abc import Iterator, Mapping
from hashlib import sha256
from typing import Final
from unittest.mock import MagicMock

import httpx2
import jwt
import pytest
import respx
from fastapi import HTTPException
from mcp.server.context import ServerRequestContext
from mcp.types import CallToolResult
from pydantic import TypeAdapter

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.mcp_server.mcp_context import active_mcp_request_ctx_var
from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager
from litellm.proxy.mcp_server.outbound_credentials.resolver import UpstreamCredentialProvider
from litellm.proxy.mcp_server.upstream import prepare_upstream_client
from litellm.types.mcp import MCPAuth, MCPTransport, MCPUpstreamProtocol
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from litellm.types.proxy.auth.user_api_key_auth import MCPPassthroughAttribution
from tests._support.mcp_count_tool_upstream import count_tool_upstream, methods_received

_VERIFIED_BEARER: Final = " ".join(("Bearer", "fake-jwt"))
_REPLACEMENT_BEARER: Final = " ".join(("Bearer", "replacement"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("server_id", "headers", "override"),
    [
        pytest.param("another-server", {"Authorization": _VERIFIED_BEARER}, None, id="new-target"),
        pytest.param("verified-server", {"Authorization": _REPLACEMENT_BEARER}, None, id="changed-bearer"),
        pytest.param(
            "verified-server",
            {"Authorization": _VERIFIED_BEARER, "authorization": _REPLACEMENT_BEARER},
            None,
            id="duplicate-bearer",
        ),
        pytest.param("verified-server", {"Authorization": _VERIFIED_BEARER}, _REPLACEMENT_BEARER, id="per-server"),
    ],
)
async def test_attributed_upstream_rejects_changed_target_or_bearer(
    server_id: str, headers: dict[str, str], override: str | None
) -> None:
    server: Final = MCPServer(
        name="network",
        server_id=server_id,
        url=_HTTP_URL,
        transport=MCPTransport.http,
        auth_type=MCPAuth.true_passthrough,
    )
    auth: Final = UserAPIKeyAuth()
    auth.mcp_passthrough_attribution = MCPPassthroughAttribution(
        "network-team",
        "verified-server",
        sha256(_VERIFIED_BEARER.encode()).digest(),
    )

    with pytest.raises(HTTPException) as rejection:
        await prepare_upstream_client(
            server,
            provider=UpstreamCredentialProvider(),
            root_path="/mcp",
            protocol_version="auto",
            user_api_key_auth=auth,
            mcp_auth_header=override,
            extra_headers=headers,
        )

    assert rejection.value.status_code == 400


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
