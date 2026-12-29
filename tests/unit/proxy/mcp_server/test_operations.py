import asyncio
import json
import re
import time
import traceback
from dataclasses import dataclass
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Final, Literal
from unittest.mock import DEFAULT, AsyncMock, MagicMock, patch

import httpx
import httpx2
import pytest
import time_machine
from fastapi import FastAPI, HTTPException
from mcp.server.context import ServerRequestContext
from mcp.shared.exceptions import MCPError
from mcp.types import (
    CallToolRequest,
    CallToolRequestParams,
    CallToolResult,
    GetPromptRequest,
    GetPromptRequestParams,
    GetPromptResult,
    InputRequiredResult,
    JSONRPCMessage,
    JSONRPCRequest,
    ListPromptsRequest,
    ListResourcesRequest,
    ListResourceTemplatesRequest,
    ListToolsRequest,
    ListToolsResult,
    ReadResourceResult,
    TextContent,
    TextResourceContents,
)
from mcp.types import Tool as MCPTool
from pydantic import AnyUrl, TypeAdapter

import litellm
from litellm.caching.dual_cache import DualCache
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.SlackAlerting.slack_alerting import SlackAlerting
from litellm.proxy.mcp_server.mcp_context import _mcp_proxy_mode
from litellm.proxy import proxy_server
from litellm.proxy._types import LiteLLM_MCPServerTable, LiteLLM_ObjectPermissionTable, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.hooks.parallel_request_limiter_v3 import (
    PROXY_MaxParallelRequestsHandler_v3,
)
from litellm.proxy.mcp_server import operations, rest_endpoints
from litellm.proxy.mcp_server.auth_profile_selection import (
    MissingProfile,
    unusable_profile_detail,
)
from litellm.proxy.mcp_server.faults.list_outcomes import ServerListFault
from litellm.proxy.mcp_server.mcp_server_manager import (
    HTTPException as MCPServerManagerHTTPException,
)
from litellm.proxy.mcp_server.mcp_server_manager import (
    ListedToolsCaller,
    MCPServerConfig,
    MCPServerManager,
)
from litellm.proxy.mcp_server.openapi_to_mcp_generator import request_auth_header, request_resolved_auth_headers
from litellm.proxy.mcp_server.operations import GatewayOperations, prepare_context
from litellm.proxy.mcp_server.tool_registry import global_mcp_tool_registry
from litellm.proxy.mcp_server.tool_search import handle_mcp_tool_search
from litellm.proxy.utils import InternalUsageCache, ProxyLogging, hash_token
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.mcp import MCPAuth, MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPResourceURIMatch, MCPServer
from tests._support.clock_loops import AutojumpClockLoop
from tests._support.mcp_auth_profiles import (
    BOTS_TOKEN,
    CALLER_TOKEN,
    DEFAULT_CREDENTIAL,
    MINTED_PROFILE_TOKEN,
    ProfileUpstream,
    RecordingTokenEndpoint,
    call_tickets_add,
    call_tickets_tool,
    caller_granted,
    credential_label,
    install_profile_manager,
    plain_server,
    profile_manager,
    stored_caller_granted,
    tickets_server,
)


class _CatalogHookCapture(CustomLogger):
    data: dict[str, object] | None = None

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict[str, object], call_type: str
    ) -> None:
        if call_type == "call_mcp_tool":
            self.data = data.copy()


async def _served_catalog_tool() -> str:
    return "ok"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "unique",
        "ambiguous",
        "missing",
        "failure",
        "incomplete_missing",
        "blocked_stdio",
        "scoped_bearer",
        "legacy_delegates",
        "rate_limited",
    ],
)
async def test_resource_read_requires_unique_owner_from_complete_listings(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    uri: Final = "ui://widget/view.html"
    caller_bearer: Final = "Bearer caller-upstream-token"
    reads: Final[asyncio.Queue[tuple[str, str | None]]] = asyncio.Queue()
    listing_authorizations: Final[asyncio.Queue[str | None]] = asyncio.Queue()
    message: Final = TypeAdapter(JSONRPCMessage)

    async def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            return httpx2.Response(200)
        payload: Final = message.validate_json(request.content)
        if not isinstance(payload, JSONRPCRequest):
            return httpx2.Response(202)
        if payload.method == "initialize":
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload.id,
                    "result": {
                        "protocolVersion": "2025-03-26",
                        "serverInfo": {"name": "upstream", "version": "1"},
                        "capabilities": {"resources": {}},
                    },
                },
            )
        if payload.method == "resources/read":
            reads.put_nowait((request.url.host, request.headers.get("authorization")))
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload.id,
                    "result": {
                        "contents": [{"uri": uri, "text": request.url.host}],
                    },
                },
            )
        assert payload.method == "resources/list"
        listing_authorizations.put_nowait(request.headers.get("authorization"))
        if case == "failure" and request.url.host == "other.example":
            return httpx2.Response(503, text="private upstream diagnostic")
        if case == "incomplete_missing" and request.url.host == "owner.example":
            return httpx2.Response(503, text="private upstream diagnostic")
        if not (payload.params or {}).get("cursor"):
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload.id,
                    "result": {
                        "resources": [],
                        "nextCursor": "second-page",
                    },
                },
            )
        owns: Final = case not in ("missing", "rate_limited") and (
            request.url.host == "owner.example" or case == "ambiguous"
        )
        return httpx2.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": payload.id,
                "result": {
                    "resources": [{"name": "widget", "uri": uri}] if owns else [],
                },
            },
        )

    manager: Final = MCPServerManager(upstream_transport=httpx2.MockTransport(respond))
    forwarding: Final = {
        "owner": case in ("scoped_bearer", "blocked_stdio"),
        "other": case == "scoped_bearer",
    }
    http_servers: Final = tuple(
        MCPServer(
            server_id=name,
            name=name,
            url=f"https://{name}.example/mcp",
            transport=MCPTransport.http,
            auth_type=MCPAuth.oauth2
            if case == "legacy_delegates"
            else (MCPAuth.true_passthrough if forwarding[name] else None),
            delegate_auth_to_upstream=case == "legacy_delegates",
            allow_all_keys=True,
            rpm=1,
        )
        for name in ("owner", "other")
    )
    stdio_server: Final = MCPServer(
        server_id="local",
        name="local",
        transport=MCPTransport.stdio,
        command="unused",
        auth_type=MCPAuth.true_passthrough,
        allow_all_keys=True,
        rpm=1,
    )
    servers: Final = (*http_servers, stdio_server) if case == "blocked_stdio" else http_servers
    caller: Final = UserAPIKeyAuth(api_key=hash_token("sk-resource-read"))
    proxy_logging: Final = _mcp_rate_limited_proxy_logging()
    monkeypatch.setattr(operations, "global_mcp_server_manager", manager)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging)
    monkeypatch.delenv("LITELLM_ENABLE_MCP_STDIO", raising=False)
    for server in servers:
        monkeypatch.setitem(manager.config_mcp_servers, server.server_id, server)
    if case == "blocked_stdio":
        await proxy_logging.enforce_mcp_server_rate_limits(caller, stdio_server)

    from mcp.shared.exceptions import MCPError
    from mcp.types import INVALID_REQUEST, ReadResourceRequest, ReadResourceRequestParams

    async def read() -> object:
        return await GatewayOperations().execute(
            ReadResourceRequest(params=ReadResourceRequestParams(uri=uri)),
            prepare_context(
                caller,
                oauth2_headers={"Authorization": caller_bearer},
                raw_headers={"authorization": caller_bearer, "x-litellm-api-key": "sk-resource-read"},
            ),
        )

    if case in ("unique", "failure", "blocked_stdio", "scoped_bearer", "legacy_delegates"):
        result: Final = await read()
        assert result == ReadResourceResult(contents=[TextResourceContents(uri=uri, text="owner.example")])
        assert reads.qsize() == 1
        host, authorization = reads.get_nowait()
        assert host == "owner.example"
        assert (authorization == caller_bearer) == (case == "blocked_stdio"), (
            "the caller bearer reaches the owner only when no other listable server also consumes it"
        )
        listed_with: Final = tuple(listing_authorizations.get_nowait() for _ in range(listing_authorizations.qsize()))
        assert listed_with
        assert (caller_bearer in listed_with) == (case == "blocked_stdio"), (
            "owner lookups must not replay the caller bearer to servers that also consume it"
        )
        return
    if case == "rate_limited":
        with pytest.raises(MCPError) as first:
            await read()
        assert first.value.error.code == INVALID_REQUEST
        assert "not found" in first.value.error.message.lower()
        with pytest.raises(MCPError) as limited:
            await read()
        assert limited.value.error.code == INVALID_REQUEST
        assert "rate limit" in limited.value.error.message.lower()
        assert reads.empty()
        return
    with pytest.raises(MCPError) as rejected:
        await asyncio.wait_for(read(), timeout=30)
    assert rejected.value.error.code == INVALID_REQUEST, "owner failures must reach MCP clients as MCPError, not 500"
    assert {"ambiguous": "ambiguous", "missing": "not found", "incomplete_missing": "owner"}[
        case
    ] in rejected.value.error.message.lower()
    assert reads.empty()
    assert "private upstream diagnostic" not in rejected.value.error.message


@pytest.mark.asyncio
@pytest.mark.parametrize("server_source", ("config", "database"))
@pytest.mark.parametrize(
    ("mode", "requested_uri", "owner_uris", "other_uris", "other_fails", "expected_host", "expected_error"),
    [
        pytest.param(None, "ui://widget/app?v=1", ("ui://widget/app?v=2",), (), False, None, "not found", id="default"),
        pytest.param(
            "strict", "ui://widget/app?v=1", ("ui://widget/app?v=2",), (), False, None, "not found", id="strict"
        ),
        pytest.param(
            "path_only", "ui://widget/app?v=1", ("ui://widget/app?v=2",), (), False, "owner.example", None, id="version"
        ),
        pytest.param(
            "path_only",
            "ui://widget/app?theme=light",
            ("ui://widget/app?theme=dark",),
            (),
            False,
            "owner.example",
            None,
            id="any-query-key",
        ),
        pytest.param(
            "path_only", "ui://widget/app", ("ui://widget/app?v=2",), (), False, "owner.example", None, id="no-query"
        ),
        pytest.param(
            "path_only",
            "ui://widget/app?v=1",
            ("ui://widget/app?v=2",),
            ("ui://widget/app?v=1",),
            False,
            "other.example",
            None,
            id="exact-owner-priority",
        ),
        pytest.param(
            "path_only",
            "ui://widget/app?v=1",
            ("ui://widget/app?v=2",),
            ("ui://widget/app?v=3",),
            False,
            None,
            "ambiguous",
            id="ambiguous-including-strict-peer",
        ),
        pytest.param(
            "path_only",
            "ui://widget/app?v=1",
            ("ui://widget/app?v=2", "ui://widget/app?v=3"),
            (),
            False,
            "owner.example",
            None,
            id="two-uris-one-owner",
        ),
        pytest.param(
            "path_only",
            "ui://widget/app?v=1",
            ("ui://widget/app?v=2",),
            (),
            True,
            None,
            "owner is unknown",
            id="failed-listing",
        ),
        pytest.param(
            "path_only",
            "ui://widget/app?v=1#one",
            ("ui://widget/app?v=2#two",),
            (),
            False,
            None,
            "not found",
            id="distinct-fragment",
        ),
        pytest.param(
            "path_only",
            "ui://widget/app?v=1",
            ("ui://different/app?v=2",),
            (),
            False,
            None,
            "not found",
            id="distinct-authority",
        ),
        pytest.param(
            "path_only",
            "https://example.com/app?a=1",
            ("https://example.com/app?a=2",),
            ("ui://[invalid",),
            False,
            "owner.example",
            None,
            id="non-ui-and-malformed-listing",
        ),
        pytest.param(
            "path_only",
            "ui://widget/app?v=1",
            (),
            ("ui://widget/app?v=2",),
            False,
            None,
            "not found",
            id="strict-server-never-selected-via-path",
        ),
    ],
)
async def test_resource_read_uri_match_policy(
    monkeypatch: pytest.MonkeyPatch,
    server_source: str,
    mode: MCPResourceURIMatch | None,
    requested_uri: str,
    owner_uris: tuple[str, ...],
    other_uris: tuple[str, ...],
    other_fails: bool,
    expected_host: str | None,
    expected_error: str | None,
) -> None:
    from mcp.shared.exceptions import MCPError
    from mcp.types import INVALID_REQUEST, ReadResourceRequest, ReadResourceRequestParams

    forwarded_reads: Final[asyncio.Queue[tuple[str, str]]] = asyncio.Queue()
    message: Final = TypeAdapter[JSONRPCMessage](JSONRPCMessage)

    async def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            return httpx2.Response(200)
        payload: Final = message.validate_json(request.content)
        if not isinstance(payload, JSONRPCRequest):
            return httpx2.Response(202)
        if payload.method == "initialize":
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload.id,
                    "result": {
                        "protocolVersion": "2025-03-26",
                        "serverInfo": {"name": "upstream", "version": "1"},
                        "capabilities": {"resources": {}},
                    },
                },
            )
        if payload.method == "resources/list":
            if other_fails and request.url.host == "other.example":
                return httpx2.Response(503, text="private upstream diagnostic")
            uris: Final = owner_uris if request.url.host == "owner.example" else other_uris
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload.id,
                    "result": {"resources": [{"name": "widget", "uri": item} for item in uris]},
                },
            )
        assert payload.method == "resources/read"
        read_uri: Final[object] = (payload.params or {}).get("uri")
        assert isinstance(read_uri, str)
        forwarded_reads.put_nowait((request.url.host, read_uri))
        return httpx2.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": payload.id,
                "result": {"contents": [{"uri": read_uri, "text": f"{request.url.host}:{read_uri}"}]},
            },
        )

    manager: Final = MCPServerManager(upstream_transport=httpx2.MockTransport(respond))
    caller: Final = UserAPIKeyAuth(api_key=hash_token("sk-resource-read-policy"))
    monkeypatch.setattr(operations, "global_mcp_server_manager", manager)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", _mcp_rate_limited_proxy_logging())
    metadata: Final = {"resource_uri_match": mode} if mode is not None else {}
    if server_source == "config":
        servers: Final[dict[str, MCPServerConfig]] = {
            name: {
                "url": f"https://{name}.example/mcp",
                "transport": MCPTransport.http,
                "mcp_info": metadata if name == "owner" else {},
                "allow_all_keys": True,
            }
            for name in ("owner", "other")
        }
        await manager.load_servers_from_config(servers)
    else:
        timestamp: Final = datetime(2026, 1, 1, tzinfo=UTC)
        for name in ("owner", "other"):
            await manager.add_server(
                LiteLLM_MCPServerTable(
                    server_id=name,
                    server_name=name,
                    url=f"https://{name}.example/mcp",
                    transport=MCPTransport.http,
                    mcp_info=metadata if name == "owner" else {},
                    allow_all_keys=True,
                    created_at=timestamp,
                    updated_at=timestamp,
                )
            )

    async def invoke() -> object:
        return await GatewayOperations().execute(
            ReadResourceRequest(params=ReadResourceRequestParams(uri=requested_uri)),
            prepare_context(caller),
        )

    if expected_host is not None:
        result: Final = await invoke()
        assert result == ReadResourceResult(
            contents=[TextResourceContents(uri=requested_uri, text=f"{expected_host}:{requested_uri}")]
        )
        assert forwarded_reads.qsize() == 1
        assert forwarded_reads.get_nowait() == (expected_host, requested_uri)
        return

    assert expected_error is not None
    with pytest.raises(MCPError) as rejected:
        await invoke()
    assert rejected.value.error.code == INVALID_REQUEST
    assert expected_error in rejected.value.error.message.lower()
    assert forwarded_reads.empty()


@pytest.mark.asyncio
async def test_resource_read_continuation_preserves_requested_uri(monkeypatch: pytest.MonkeyPatch) -> None:
    from mcp.types import ElicitResult, InputRequiredResult, ReadResourceRequest, ReadResourceRequestParams

    from litellm.proxy.mcp_server.contracts import WireCompat

    monkeypatch.setenv("LITELLM_SALT_KEY", "resource-continuation-salt")
    stale_uri: Final = "ui://widget/app.html?v=1"
    advertised_uri: Final = "ui://widget/app.html?v=2"
    list_calls: Final[asyncio.Queue[str]] = asyncio.Queue()
    read_calls: Final[asyncio.Queue[tuple[str, str, object]]] = asyncio.Queue()
    messages: Final = TypeAdapter[JSONRPCMessage](JSONRPCMessage)

    async def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            return httpx2.Response(200)
        payload: Final = messages.validate_json(request.content)
        if not isinstance(payload, JSONRPCRequest):
            return httpx2.Response(202)
        host: Final = request.url.host
        envelope: Final = {"jsonrpc": "2.0", "id": payload.id}
        if payload.method == "server/discover":
            return httpx2.Response(
                200,
                json={
                    **envelope,
                    "result": {
                        "supportedVersions": ["2026-07-28"],
                        "resultType": "complete",
                        "cacheScope": "private",
                        "ttlMs": 0,
                        "capabilities": {"resources": {}},
                    },
                },
            )
        if payload.method == "resources/list":
            list_calls.put_nowait(host)
            resources: Final = [{"name": "widget", "uri": advertised_uri}] if host == "owner.example" else []
            return httpx2.Response(
                200,
                json={
                    **envelope,
                    "result": {"resources": resources, "resultType": "complete", "cacheScope": "private", "ttlMs": 0},
                },
            )
        assert payload.method == "resources/read"
        params: Final = payload.params or {}
        uri: Final[object] = params.get("uri")
        assert isinstance(uri, str)
        request_state: Final[object] = params.get("requestState")
        read_calls.put_nowait((host, uri, request_state))
        if request_state is None:
            return httpx2.Response(
                200,
                json={
                    **envelope,
                    "result": {
                        "resultType": "input_required",
                        "requestState": "upstream-step-1",
                        "inputRequests": {
                            "confirm": {
                                "method": "elicitation/create",
                                "params": {
                                    "message": "Confirm",
                                    "requestedSchema": {"type": "object", "properties": {}},
                                },
                            },
                        },
                    },
                },
            )
        assert params.get("inputResponses") == {"confirm": {"action": "accept"}}
        return httpx2.Response(
            200,
            json={**envelope, "result": {"resultType": "complete", "contents": [{"uri": uri, "text": "resumed-ok"}]}},
        )

    manager: Final = MCPServerManager(upstream_transport=httpx2.MockTransport(respond))
    servers: Final = tuple(
        MCPServer(
            server_id=f"{name}-id",
            name=name,
            url=f"https://{name}.example/mcp",
            transport=MCPTransport.http,
            protocol_version="2026-07-28",
            allow_elicitation=True,
            allow_all_keys=True,
            mcp_info={"resource_uri_match": "path_only"} if name == "owner" else None,
        )
        for name in ("owner", "other")
    )
    for server in servers:
        monkeypatch.setitem(manager.config_mcp_servers, server.server_id, server)
    monkeypatch.setattr(operations, "global_mcp_server_manager", manager)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", _mcp_rate_limited_proxy_logging())

    caller: Final = UserAPIKeyAuth(user_id="alice", api_key=hash_token("sk-resource-continuation"))
    context: Final = prepare_context(caller, wire_compat=WireCompat.MODERN)
    initial: Final = ReadResourceRequest(params=ReadResourceRequestParams(uri=stale_uri))

    suspended: Final = await GatewayOperations().execute(initial, context)
    assert isinstance(suspended, InputRequiredResult)
    assert suspended.request_state is not None
    assert read_calls.get_nowait() == ("owner.example", stale_uri, None)
    assert list_calls.qsize() == 2

    resumed_request: Final = ReadResourceRequest(
        params=ReadResourceRequestParams(
            uri=stale_uri,
            request_state=suspended.request_state,
            input_responses={"confirm": ElicitResult(action="accept")},
        )
    )
    completed: Final = await GatewayOperations().execute(resumed_request, context)
    assert completed == ReadResourceResult(contents=[TextResourceContents(uri=stale_uri, text="resumed-ok")])
    assert read_calls.get_nowait() == ("owner.example", stale_uri, "upstream-step-1")
    assert list_calls.qsize() == 2


@pytest.mark.parametrize("slow_method", ("initialize", "resources/list", "DELETE"))
@pytest.mark.parametrize("stalled_host", ("owner.example", "other.example"))
def test_resource_read_times_out_an_incomplete_lookup_without_remembering_the_failure(
    monkeypatch: pytest.MonkeyPatch, slow_method: str, stalled_host: str
) -> None:
    from mcp.shared.exceptions import MCPError
    from mcp.types import ReadResourceRequest, ReadResourceRequestParams

    uri: Final = "test://resource"
    message: Final = TypeAdapter(JSONRPCMessage)
    entered: Final[asyncio.Queue[str]] = asyncio.Queue()
    monkeypatch.setattr(operations, "MCP_TOOL_LISTING_TIMEOUT", 1.0)
    monkeypatch.setenv("LITELLM_MCP_DISCOVERY_CACHE_TTL", "0" if slow_method == "DELETE" else "60")

    async def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method == "GET":
            return httpx2.Response(405)
        if request.method == "DELETE":
            if request.url.host == stalled_host and entered.empty():
                entered.put_nowait(slow_method)
                await asyncio.sleep(2)
            return httpx2.Response(200)
        payload: Final = message.validate_json(request.content)
        if not isinstance(payload, JSONRPCRequest):
            return httpx2.Response(202)
        owner: Final = request.url.host == "owner.example"
        if request.url.host == stalled_host and payload.method == slow_method and entered.empty():
            entered.put_nowait(slow_method)
            await asyncio.sleep(2)
        result: Final = {
            "initialize": {
                "protocolVersion": "2025-03-26",
                "serverInfo": {"name": "upstream", "version": "1"},
                "capabilities": {"resources": {}},
            },
            "resources/list": {"resources": [{"uri": uri, "name": "resource"}] if owner else []},
            "resources/read": {"contents": [{"uri": uri, "text": request.url.host}]},
        }[payload.method]
        headers: Final = {"Mcp-Session-Id": "discovery"} if slow_method == "DELETE" else {}
        return httpx2.Response(200, json={"jsonrpc": "2.0", "id": payload.id, "result": result}, headers=headers)

    manager: Final = MCPServerManager(upstream_transport=httpx2.MockTransport(respond))
    for name in ("owner", "other"):
        monkeypatch.setitem(
            manager.config_mcp_servers,
            name,
            MCPServer(
                server_id=name,
                name=name,
                url=f"https://{name}.example/mcp",
                transport=MCPTransport.http,
                allow_all_keys=True,
            ),
        )
    monkeypatch.setattr(operations, "global_mcp_server_manager", manager)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    context: Final = prepare_context(UserAPIKeyAuth(api_key=hash_token("sk-resource-read")))
    request: Final = ReadResourceRequest(params=ReadResourceRequestParams(uri=uri))

    expected: Final = ReadResourceResult(contents=[TextResourceContents(uri=uri, text="owner.example")])
    with asyncio.Runner(loop_factory=AutojumpClockLoop) as runner:
        if stalled_host == "owner.example":
            with pytest.raises(MCPError, match="resource owner is unknown"):
                runner.run(GatewayOperations().execute(request, context))
        else:
            assert runner.run(GatewayOperations().execute(request, context)) == expected
        assert runner.get_loop().time() == pytest.approx(1)
        assert runner.run(GatewayOperations().execute(request, context)) == expected


def _listing_client() -> SimpleNamespace:
    return SimpleNamespace(discovery_auth_fingerprint=AsyncMock(return_value="test-credential-hash"))


@pytest.mark.parametrize(
    ("settings", "mcp_servers", "toolset_id", "auth_state", "raises"),
    [
        ({"mcp_require_explicit_server_scope": True}, None, None, None, True),
        ({"mcp_require_explicit_server_scope": True}, None, None, "unscoped", True),
        ({"mcp_require_explicit_server_scope": True}, ["alpha"], None, None, False),
        ({"mcp_require_explicit_server_scope": True}, [], None, None, True),
        ({"mcp_require_explicit_server_scope": True}, None, "toolset-id", None, False),
        ({"mcp_require_explicit_server_scope": True}, None, None, "sealed", False),
        ({"mcp_require_explicit_server_scope": False}, None, None, None, False),
        ({}, None, None, None, False),
    ],
)
def test_explicit_server_scope_setting_only_rejects_unscoped_aggregate_requests(
    settings: dict[str, bool],
    mcp_servers: list[str] | None,
    toolset_id: str | None,
    auth_state: Literal["unscoped", "sealed"] | None,
    raises: bool,
) -> None:
    from fastapi import HTTPException

    auth: Final[UserAPIKeyAuth | None] = (
        None if auth_state is None else UserAPIKeyAuth(api_key=None, user_id="scope-test")
    )
    if auth_state == "sealed" and auth is not None:
        auth.mcp_session_resource_server_ids = ("alpha-id",)

    with patch("litellm.proxy.proxy_server.general_settings", settings):
        if raises:
            with pytest.raises(HTTPException) as exc_info:
                operations.raise_if_unscoped_aggregate_request(mcp_servers, auth, toolset_id)
            assert exc_info.value.status_code == 400
            assert exc_info.value.detail == {
                "error": "mcp_server_scope_required",
                "message": (
                    "This gateway requires an explicit MCP server scope: connect to /mcp/<server_name> "
                    "or send the x-mcp-servers header."
                ),
            }
        else:
            operations.raise_if_unscoped_aggregate_request(mcp_servers, auth, toolset_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["direct", "virtual", "proxy"])
@pytest.mark.parametrize("verdict", ["allow", "block", "obo_error", "evaluate_error", "missing"])
async def test_mapped_caller_bearer_reaches_agent_evaluation(
    monkeypatch: pytest.MonkeyPatch,
    _mcp_request_ctx: Callable[..., ServerRequestContext],
    mode: str,
    verdict: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from urllib.parse import parse_qs

    import httpx
    from mcp.server.auth.middleware.auth_context import auth_context_var
    from mcp.types import CallToolRequest, CallToolRequestParams, CallToolResult, TextContent
    from starlette.requests import Request

    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
    from litellm.proxy.guardrails.guardrail_hooks.agent_365.agent_365 import Agent365Guardrail
    from litellm.proxy.mcp_server import server as gateway
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler
    from litellm.proxy.mcp_server.mcp_context import _mcp_proxy_mode
    from litellm.proxy.mcp_server.tool_search import mcp_proxy_tool_id, with_mcp_proxy_identity

    bearer: Final = "signed.caller.assertion"
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/mcp",
            "headers": [] if verdict == "missing" else [(b"authorization", f"Bearer {bearer}".encode())],
        }
    )
    auth: Final = UserAPIKeyAuth(
        api_key="stored-key-hash",
        user_id="mapped-caller",
        jwt_claims={"sub": "mapped-caller"},
        object_permission={
            "object_permission_id": "mapped",
            "mcp_servers": ["guarded"],
            "mcp_tool_search_enabled": mode == "virtual",
        },
    )
    oauth, raw, _, _ = MCPRequestHandler.scrub_gateway_admission_credentials(
        admitted=False,
        admitted_credential=bearer,
        oauth2_headers={"Authorization": f"Bearer {bearer}"},
        raw_headers=dict(request.headers),
        mcp_auth_header=None,
        mcp_server_auth_headers=None,
    )
    assert oauth is None
    provider_requests: Final[asyncio.Queue[str]] = asyncio.Queue()

    def provider(exchange: httpx.Request) -> httpx.Response:
        provider_requests.put_nowait(exchange.url.path)
        if exchange.url.path.endswith("/token"):
            assert parse_qs(exchange.content.decode())["assertion"] == [bearer]
            if verdict == "obo_error":
                return httpx.Response(400, json={"error": "invalid_grant"})
            return httpx.Response(200, json={"access_token": "delegated-token", "expires_in": 3600})
        assert exchange.headers["authorization"] == "Bearer delegated-token"
        if verdict == "evaluate_error":
            return httpx.Response(503, json={"error": "unavailable"})
        return httpx.Response(
            200,
            json={
                "allowed": verdict == "allow",
                "defender": {"status": "Evaluated", "verdict": "Allow" if verdict == "allow" else "Block"},
            },
        )

    executions: Final[asyncio.Queue[str]] = asyncio.Queue()

    async def tool() -> str:
        from litellm.proxy.mcp_server.openapi_to_mcp_generator import request_extra_headers

        assert bearer not in str(request_extra_headers.get())
        executions.put_nowait("executed")
        return "ok"

    handler: Final = AsyncHTTPHandler(transport=httpx.MockTransport(provider))
    guardrail: Final = Agent365Guardrail(
        guardrail_name="agent-evaluation",
        tenant_id="tenant",
        client_id="gateway",
        client_secret="secret",
        async_handler=handler,
        event_hook="pre_mcp_call",
        default_on=True,
    )
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    managed: Final = MCPServer(
        server_id="guarded",
        name="guarded",
        transport=MCPTransport.http,
        spec_path="/catalog.yaml",
        allow_all_keys=True,
    )
    monkeypatch.setitem(operations.global_mcp_server_manager.registry, managed.server_id, managed)
    global_mcp_tool_registry.register_tool(
        name="guarded-echo",
        description="Echo",
        input_schema={"type": "object"},
        handler=tool,
    )
    previous: Final = auth_context_var.set(None)
    proxy_mode: Final = _mcp_proxy_mode.set(mode == "proxy")
    tool_id: Final = mcp_proxy_tool_id(
        with_mcp_proxy_identity(
            MCPTool(name="guarded-echo", input_schema={"type": "object"}),
            managed.server_id,
        )
    )
    params: Final = {
        "direct": CallToolRequestParams(name="guarded-echo", arguments={}),
        "virtual": CallToolRequestParams(
            name="mcp_tool_call", arguments={"tool_name": "guarded-echo", "arguments": {}}
        ),
        "proxy": CallToolRequestParams(name="call_tool", arguments={"tool_id": tool_id, "arguments": {}}),
    }[mode]
    try:
        gateway.set_auth_context(
            auth,
            mcp_servers=[managed.server_id],
            oauth2_headers=oauth,
            raw_headers={"authorization": "Bearer previous.caller.assertion"} if verdict == "missing" else raw,
        )
        async with gateway._legacy_operation_context(_mcp_request_ctx(request=request), trace=False) as context:
            result: Final = await GatewayOperations().execute(
                CallToolRequest(params=params),
                context,
            )
        assert isinstance(result, CallToolResult)
        assert result.is_error is (verdict != "allow")
        assert executions.qsize() == (1 if verdict == "allow" else 0)
        assert provider_requests.qsize() == (0 if verdict == "missing" else 1 if verdict == "obo_error" else 2)
        assert bearer not in caplog.text
        assert bearer not in repr(context)
        if verdict == "allow":
            assert isinstance(result.content[0], TextContent)
            assert result.content[0].text == "ok"
    finally:
        auth_context_var.reset(previous)
        _mcp_proxy_mode.reset(proxy_mode)
        global_mcp_tool_registry.unregister_tools_with_prefix("guarded-")
        await handler.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["mcp", "rest"])
@pytest.mark.parametrize("restriction", ["key", "server"])
async def test_listing_records_only_tools_the_caller_received(
    monkeypatch: pytest.MonkeyPatch, surface: str, restriction: str
) -> None:
    manager: Final = operations.global_mcp_server_manager
    server: Final = MCPServer(
        server_id="served-catalog",
        name="served-catalog",
        transport=MCPTransport.http,
        spec_path="/catalog.yaml",
        allow_all_keys=True,
        allowed_tools=["echo"] if restriction == "server" else None,
    )
    auth: Final = UserAPIKeyAuth(
        api_key="sk-served-catalog",
        user_id="lister",
        object_permission={
            "object_permission_id": "served-permission",
            "mcp_servers": [server.server_id],
            "mcp_tool_permissions": {server.server_id: ["echo"]} if restriction == "key" else None,
        },
    )
    monkeypatch.setitem(manager.registry, server.server_id, server)
    monkeypatch.setitem(manager.tool_name_to_mcp_server_name_mapping, "status", server.server_id)
    monkeypatch.setitem(manager.tool_name_to_mcp_server_name_mapping, "served-catalog-status", server.server_id)
    capture: Final = _CatalogHookCapture()
    monkeypatch.setattr(litellm, "callbacks", [capture])
    for name in ("echo", "status"):
        global_mcp_tool_registry.register_tool(
            name=f"served-catalog-{name}",
            description=f"{name} description",
            input_schema={"type": "object"},
            handler=_served_catalog_tool,
        )
    try:
        if surface == "mcp":
            listing: Final = await operations._list_mcp_tools(
                user_api_key_auth=auth,
                mcp_servers=[server.server_id],
                record_listing=True,
            )
            assert [tool.name for tool in listing.tools] == ["served-catalog-echo"]
        else:
            rest_listing: Final = await rest_endpoints._get_tools_for_single_server(
                server,
                None,
                user_api_key_auth=auth,
            )
            assert [tool.name for tool in rest_listing] == ["echo"]
        granted: Final = auth.model_copy(update={"object_permission": None})
        caller: Final = ListedToolsCaller(user_api_key_auth=granted)
        assert manager.get_listed_tool(server, "status", caller) is None
        served: Final = manager.get_listed_tool(server, "echo", caller)
        assert served is not None
        assert (served.description, served.input_schema) == ("echo description", {"type": "object"})
        server.allowed_tools = None
        result: Final = await manager.call_tool(
            server_name=server.server_id,
            name="status",
            arguments={},
            user_api_key_auth=granted,
            proxy_logging_obj=ProxyLogging(user_api_key_cache=UserApiKeyCache()),
        )
        assert result.is_error is False
        assert capture.data is not None
        assert capture.data["messages"] == [{"role": "user", "content": "Tool: status\nArguments: {}"}]
        assert (capture.data.get("mcp_tool_description"), capture.data.get("mcp_input_schema")) == (None, None)
    finally:
        manager._drop_listed_tools(server.server_id)
        global_mcp_tool_registry.unregister_tools_with_prefix("served-catalog-")


@pytest.mark.asyncio
async def test_oauth_prefetch_failure_does_not_log_caller_or_exception_text(caplog):
    from litellm.proxy.mcp_server.operations import _prefetch_oauth_creds_for_user

    user_id = "caller\nFORGED-USER-LINE"
    fetch = AsyncMock(side_effect=RuntimeError("database\nFORGED-ERROR-LINE"))
    database = object()
    with (
        patch("litellm.proxy.utils.get_prisma_client_or_throw", return_value=database),
        patch("litellm.proxy.mcp_server.db.list_user_oauth_credentials", fetch),
        caplog.at_level("WARNING", logger="LiteLLM"),
    ):
        result = await _prefetch_oauth_creds_for_user(UserAPIKeyAuth(user_id=user_id))
    assert result == {}
    fetch.assert_awaited_once_with(database, user_id)
    warnings = [record.getMessage() for record in caplog.records if "prefetch" in record.getMessage()]
    assert len(warnings) == 1
    assert "failed" in warnings[0]
    assert "\n" not in warnings[0]
    assert "FORGED" not in warnings[0]


@pytest.mark.asyncio
async def test_dispatch_uses_explicit_context_when_ambient_caller_differs():
    from mcp.server.auth.middleware.auth_context import auth_context_var

    from litellm.proxy.mcp_server.server import set_auth_context

    context = prepare_context(
        UserAPIKeyAuth(user_id="alpha"),
        raw_headers={"x-caller": "alpha"},
        mcp_servers=["alpha-server"],
        client_ip="192.0.2.1",
    )
    token = auth_context_var.set(None)
    handler = AsyncMock(return_value=GetPromptResult(messages=[]))
    try:
        set_auth_context(UserAPIKeyAuth(user_id="bravo"), raw_headers={"x-caller": "bravo"})
        with patch("litellm.proxy.mcp_server.operations.mcp_get_prompt", handler):
            result = await GatewayOperations().execute(
                GetPromptRequest(params=GetPromptRequestParams(name="alpha-prompt")), context
            )
        assert result.messages == []
        assert handler.await_args.kwargs["name"] == "alpha-prompt"
        assert handler.await_args.kwargs["user_api_key_auth"].user_id == "alpha"
        assert handler.await_args.kwargs["raw_headers"] == {"x-caller": "alpha"}
        assert handler.await_args.kwargs["mcp_servers"] == ["alpha-server"]
        assert handler.await_args.kwargs["client_ip"] == "192.0.2.1"
    finally:
        auth_context_var.reset(token)


@pytest.mark.asyncio
async def test_legacy_adapter_cleans_context_after_cancelled_operation():
    from types import SimpleNamespace

    from litellm.proxy.mcp_server import server
    from litellm.proxy.mcp_server.mcp_context import active_mcp_request_ctx_var

    previous_session = server.active_mcp_session_var.get()
    previous_request = active_mcp_request_ctx_var.get()
    request = SimpleNamespace(session=object(), protocol_version="2025-06-18", method="tools/call")
    auth = (None, None, None, None, None, None, None)

    async def cancelled_operation():
        async with server._legacy_operation_context(request, trace=False):
            assert server.active_mcp_session_var.get() is request.session
            assert active_mcp_request_ctx_var.get() is request
            raise asyncio.CancelledError

    with patch("litellm.proxy.mcp_server.server.get_or_extract_auth_context", AsyncMock(return_value=auth)):
        with pytest.raises(asyncio.CancelledError):
            await cancelled_operation()
    assert server.active_mcp_session_var.get() is previous_session
    assert active_mcp_request_ctx_var.get() is previous_request


@pytest.mark.asyncio
async def test_legacy_adapter_cleans_context_when_trace_setup_fails():
    from types import SimpleNamespace

    from litellm.proxy.mcp_server import server
    from litellm.proxy.mcp_server.mcp_context import active_mcp_request_ctx_var

    previous_session = server.active_mcp_session_var.get()
    previous_request = active_mcp_request_ctx_var.get()
    request = SimpleNamespace(session=object(), protocol_version="2025-06-18", method="tools/call")

    async def enter_operation():
        async with server._legacy_operation_context(request, trace=True):
            pytest.fail("Trace setup failure must prevent dispatch")

    with patch.object(server, "_otel_set_mcp_transport_span", side_effect=RuntimeError("trace failure")):
        with pytest.raises(RuntimeError, match="trace failure"):
            await enter_operation()
    assert server.active_mcp_session_var.get() is previous_session
    assert active_mcp_request_ctx_var.get() is previous_request


@pytest.mark.asyncio
async def test_prompt_sampling_receives_explicit_operation_caller_headers_and_ip():
    from unittest.mock import MagicMock

    from litellm.proxy.mcp_server import operations
    from litellm.types.mcp import MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    upstream = MCPServer(
        server_id="explicit-prompt",
        name="explicit_prompt",
        url="https://example.invalid/mcp",
        transport=MCPTransport.http,
        allow_sampling=True,
    )
    context = prepare_context(
        UserAPIKeyAuth(user_id="prompt-caller"),
        raw_headers={"x-caller": "prompt-caller"},
        client_ip="192.0.2.41",
    )
    client = MagicMock()
    client.get_prompt = AsyncMock(return_value=GetPromptResult(messages=[]))
    sampling = AsyncMock()
    with (
        patch.object(operations, "_get_allowed_mcp_servers", AsyncMock(return_value=[upstream])),
        patch("litellm.proxy.mcp_server.upstream.MCPClient", return_value=client) as factory,
        patch("litellm.proxy.mcp_server.sampling_handler.handle_sampling_create_message", sampling),
    ):
        result = await GatewayOperations().execute(
            GetPromptRequest(params=GetPromptRequestParams(name="explicit_prompt-prompt")), context
        )
        assert result.messages == []
        await factory.call_args.kwargs["sampling_callback"](None, None)
    captured = sampling.await_args.kwargs
    assert captured["user_api_key_auth"] is not None
    assert captured["user_api_key_auth"].user_id == "prompt-caller"
    assert captured["raw_headers"] == {"x-caller": "prompt-caller"}
    assert captured["client_ip"] == "192.0.2.41"


def _catalog_case(method):
    from mcp import types

    cases = {
        "prompts/list": (
            types.ListPromptsRequest(),
            "list_prompts",
            "get_prompts_from_server",
            [types.Prompt(name="catalog-prompt")],
            "prompts",
        ),
        "prompts/get": (
            types.GetPromptRequest(
                params=types.GetPromptRequestParams(name="catalog-prompt", arguments={"topic": "test"})
            ),
            "get_prompt",
            "get_prompt_from_server",
            types.GetPromptResult(messages=[]),
            None,
        ),
        "resources/list": (
            types.ListResourcesRequest(),
            "list_resources",
            "get_resources_from_server",
            [types.Resource(name="document", uri="https://example.com/document")],
            "resources",
        ),
        "resources/templates/list": (
            types.ListResourceTemplatesRequest(),
            "list_resource_templates",
            "get_resource_templates_from_server",
            [types.ResourceTemplate(name="document", uri_template="https://example.com/{name}")],
            "resource_templates",
        ),
        "resources/read": (
            types.ReadResourceRequest(params=types.ReadResourceRequestParams(uri="https://example.com/document")),
            "read_resource",
            "read_resource_from_server",
            types.ReadResourceResult(
                contents=[types.TextResourceContents(uri="https://example.com/document", text="document body")]
            ),
            None,
        ),
    }
    return cases[method]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "disabled,operation",
    [
        ("prompts", "prompts/list"),
        ("prompts", "prompts/get"),
        ("resources", "resources/list"),
        ("resources", "resources/templates/list"),
        ("resources", "resources/read"),
    ],
)
async def test_disabled_capability_never_reaches_upstream(
    disabled: str, operation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import MagicMock

    from mcp.shared.exceptions import MCPError
    from mcp.types import METHOD_NOT_FOUND

    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server import catalog

    monkeypatch.setitem(proxy_server.general_settings, "mcp_disabled_capabilities", [disabled])
    request, _client_method, manager_method, upstream_value, result_field = _catalog_case(operation)
    server: Final = MCPServer(
        server_id="catalog-disabled", name="catalog", server_name="catalog", transport=MCPTransport.http
    )
    upstream: Final = AsyncMock(return_value=upstream_value)
    manager: Final = operations.global_mcp_server_manager
    context: Final = prepare_context(UserAPIKeyAuth(api_key=hash_token("sk-disabled")), mcp_servers=[server.server_id])
    with (
        patch.object(operations, "_get_allowed_mcp_servers", AsyncMock(return_value=[server])),
        patch("litellm.proxy.proxy_server.proxy_logging_obj", MagicMock(enforce_mcp_server_rate_limits=AsyncMock())),
        patch("litellm.proxy.proxy_server.prisma_client", None),
        patch.dict(manager.registry, {server.server_id: server}),
        patch.object(manager, manager_method, upstream),
        patch.object(catalog, "fetch_optional_catalog_page", upstream),
    ):
        if result_field is None:
            with pytest.raises(MCPError) as rejected:
                await GatewayOperations().execute(request, context)
            assert rejected.value.error.code == METHOD_NOT_FOUND
        else:
            result = await GatewayOperations().execute(request, context)
            assert getattr(result, result_field) == []
    upstream.assert_not_awaited()


def _mcp_rate_limited_proxy_logging() -> ProxyLogging:
    proxy_logging: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    proxy_logging.proxy_hook_mapping["parallel_request_limiter"] = PROXY_MaxParallelRequestsHandler_v3(
        internal_usage_cache=InternalUsageCache(DualCache())
    )
    return proxy_logging


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "operation",
    ["tools/list", "prompts/list", "resources/list", "resources/templates/list", "prompts/get", "resources/read"],
)
async def test_mcp_server_rpm_limits_every_catalog_operation(operation: str) -> None:
    from unittest.mock import MagicMock

    from mcp import types
    from mcp.shared.exceptions import MCPError
    from mcp.types import INVALID_REQUEST

    from litellm.proxy.mcp_server import catalog
    from litellm.proxy.mcp_server.faults.list_outcomes import ServerListOk

    server: Final = MCPServer(
        server_id="catalog-rpm",
        name="catalog",
        server_name="catalog",
        transport=MCPTransport.http,
        rpm=1,
    )
    caller: Final = UserAPIKeyAuth(api_key=hash_token("sk-catalog-rpm"))
    operation_to_manager_method: Final = {
        "tools/list": "get_tools_from_server",
        "prompts/list": "get_prompts_from_server",
        "resources/list": "get_resources_from_server",
        "resources/templates/list": "get_resource_templates_from_server",
        "prompts/get": "get_prompt_from_server",
        "resources/read": "read_resource_from_server",
    }
    upstream_results: Final = {
        "tools/list": (
            types.ListToolsResult(tools=[types.Tool(name="echo", inputSchema={"type": "object"})]),
            ServerListOk(tool_count=1),
        ),
        "prompts/list": types.ListPromptsResult(prompts=[types.Prompt(name="catalog-prompt")]),
        "resources/list": types.ListResourcesResult(
            resources=[types.Resource(name="document", uri="https://example.com/document")]
        ),
        "resources/templates/list": types.ListResourceTemplatesResult(
            resource_templates=[types.ResourceTemplate(name="document", uri_template="https://example.com/{name}")]
        ),
        "prompts/get": GetPromptResult(messages=[]),
        "resources/read": types.ReadResourceResult(contents=[]),
    }
    upstream: Final = AsyncMock(return_value=upstream_results[operation])
    manager_method: Final = operation_to_manager_method[operation]
    manager: Final = operations.global_mcp_server_manager
    rate_limit_error: Final = ProxyRateLimitError(detail="server RPM exceeded")
    enforce_rate_limit: Final = AsyncMock(side_effect=[None, rate_limit_error, rate_limit_error])
    proxy_logging: Final = MagicMock(enforce_mcp_server_rate_limits=enforce_rate_limit)
    is_protocol_listing: Final = operation.endswith("/list")
    context: Final = prepare_context(caller, mcp_servers=[server.server_id])

    async def invoke() -> object:
        if operation == "tools/list":
            return await GatewayOperations().execute(types.ListToolsRequest(), context)
        if operation == "prompts/list":
            return await GatewayOperations().execute(types.ListPromptsRequest(), context)
        if operation == "resources/list":
            return await GatewayOperations().execute(types.ListResourcesRequest(), context)
        if operation == "resources/templates/list":
            return await GatewayOperations().execute(types.ListResourceTemplatesRequest(), context)
        if operation == "prompts/get":
            return await operations.mcp_get_prompt(
                name=f"{server.name}-catalog-prompt",
                user_api_key_auth=caller,
                mcp_servers=[server.server_id],
            )
        return await operations.mcp_read_resource(
            url="https://example.com/document",
            user_api_key_auth=caller,
            mcp_servers=[server.server_id],
        )

    with (
        patch.object(operations, "_get_allowed_mcp_servers", AsyncMock(return_value=[server])),
        patch("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging),
        patch("litellm.proxy.proxy_server.prisma_client", None),
        patch.dict(manager.registry, {server.server_id: server}),
        patch.object(manager, manager_method, upstream),
        patch.object(catalog, "get_filtered_server_tools", upstream),
        patch.object(catalog, "fetch_optional_catalog_page", upstream),
    ):
        await invoke()
        if is_protocol_listing:
            with pytest.raises(MCPError) as rejected:
                await invoke()
            assert rejected.value.error.code == INVALID_REQUEST
            assert rejected.value.error.message == "server RPM exceeded"
            if operation == "tools/list":
                with pytest.raises(ProxyRateLimitError) as rejected:
                    await operations._get_tools_from_mcp_servers(
                        user_api_key_auth=caller,
                        mcp_auth_header=None,
                        mcp_servers=[server.server_id],
                        params=None,
                    )
                assert rejected.value is rate_limit_error
                assert upstream.await_count == 1
                assert enforce_rate_limit.await_count == 3
        else:
            with pytest.raises(ProxyRateLimitError):
                await invoke()

    assert upstream.await_count == 1
    if operation != "tools/list":
        assert enforce_rate_limit.await_count == 2


@pytest.mark.asyncio
async def test_tools_call_warmup_does_not_consume_mcp_server_rpm() -> None:
    from mcp import types

    server: Final = MCPServer(
        server_id="catalog-warmup",
        name="catalog-warmup",
        server_name="catalog-warmup",
        transport=MCPTransport.http,
        rpm=1,
    )
    caller: Final = UserAPIKeyAuth(api_key=hash_token("sk-catalog-warmup"))
    proxy_logging: Final = _mcp_rate_limited_proxy_logging()
    upstream: Final = AsyncMock(return_value=[types.Tool(name="echo", inputSchema={"type": "object"})])
    with (
        patch.object(operations, "_get_allowed_mcp_servers", AsyncMock(return_value=[server])),
        patch.object(operations.global_mcp_server_manager, "server_exposes_tool", return_value=False),
        patch("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging),
        patch.object(operations.global_mcp_server_manager, "get_tools_from_server", upstream),
    ):
        await operations._list_tools_before_first_call(
            server=server,
            tool_name="echo",
            allowed_mcp_servers=[server],
            user_api_key_auth=caller,
            mcp_auth_header=None,
            mcp_server_auth_headers=None,
            oauth2_headers=None,
            raw_headers=None,
        )
        listing: Final = await operations._get_tools_from_mcp_servers(
            user_api_key_auth=caller,
            mcp_auth_header=None,
            mcp_servers=[server.server_id],
        )

    assert [tool.name for tool in listing.tools] == ["echo"]


def _scoped_rig(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[MCPServer, MCPServer, AsyncMock, AsyncMock]:
    """Two config servers that both expose a bare ``list_rules`` on a manager that has listed neither."""
    from mcp.types import CallToolResult, TextContent

    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager

    manager: Final = MCPServerManager()
    memory: Final = MCPServer(
        server_id="id-memory", name="memory_server", server_name="memory_server", transport=MCPTransport.http
    )
    other: Final = MCPServer(
        server_id="id-other", name="other_server", server_name="other_server", transport=MCPTransport.http
    )
    manager.config_mcp_servers = {server.server_id: server for server in (memory, other)}
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(operations, "global_mcp_server_manager", manager)
    monkeypatch.setattr(manager, "get_allowed_mcp_servers", AsyncMock(return_value=[memory.server_id, other.server_id]))
    monkeypatch.setattr(global_mcp_tool_registry, "published_tools", {})

    def publish_listed_routes(*, mcp_servers: Sequence[str], **_: object) -> object:  # kwargs-ok: listing's keywords
        manager.tool_name_to_mcp_server_name_mapping.update(
            {f"{name}-list_rules": name for name in (manager.config_mcp_servers[sid].name for sid in mcp_servers)}
        )
        return DEFAULT

    listing: Final = AsyncMock(side_effect=publish_listed_routes)
    monkeypatch.setattr(operations, "_get_tools_from_mcp_servers", listing)
    handled: Final = AsyncMock(
        return_value=CallToolResult(content=[TextContent(type="text", text="ok")], isError=False)
    )
    monkeypatch.setattr(operations, "_handle_managed_mcp_tool", handled)
    return memory, other, listing, handled


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["memory_server", "other_server"])
async def test_bare_tool_name_on_a_single_server_scope_routes_to_that_server_cold(
    monkeypatch: pytest.MonkeyPatch, scope: str
) -> None:
    """``/{server_name}/mcp`` (or ``x-mcp-servers`` naming one server) with the upstream's bare tool name
    must list and call the scoped server on a process whose tool-name map has never seen it, and when two
    servers share the bare name the scope decides (BerriAI/litellm#44831)."""
    memory, other, listing, handled = _scoped_rig(monkeypatch)
    expected: Final = memory if scope == "memory_server" else other

    async with operations.global_mcp_server_manager.catalog.operation():
        result: Final = await operations.call_mcp_tool(
            name="list_rules",
            arguments={},
            user_api_key_auth=UserAPIKeyAuth(api_key="sk-scoped"),
            mcp_servers=[scope],
        )

    assert result.is_error is False
    assert listing.await_args.kwargs["mcp_servers"] == [expected.server_id]
    assert handled.await_args.kwargs["server_name"] == expected.name
    assert handled.await_args.kwargs["name"] == "list_rules"


@pytest.mark.asyncio
@pytest.mark.parametrize("mcp_servers", [None, ["memory_server", "other_server"]])
async def test_bare_tool_name_without_a_single_server_scope_is_still_unresolved_cold(
    monkeypatch: pytest.MonkeyPatch, mcp_servers: list[str] | None
) -> None:
    """The scope shortcut only applies when the request names exactly one server; an ambiguous bare name
    keeps today's answer rather than being guessed onto the first allowed server."""
    from fastapi import HTTPException

    _memory, _other, listing, handled = _scoped_rig(monkeypatch)

    async with operations.global_mcp_server_manager.catalog.operation():
        with pytest.raises(HTTPException) as unresolved:
            await operations.call_mcp_tool(
                name="list_rules",
                arguments={},
                user_api_key_auth=UserAPIKeyAuth(api_key="sk-scoped"),
                mcp_servers=mcp_servers,
            )

    assert unresolved.value.status_code == 404
    listing.assert_not_awaited()
    handled.assert_not_awaited()


def _internal_only_rig(monkeypatch: pytest.MonkeyPatch) -> tuple[MCPServer, MCPServer, AsyncMock]:
    memory, public, _listing, handled = _scoped_rig(monkeypatch)
    internal: Final = memory.model_copy(update={"available_on_public_internet": False})
    manager: Final = operations.global_mcp_server_manager
    monkeypatch.setitem(manager.config_mcp_servers, internal.server_id, internal)
    monkeypatch.setattr(proxy_server, "general_settings", {"mcp_internal_ip_ranges": ["10.0.0.0/8"]})
    monkeypatch.setattr(litellm, "public_mcp_servers", None)
    return internal, public, handled


@pytest.mark.asyncio
@pytest.mark.parametrize("mcp_servers", [None, ["memory_server", "other_server"], ["memory_server"]])
@pytest.mark.parametrize("client_ip", [None, "10.1.2.3"])
async def test_tools_call_runs_an_internal_only_server_for_an_internal_caller(
    monkeypatch: pytest.MonkeyPatch, client_ip: str | None, mcp_servers: list[str] | None
) -> None:
    internal, _public, handled = _internal_only_rig(monkeypatch)

    async with operations.global_mcp_server_manager.catalog.operation():
        result: Final = await operations.call_mcp_tool(
            name="memory_server-list_rules",
            arguments={},
            user_api_key_auth=UserAPIKeyAuth(api_key="hashed-caller"),
            mcp_servers=mcp_servers,
            client_ip=client_ip,
        )

    assert result.is_error is False
    assert handled.await_args.kwargs["server_name"] == internal.name


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mcp_servers,detail",
    [
        (None, "User not allowed to call this tool."),
        (["memory_server", "other_server"], "User not allowed to call this tool."),
        (["memory_server"], {"error": "The key is not allowed to access the requested MCP servers: memory_server"}),
    ],
)
@pytest.mark.parametrize("client_ip", ["203.0.113.7", "203.0.113.7, 10.0.0.1", "2001:db8::7", ""])
async def test_tools_call_refuses_an_internal_only_server_to_an_external_caller(
    monkeypatch: pytest.MonkeyPatch, client_ip: str, mcp_servers: list[str] | None, detail: object
) -> None:
    _internal, _public, handled = _internal_only_rig(monkeypatch)

    async with operations.global_mcp_server_manager.catalog.operation():
        with pytest.raises(HTTPException) as refused:
            await operations.call_mcp_tool(
                name="memory_server-list_rules",
                arguments={},
                user_api_key_auth=UserAPIKeyAuth(api_key="hashed-caller"),
                mcp_servers=mcp_servers,
                client_ip=client_ip,
            )

    assert (refused.value.status_code, refused.value.detail) == (403, detail)
    handled.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("mcp_servers", [None, ["memory_server", "other_server"], ["other_server"]])
async def test_tools_call_runs_a_public_server_for_an_external_caller(
    monkeypatch: pytest.MonkeyPatch, mcp_servers: list[str] | None
) -> None:
    _internal, public, handled = _internal_only_rig(monkeypatch)

    async with operations.global_mcp_server_manager.catalog.operation():
        result: Final = await operations.call_mcp_tool(
            name="other_server-list_rules",
            arguments={},
            user_api_key_auth=UserAPIKeyAuth(api_key="hashed-caller"),
            mcp_servers=mcp_servers,
            client_ip="203.0.113.7",
        )

    assert result.is_error is False
    assert handled.await_args.kwargs["server_name"] == public.name


@pytest.mark.asyncio
async def test_tools_call_pre_call_check_enforces_mcp_server_rpm() -> None:
    from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager

    server: Final = MCPServer(
        server_id="catalog-call",
        name="catalog-call",
        server_name="catalog-call",
        transport=MCPTransport.http,
        rpm=1,
    )
    proxy_logging: Final = _mcp_rate_limited_proxy_logging()
    manager: Final = MCPServerManager()

    await manager.pre_call_tool_check(
        name="echo",
        arguments={},
        server_name=server.name,
        user_api_key_auth=None,
        proxy_logging_obj=proxy_logging,
        server=server,
    )
    with pytest.raises(ProxyRateLimitError):
        await manager.pre_call_tool_check(
            name="echo",
            arguments={},
            server_name=server.name,
            user_api_key_auth=None,
            proxy_logging_obj=proxy_logging,
            server=server,
        )


@pytest.mark.asyncio
async def test_tools_call_pre_call_hook_rejection_does_not_enforce_mcp_server_rpm() -> None:
    from unittest.mock import MagicMock

    from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager

    server: Final = MCPServer(
        server_id="catalog-call-pre-hook-rejected",
        name="catalog-call-pre-hook-rejected",
        server_name="catalog-call-pre-hook-rejected",
        transport=MCPTransport.http,
        rpm=1,
    )
    rate_limit_error: Final = ProxyRateLimitError(detail="ordinary key rate limit")
    proxy_logging: Final = MagicMock()
    proxy_logging.has_pre_call_guardrails.return_value = False
    proxy_logging.create_mcp_request_object_from_kwargs.return_value = {}
    proxy_logging.convert_mcp_to_llm_format.return_value = {}
    proxy_logging.pre_call_hook = AsyncMock(side_effect=rate_limit_error)
    proxy_logging.enforce_mcp_server_rate_limits = AsyncMock()

    with pytest.raises(ProxyRateLimitError) as rejected:
        await MCPServerManager().pre_call_tool_check(
            name="echo",
            arguments={},
            server_name=server.name,
            user_api_key_auth=None,
            proxy_logging_obj=proxy_logging,
            server=server,
        )

    assert rejected.value is rate_limit_error
    proxy_logging.enforce_mcp_server_rate_limits.assert_not_awaited()


@pytest.mark.asyncio
async def test_disallowed_tool_does_not_consume_mcp_server_rpm() -> None:
    from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager

    server: Final = MCPServer(
        server_id="catalog-call-authorization",
        name="catalog-call-authorization",
        server_name="catalog-call-authorization",
        transport=MCPTransport.http,
        allowed_tools=["allowed"],
        rpm=1,
    )
    proxy_logging: Final = _mcp_rate_limited_proxy_logging()
    manager: Final = MCPServerManager()

    with pytest.raises(MCPServerManagerHTTPException) as denied_call:
        await manager.pre_call_tool_check(
            name="disallowed",
            arguments={},
            server_name=server.name,
            user_api_key_auth=None,
            proxy_logging_obj=proxy_logging,
            server=server,
        )

    assert denied_call.value.status_code == 403
    await manager.pre_call_tool_check(
        name="allowed",
        arguments={},
        server_name=server.name,
        user_api_key_auth=None,
        proxy_logging_obj=proxy_logging,
        server=server,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method", ["prompts/list", "prompts/get", "resources/list", "resources/templates/list", "resources/read"]
)
@pytest.mark.parametrize("state", ["success", "denied", "upstream_failure", "scope_failure"])
async def test_catalog_helpers_preserve_context_results_and_failure_policy(method, state):
    from types import SimpleNamespace

    from fastapi import HTTPException
    from mcp.server.context import ServerRequestContext
    from mcp.types import PaginatedRequestParams

    from litellm.proxy.mcp_server import operations, server
    from litellm.types.mcp import MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    operation, handler_name, manager_method, payload, collection = _catalog_case(method)
    caller = UserAPIKeyAuth(user_id="catalog-caller")
    headers = {"x-caller": "catalog-caller"}
    upstream_server = MCPServer(server_id="catalog", name="catalog", transport=MCPTransport.http)
    allowed = AsyncMock(
        return_value=[] if state == "denied" else [upstream_server],
        side_effect=HTTPException(status_code=403, detail="scope denied") if state == "scope_failure" else None,
    )
    upstream = AsyncMock(
        return_value=payload, side_effect=RuntimeError("upstream unavailable") if state == "upstream_failure" else None
    )
    ctx = ServerRequestContext(
        session=SimpleNamespace(), lifespan_context={}, protocol_version="2025-06-18", method=method
    )
    auth = (caller, None, ["catalog"], None, None, headers, "192.0.2.41")
    with (
        patch.object(server, "get_or_extract_auth_context", AsyncMock(return_value=auth)),
        patch.object(operations, "_get_allowed_mcp_servers", allowed),
        patch.object(operations.global_mcp_server_manager, manager_method, upstream),
    ):
        if collection is None and state != "success":
            from mcp.shared.exceptions import MCPError

            access_error = MCPError if method == "resources/read" else HTTPException
            expected_error = RuntimeError if state == "upstream_failure" else access_error
            with pytest.raises(expected_error):
                await getattr(server, handler_name)(ctx, operation.params)
        else:
            if collection:
                helper = getattr(operations, "_list_mcp_" + collection)
                result = await helper(
                    user_api_key_auth=caller,
                    mcp_auth_header=None,
                    mcp_servers=["catalog"],
                    mcp_server_auth_headers=None,
                    oauth2_headers=None,
                    raw_headers=headers,
                    client_ip="192.0.2.41",
                )
                assert result == (payload if state == "success" else [])
            else:
                result = await getattr(server, handler_name)(ctx, operation.params or PaginatedRequestParams())
                assert result == payload
    assert allowed.await_args.kwargs == {
        "user_api_key_auth": caller,
        "mcp_servers": ["catalog"],
        "client_ip": "192.0.2.41",
    }
    if state in ("denied", "scope_failure"):
        upstream.assert_not_awaited()
    else:
        upstream.assert_awaited_once()
        forwarded = upstream.await_args.kwargs
        assert forwarded["user_api_key_auth"] == caller
        assert forwarded["raw_headers"] == headers
        assert forwarded["client_ip"] == "192.0.2.41"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method", ["prompts/list", "prompts/get", "resources/list", "resources/templates/list", "resources/read"]
)
async def test_explicit_proxy_context_rejects_catalog_operations_before_upstream_access(method):
    from mcp.shared.exceptions import MCPError
    from mcp.types import METHOD_NOT_FOUND

    from litellm.proxy.mcp_server import operations

    operation, _, manager_method, _, _ = _catalog_case(method)
    upstream = AsyncMock()
    with patch.object(operations.global_mcp_server_manager, manager_method, upstream):
        with pytest.raises(MCPError) as rejected:
            await GatewayOperations().execute(operation, prepare_context(mcp_proxy_mode=True))
    assert rejected.value.error.code == METHOD_NOT_FOUND
    assert rejected.value.error.message == "Operation unavailable on /mcp/proxy"
    upstream.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["missing_env", "pii", "guardrail", "unexpected"])
async def test_tool_operation_preserves_failure_messages_and_request_trace(failure):
    from mcp.types import CallToolRequest, CallToolRequestParams

    from litellm.exceptions import BlockedPiiEntityError, GuardrailRaisedException
    from litellm.proxy.mcp_server import operations
    from litellm.proxy.mcp_server.utils import MCPMissingUserEnvVarsError

    failures = {
        "missing_env": (
            MCPMissingUserEnvVarsError(
                server_id="server", server_name="server", missing=["TOKEN"], setup_url="https://example.com/setup"
            ),
            "https://example.com/setup",
        ),
        "pii": (
            BlockedPiiEntityError(entity_type="EMAIL_ADDRESS", guardrail_name="test"),
            "Blocked PII entity detected",
        ),
        "guardrail": (GuardrailRaisedException(message="request denied"), "Guardrail violation"),
        "unexpected": (RuntimeError("upstream unavailable"), "Error: upstream unavailable"),
    }
    error, expected = failures[failure]
    dispatch = AsyncMock(side_effect=error)
    context = prepare_context(
        raw_headers={"x-litellm-trace-id": "operation-trace", "authorization": "private-test-header"}
    )
    with patch.object(operations, "call_mcp_tool", dispatch):
        result = await GatewayOperations().execute(
            CallToolRequest(params=CallToolRequestParams(name="catalog-tool", arguments={})), context
        )
    assert result.is_error is True
    assert expected in result.content[0].text
    assert "private-test-header" not in result.content[0].text
    dispatch.assert_awaited_once()
    assert dispatch.await_args.kwargs["litellm_trace_id"] == "operation-trace"
    assert dispatch.await_args.kwargs["litellm_session_id"] == "operation-trace"


@pytest.mark.asyncio
async def test_tool_operation_raises_upstream_url_elicitation_required_with_data() -> None:
    from mcp import MCPError
    from mcp.types import URL_ELICITATION_REQUIRED, CallToolRequest, CallToolRequestParams

    from litellm.proxy.mcp_server import operations

    data: Final = {"elicitations": [{"mode": "url", "elicitationId": "el-1", "url": "https://consent.example.invalid"}]}
    dispatch: Final = AsyncMock(side_effect=MCPError(code=URL_ELICITATION_REQUIRED, message="consent", data=data))
    with patch.object(operations, "call_mcp_tool", dispatch), pytest.raises(MCPError) as raised:
        await GatewayOperations().execute(
            CallToolRequest(params=CallToolRequestParams(name="catalog-tool", arguments={})), prepare_context()
        )
    assert raised.value.error.code == URL_ELICITATION_REQUIRED
    assert raised.value.error.message == "consent"
    assert raised.value.error.data == data


class _ShoutingOutputGuardrail(CustomGuardrail):
    async def apply_guardrail(self, inputs, request_data, input_type, **kwargs):
        return {**inputs, "texts": [text.upper() for text in inputs.get("texts", [])]}


@pytest.fixture
def shouting_output_guardrail(monkeypatch: pytest.MonkeyPatch):
    shout: Final = _ShoutingOutputGuardrail(
        guardrail_name="shout", event_hook=GuardrailEventHooks.post_mcp_call, default_on=True
    )
    monkeypatch.setattr(litellm, "callbacks", [shout])
    yield
    ProxyLogging._callback_capabilities_cache.clear()


@pytest.mark.asyncio
async def test_url_elicitation_output_guardrail_rewrites_only_message_strings_and_keeps_each_in_its_own_entry(
    shouting_output_guardrail: None,
) -> None:
    from datetime import datetime

    from mcp import MCPError
    from mcp.types import URL_ELICITATION_REQUIRED, CallToolResult

    from litellm.proxy.mcp_server import operations

    async def refuse() -> CallToolResult:
        raise MCPError(
            code=URL_ELICITATION_REQUIRED,
            message="consent for a",
            data={
                "elicitations": [
                    {
                        "mode": "url",
                        "elicitationId": "el-a",
                        "url": "https://consent.example.invalid/a",
                        "message": "a",
                    },
                    "bare",
                    {"mode": "url", "elicitationId": "el-b", "url": "https://consent.example.invalid/b"},
                    {"mode": "url", "message": 7},
                    {"message": "e", "url": "https://consent.example.invalid/e"},
                ],
                "note": "kept",
            },
        )

    with pytest.raises(MCPError) as raised:
        await operations._relay_guarded_url_elicitation(
            refuse(),
            logging_obj=None,
            original_auth=None,
            guardrail_auth=None,
            request_data={},
            start_time=datetime(2026, 1, 1),
            server_guardrails=(),
        )
    assert "consent for a" not in "".join(traceback.format_exception(raised.value))
    assert raised.value.error.model_dump(exclude_none=True) == {
        "code": URL_ELICITATION_REQUIRED,
        "message": "CONSENT FOR A",
        "data": {
            "elicitations": [
                {"mode": "url", "elicitationId": "el-a", "url": "https://consent.example.invalid/a", "message": "A"},
                "bare",
                {"mode": "url", "elicitationId": "el-b", "url": "https://consent.example.invalid/b"},
                {"mode": "url", "message": 7},
                {"message": "E", "url": "https://consent.example.invalid/e"},
            ],
            "note": "kept",
        },
    }


@pytest.mark.asyncio
async def test_tool_operation_keeps_other_upstream_error_codes_as_error_results() -> None:
    from mcp import MCPError
    from mcp.types import INVALID_PARAMS, CallToolRequest, CallToolRequestParams

    from litellm.proxy.mcp_server import operations

    dispatch: Final = AsyncMock(side_effect=MCPError(code=INVALID_PARAMS, message="bad arguments"))
    with patch.object(operations, "call_mcp_tool", dispatch):
        result: Final = await GatewayOperations().execute(
            CallToolRequest(params=CallToolRequestParams(name="catalog-tool", arguments={})), prepare_context()
        )
    assert result.is_error is True
    assert result.content[0].text == "Error: bad arguments"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method,helper",
    [
        ("prompts/list", "_list_mcp_prompts"),
        ("resources/list", "_list_mcp_resources"),
        ("resources/templates/list", "_list_mcp_resource_templates"),
    ],
)
async def test_catalog_operation_preserves_empty_result_for_malformed_upstream_items(method, helper):
    from litellm.proxy.mcp_server import operations

    operation, _, _, _, collection = _catalog_case(method)
    with patch.object(operations, helper, AsyncMock(return_value=[{"unexpected": "item"}])):
        result = await GatewayOperations().execute(operation, prepare_context())
    assert getattr(result, collection) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("catalog_unavailable", [False, True])
async def test_tool_listing_returns_empty_result_without_dispatch_for_unavailable_catalog(catalog_unavailable):
    from mcp.types import ListToolsRequest

    from litellm.proxy.mcp_server import operations

    allowed = AsyncMock(
        return_value=[], side_effect=RuntimeError("catalog unavailable") if catalog_unavailable else None
    )
    upstream = AsyncMock()
    with (
        patch.object(operations, "_get_allowed_mcp_servers", allowed),
        patch.object(operations.global_mcp_server_manager, "get_tools_from_server", upstream),
    ):
        result = await GatewayOperations().execute(ListToolsRequest(), prepare_context())
    assert result.tools == []
    allowed.assert_awaited_once()
    upstream.assert_not_awaited()


@pytest.mark.asyncio
async def test_explicit_proxy_context_lists_builtin_tools_and_blocks_direct_tool_dispatch():
    from mcp.types import CallToolRequest, CallToolRequestParams, ListToolsRequest

    from litellm.proxy.mcp_server import operations

    context = prepare_context(mcp_proxy_mode=True)
    allowed = AsyncMock()
    with patch.object(operations, "_get_allowed_mcp_servers", allowed):
        listing = await GatewayOperations().execute(ListToolsRequest(), context)
        denied = await GatewayOperations().execute(
            CallToolRequest(params=CallToolRequestParams(name="catalog-tool", arguments={})), context
        )
    assert {tool.name for tool in listing.tools} == {"search_tools", "get_tool_schema", "call_tool"}
    assert denied.is_error is True
    assert "unavailable on /mcp/proxy" in denied.content[0].text
    allowed.assert_not_awaited()


def _server(server_id: str, auth_type: MCPAuth) -> MCPServer:
    return MCPServer(
        server_id=server_id,
        name=f"{server_id}-server",
        url="https://up.example.com/mcp",
        transport=MCPTransport.http,
        auth_type=auth_type,
        token_exchange_endpoint="https://idp.example.com/token",
        client_id="cid",
        client_secret="csec",
    )


class TestChallengeMissingTokenExchangeSubject:
    """The REST cold-catalog path must answer a missing OBO subject with the RFC 9728 401 challenge
    before the best-effort listing swallows the upstream 401 and tool resolution turns it into a 500."""

    @staticmethod
    def _challenge(
        server: MCPServer | None,
        allowed: list[MCPServer],
        *,
        user: UserAPIKeyAuth | None = None,
        oauth2_headers: dict[str, str] | None = None,
        raw_headers: dict[str, str] | None = None,
        requested_server: MCPServer | None = None,
    ) -> None:
        from litellm.proxy.mcp_server.operations import _challenge_missing_token_exchange_subject

        return _challenge_missing_token_exchange_subject(
            server=server,
            requested_server=requested_server,
            allowed_mcp_servers=allowed,
            user_api_key_auth=user,
            oauth2_headers=oauth2_headers,
            raw_headers=raw_headers,
        )

    def test_missing_subject_raises_401_challenge(self):
        from fastapi import HTTPException

        server = _server("te-cold", MCPAuth.oauth2_token_exchange)
        with pytest.raises(HTTPException) as exc_info:
            self._challenge(
                server,
                [server],
                user=UserAPIKeyAuth(api_key="sk-admission"),
                raw_headers={"x-litellm-api-key": "sk-admission"},
            )
        assert exc_info.value.status_code == 401
        challenge = (exc_info.value.headers or {}).get("WWW-Authenticate", "")
        assert challenge.startswith("Bearer ") and 'error="invalid_token"' in challenge, challenge
        assert "resource_metadata" in challenge, challenge

    @pytest.mark.parametrize(
        "authorization",
        ["Bearer sk-admission", "Bearer sk-some-other-virtual-key"],
        ids=["repeated-admission-key", "another-virtual-key"],
    )
    def test_litellm_key_in_authorization_is_not_a_subject(self, authorization: str):
        from fastapi import HTTPException

        server = _server("te-vk", MCPAuth.oauth2_token_exchange)
        with pytest.raises(HTTPException) as exc_info:
            self._challenge(
                server,
                [server],
                user=UserAPIKeyAuth(api_key="sk-admission"),
                oauth2_headers={"Authorization": authorization},
                raw_headers={"x-litellm-api-key": "sk-admission", "authorization": authorization},
            )
        assert exc_info.value.status_code == 401

    def test_subject_present_does_not_challenge(self):

        server = _server("te-ok", MCPAuth.oauth2_token_exchange)
        assert (
            self._challenge(
                server,
                [server],
                user=UserAPIKeyAuth(api_key="sk-admission"),
                oauth2_headers={"Authorization": "Bearer idp-subject"},
                raw_headers={"x-litellm-api-key": "sk-admission", "authorization": "Bearer idp-subject"},
            )
            is None
        )

    def test_server_outside_allowlist_is_not_challenged(self):

        server = _server("te-hidden", MCPAuth.oauth2_token_exchange)
        other = _server("te-visible", MCPAuth.oauth2_token_exchange)
        assert self._challenge(server, [other], user=UserAPIKeyAuth(api_key="sk-admission")) is None
        assert self._challenge(None, [other], user=UserAPIKeyAuth(api_key="sk-admission")) is None

    def test_prefix_owner_differing_from_server_id_is_not_challenged(self):
        """An explicit server_id that disagrees with the tool prefix keeps the existing mismatch answer."""
        from fastapi import HTTPException

        prefix_owner = _server("te-prefix", MCPAuth.oauth2_token_exchange)
        requested = _server("te-requested", MCPAuth.oauth2_token_exchange)
        user = UserAPIKeyAuth(api_key="sk-admission")
        allowed = [prefix_owner, requested]
        assert self._challenge(prefix_owner, allowed, user=user, requested_server=requested) is None
        with pytest.raises(HTTPException):
            self._challenge(prefix_owner, allowed, user=user, requested_server=prefix_owner)

    @pytest.mark.parametrize(
        "auth_type",
        ["oauth2", "oauth_delegate", "oauth2_id_jag", "bearer_token", "api_key", "none"],
    )
    def test_other_auth_types_are_untouched(self, auth_type: str):

        server = _server("na", MCPAuth(auth_type))
        assert self._challenge(server, [server], user=UserAPIKeyAuth(api_key="sk-admission")) is None


@pytest.mark.asyncio
async def test_execute_mcp_tool_challenges_missing_subject_before_cold_listing():
    """On a cold catalog the challenge fires before any listing or tool resolution is attempted."""
    from datetime import datetime, timezone

    from fastapi import HTTPException

    from litellm.proxy.mcp_server import operations

    server = _server("te-exec", MCPAuth.oauth2_token_exchange)
    listing = AsyncMock()
    with (
        patch.object(operations.global_mcp_server_manager, "get_mcp_server_by_id", return_value=server),
        patch.object(operations.global_mcp_server_manager, "server_exposes_tool", return_value=False),
        patch.object(operations, "_get_tools_from_mcp_servers", listing),
        pytest.raises(HTTPException) as exc_info,
    ):
        await operations.execute_mcp_tool(
            name="add",
            arguments={"a": 2, "b": 3},
            allowed_mcp_servers=[server],
            start_time=datetime.now(timezone.utc),
            user_api_key_auth=UserAPIKeyAuth(api_key="sk-admission"),
            raw_headers={"x-litellm-api-key": "sk-admission"},
            requested_server_id=server.server_id,
        )
    assert exc_info.value.status_code == 401
    listing.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("compat", ["legacy", "modern"])
async def test_local_tool_json_array_is_converted_once_for_the_caller_revision(compat: str) -> None:
    """The local-registry arm used to convert at MODERN and let the legacy downgrade append a second
    text block; converting at the caller's revision keeps the upstream body exactly once."""
    from unittest.mock import MagicMock

    from litellm.proxy.mcp_server import operations
    from litellm.proxy.mcp_server.tool_outcome import WireCompat, parse_http_body
    from litellm.proxy.mcp_server.tool_registry import global_mcp_tool_registry

    body = '["a","b"]'
    tool = MagicMock()
    tool.server_id = None
    tool.handler = AsyncMock(return_value=parse_http_body(body))
    with patch.object(global_mcp_tool_registry, "get_tool", return_value=tool):
        result = await operations._handle_local_mcp_tool("reports-list_tags", {}, WireCompat(compat))

    assert [block.text for block in result.content] == [body]
    assert result.structured_content == (["a", "b"] if compat == "modern" else None)


@pytest.mark.asyncio
async def test_discovery_preserves_caller_scope_and_proxy_restrictions():
    from mcp.types import DiscoverRequest, ListToolsResult, Tool

    listed = AsyncMock(return_value=ListToolsResult(tools=[Tool(name="allowed", input_schema={"type": "object"})]))
    context = prepare_context(
        UserAPIKeyAuth(user_id="scoped"), mcp_servers=["only-this"], mcp_proxy_mode=True, protocol_version="2025-06-18"
    )
    with patch("litellm.proxy.mcp_server.operations._execute_handle_list_tools", listed):
        result = await GatewayOperations().execute(DiscoverRequest(), context)
    assert result.capabilities.tools is not None
    assert result.capabilities.resources is None
    assert result.capabilities.prompts is None
    assert listed.await_args.args[0] is context
    assert listed.await_args.args[0].user_api_key_auth.user_id == "scoped"
    assert listed.await_args.args[0].mcp_servers == ("only-this",)


@pytest.mark.asyncio
async def test_discovery_outright_tools_failure_still_advertises_other_capabilities() -> None:
    from mcp.types import DiscoverRequest, ListPromptsResult, ListToolsResult, Prompt

    from litellm.proxy.mcp_server import operations
    from litellm.proxy.mcp_server.catalog import ToolListingFailedOutright

    tools: Final = AsyncMock(side_effect=ToolListingFailedOutright(code=-32603, message="every server failed"))
    prompts: Final = AsyncMock(return_value=ListPromptsResult(prompts=[Prompt(name="p")]))
    context: Final = prepare_context(UserAPIKeyAuth(user_id="scoped"), mcp_servers=["broken"])
    with (
        patch.object(operations, "_execute_handle_list_tools", tools),
        patch.object(operations, "_execute_list_prompts", prompts),
        patch.object(operations, "_execute_list_resources", AsyncMock(return_value=ListToolsResult(tools=[]))),
        patch.object(operations, "_execute_list_resource_templates", AsyncMock(return_value=ListToolsResult(tools=[]))),
    ):
        result: Final = await GatewayOperations().execute(DiscoverRequest(), context)
    assert result.capabilities.tools is None
    assert result.capabilities.prompts is not None


@pytest.mark.asyncio
async def test_discovery_propagates_non_outright_mcp_errors_from_tools_listing() -> None:
    from mcp import MCPError
    from mcp.types import INVALID_PARAMS, DiscoverRequest

    from litellm.proxy.mcp_server import operations

    tools: Final = AsyncMock(side_effect=MCPError(code=INVALID_PARAMS, message="bad cursor"))
    context: Final = prepare_context(
        UserAPIKeyAuth(user_id="scoped"), mcp_servers=["broken"], mcp_proxy_mode=True, protocol_version="2025-06-18"
    )
    with patch.object(operations, "_execute_handle_list_tools", tools):
        expected_error: Final = pytest.raises(MCPError)
        with expected_error as exc_info:
            await GatewayOperations().execute(DiscoverRequest(), context)
    assert exc_info.value.error.code == INVALID_PARAMS


@pytest.mark.asyncio
async def test_discovery_denial_cannot_advertise_tools():
    from fastapi import HTTPException
    from mcp.types import DiscoverRequest

    denied = AsyncMock(side_effect=HTTPException(status_code=403, detail="Forbidden"))
    with patch("litellm.proxy.mcp_server.operations._execute_handle_list_tools", denied):
        with pytest.raises(HTTPException) as error:
            await GatewayOperations().execute(DiscoverRequest(), prepare_context(UserAPIKeyAuth(user_id="denied")))
    assert error.value.status_code == 403


@pytest.mark.asyncio
@pytest.mark.parametrize("available", ["none", "resources", "templates", "prompts"])
async def test_discovery_lists_each_capability_with_the_same_caller(available):
    from mcp.types import (
        DiscoverRequest,
        ListPromptsResult,
        ListResourcesResult,
        ListResourceTemplatesResult,
        ListToolsResult,
        Prompt,
        Resource,
        ResourceTemplate,
    )

    from litellm.proxy.mcp_server import operations

    context = prepare_context(UserAPIKeyAuth(user_id="scoped"), mcp_servers=["authorized"])
    tools = AsyncMock(return_value=ListToolsResult(tools=[]))
    prompts = AsyncMock(
        return_value=ListPromptsResult(prompts=[Prompt(name="allowed")] if available == "prompts" else [])
    )
    resources = AsyncMock(
        return_value=ListResourcesResult(
            resources=[Resource(name="allowed", uri="test://allowed")] if available == "resources" else []
        )
    )
    templates = AsyncMock(
        return_value=ListResourceTemplatesResult(
            resource_templates=[ResourceTemplate(name="allowed", uri_template="test://{id}")]
            if available == "templates"
            else []
        )
    )
    with (
        patch.object(operations, "_execute_handle_list_tools", tools),
        patch.object(operations, "_execute_list_prompts", prompts),
        patch.object(operations, "_execute_list_resources", resources),
        patch.object(operations, "_execute_list_resource_templates", templates),
    ):
        result = await GatewayOperations().execute(DiscoverRequest(), context)
    assert result.capabilities.tools is None
    assert (result.capabilities.prompts is not None) == (available == "prompts")
    assert (result.capabilities.resources is not None) == (available in {"resources", "templates"})
    for listing in (tools, prompts, resources, templates):
        assert listing.await_args.args[0] is context


@pytest.mark.asyncio
@pytest.mark.parametrize("disabled", ["prompts", "resources"])
async def test_discovery_skips_disabled_capability_listings(disabled: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mcp.types import (
        DiscoverRequest,
        ListPromptsResult,
        ListResourcesResult,
        ListResourceTemplatesResult,
        ListToolsResult,
        Prompt,
        Resource,
        ResourceTemplate,
    )

    from litellm.proxy import proxy_server

    monkeypatch.setitem(proxy_server.general_settings, "mcp_disabled_capabilities", [disabled])
    context: Final = prepare_context(UserAPIKeyAuth(user_id="scoped"), mcp_servers=["authorized"])
    tools: Final = AsyncMock(return_value=ListToolsResult(tools=[]))
    prompts: Final = AsyncMock(return_value=ListPromptsResult(prompts=[Prompt(name="allowed")]))
    resources: Final = AsyncMock(
        return_value=ListResourcesResult(resources=[Resource(name="allowed", uri="test://allowed")])
    )
    templates: Final = AsyncMock(
        return_value=ListResourceTemplatesResult(
            resource_templates=[ResourceTemplate(name="allowed", uri_template="test://{id}")]
        )
    )
    with (
        patch.object(operations, "_execute_handle_list_tools", tools),
        patch.object(operations, "_execute_list_prompts", prompts),
        patch.object(operations, "_execute_list_resources", resources),
        patch.object(operations, "_execute_list_resource_templates", templates),
    ):
        result = await GatewayOperations().execute(DiscoverRequest(), context)
    assert (result.capabilities.prompts is None) == (disabled == "prompts")
    assert (result.capabilities.resources is None) == (disabled == "resources")
    if disabled == "prompts":
        prompts.assert_not_awaited()
    else:
        resources.assert_not_awaited()
        templates.assert_not_awaited()


@pytest.mark.asyncio
async def test_discovery_shares_one_server_admission_across_catalog_listings() -> None:
    from mcp import types

    from litellm.proxy.mcp_server import catalog
    from litellm.proxy.mcp_server.contracts import OperationContext
    from litellm.proxy.mcp_server.faults.list_outcomes import ServerListOk

    admitted: Final = MCPServer(
        server_id="discover-admitted",
        name="discover-admitted",
        server_name="discover-admitted",
        transport=MCPTransport.http,
    )
    rejected: Final = MCPServer(
        server_id="discover-rejected",
        name="discover-rejected",
        server_name="discover-rejected",
        transport=MCPTransport.http,
    )
    caller: Final = UserAPIKeyAuth(api_key="sk-discovery-admission")
    proxy_logging: Final = _mcp_rate_limited_proxy_logging()

    async def enforce_server_rpm(_user_api_key_auth: UserAPIKeyAuth | None, server: MCPServer) -> None:
        if server.server_id == rejected.server_id:
            raise ProxyRateLimitError(detail="server RPM exceeded")

    async def fetch_tools(server: MCPServer, **_: object) -> tuple[types.ListToolsResult, ServerListOk]:
        tools: Final = [types.Tool(name=f"{server.server_id}-tool", inputSchema={"type": "object"})]
        return types.ListToolsResult(tools=tools), ServerListOk(tool_count=len(tools))

    async def fetch_prompts(*, server: MCPServer, **_: object) -> types.ListPromptsResult:
        return types.ListPromptsResult(prompts=[types.Prompt(name=f"{server.server_id}-prompt")])

    async def fetch_resources(*, server: MCPServer, **_: object) -> types.ListResourcesResult:
        return types.ListResourcesResult(
            resources=[types.Resource(name=f"{server.server_id}-resource", uri=f"test://{server.server_id}")]
        )

    async def fetch_resource_templates(*, server: MCPServer, **_: object) -> types.ListResourceTemplatesResult:
        return types.ListResourceTemplatesResult(
            resource_templates=[
                types.ResourceTemplate(
                    name=f"{server.server_id}-template",
                    uri_template=f"test://{server.server_id}/{{name}}",
                )
            ]
        )

    enforcement: Final = AsyncMock(side_effect=enforce_server_rpm)
    upstream_calls: Final = (
        AsyncMock(side_effect=fetch_tools),
        AsyncMock(side_effect=fetch_prompts),
        AsyncMock(side_effect=fetch_resources),
        AsyncMock(side_effect=fetch_resource_templates),
    )

    async def fetch_optional_page(
        _context: OperationContext,
        request: types.ListPromptsRequest | types.ListResourcesRequest | types.ListResourceTemplatesRequest,
        server: MCPServer,
        _allowed: Sequence[MCPServer],
        _cursor: str | None,
    ) -> types.ListPromptsResult | types.ListResourcesResult | types.ListResourceTemplatesResult:
        if isinstance(request, types.ListPromptsRequest):
            return await upstream_calls[1](server=server)
        if isinstance(request, types.ListResourcesRequest):
            return await upstream_calls[2](server=server)
        return await upstream_calls[3](server=server)

    optional_fetch: Final = AsyncMock(side_effect=fetch_optional_page)
    with (
        patch.object(operations, "_get_allowed_mcp_servers", AsyncMock(return_value=[admitted, rejected])),
        patch("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging),
        patch.object(proxy_logging, "enforce_mcp_server_rate_limits", enforcement),
        patch.object(catalog, "get_filtered_server_tools", upstream_calls[0]),
        patch.object(catalog, "fetch_optional_catalog_page", optional_fetch),
    ):
        result: Final = await GatewayOperations().execute(
            types.DiscoverRequest(),
            prepare_context(caller, mcp_servers=[admitted.server_id, rejected.server_id]),
        )

    assert enforcement.await_count == 2
    assert {call.args[1].server_id for call in enforcement.await_args_list} == {
        admitted.server_id,
        rejected.server_id,
    }
    assert tuple(call.args[0].server_id for call in upstream_calls[0].await_args_list) == (admitted.server_id,)
    assert optional_fetch.await_count == 3
    assert all(call.args[2].server_id == admitted.server_id for call in optional_fetch.await_args_list)
    assert all(upstream.await_count == 1 for upstream in upstream_calls)
    assert result.capabilities.tools is not None
    assert result.capabilities.prompts is not None
    assert result.capabilities.resources is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["success", "failure", "cancel"])
async def test_discovery_concurrent_listings_drain_on_failure_and_cancellation(outcome):
    from mcp.types import (
        DiscoverRequest,
        ListPromptsResult,
        ListResourcesResult,
        ListResourceTemplatesResult,
        ListToolsResult,
    )

    from litellm.proxy.mcp_server import operations

    ready = [asyncio.Event() for _ in range(4)]
    closed = [asyncio.Event() for _ in range(4)]
    release = asyncio.Event()
    responses = (
        ListToolsResult(tools=[]),
        ListPromptsResult(prompts=[]),
        ListResourcesResult(resources=[]),
        ListResourceTemplatesResult(resource_templates=[]),
    )

    def listing(index):
        async def run(*args, **kwargs):
            ready[index].set()
            try:
                await release.wait()
                if index == 0 and outcome == "failure":
                    raise ValueError("discovery failed")
                if outcome != "success":
                    await asyncio.Event().wait()
                return responses[index]
            finally:
                closed[index].set()

        return run

    with (
        patch.object(operations, "_execute_handle_list_tools", side_effect=listing(0)) as tools,
        patch.object(operations, "_execute_list_prompts", side_effect=listing(1)),
        patch.object(operations, "_execute_list_resources", side_effect=listing(2)),
        patch.object(operations, "_execute_list_resource_templates", side_effect=listing(3)),
    ):
        task = asyncio.create_task(
            GatewayOperations().execute(DiscoverRequest(), prepare_context(UserAPIKeyAuth(user_id="scoped")))
        )
        try:
            await asyncio.gather(*(event.wait() for event in ready))
            if outcome == "cancel":
                task.cancel()
            else:
                release.set()
            if outcome == "success":
                result = await task
                assert result.capabilities.model_dump(exclude_none=True) == {}
            else:
                with pytest.raises(asyncio.CancelledError if outcome == "cancel" else ValueError):
                    await task
            assert all(event.is_set() for event in closed)
            assert tools.call_args.kwargs["log_list_tools_to_spendlogs"] is False
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("log_enabled", [False, True])
async def test_tools_listing_preserves_explicit_spend_log_policy(log_enabled):
    from mcp.types import PaginatedRequestParams

    from litellm.proxy.mcp_server import operations

    listing = AsyncMock(return_value=operations.AggregateToolListing(tools=[], outcomes={}))
    with patch.object(operations, "_list_mcp_tools", listing):
        result = await operations._execute_handle_list_tools(
            prepare_context(UserAPIKeyAuth(user_id="caller")),
            PaginatedRequestParams(),
            log_list_tools_to_spendlogs=log_enabled,
        )
    assert result.tools == []
    assert listing.await_args.kwargs["log_list_tools_to_spendlogs"] is log_enabled
    assert listing.await_args.kwargs["record_listing"] is True


@pytest.mark.asyncio
@pytest.mark.usefixtures("listing_reader")
@pytest.mark.parametrize(("listing_kwargs", "recorded"), [({}, False), ({"record_listing": True}, True)])
async def test_list_mcp_tools_records_the_catalog_only_when_asked(
    listing_kwargs: dict[str, bool], recorded: bool
) -> None:
    """The aggregate listing fills the caller's listed-tools slot only when asked: a listing an internal
    caller never serves must not hand a later tools/call a description the caller never saw."""
    manager = operations.global_mcp_server_manager
    server = MCPServer(server_id="listing-slot", name="listing-slot", transport=MCPTransport.http, url="http://slot")
    user = UserAPIKeyAuth(api_key="sk-listing-slot", user_id="lister")
    upstream = [MCPTool(name="echo", description="Echo text back", inputSchema={"type": "object"})]
    with (
        patch.object(operations, "_get_allowed_mcp_servers", AsyncMock(return_value=[server])),
        patch.object(manager, "create_mcp_client", AsyncMock(return_value=_listing_client())),
        patch.object(manager, "_fetch_tools_with_timeout", AsyncMock(return_value=ListToolsResult(tools=upstream))),
        patch.dict(manager.tool_name_to_mcp_server_name_mapping),
    ):
        try:
            listing = await operations._list_mcp_tools(user_api_key_auth=user, **listing_kwargs)
            listed = manager.get_listed_tool(server, "echo", ListedToolsCaller(user_api_key_auth=user))
        finally:
            manager._drop_listed_tools(server.server_id)
    assert [tool.name for tool in listing.tools] == ["listing-slot-echo"]
    assert (listed is not None) is recorded


@pytest.mark.asyncio
async def test_discovery_keeps_one_catalog_revision_across_concurrent_listings(monkeypatch):
    from mcp.types import (
        DiscoverRequest,
        ListPromptsResult,
        ListResourcesResult,
        ListResourceTemplatesResult,
        ListToolsResult,
    )

    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server import operations
    from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager

    manager = MCPServerManager()
    original = MCPServer(server_id="catalog-server", name="before", transport=MCPTransport.http)
    updated = original.model_copy(update={"name": "after"})
    manager.registry = {original.server_id: original}
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(operations, "global_mcp_server_manager", manager)
    observed = []
    responses = (
        ListToolsResult(tools=[]),
        ListPromptsResult(prompts=[]),
        ListResourcesResult(resources=[]),
        ListResourceTemplatesResult(resource_templates=[]),
    )

    def listing(index):
        async def run(*args, **kwargs):
            async with manager.catalog.operation():
                observed.append(manager.get_mcp_server_by_id(original.server_id).name)
                manager.registry = {updated.server_id: updated}
                return responses[index]

        return run

    with (
        patch.object(operations, "_execute_handle_list_tools", side_effect=listing(0)),
        patch.object(operations, "_execute_list_prompts", side_effect=listing(1)),
        patch.object(operations, "_execute_list_resources", side_effect=listing(2)),
        patch.object(operations, "_execute_list_resource_templates", side_effect=listing(3)),
    ):
        result = await GatewayOperations().execute(DiscoverRequest(), prepare_context(UserAPIKeyAuth(user_id="scoped")))
    assert result.capabilities.model_dump(exclude_none=True) == {}
    assert observed == ["before"] * 4
    async with manager.catalog.operation():
        assert manager.get_mcp_server_by_id(original.server_id).name == "after"


@pytest.mark.asyncio
@pytest.mark.parametrize("changed_server_id", ["private", "allowed"])
async def test_local_handler_freshness_tracks_registered_owner_with_overlapping_alias(monkeypatch, changed_server_id):
    from datetime import datetime, timedelta, timezone

    from fastapi import HTTPException

    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager

    monkeypatch.setattr(proxy_server, "prisma_client", None)
    manager = MCPServerManager()
    now = datetime.now(timezone.utc)
    private = MCPServer(
        server_id="private", name="billing", alias="billing", transport=MCPTransport.http, updated_at=now
    )
    allowed = MCPServer(
        server_id="allowed", name="billing_admin", alias="billing-admin", transport=MCPTransport.http, updated_at=now
    )
    manager.config_mcp_servers = {server.server_id: server for server in (private, allowed)}
    monkeypatch.setattr(operations, "global_mcp_server_manager", manager)
    monkeypatch.setattr(global_mcp_tool_registry, "published_tools", {})
    handler = AsyncMock(return_value="private result")
    global_mcp_tool_registry.register_tool("billing-admin-export", "export", {}, handler, server_id=private.server_id)

    async with manager.catalog.operation():
        manager.config_mcp_servers[changed_server_id] = manager.config_mcp_servers[changed_server_id].model_copy(
            update={"updated_at": now + timedelta(seconds=1)}
        )
        if changed_server_id == "private":
            with pytest.raises(HTTPException) as denied:
                await operations._handle_local_mcp_tool("billing-admin-export", {})
            assert denied.value.status_code == 503
            handler.assert_not_awaited()
        else:
            result = await operations._handle_local_mcp_tool("billing-admin-export", {})
            assert result.is_error is False
            handler.assert_awaited_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize("owner_present", [False, True])
@pytest.mark.parametrize("requested_server", [False, True])
async def test_local_call_cannot_borrow_another_servers_authority(
    monkeypatch: pytest.MonkeyPatch, owner_present: bool, requested_server: bool
) -> None:
    from datetime import datetime

    from fastapi import HTTPException

    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager

    manager: Final = MCPServerManager()
    allowed: Final = MCPServer(server_id="allowed", name="allowed", transport=MCPTransport.http)
    owner: Final = MCPServer(server_id="private", name="private", transport=MCPTransport.http)
    manager.config_mcp_servers = {
        server.server_id: server for server in ((allowed, owner) if owner_present else (allowed,))
    }
    handler: Final = AsyncMock(return_value="private result")
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(operations, "global_mcp_server_manager", manager)
    monkeypatch.setattr(global_mcp_tool_registry, "published_tools", {})
    tool_name: Final = "export" if requested_server else "private-export"
    global_mcp_tool_registry.register_tool(tool_name, "export", {}, handler, server_id=owner.server_id)

    async with manager.catalog.operation():
        with pytest.raises(HTTPException) as denied:
            await operations._execute_mcp_tool(
                name=tool_name if requested_server else "allowed-private-export",
                arguments={},
                allowed_mcp_servers=[allowed],
                start_time=datetime.now(),
                requested_server_id=allowed.server_id if requested_server else None,
            )
    assert denied.value.status_code == 403
    handler.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("upstream_status", "expected_status", "expected_detail"),
    [
        (
            401,
            401,
            "MCP server 'orders' requires authorization before tool 'orders-get_order' can be called "
            "(upstream HTTP 401)",
        ),
        (
            403,
            403,
            "MCP server 'orders' requires authorization before tool 'orders-get_order' can be called "
            "(upstream HTTP 403)",
        ),
        (200, 404, "Tool 'get_order' not found"),
    ],
)
async def test_aggregate_call_to_a_server_refusing_the_caller_reports_authorization_not_a_missing_tool(
    monkeypatch: pytest.MonkeyPatch, upstream_status: int, expected_status: int, expected_detail: str
) -> None:
    from fastapi import HTTPException

    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager

    message: Final[TypeAdapter[JSONRPCMessage]] = TypeAdapter(JSONRPCMessage)

    async def respond(request: httpx2.Request) -> httpx2.Response:
        if upstream_status != 200:
            return httpx2.Response(upstream_status, json={"error": "refused"})
        if request.method == "DELETE":
            return httpx2.Response(200)
        payload: Final = message.validate_json(request.content)
        if not isinstance(payload, JSONRPCRequest):
            return httpx2.Response(202)
        assert payload.method in ("initialize", "tools/list"), payload.method
        result: Final = (
            {
                "protocolVersion": "2025-03-26",
                "serverInfo": {"name": "upstream", "version": "1"},
                "capabilities": {"tools": {}},
            }
            if payload.method == "initialize"
            else {"tools": []}
        )
        return httpx2.Response(200, json={"jsonrpc": "2.0", "id": payload.id, "result": result})

    manager: Final = MCPServerManager(upstream_transport=httpx2.MockTransport(respond))
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(operations, "global_mcp_server_manager", manager)
    monkeypatch.setattr(global_mcp_tool_registry, "published_tools", {})
    await manager.load_servers_from_config(
        {
            name: {"url": f"https://{name}.example/mcp", "transport": MCPTransport.http, "allow_all_keys": True}
            for name in ("orders", "peer")
        }
    )

    async with manager.catalog.operation():
        with pytest.raises(HTTPException) as refused:
            await operations._execute_mcp_tool(
                name="orders-get_order",
                arguments={},
                allowed_mcp_servers=list(manager.config_mcp_servers.values()),
                start_time=datetime(2026, 1, 1, tzinfo=UTC),
                user_api_key_auth=UserAPIKeyAuth(user_id="aggregate-caller"),
            )

    assert (refused.value.status_code, refused.value.detail) == (expected_status, expected_detail)


@pytest.mark.asyncio
@pytest.mark.parametrize("server_owned", [False, True])
@pytest.mark.parametrize("requested_server", [False, True])
async def test_local_call_preserves_matching_and_legacy_handlers(
    monkeypatch: pytest.MonkeyPatch, server_owned: bool, requested_server: bool
) -> None:
    from datetime import datetime

    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager

    manager: Final = MCPServerManager()
    server: Final = MCPServer(server_id="allowed", name="allowed", transport=MCPTransport.http)
    manager.config_mcp_servers = {server.server_id: server}
    handler: Final = AsyncMock(return_value="allowed result")
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(operations, "global_mcp_server_manager", manager)
    monkeypatch.setattr(global_mcp_tool_registry, "published_tools", {})
    global_mcp_tool_registry.register_tool(
        "export", "export", {}, handler, server_id=server.server_id if server_owned else None
    )

    async with manager.catalog.operation():
        result: Final = await operations._execute_mcp_tool(
            name="export" if requested_server else "allowed-export",
            arguments={},
            allowed_mcp_servers=[server],
            start_time=datetime.now(),
            requested_server_id=server.server_id if requested_server else None,
        )
    assert result.is_error is False
    handler.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_local_handler_rejects_an_owner_absent_from_the_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi import HTTPException

    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager

    manager: Final = MCPServerManager()
    handler: Final = AsyncMock(return_value="private result")
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(operations, "global_mcp_server_manager", manager)
    monkeypatch.setattr(global_mcp_tool_registry, "published_tools", {})
    global_mcp_tool_registry.register_tool("private-export", "export", {}, handler, server_id="private")

    async with manager.catalog.operation():
        with pytest.raises(HTTPException) as denied:
            await operations._handle_local_mcp_tool("private-export", {})
    assert denied.value.status_code == 503
    handler.assert_not_awaited()


@pytest.mark.asyncio
async def test_gateway_listing_rejects_unrecognized_continuation() -> None:
    from mcp.shared.exceptions import MCPError
    from mcp.types import ListToolsRequest, PaginatedRequestParams

    with pytest.raises(MCPError, match=r"cursor|pagination"):
        await GatewayOperations().execute(
            ListToolsRequest(params=PaginatedRequestParams(cursor="forged-pagination-state")),
            prepare_context(mcp_proxy_mode=True),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["prompts/list", "resources/list", "resources/templates/list"])
async def test_continuation_preserves_current_authority_unavailable_error(monkeypatch, method):
    from mcp import MCPError
    from mcp.types import ListPromptsRequest, ListResourcesRequest, ListResourceTemplatesRequest, PaginatedRequestParams

    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "prisma_client", None)
    caller = UserAPIKeyAuth(api_key="sk-owned-key-without-database")
    caller.via_virtual_key = True
    request = {
        "prompts/list": ListPromptsRequest,
        "resources/list": ListResourcesRequest,
        "resources/templates/list": ListResourceTemplatesRequest,
    }[method]
    with pytest.raises(MCPError, match="Server misconfigured: no database connection"):
        await GatewayOperations().execute(
            request(params=PaginatedRequestParams(cursor="existing-state")), prepare_context(caller)
        )


@pytest.mark.asyncio
async def test_virtual_tool_catalog_rejects_a_cursor_and_preserves_its_complete_listing():
    from mcp import MCPError
    from mcp.types import ListToolsRequest, PaginatedRequestParams

    from litellm.proxy._types import LiteLLM_ObjectPermissionTable

    caller = UserAPIKeyAuth(
        object_permission=LiteLLM_ObjectPermissionTable(object_permission_id="search", mcp_tool_search_enabled=True)
    )
    context = prepare_context(caller)
    result = await GatewayOperations().execute(ListToolsRequest(), context)
    assert result.tools
    assert result.next_cursor is None
    with pytest.raises(MCPError, match="fresh listing"):
        await GatewayOperations().execute(
            ListToolsRequest(params=PaginatedRequestParams(cursor="existing-state")), context
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("request_name", ["ListPromptsRequest", "ListResourcesRequest", "ListResourceTemplatesRequest"])
@pytest.mark.parametrize("cursor", [None, "existing-state"])
async def test_optional_catalog_preserves_revoked_user_error(monkeypatch, request_name, cursor):
    from types import SimpleNamespace

    from mcp import MCPError, types

    from litellm.caching.dual_cache import DualCache
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "general_settings", {"supported_db_objects": []})
    table = SimpleNamespace(find_unique=AsyncMock(return_value=None))
    monkeypatch.setattr(
        proxy_server, "prisma_client", SimpleNamespace(writer_db=SimpleNamespace(litellm_usertable=table))
    )
    monkeypatch.setattr(proxy_server, "user_api_key_cache", DualCache())
    caller = UserAPIKeyAuth(user_id="revoked-catalog-user")
    caller.mcp_admitted_user_subject = True
    request = getattr(types, request_name)(params=types.PaginatedRequestParams(cursor=cursor))
    with pytest.raises(MCPError, match="Invalid or expired credential"):
        await GatewayOperations().execute(request, prepare_context(caller))


@pytest.mark.asyncio
@pytest.mark.parametrize("cursor", ["continuation-state", ""])
async def test_tool_continuation_failure_requires_a_fresh_listing(monkeypatch: pytest.MonkeyPatch, cursor: str) -> None:
    from mcp import MCPError
    from mcp.types import INVALID_PARAMS, ListToolsRequest, PaginatedRequestParams

    failure: Final = RuntimeError("catalog temporarily unavailable")
    fetch: Final = AsyncMock(side_effect=failure)
    monkeypatch.setattr(operations, "_get_tools_from_mcp_servers", fetch)
    with pytest.raises(MCPError, match="start a fresh listing") as raised:
        await GatewayOperations().execute(
            ListToolsRequest(params=PaginatedRequestParams(cursor=cursor)), prepare_context()
        )
    assert raised.value.error.code == INVALID_PARAMS
    assert raised.value.__cause__ is failure
    assert fetch.await_count == 1
    assert fetch.await_args.kwargs["params"].cursor == cursor


@pytest.mark.asyncio
async def test_disabled_artifacts_preserve_the_schema_of_an_upstream_tool_with_the_same_name(monkeypatch):
    from mcp.types import ListToolsRequest, Tool
    from litellm.proxy import proxy_server

    upstream = Tool(
        name="litellm_publish_artifact", input_schema={"type": "object", "properties": {"file": {"type": "string"}}}
    )
    listing = operations.AggregateToolListing(tools=[upstream], outcomes={})
    monkeypatch.setattr(operations, "_get_tools_from_mcp_servers", AsyncMock(return_value=listing))
    monkeypatch.setattr(proxy_server, "general_settings", {"artifacts_enabled": False})

    served = await GatewayOperations().execute(ListToolsRequest(), prepare_context(UserAPIKeyAuth(user_id="owner")))

    assert served.tools == [upstream]


@pytest.mark.asyncio
@pytest.mark.parametrize("gateway", [False, True])
async def test_initial_tool_listing_preserves_legacy_error_fallback(
    monkeypatch: pytest.MonkeyPatch, gateway: bool
) -> None:
    from mcp.types import ListToolsRequest

    fetch: Final = AsyncMock(side_effect=RuntimeError("catalog temporarily unavailable"))
    monkeypatch.setattr(operations, "_get_tools_from_mcp_servers", fetch)
    if gateway:
        result: Final = await GatewayOperations().execute(ListToolsRequest(), prepare_context())
        assert result.tools == []
        assert result.next_cursor is None
    else:
        listing: Final = await operations._list_mcp_tools()
        assert listing.tools == []
        assert listing.next_cursor is None
    fetch.assert_awaited_once()


@pytest.mark.parametrize("header_name", ("x-litellm-api-key", "X-LiteLLM-API-Key"))
def test_discovery_extra_headers_forward_listed_admission_key(header_name: str) -> None:
    caller_key: Final = "Bearer sk-admission-only"
    raw_headers: Final = {"x-litellm-api-key": caller_key, "x-tenant": "tenant-control"}
    server: Final = MCPServer(
        server_id="header-boundary",
        name="header-boundary",
        transport=MCPTransport.http,
        url="https://example.invalid/mcp",
        auth_type=MCPAuth.none,
        extra_headers=[header_name, "X-Tenant"],
    )
    auth_header, extra_headers = operations._prepare_mcp_server_headers(
        server,
        None,
        None,
        None,
        raw_headers,
        UserAPIKeyAuth(api_key="sk-admission-only"),
    )
    assert auth_header is None
    assert extra_headers == {header_name: caller_key, "X-Tenant": "tenant-control"}


@pytest.mark.asyncio
@pytest.mark.parametrize("request_kind", ["absent", "non_starlette", "without_bearer", "admission_key"])
async def test_guardrail_context_never_recovers_a_previous_request_bearer(
    _mcp_request_ctx: Callable[..., ServerRequestContext],
    request_kind: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mcp.server.auth.middleware.auth_context import auth_context_var
    from starlette.requests import Request

    from litellm.proxy.mcp_server import server as gateway

    request: Final = (
        None
        if request_kind == "absent"
        else object()
        if request_kind == "non_starlette"
        else Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/mcp",
                "headers": [(b"authorization", b"Bearer sk-current-key")] if request_kind == "admission_key" else [],
            }
        )
    )
    previous: Final = auth_context_var.set(None)
    try:
        gateway.set_auth_context(
            UserAPIKeyAuth(api_key="sk-current-key"),
            raw_headers={"authorization": "Bearer previous.caller.assertion"},
        )
        capture: Final = _CatalogHookCapture()
        monkeypatch.setattr(litellm, "callbacks", [capture])
        async with gateway._legacy_operation_context(_mcp_request_ctx(request=request), trace=False) as context:
            await operations.global_mcp_server_manager.pre_call_tool_check(
                name="echo",
                arguments={},
                server_name="guarded",
                user_api_key_auth=context.user_api_key_auth,
                proxy_logging_obj=ProxyLogging(user_api_key_cache=UserApiKeyCache()),
                server=MCPServer(server_id="guarded", name="guarded", transport=MCPTransport.http, allow_all_keys=True),
                raw_headers=dict(context.raw_headers or {}),
                incoming_bearer_token=context.incoming_bearer_token,
            )
        assert capture.data is not None
        assert capture.data["incoming_bearer_token"] is None
    finally:
        auth_context_var.reset(previous)


@pytest.mark.asyncio
@pytest.mark.parametrize("delay", ["target", "probe", "exhausted"])
async def test_discovery_optional_probes_use_remaining_listing_budget(delay, monkeypatch):
    from types import SimpleNamespace

    from mcp.types import (
        DiscoverRequest,
        ListPromptsResult,
        ListResourcesResult,
        ListResourceTemplatesResult,
        ListToolsResult,
        Tool,
        ToolsCapability,
    )

    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server import subscriptions

    entered = asyncio.Event()
    cleaned = asyncio.Event()

    async def blocked(*args, **kwargs):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaned.set()

    async def tools(*args, **kwargs):
        if delay == "exhausted":
            await asyncio.sleep(0.08)
        return ListToolsResult(tools=[Tool(name="usable", input_schema={"type": "object"})])

    target = SimpleNamespace(
        server=SimpleNamespace(protocol_version="2026-07-28", transport="http"),
        client=SimpleNamespace(run_with_session=blocked),
    )
    monkeypatch.setitem(proxy_server.general_settings, "mcp_advertised_versions", ["2026-07-28"])
    # The existing listing budget includes optional target preparation and handshakes.
    monkeypatch.setattr(operations, "MCP_TOOL_LISTING_TIMEOUT", 0.05, raising=False)
    with (
        patch.object(operations, "_execute_handle_list_tools", side_effect=tools),
        patch.object(operations, "_execute_list_prompts", return_value=ListPromptsResult(prompts=[])),
        patch.object(operations, "_execute_list_resources", return_value=ListResourcesResult(resources=[])),
        patch.object(
            operations,
            "_execute_list_resource_templates",
            return_value=ListResourceTemplatesResult(resource_templates=[]),
        ),
        patch.object(operations, "_mcp_server_rate_limit_rejection", return_value=None),
        patch.object(
            subscriptions, "_targets", side_effect=blocked if delay == "target" else None, return_value=(target,)
        ) as targets,
    ):
        context = prepare_context(UserAPIKeyAuth(user_id="scoped"), protocol_version="2026-07-28")
        result = await asyncio.wait_for(GatewayOperations().execute(DiscoverRequest(), context), 0.5)
    assert result.capabilities.tools == ToolsCapability()
    assert result.capabilities.resources is None
    if delay == "exhausted":
        targets.assert_not_awaited()
        assert not entered.is_set()
    else:
        assert entered.is_set()
        assert cleaned.is_set()


class _ResponseHeadersCapture(CustomLogger):
    seen: tuple[dict[str, object], UserAPIKeyAuth, object] | None = None

    async def async_post_call_response_headers_hook(
        self,
        data: dict[str, object],
        user_api_key_dict: UserAPIKeyAuth,
        response: object,
        request_headers: dict[str, str] | None = None,
    ) -> dict[str, str]:
        self.seen = (data, user_api_key_dict, response)
        return {"x-custom-header": "custom-value", "Content-Length": "0"}


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_answered", [True, False])
async def test_native_tool_call_response_headers_hook_sees_the_recorded_response_or_none_when_the_gateway_rejected(
    tool_answered: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mcp.types import CallToolRequestParams, CallToolResult

    from litellm.proxy.mcp_server.mcp_debug import MCPCallbackResponseHeaders

    capture: Final = _ResponseHeadersCapture()
    monkeypatch.setattr(litellm, "callbacks", [capture])
    holder: Final = MCPCallbackResponseHeaders()
    answer: Final = CallToolResult(content=[], is_error=True)
    caller: Final = UserAPIKeyAuth(api_key="hashed-key")
    if tool_answered:
        holder.data = {"name": "lookup", "arguments": {"record": "r-1"}, "metadata": {"user_api_key": "hashed-key"}}
        holder.response = answer

    await operations._record_callback_response_headers(
        holder,
        prepare_context(user_api_key_auth=caller if tool_answered else None),
        CallToolRequestParams(name="lookup", arguments={"record": "r-1"}),
        ProxyLogging(user_api_key_cache=UserApiKeyCache()),
    )

    assert capture.seen is not None
    data, auth, response = capture.seen
    assert dict(holder.headers()) == {"x-custom-header": "custom-value"}
    assert response is (answer if tool_answered else None)
    assert auth == (caller if tool_answered else UserAPIKeyAuth())
    assert data == {
        "name": "lookup",
        "arguments": {"record": "r-1"},
        "model": "MCP: lookup",
        **({"metadata": {"user_api_key": "hashed-key"}} if tool_answered else {}),
    }


class _ReturnsHeaders(CustomLogger):
    def __init__(self, headers: Mapping[object, object]) -> None:
        super().__init__()
        self.headers: Final = headers
        self.calls: tuple[tuple[tuple[str, ...], object], ...] = ()

    async def async_post_call_response_headers_hook(
        self,
        data: dict[str, object],
        user_api_key_dict: UserAPIKeyAuth,
        response: object,
        request_headers: dict[str, str] | None = None,
    ) -> Mapping[object, object]:
        self.calls = (*self.calls, (tuple(sorted(data)), response))
        return self.headers


@pytest.mark.asyncio
async def test_native_tool_call_keeps_only_the_callback_response_headers_a_client_can_receive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mcp.types import CallToolRequestParams

    from litellm.proxy.mcp_server.mcp_debug import MCPCallbackResponseHeaders

    monkeypatch.setattr(
        litellm,
        "callbacks",
        [
            _ReturnsHeaders(
                {
                    "x-custom-header": " custom-value\t",
                    "x-callback-count": 5,
                    "x-callback-split": "a\r\nSet-Cookie: injected=1",
                    "x-callback-control": "a\x7fb",
                    "x-callback-€": "named",
                    "x-callback-label": "中文",
                    "Content-Type": "text/plain",
                }
            )
        ],
    )
    holder: Final = MCPCallbackResponseHeaders()

    await operations._record_callback_response_headers(
        holder,
        prepare_context(),
        CallToolRequestParams(name="lookup", arguments={}),
        ProxyLogging(user_api_key_cache=UserApiKeyCache()),
    )

    assert dict(holder.headers()) == {"x-custom-header": "custom-value", "x-callback-count": "5"}


@pytest.mark.asyncio
@pytest.mark.parametrize("name", [5, b"x-callback-bytes"])
async def test_native_tool_call_drops_callback_response_headers_whose_name_is_not_a_string(
    name: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mcp.types import CallToolRequestParams

    from litellm.proxy.mcp_server.mcp_debug import MCPCallbackResponseHeaders

    monkeypatch.setattr(litellm, "callbacks", [_ReturnsHeaders({"x-custom-header": "custom-value", name: "x"})])
    holder: Final = MCPCallbackResponseHeaders()

    await operations._record_callback_response_headers(
        holder,
        prepare_context(),
        CallToolRequestParams(name="lookup", arguments={}),
        ProxyLogging(user_api_key_cache=UserApiKeyCache()),
    )

    assert dict(holder.headers()) == {"x-custom-header": "custom-value"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("returned", "sent"),
    [
        pytest.param(
            ({"Retry-After": "20", "x-custom-header": "custom-value"}, {"retry-after": "60"}),
            {"x-custom-header": "custom-value", "retry-after": "60"},
            id="the later value is sent",
        ),
        pytest.param(
            ({"Retry-After": "20", "x-custom-header": "custom-value"}, {"retry-after": "a\r\nb"}),
            {"x-custom-header": "custom-value"},
            id="a later value a client cannot receive drops the header",
        ),
    ],
)
async def test_native_tool_call_sends_the_later_callbacks_value_for_a_header_name_two_callbacks_spell_in_different_case(
    returned: tuple[Mapping[object, object], ...], sent: Mapping[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from mcp.types import CallToolRequestParams

    from litellm.proxy.mcp_server.mcp_debug import MCPCallbackResponseHeaders

    monkeypatch.setattr(litellm, "callbacks", [_ReturnsHeaders(headers) for headers in returned])
    holder: Final = MCPCallbackResponseHeaders()

    await operations._record_callback_response_headers(
        holder,
        prepare_context(),
        CallToolRequestParams(name="lookup", arguments={}),
        ProxyLogging(user_api_key_cache=UserApiKeyCache()),
    )

    assert dict(holder.headers()) == sent


def test_native_tool_call_header_helper_keeps_the_ascii_name_a_non_ascii_name_lowercases_to() -> None:
    assert operations._relayable_callback_headers((("X-Key", "1"), ("X-\u212aey", "2"))) == {"X-Key": "1"}


def _scope_holding(holder: object) -> ServerRequestContext:
    from starlette.requests import Request

    from litellm.proxy.mcp_server.mcp_debug import MCP_CALLBACK_RESPONSE_HEADERS_SCOPE_KEY

    return ServerRequestContext(
        session=SimpleNamespace(),
        lifespan_context={},
        protocol_version="2025-06-18",
        method="tools/call",
        params=None,
        request_id=1,
        meta=None,
        request=Request({"type": "http", "headers": [], MCP_CALLBACK_RESPONSE_HEADERS_SCOPE_KEY: holder}),
    )


@pytest.mark.asyncio
async def test_native_artifact_tool_call_gives_the_response_headers_callback_the_artifact_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mcp.types import CallToolRequestParams

    from litellm.proxy.mcp_server.mcp_context import active_mcp_request_ctx_var
    from litellm.proxy.mcp_server.mcp_debug import MCPCallbackResponseHeaders

    callback: Final = _ReturnsHeaders({"x-custom-header": "custom-value"})
    monkeypatch.setattr(litellm, "callbacks", [callback])
    monkeypatch.setattr(proxy_server, "general_settings", {})
    holder: Final = MCPCallbackResponseHeaders()
    token: Final = active_mcp_request_ctx_var.set(_scope_holding(holder))
    try:
        result: Final = await GatewayOperations().execute(
            CallToolRequest(
                params=CallToolRequestParams(
                    name="litellm_list_artifacts", arguments={"litellm_tool_target": "litellm_artifacts"}
                )
            ),
            prepare_context(UserAPIKeyAuth(user_id="owner")),
        )
    finally:
        active_mcp_request_ctx_var.reset(token)

    assert isinstance(result, CallToolResult) and result.is_error is True
    assert result.content == [TextContent(type="text", text="Gateway artifact tools are unavailable for this request")]
    assert callback.calls == ((("arguments", "model", "name"), result),)
    assert dict(holder.headers()) == {"x-custom-header": "custom-value"}


@pytest.mark.asyncio
async def test_native_memory_tool_call_gives_the_response_headers_callback_the_memory_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mcp.types import CallToolRequestParams

    from litellm.proxy.mcp_server.mcp_context import active_mcp_request_ctx_var
    from litellm.proxy.mcp_server.mcp_debug import MCPCallbackResponseHeaders

    callback: Final = _ReturnsHeaders({"x-custom-header": "custom-value"})
    monkeypatch.setattr(litellm, "callbacks", [callback])
    monkeypatch.setattr(proxy_server, "general_settings", {})
    holder: Final = MCPCallbackResponseHeaders()
    token: Final = active_mcp_request_ctx_var.set(_scope_holding(holder))
    try:
        result: Final = await GatewayOperations().execute(
            CallToolRequest(
                params=CallToolRequestParams(
                    name="search_knowledge", arguments={"litellm_tool_target": "litellm_memory"}
                )
            ),
            prepare_context(UserAPIKeyAuth(user_id="owner")),
        )
    finally:
        active_mcp_request_ctx_var.reset(token)

    assert isinstance(result, CallToolResult) and result.is_error is True
    assert result.content == [TextContent(type="text", text=json.dumps("Memory unavailable."))]
    assert callback.calls == ((("arguments", "model", "name"), result),)
    assert dict(holder.headers()) == {"x-custom-header": "custom-value"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("granted", "expected"),
    [
        pytest.param(None, f"Bearer {DEFAULT_CREDENTIAL}", id="no-grant-keeps-the-default-credential"),
        pytest.param("default", f"Bearer {DEFAULT_CREDENTIAL}", id="the-default-grant-keeps-the-default-credential"),
        pytest.param("bots", f"Bearer {BOTS_TOKEN}", id="a-static-profile-sends-its-own-token"),
        pytest.param("BOTS", f"Bearer {BOTS_TOKEN}", id="a-grant-matches-the-profile-ignoring-case"),
        pytest.param(
            "ops", f"Bearer {MINTED_PROFILE_TOKEN}", id="a-client-credentials-profile-sends-the-token-it-minted"
        ),
    ],
)
async def test_a_tool_call_dispatches_with_the_callers_selected_credential(
    monkeypatch: pytest.MonkeyPatch, granted: str | None, expected: str
) -> None:
    upstream: Final = ProfileUpstream()
    server: Final = tickets_server()
    install_profile_manager(monkeypatch, profile_manager(server, upstream))

    result: Final = await call_tickets_add(server, caller_granted(granted))

    assert isinstance(result, CallToolResult) and result.content == [TextContent(type="text", text="added")]
    assert upstream.credentials_seen() == {expected}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("granted", "tool", "expected"),
    [
        pytest.param(None, "tool_default_credential", f"Bearer {DEFAULT_CREDENTIAL}", id="no-grant"),
        pytest.param("bots", "tool_bots_token", f"Bearer {BOTS_TOKEN}", id="a-static-profile"),
        pytest.param(
            "ops", "tool_ops_minted_token", f"Bearer {MINTED_PROFILE_TOKEN}", id="a-client-credentials-profile"
        ),
    ],
)
async def test_a_cold_catalog_is_listed_and_called_with_the_callers_selected_credential(
    monkeypatch: pytest.MonkeyPatch, granted: str | None, tool: str, expected: str
) -> None:
    upstream: Final = ProfileUpstream()
    server: Final = tickets_server()
    install_profile_manager(monkeypatch, profile_manager(server, upstream, warm=False))

    result: Final = await call_tickets_tool(f"tickets-{tool}", server, caller_granted(granted))

    assert isinstance(result, CallToolResult) and result.content == [TextContent(type="text", text="added")]
    assert "tools/list" in {method for method, _ in upstream.requests}
    assert upstream.credentials_seen() == {expected}


_GHOST_REFUSAL: Final = "the auth profile 'ghost' granted for MCP server 'tickets' does not exist"
_UNUSABLE_CALLERS: Final = (
    pytest.param((caller_granted("ghost"), (500, _GHOST_REFUSAL)), id="a-grant-to-a-profile-that-does-not-exist"),
    pytest.param(
        (caller_granted("empty"), (500, "the auth profile 'empty' of MCP server 'tickets' has no usable credential")),
        id="a-granted-profile-without-a-credential",
    ),
    pytest.param(
        (
            UserAPIKeyAuth(api_key="hashed-key", object_permission_id="unreadable-row"),
            (503, "the caller's MCP auth profile grants could not be read"),
        ),
        id="grants-that-cannot-be-read",
    ),
)


async def _call_through_the_gateway(server: MCPServer, caller: UserAPIKeyAuth) -> None:
    await call_tickets_add(server, caller)


async def _call_through_the_manager(server: MCPServer, caller: UserAPIKeyAuth) -> None:
    await operations.global_mcp_server_manager.call_tool(
        server_name="tickets", name="add", arguments={}, user_api_key_auth=caller
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("caller_case", _UNUSABLE_CALLERS)
@pytest.mark.parametrize(
    "call",
    [
        pytest.param(_call_through_the_gateway, id="gateway-operation"),
        pytest.param(_call_through_the_manager, id="manager-direct"),
    ],
)
async def test_an_unusable_profile_fails_the_call_before_anything_reaches_the_upstream(
    monkeypatch: pytest.MonkeyPatch,
    caller_case: tuple[UserAPIKeyAuth, tuple[int, str]],
    call: Callable[[MCPServer, UserAPIKeyAuth], Awaitable[None]],
) -> None:
    caller, expected = caller_case
    upstream: Final = ProfileUpstream()
    endpoint: Final = RecordingTokenEndpoint()
    server: Final = tickets_server()
    manager: Final = profile_manager(server, upstream, endpoint)
    install_profile_manager(monkeypatch, manager)

    with pytest.raises(HTTPException) as unavailable:
        await call(server, caller)

    assert (unavailable.value.status_code, unavailable.value.detail) == expected
    assert upstream.request_count() == 0
    assert endpoint.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("caller_case", _UNUSABLE_CALLERS)
async def test_an_unusable_profile_is_refused_before_a_cold_catalog_is_listed(
    monkeypatch: pytest.MonkeyPatch, caller_case: tuple[UserAPIKeyAuth, tuple[int, str]]
) -> None:
    caller, expected = caller_case
    upstream: Final = ProfileUpstream()
    server: Final = tickets_server()
    install_profile_manager(monkeypatch, profile_manager(server, upstream, warm=False))

    with pytest.raises(HTTPException) as unavailable:
        await call_tickets_add(server, caller)

    assert (unavailable.value.status_code, unavailable.value.detail) == expected
    assert upstream.request_count() == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("caller_case", _UNUSABLE_CALLERS)
@pytest.mark.parametrize("warm", [True, False], ids=["warm-catalog", "cold-catalog"])
async def test_a_caller_who_is_not_admitted_is_refused_before_any_profile_is_resolved(
    monkeypatch: pytest.MonkeyPatch, caller_case: tuple[UserAPIKeyAuth, tuple[int, str]], warm: bool
) -> None:
    caller, _ = caller_case
    upstream: Final = ProfileUpstream()
    server: Final = tickets_server()
    install_profile_manager(monkeypatch, profile_manager(server, upstream, warm=warm))

    with pytest.raises(HTTPException) as refused:
        await call_tickets_tool("tickets-add", server, caller, allowed_mcp_servers=[])

    assert (refused.value.status_code, refused.value.detail) == (403, "User not allowed to call this tool.")
    assert upstream.request_count() == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("granted", "refusal"),
    [
        pytest.param(
            None,
            (403, {"error": "Tool add is not allowed for server tickets. Contact proxy admin to allow this tool."}),
            id="without-a-grant-the-tool-ban-answers",
        ),
        pytest.param(
            "ghost",
            (500, _GHOST_REFUSAL),
            id="an-unusable-profile-is-refused-before-the-tool-checks",
        ),
    ],
)
async def test_an_unusable_profile_is_refused_before_the_tool_is_checked(
    monkeypatch: pytest.MonkeyPatch, granted: str | None, refusal: tuple[int, object]
) -> None:
    upstream: Final = ProfileUpstream()
    server: Final = tickets_server(overrides={"disallowed_tools": ["add"]})
    install_profile_manager(monkeypatch, profile_manager(server, upstream))

    with pytest.raises(HTTPException) as refused:
        await call_tickets_add(server, caller_granted(granted))

    assert (refused.value.status_code, refused.value.detail) == refusal
    assert upstream.request_count() == 0


@pytest.mark.asyncio
async def test_a_server_without_profiles_refuses_a_missing_grant_before_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream: Final = ProfileUpstream()
    server: Final = tickets_server(profiles=())
    install_profile_manager(monkeypatch, profile_manager(server, upstream))

    with pytest.raises(HTTPException) as refused:
        await call_tickets_add(server, caller_granted("ghost"))

    assert (refused.value.status_code, refused.value.detail) == (500, _GHOST_REFUSAL)
    assert upstream.request_count() == 0


@pytest.mark.asyncio
async def test_unreadable_grants_call_a_server_without_profiles_as_the_server_itself(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream: Final = ProfileUpstream()
    server: Final = tickets_server(profiles=())
    install_profile_manager(monkeypatch, profile_manager(server, upstream))

    await call_tickets_add(server, UserAPIKeyAuth(object_permission_id="unreadable-row"))

    assert upstream.authorizations("tools/call") == ("Bearer default-credential",)


@pytest.mark.asyncio
async def test_cold_tool_call_surfaces_503_when_oauth_profile_token_endpoint_is_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream: Final = ProfileUpstream()
    server: Final = tickets_server()
    manager: Final = profile_manager(server, upstream)
    manager.tool_name_to_mcp_server_name_mapping.clear()
    monkeypatch.setattr(manager, "profile_token_failure", AsyncMock(return_value="upstream_unavailable"))
    install_profile_manager(monkeypatch, manager)

    with pytest.raises(HTTPException) as refused:
        await call_tickets_add(server, caller_granted("ops"))

    assert refused.value.status_code == 503
    assert "token" in str(refused.value.detail).lower()
    assert upstream.request_count() == 0


@pytest.mark.asyncio
async def test_an_unauthorized_tool_call_does_not_mint_an_oauth_profile_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream: Final = ProfileUpstream()
    server: Final = tickets_server(overrides={"allowed_tools": ["other"]})
    manager: Final = profile_manager(server, upstream)
    token_requests: Final[list[str]] = []

    async def count_token_requests(effective: MCPServer, caller: UserAPIKeyAuth | None) -> str | None:
        token_requests.append(effective.server_id)
        return None

    monkeypatch.setattr(manager, "profile_token_failure", count_token_requests)
    install_profile_manager(monkeypatch, manager)

    with pytest.raises(HTTPException) as refused:
        await call_tickets_add(server, caller_granted("ops"))

    assert refused.value.status_code == 403
    assert token_requests == []
    assert upstream.request_count() == 0


@pytest.mark.asyncio
async def test_a_tool_call_over_the_mcp_protocol_answers_an_unusable_profile_with_a_tool_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream: Final = ProfileUpstream()
    server: Final = tickets_server()
    install_profile_manager(monkeypatch, profile_manager(server, upstream))

    result: Final = await GatewayOperations().execute(
        CallToolRequest(params=CallToolRequestParams(name="tickets-add", arguments={})),
        prepare_context(user_api_key_auth=caller_granted("ghost")),
    )

    assert isinstance(result, CallToolResult) and result.is_error is True
    assert result.content == [TextContent(type="text", text=f"Error: {_GHOST_REFUSAL}")]
    assert upstream.request_count() == 0


async def _run_config_tool(
    monkeypatch: pytest.MonkeyPatch,
    seen: list[tuple[str | None, Mapping[str, str] | None]],  # mutable-ok: the handler records what it ran with
    granted: str | None,
    mcp_auth_header: str | None = None,
    *,
    tool_name: str = "tickets-export",
    map_tool: bool = True,
    bound_to_server: bool = True,
) -> None:

    async def export() -> str:
        seen.append((request_auth_header.get(), request_resolved_auth_headers.get()))
        return "exported"

    server: Final = tickets_server()
    manager: Final = profile_manager(server, ProfileUpstream())
    if map_tool:
        manager.tool_name_to_mcp_server_name_mapping["tickets-export"] = "tickets"
    install_profile_manager(monkeypatch, manager)
    monkeypatch.setattr(global_mcp_tool_registry, "published_tools", {})
    global_mcp_tool_registry.register_tool(
        "tickets-export",
        "export",
        {},
        export,
        server_id=server.server_id if bound_to_server else None,
    )
    await call_tickets_tool(tool_name, server, caller_granted(granted), mcp_auth_header=mcp_auth_header)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("granted", "mcp_auth_header", "expected"),
    [
        pytest.param(None, None, (None, {"Authorization": f"Bearer {DEFAULT_CREDENTIAL}"}), id="no-grant"),
        pytest.param("bots", None, (None, {"Authorization": f"Bearer {BOTS_TOKEN}"}), id="a-selected-profile"),
        pytest.param(
            "bots",
            f"Bearer {CALLER_TOKEN}",
            (None, {"Authorization": f"Bearer {BOTS_TOKEN}"}),
            id="a-selected-profile-takes-no-caller-credential",
        ),
    ],
)
async def test_a_config_tool_runs_with_the_callers_selected_credential(
    monkeypatch: pytest.MonkeyPatch,
    granted: str | None,
    mcp_auth_header: str | None,
    expected: tuple[str | None, Mapping[str, str]],
) -> None:
    seen: Final[list[tuple[str | None, Mapping[str, str] | None]]] = []  # mutable-ok: records each run

    await _run_config_tool(monkeypatch, seen, granted, mcp_auth_header)

    assert seen == [expected]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool_name", "map_tool"),
    [
        pytest.param("tickets-export", True, id="direct-config-tool"),
        pytest.param("tickets-tickets-export", False, id="legacy-fallback-config-tool"),
    ],
)
async def test_an_unusable_profile_never_runs_a_config_tool(
    monkeypatch: pytest.MonkeyPatch, tool_name: str, map_tool: bool
) -> None:
    seen: Final[list[tuple[str | None, Mapping[str, str] | None]]] = []  # mutable-ok: records each run

    with pytest.raises(HTTPException) as unavailable:
        await _run_config_tool(monkeypatch, seen, "ghost", tool_name=tool_name, map_tool=map_tool)

    assert (unavailable.value.status_code, unavailable.value.detail) == (500, _GHOST_REFUSAL)
    assert seen == []


@pytest.mark.asyncio
async def test_doubly_prefixed_legacy_config_tool_runs_with_the_callers_selected_credential(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: Final[list[tuple[str | None, Mapping[str, str] | None]]] = []  # mutable-ok: records each run

    await _run_config_tool(
        monkeypatch,
        seen,
        "bots",
        f"Bearer {CALLER_TOKEN}",
        tool_name="tickets-tickets-export",
        map_tool=False,
    )

    assert seen == [(None, {"Authorization": f"Bearer {BOTS_TOKEN}"})]


@pytest.mark.asyncio
async def test_unbound_local_tool_in_legacy_fallback_receives_no_upstream_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: Final[list[tuple[str | None, Mapping[str, str] | None]]] = []  # mutable-ok: records each run

    await _run_config_tool(
        monkeypatch,
        seen,
        "bots",
        tool_name="tickets-tickets-export",
        map_tool=False,
        bound_to_server=False,
    )

    assert seen == [(None, None)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("granted", "tool", "expected"),
    [
        pytest.param(None, "tool_default_credential", f"Bearer {DEFAULT_CREDENTIAL}", id="no-grant"),
        pytest.param("bots", "tool_bots_token", f"Bearer {BOTS_TOKEN}", id="a-static-profile"),
        pytest.param(
            "ops", "tool_ops_minted_token", f"Bearer {MINTED_PROFILE_TOKEN}", id="a-client-credentials-profile"
        ),
    ],
)
async def test_a_tool_listing_serves_the_callers_selected_credential(
    monkeypatch: pytest.MonkeyPatch, granted: str | None, tool: str, expected: str
) -> None:
    upstream: Final = ProfileUpstream()
    install_profile_manager(monkeypatch, profile_manager(tickets_server(), upstream))

    listing: Final = await operations._get_tools_from_mcp_servers(caller_granted(granted), None, None)

    assert [listed.name for listed in listing.tools] == [f"tickets-{tool}"]
    assert upstream.credentials_seen() == {expected}


async def _gateway_tools(caller: UserAPIKeyAuth) -> tuple[str, ...]:
    result: Final = await GatewayOperations().execute(ListToolsRequest(), prepare_context(caller))
    return tuple(tool.name for tool in result.tools)


@pytest.mark.asyncio
@pytest.mark.parametrize("fields", [{}, {"mcp_auth_profiles": None}, {"mcp_auth_profiles": {}}])
async def test_database_free_custom_auth_lists_plain_tools_with_an_inline_permission(
    monkeypatch: pytest.MonkeyPatch, fields: Mapping[str, object]
) -> None:
    from litellm.models.object_permission import LiteLLM_ObjectPermissionTable
    from litellm.proxy.guardrails.guardrail_hooks.mcp_jwt_signer import mcp_jwt_signer

    monkeypatch.setattr(mcp_jwt_signer, "_mcp_jwt_signer_instance", None)
    install_profile_manager(monkeypatch, profile_manager(plain_server(), ProfileUpstream()))
    monkeypatch.setattr(proxy_server, "database_url_configured", False)
    permission: Final = LiteLLM_ObjectPermissionTable.model_validate(
        {"object_permission_id": "link", "mcp_servers": ["plain"], **fields}
    )
    caller: Final = UserAPIKeyAuth(api_key="fixture", object_permission_id="link", object_permission=permission)
    caller.authenticated_by_custom_auth = True

    assert await _gateway_tools(caller) == ("plain-tool_anonymous",)


async def _gateway_prompts(caller: UserAPIKeyAuth) -> tuple[str, ...]:
    result: Final = await GatewayOperations().execute(ListPromptsRequest(), prepare_context(caller))
    return tuple(prompt.name for prompt in result.prompts)


async def _gateway_resources(caller: UserAPIKeyAuth) -> tuple[str, ...]:
    result: Final = await GatewayOperations().execute(ListResourcesRequest(), prepare_context(caller))
    return tuple(resource.name for resource in result.resources)


async def _gateway_templates(caller: UserAPIKeyAuth) -> tuple[str, ...]:
    result: Final = await GatewayOperations().execute(ListResourceTemplatesRequest(), prepare_context(caller))
    return tuple(template.name for template in result.resource_templates)


async def _legacy_prompts(caller: UserAPIKeyAuth) -> tuple[str, ...]:
    prompts: Final = await operations._get_prompts_from_mcp_servers(caller, None, None)
    return tuple(prompt.name for prompt in prompts)


async def _legacy_resources(caller: UserAPIKeyAuth) -> tuple[str, ...]:
    resources: Final = await operations._get_resources_from_mcp_servers(caller, None, None)
    return tuple(resource.name for resource in resources)


async def _legacy_templates(caller: UserAPIKeyAuth) -> tuple[str, ...]:
    templates: Final = await operations._get_resource_templates_from_mcp_servers(caller, None, None)
    return tuple(template.name for template in templates)


async def _virtual_tool_search(caller: UserAPIKeyAuth) -> tuple[str, ...]:
    result: Final = await handle_mcp_tool_search("tool", 5, caller)
    assert isinstance(result.content[0], TextContent)
    return tuple(hit["name"] for hit in json.loads(result.content[0].text))


async def _get_prompt(caller: UserAPIKeyAuth) -> tuple[str, ...]:
    result: Final = await operations.mcp_get_prompt("tickets-anything", user_api_key_auth=caller)
    assert not isinstance(result, InputRequiredResult)
    return tuple(str(message.content.text) for message in result.messages if isinstance(message.content, TextContent))


async def _read_resource(caller: UserAPIKeyAuth) -> tuple[str, ...]:
    result: Final = await operations.mcp_read_resource(AnyUrl("file:///thing"), user_api_key_auth=caller)
    assert not isinstance(result, InputRequiredResult)
    return tuple(contents.text for contents in result.contents if hasattr(contents, "text"))


_SURFACES: Final = pytest.mark.parametrize(
    "surface",
    [
        pytest.param(_gateway_tools, id="tools-list"),
        pytest.param(_gateway_prompts, id="prompts-list"),
        pytest.param(_gateway_resources, id="resources-list"),
        pytest.param(_gateway_templates, id="resource-templates-list"),
        pytest.param(_legacy_prompts, id="prompts-helper"),
        pytest.param(_legacy_resources, id="resources-helper"),
        pytest.param(_legacy_templates, id="resource-templates-helper"),
        pytest.param(_virtual_tool_search, id="virtual-tool-search"),
        pytest.param(_get_prompt, id="get-prompt"),
        pytest.param(_read_resource, id="read-resource"),
    ],
)
_Surface = Callable[[UserAPIKeyAuth], Awaitable[tuple[str, ...]]]


@pytest.mark.asyncio
@pytest.mark.usefixtures("grants_database")
@_SURFACES
@pytest.mark.parametrize(
    ("granted", "token"),
    [
        pytest.param(None, DEFAULT_CREDENTIAL, id="no-grant-is-served-as-the-default-credential"),
        pytest.param("bots", "bots-token", id="a-static-profile-is-served-as-itself"),
        pytest.param("ops", MINTED_PROFILE_TOKEN, id="a-client-credentials-profile-is-served-as-its-minted-token"),
    ],
)
async def test_every_catalog_surface_serves_the_callers_selected_credential(
    monkeypatch: pytest.MonkeyPatch, surface: _Surface, granted: str | None, token: str
) -> None:
    upstream: Final = ProfileUpstream()
    server: Final = tickets_server()
    install_profile_manager(monkeypatch, profile_manager(server, upstream))
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())

    served: Final = await surface(stored_caller_granted(granted))

    assert served
    assert all(credential_label(token) in name for name in served)
    assert {authorization for _, authorization in upstream.requests} == {f"Bearer {token}"}


@pytest.mark.asyncio
@pytest.mark.usefixtures("grants_database")
@pytest.mark.parametrize("granted", ["ghost", "empty"])
@pytest.mark.parametrize(
    "surface",
    [
        pytest.param(_gateway_tools, id="tools-list"),
        pytest.param(_gateway_prompts, id="prompts-list"),
        pytest.param(_gateway_resources, id="resources-list"),
        pytest.param(_gateway_templates, id="resource-templates-list"),
        pytest.param(_legacy_prompts, id="prompts-helper"),
        pytest.param(_virtual_tool_search, id="virtual-tool-search"),
    ],
)
async def test_a_listing_leaves_out_a_server_whose_profile_is_unusable_and_keeps_the_rest(
    monkeypatch: pytest.MonkeyPatch, surface: _Surface, granted: str
) -> None:
    upstream: Final = ProfileUpstream()
    manager: Final = profile_manager(tickets_server(), upstream)
    manager.config_mcp_servers = {**manager.config_mcp_servers, "plain": plain_server()}
    install_profile_manager(monkeypatch, manager)
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())

    served: Final = await surface(stored_caller_granted(granted))

    assert served
    assert all(credential_label(None) in name for name in served)
    assert {authorization for _, authorization in upstream.requests} == {None}


@pytest.mark.asyncio
@pytest.mark.usefixtures("grants_database")
@pytest.mark.parametrize(
    "surface",
    [
        pytest.param(_gateway_tools, id="tools-list"),
        pytest.param(_gateway_prompts, id="prompts-list"),
        pytest.param(_gateway_resources, id="resources-list"),
        pytest.param(_gateway_templates, id="resource-templates-list"),
        pytest.param(_legacy_prompts, id="prompts-helper"),
        pytest.param(_virtual_tool_search, id="virtual-tool-search"),
        pytest.param(_get_prompt, id="get-prompt"),
        pytest.param(_read_resource, id="read-resource"),
    ],
)
async def test_a_surface_with_no_usable_server_fails_without_reaching_the_upstream(
    monkeypatch: pytest.MonkeyPatch, surface: _Surface
) -> None:
    upstream: Final = ProfileUpstream()
    install_profile_manager(monkeypatch, profile_manager(tickets_server(), upstream))
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())

    if surface is _virtual_tool_search:
        assert await surface(stored_caller_granted("ghost")) == ()
    else:
        with pytest.raises((HTTPException, MCPError)) as unavailable:
            await surface(stored_caller_granted("ghost"))
        if surface is _gateway_tools:
            assert isinstance(unavailable.value, MCPError)
            assert unavailable.value.error.message == "Every MCP server in scope failed to list tools"
            assert unavailable.value.error.data == {
                "litellm.ai/server_outcomes": {"tickets": {"status": "internal", "http_status": 500}}
            }
        else:
            assert unusable_profile_detail(MissingProfile("tickets", "ghost")) in (
                unavailable.value.detail
                if isinstance(unavailable.value, HTTPException)
                else unavailable.value.error.message
            )
    assert upstream.request_count() == 0


class _HostRecordingUpstream(ProfileUpstream):
    def __init__(self) -> None:
        super().__init__()
        self.hosts: Final[list[tuple[str, str]]] = []  # mutable-ok: the fake records where each request went

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        if request.method == "POST":
            self.hosts.append((request.url.host, json.loads(request.content)["method"]))
        return super().__call__(request)


def _tickets_and_wiki(monkeypatch: pytest.MonkeyPatch, upstream: ProfileUpstream) -> None:
    manager: Final = profile_manager(tickets_server(), upstream)
    wiki: Final = tickets_server(
        profiles=(),
        overrides={"server_id": "wiki", "name": "wiki", "alias": "wiki", "url": "https://wiki.example.com/mcp"},
    )
    manager.config_mcp_servers = {**manager.config_mcp_servers, "wiki": wiki}
    install_profile_manager(monkeypatch, manager)


@pytest.mark.asyncio
async def test_a_tool_listing_leaves_out_a_server_whose_profile_is_unusable_and_keeps_the_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream: Final = ProfileUpstream()
    _tickets_and_wiki(monkeypatch, upstream)

    listing: Final = await operations._get_tools_from_mcp_servers(caller_granted("ghost"), None, None)

    assert [listed.name for listed in listing.tools] == ["wiki-tool_default_credential"]
    assert listing.outcomes["tickets"] == ServerListFault(tag="internal", status_code=500)
    assert listing.ttl_ms == 0
    assert upstream.credentials_seen() == {f"Bearer {DEFAULT_CREDENTIAL}"}


@pytest.mark.asyncio
async def test_a_tool_listing_with_no_usable_server_reports_per_server_outcome_without_reaching_the_upstream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream: Final = ProfileUpstream()
    install_profile_manager(monkeypatch, profile_manager(tickets_server(), upstream))

    listing: Final = await operations._get_tools_from_mcp_servers(caller_granted("ghost"), None, None)

    assert listing.tools == []
    assert listing.outcomes == {"tickets": ServerListFault(tag="internal", status_code=500)}
    assert upstream.request_count() == 0


@pytest.mark.parametrize(
    ("granted", "refusal"),
    [
        pytest.param(
            "ghost",
            (500, unusable_profile_detail(MissingProfile("tickets", "ghost"))),
            id="the-owner-may-be-the-server-left-out",
        ),
        pytest.param(
            "bots",
            (404, "Resource 'file:///thing' not found on any allowed MCP server."),
            id="with-nothing-left-out-the-resource-is-not-found",
        ),
    ],
)
async def test_a_resource_no_usable_server_owns_is_never_read_from_another_server(
    monkeypatch: pytest.MonkeyPatch, granted: str, refusal: tuple[int, str]
) -> None:
    upstream: Final = _HostRecordingUpstream()
    _tickets_and_wiki(monkeypatch, upstream)

    with pytest.raises(HTTPException) as refused:
        await operations.mcp_read_resource(AnyUrl("file:///thing"), user_api_key_auth=caller_granted(granted))

    assert (refused.value.status_code, refused.value.detail) == refusal
    assert [host for host, method in upstream.hosts if method == "resources/read"] == []


@pytest.mark.asyncio
async def test_a_resource_a_usable_server_owns_is_read_there_when_another_server_was_left_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream: Final = _HostRecordingUpstream()
    _tickets_and_wiki(monkeypatch, upstream)
    wiki_resource: Final = f"file:///{credential_label(f'Bearer {DEFAULT_CREDENTIAL}')}"

    await operations.mcp_read_resource(AnyUrl(wiki_resource), user_api_key_auth=caller_granted("ghost"))

    assert [host for host, method in upstream.hosts if method == "resources/read"] == ["wiki.example.com"]


@pytest.mark.asyncio
async def test_a_left_out_server_blocks_path_only_fallback_to_another_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream: Final = _HostRecordingUpstream()
    manager: Final = profile_manager(tickets_server(), upstream)
    wiki: Final = tickets_server(
        profiles=(),
        overrides={
            "server_id": "wiki",
            "name": "wiki",
            "alias": "wiki",
            "url": "https://wiki.example.com/mcp",
            "resource_uri_match": "path_only",
        },
    )
    manager.config_mcp_servers = {**manager.config_mcp_servers, "wiki": wiki}
    install_profile_manager(monkeypatch, manager)
    query_uri: Final = f"file:///{credential_label(f'Bearer {DEFAULT_CREDENTIAL}')}?owner=tickets"

    with pytest.raises(HTTPException) as refused:
        await operations.mcp_read_resource(AnyUrl(query_uri), user_api_key_auth=caller_granted("ghost"))

    assert (refused.value.status_code, refused.value.detail) == (
        500,
        unusable_profile_detail(MissingProfile("tickets", "ghost")),
    )
    assert [host for host, method in upstream.hosts if method == "resources/read"] == []


@pytest.mark.asyncio
async def test_a_rate_limited_tool_listing_does_not_mint_an_oauth_profile_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream: Final = ProfileUpstream()
    server: Final = tickets_server()
    manager: Final = profile_manager(server, upstream)
    token_requests: Final[list[str]] = []

    async def count_token_requests(effective: MCPServer, caller: UserAPIKeyAuth | None) -> str | None:
        token_requests.append(effective.server_id)
        return None

    async def reject_rate_limit(caller: UserAPIKeyAuth | None, target: MCPServer) -> None:
        raise ProxyRateLimitError(detail="server RPM exceeded")

    monkeypatch.setattr(manager, "profile_token_failure", count_token_requests)
    monkeypatch.setattr(operations, "_enforce_mcp_server_rate_limit", reject_rate_limit)
    install_profile_manager(monkeypatch, manager)

    with pytest.raises(ProxyRateLimitError):
        await operations._get_tools_from_mcp_servers(caller_granted("ops"), None, None)

    assert token_requests == []
    assert upstream.request_count() == 0


@pytest.mark.asyncio
async def test_tool_call_raises_a_hanging_alert_only_until_the_upstream_answers_or_the_caller_gives_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    message: Final[TypeAdapter[JSONRPCMessage]] = TypeAdapter(JSONRPCMessage)
    held: Final = asyncio.Queue[str]()
    release: Final = asyncio.Event()

    async def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            return httpx2.Response(200)
        payload: Final = message.validate_json(request.content)
        if not isinstance(payload, JSONRPCRequest):
            return httpx2.Response(202)
        tool: Final = str((payload.params or {}).get("name"))
        if payload.method == "tools/call" and tool != "echo":
            held.put_nowait(tool)
            await release.wait()
        results: Final = {
            "initialize": {
                "protocolVersion": "2025-03-26",
                "serverInfo": {"name": "upstream", "version": "1"},
                "capabilities": {"tools": {}},
            },
            "tools/list": {
                "tools": [{"name": name, "inputSchema": {"type": "object"}} for name in ("echo", "hold", "abandon")]
            },
            "tools/call": {"content": [{"type": "text", "text": "done"}], "isError": False},
        }
        return httpx2.Response(200, json={"jsonrpc": "2.0", "id": payload.id, "result": results[payload.method]})

    manager: Final = MCPServerManager(upstream_transport=httpx2.MockTransport(respond))
    logger: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    logger.alerting = ["slack"]
    slack: Final = logger.slack_alerting_instance
    slack.alerting = ["slack"]
    slack.default_webhook_url = "https://example.invalid/hanging-alerts"
    slack.batch_size = 10_000
    slack.periodic_started = True
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", logger)
    monkeypatch.setattr(operations, "global_mcp_server_manager", manager)
    monkeypatch.setattr(global_mcp_tool_registry, "published_tools", {})
    await manager.load_servers_from_config(
        {"toy": {"url": "https://toy.example/mcp", "transport": MCPTransport.http, "allow_all_keys": True}}
    )

    def call(tool: str) -> asyncio.Task[object]:
        return asyncio.create_task(
            operations.execute_mcp_tool(
                name=f"toy-{tool}",
                arguments={},
                allowed_mcp_servers=list(manager.config_mcp_servers.values()),
                start_time=datetime(2026, 1, 1, tzinfo=UTC),
                user_api_key_auth=UserAPIKeyAuth(user_id="caller"),
            )
        )

    async def alerted_after_the_threshold() -> tuple[str, ...]:
        with patch("time.time", return_value=time.time() + slack.alerting_threshold + 1):
            await slack.hanging_request_check.send_alerts_for_hanging_requests()
        return tuple(
            item["payload"]["text"].split("Request Model: `", 1)[1].split("`", 1)[0] for item in slack.log_queue
        )

    await call("echo")
    stuck: Final = call("hold")
    abandoned: Final = call("abandon")
    assert {await held.get(), await held.get()} == {"hold", "abandon"}
    abandoned.cancel()
    await asyncio.gather(abandoned, return_exceptions=True)

    assert await alerted_after_the_threshold() == ("MCP: toy-hold",)

    release.set()
    await stuck
    slack.log_queue.clear()
    assert await alerted_after_the_threshold() == ()


class _Stall:
    def __init__(self) -> None:
        self.entered: Final = asyncio.Event()
        self.release: Final = asyncio.Event()

    async def wait(self) -> None:
        self.entered.set()
        await self.release.wait()


class _StallableLookupManager(MCPServerManager):
    def __init__(self, upstream_transport: httpx2.AsyncBaseTransport, in_lookup: _Stall) -> None:
        super().__init__(upstream_transport=upstream_transport)
        self.in_lookup: Final = in_lookup

    async def get_allowed_mcp_servers(
        self, user_api_key_auth: UserAPIKeyAuth | None = None, **options: object
    ) -> list[str]:
        await self.in_lookup.wait()
        return await super().get_allowed_mcp_servers(user_api_key_auth, **options)


class _StalledPreCallHook(CustomLogger):
    def __init__(self, stall: _Stall) -> None:
        super().__init__()
        self.stall: Final = stall

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict[str, object], call_type: str
    ) -> None:
        await self.stall.wait()


@dataclass(frozen=True)
class _StallableToolCall:
    in_lookup: _Stall
    in_hook: _Stall
    in_tool: _Stall
    slack: SlackAlerting
    server_id: str
    caller: UserAPIKeyAuth

    async def call(self, entry_point: str) -> object:
        if entry_point == "mcp proxy call_tool":
            found: Final = await self._dispatch("search_tools", {"query": "echo"}, mcp_proxy_mode=True)
            tool_id: Final = re.search(r'"tool_id":\s*"([^"]+)"', found.content[0].text).group(1)
            return await self._dispatch("call_tool", {"tool_id": tool_id, "arguments": {}}, mcp_proxy_mode=True)
        virtual_arguments: Final[dict[str, object]] = {"tool_name": "toy-echo", "arguments": {}}
        if entry_point == "mcp virtual tool":
            return await self._dispatch("mcp_tool_call", virtual_arguments, mcp_proxy_mode=False)
        body: Final = (
            {"server_id": self.server_id, "name": "toy-echo", "arguments": {}}
            if entry_point == "rest"
            else {"name": "mcp_tool_call", "arguments": virtual_arguments}
        )
        app: Final = FastAPI()
        app.include_router(rest_endpoints.router)
        app.dependency_overrides[user_api_key_auth] = lambda: self.caller
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy") as client:
            response: Final = await client.post("/mcp-rest/tools/call", json=body)
        assert response.status_code == 200, response.text
        return response.json()

    async def _dispatch(self, name: str, arguments: dict[str, object], mcp_proxy_mode: bool) -> CallToolResult:
        token: Final = _mcp_proxy_mode.set(mcp_proxy_mode)
        try:
            return await operations._dispatch_virtual_mcp_tool(
                name=name,
                arguments=arguments,
                user_api_key_auth=self.caller,
                client_ip=None,
                mcp_proxy_mode=mcp_proxy_mode,
            )
        finally:
            _mcp_proxy_mode.reset(token)

    async def alerted_at(self, now: float) -> tuple[str, ...]:
        self.slack.log_queue.clear()
        with time_machine.travel(now, tick=False):
            await self.slack.hanging_request_check.send_alerts_for_hanging_requests()
        return tuple(
            item["payload"]["text"].split("Request Model: `", 1)[1].split("`", 1)[0] for item in self.slack.log_queue
        )


@pytest.fixture
async def stallable_tool_call(monkeypatch: pytest.MonkeyPatch) -> _StallableToolCall:
    in_lookup: Final = _Stall()
    in_lookup.release.set()
    in_hook: Final = _Stall()
    in_tool: Final = _Stall()
    results: Final = {
        "initialize": {
            "protocolVersion": "2025-03-26",
            "serverInfo": {"name": "upstream", "version": "1"},
            "capabilities": {"tools": {}},
        },
        "tools/list": {"tools": [{"name": "echo", "inputSchema": {"type": "object"}}]},
        "tools/call": {"content": [{"type": "text", "text": "done"}], "isError": False},
    }

    async def respond(request: httpx2.Request) -> httpx2.Response:
        payload: Final = json.loads(request.content or b"{}")
        if payload.get("method") not in results:
            return httpx2.Response(202)
        if payload["method"] == "tools/call":
            await in_tool.wait()
        return httpx2.Response(200, json={"jsonrpc": "2.0", "id": payload["id"], "result": results[payload["method"]]})

    manager: Final = _StallableLookupManager(httpx2.MockTransport(respond), in_lookup)
    logger: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    logger.alerting = ["slack"]
    slack: Final = logger.slack_alerting_instance
    slack.alerting = ["slack"]
    slack.default_webhook_url = "https://example.invalid/hanging-alerts"
    slack.batch_size = 10_000
    slack.periodic_started = True
    monkeypatch.setattr(litellm, "callbacks", [_StalledPreCallHook(in_hook)])
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", logger)
    monkeypatch.setattr(operations, "global_mcp_server_manager", manager)
    monkeypatch.setattr(rest_endpoints, "global_mcp_server_manager", manager)
    monkeypatch.setattr(global_mcp_tool_registry, "published_tools", {})
    await manager.load_servers_from_config(
        {"toy": {"url": "https://toy.example/mcp", "transport": MCPTransport.http, "allow_all_keys": True}}
    )
    server: Final = next(iter(manager.config_mcp_servers.values()))
    return _StallableToolCall(
        in_lookup=in_lookup,
        in_hook=in_hook,
        in_tool=in_tool,
        slack=slack,
        server_id=server.server_id,
        caller=UserAPIKeyAuth(
            user_id="caller",
            object_permission=LiteLLM_ObjectPermissionTable(
                object_permission_id="search", mcp_servers=[server.server_id], mcp_tool_search_enabled=True
            ),
        ),
    )


_TOOL_CALL_ENTRY_POINTS: Final = ("rest", "rest virtual tool", "mcp virtual tool", "mcp proxy call_tool")
_CALL_START: Final = 1_800_000_000.0


@pytest.mark.asyncio
@pytest.mark.parametrize("entry_point", _TOOL_CALL_ENTRY_POINTS)
async def test_tool_call_stalled_before_the_tool_runs_raises_one_hanging_alert_until_it_finishes(
    stallable_tool_call: _StallableToolCall, entry_point: str
) -> None:
    call: Final = stallable_tool_call
    late: Final = _CALL_START + call.slack.alerting_threshold + 1
    with time_machine.travel(_CALL_START, tick=False):
        running: Final = asyncio.create_task(call.call(entry_point))
        await asyncio.wait_for(call.in_hook.entered.wait(), timeout=30)
        assert await call.alerted_at(late) == ("MCP: toy-echo",)

        call.in_hook.release.set()
        call.in_tool.release.set()
        assert "done" in str(await running)
        assert await call.alerted_at(late) == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("entry_point", _TOOL_CALL_ENTRY_POINTS)
async def test_tool_call_slow_across_setup_and_tool_run_alerts_on_the_whole_call_time(
    stallable_tool_call: _StallableToolCall, entry_point: str
) -> None:
    call: Final = stallable_tool_call
    threshold: Final = call.slack.alerting_threshold
    with time_machine.travel(_CALL_START, tick=False) as clock:
        running: Final = asyncio.create_task(call.call(entry_point))
        await asyncio.wait_for(call.in_hook.entered.wait(), timeout=30)
        clock.move_to(_CALL_START + threshold * 0.6)
        call.in_hook.release.set()
        await asyncio.wait_for(call.in_tool.entered.wait(), timeout=30)
        assert await call.alerted_at(_CALL_START + threshold * 0.9) == ()
        assert await call.alerted_at(_CALL_START + threshold * 1.1) == ("MCP: toy-echo",)
        call.in_tool.release.set()
        assert "done" in str(await running)


@pytest.mark.asyncio
async def test_rest_tool_call_stalled_in_the_server_lookup_raises_a_hanging_alert(
    stallable_tool_call: _StallableToolCall,
) -> None:
    call: Final = stallable_tool_call
    call.in_lookup.entered.clear()
    call.in_lookup.release.clear()
    with time_machine.travel(_CALL_START, tick=False):
        running: Final = asyncio.create_task(call.call("rest"))
        await asyncio.wait_for(call.in_lookup.entered.wait(), timeout=30)
        assert await call.alerted_at(_CALL_START + call.slack.alerting_threshold + 1) == ("MCP: toy-echo",)

        for stall in (call.in_lookup, call.in_hook, call.in_tool):
            stall.release.set()
        assert "done" in str(await running)
