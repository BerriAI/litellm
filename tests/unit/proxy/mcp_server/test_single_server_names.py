import contextlib
import itertools
import json
import uuid
from collections.abc import AsyncIterator, Mapping, Sequence
from types import MappingProxyType
from typing import Final

import httpx
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import Receive, Scope, Send

from litellm.proxy._types import LiteLLM_ObjectPermissionTable, MCPTransport, hash_token
from litellm.proxy.mcp_server import operations as mcp_operations
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from tests.unit.proxy.rust_auth_stores import FakeKeyStore, RustAuthStores, install_rust_auth_stores

pytestmark = pytest.mark.usefixtures("row_stores")

_MASTER_KEY: Final = "master-key"
_VIRTUAL_KEY_PREFIX: Final = "sk"
_CALLER_KEY: Final = f"{_VIRTUAL_KEY_PREFIX}-caller"


class _EmptyDatabase:
    """A Prisma client whose every query finds nothing. Key and permission rows come from the Rust repositories."""

    def __getattr__(self, name: str) -> "_EmptyDatabase":
        return self

    async def __call__(self, *args: object, **kwargs: object) -> None:  # kwargs-ok: stands in for any Prisma query
        return None


class _FakeUpstream:
    """Upstream MCP servers at ``http://upstream/<name>/mcp``. A tool's description is its own name."""

    def __init__(
        self,
        tools: Mapping[str, Sequence[str]],
        prompts: Mapping[str, Sequence[str]] | None = None,
        *,
        asks_first: bool = False,
        page_size: int = 100,
    ) -> None:
        self.tools = tools
        self.prompts = prompts or {}
        self.ran: list[tuple[str, str]] = []  # mutable-ok: records each call the upstream runs
        self.asks_first = asks_first
        self.page_size = page_size

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        request: Final = Request(scope, receive)
        message: Final = await request.json() if request.method == "POST" else {}
        if "id" not in message:
            await Response(status_code=202 if message else 405)(scope, receive, send)
            return
        reply: Final = self._reply(request.url.path.split("/")[1], message["method"], message.get("params") or {})
        await JSONResponse({"jsonrpc": "2.0", "id": message["id"], **reply})(scope, receive, send)

    def _reply(self, server: str, method: str, params: Mapping[str, object]) -> Mapping[str, object]:
        if method == "initialize":
            capabilities: Final = {"tools": {}, "prompts": {}, "resources": {}}
            info: Final = {"name": server, "version": "1"}
            return {
                "result": {
                    "protocolVersion": params["protocolVersion"],
                    "capabilities": capabilities,
                    "serverInfo": info,
                }
            }
        fresh: Final = {"ttlMs": 0, "cacheScope": "private", "resultType": "complete"}
        if method == "server/discover":
            found: Final = {"supportedVersions": ["2026-07-28"], "capabilities": {"tools": {}}, **fresh}
            return {"result": found}
        if method == "tools/list":
            tools: Final = [
                {"name": t, "description": t, "inputSchema": {"type": "object"}} for t in self.tools.get(server, ())
            ]
            start: Final = int(str(params.get("cursor", 0)))
            end: Final = start + self.page_size
            more: Final = {"nextCursor": str(end)} if end < len(tools) else {}
            return {"result": {"tools": tools[start:end], **more, **fresh}}
        if method == "prompts/list":
            return {"result": {"prompts": [{"name": p} for p in self.prompts.get(server, ())], **fresh}}
        if method == "resources/list":
            return {"result": {"resources": [{"name": "doc", "uri": f"doc://{server}"}], **fresh}}
        if method == "resources/templates/list":
            template: Final = {"name": "page", "uriTemplate": f"doc://{server}/{{page}}"}
            return {"result": {"resourceTemplates": [template], **fresh}}
        if method == "resources/read":
            return {"result": {"contents": [{"uri": params["uri"], "text": "body"}], **fresh}}
        name: Final = str(params.get("name"))
        if method == "tools/call" and name in self.tools.get(server, ()):
            if self.asks_first and "requestState" not in params:
                return {"result": {"resultType": "input_required", "requestState": "asked"}}
            self.ran.append((server, name))
            return {"result": {"content": [{"type": "text", "text": f"ran {name}"}], "resultType": "complete"}}
        if method == "prompts/get" and name in self.prompts.get(server, ()):
            self.ran.append((server, name))
            return {"result": {"messages": [{"role": "user", "content": {"type": "text", "text": name}}]}}
        return {"error": {"code": -32601 if method != "tools/call" else -32602, "message": f"unknown {method} {name}"}}


class _GatewayClient:
    def __init__(self, http: httpx.AsyncClient) -> None:
        self.http = http

    async def rpc(
        self,
        path: str,
        method: str,
        params: Mapping[str, object] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> Mapping[str, object]:
        response: Final = await self.http.post(
            path,
            json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}},
            headers={
                "x-litellm-api-key": f"Bearer {_CALLER_KEY}",
                "accept": "application/json, text/event-stream",
                "mcp-protocol-version": "2025-11-25",
                **(headers or {}),
            },
        )
        lines: Final = [line[5:] for line in response.text.splitlines() if line.startswith("data:")]
        return json.loads(lines[-1] if lines else response.text)

    async def call(self, path: str, name: str) -> str:
        return json.dumps(await self.rpc(path, "tools/call", {"name": name, "arguments": {}}))

    async def names(self, path: str, kind: str = "tools", headers: Mapping[str, str] | None = None) -> Sequence[str]:
        method: Final = "resources/templates/list" if kind == "resourceTemplates" else f"{kind}/list"
        listed: Final = (await self.rpc(path, method, headers=headers))["result"][kind]
        return sorted(item["name"] for item in listed)


def _http_server(server_name: str, overrides: Mapping[str, object] = MappingProxyType({})) -> MCPServer:
    return MCPServer.model_validate(
        {
            "server_id": uuid.uuid4().hex,
            "name": overrides.get("alias") or server_name,
            "server_name": server_name,
            "transport": MCPTransport.http,
            "url": f"http://upstream/{server_name.replace(' ', '_')}/mcp",
            "allow_all_keys": True,
            **overrides,
        }
    )


@contextlib.asynccontextmanager
async def _single_server_gateway(
    monkeypatch: pytest.MonkeyPatch,
    upstream: _FakeUpstream,
    servers: Sequence[MCPServer],
    *,
    setting: bool | None = True,
    key: Mapping[str, object] | None = None,
    grant: LiteLLM_ObjectPermissionTable | None = None,
) -> AsyncIterator[_GatewayClient]:
    """The proxy app in front of ``servers``, with only their HTTP transport and the database faked."""
    import httpx2
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager

    from litellm.proxy import proxy_server
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.mcp_server import server as gateway

    token: Final = hash_token(_CALLER_KEY)
    permission: Final = {} if grant is None else {"object_permission_id": grant.object_permission_id}
    keys: Final = FakeKeyStore(rows={token: {"token": token, **(key or {}), **permission}})
    stores: Final = install_rust_auth_stores(monkeypatch, RustAuthStores(key=keys))
    if grant is not None:
        stores.object_permission.seed(grant.object_permission_id, grant)
    monkeypatch.setattr(proxy_server, "prisma_client", _EmptyDatabase())
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr(proxy_server, "master_key", _MASTER_KEY)
    settings: Final = {} if setting is None else {"mcp_remove_single_server_prefix": setting}
    monkeypatch.setattr(
        proxy_server,
        "general_settings",
        {"mcp_advertised_versions": ["2025-11-25", "2026-07-28"], "supported_db_objects": [], **settings},
    )
    manager: Final = mcp_operations.global_mcp_server_manager
    monkeypatch.setattr(manager, "_upstream_transport", httpx2.ASGITransport(app=upstream))
    monkeypatch.setattr(manager, "registry", {server.server_id: server for server in servers})
    sessions: Final = StreamableHTTPSessionManager(app=gateway.server, json_response=False, stateless=True)
    monkeypatch.setattr(gateway, "session_manager_stateless", sessions)
    monkeypatch.setattr(gateway, "_SESSION_MANAGERS_INITIALIZED", True)
    async with sessions.run():
        transport: Final = httpx.ASGITransport(app=proxy_server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as http:
            yield _GatewayClient(http)


_SINGLE_SERVER_PATHS: Final = ("/demo/mcp", "/mcp/demo")


@pytest.mark.asyncio
@pytest.mark.parametrize("path", _SINGLE_SERVER_PATHS)
async def test_single_server_endpoint_uses_the_servers_own_names(path: str, monkeypatch: pytest.MonkeyPatch) -> None:
    upstream: Final = _FakeUpstream({"demo": ("free", "demo-free")}, {"demo": ("ask", "demo-ask")})
    async with _single_server_gateway(monkeypatch, upstream, [_http_server("demo")]) as client:
        assert await client.names(path, "tools") == ["demo-free", "free"]
        assert await client.names(path, "prompts") == ["ask", "demo-ask"]
        assert await client.names(path, "resources") == ["doc"]
        assert await client.names(path, "resourceTemplates") == ["page"]
        assert (await client.rpc(path, "ping"))["result"] == {}
        for tool in ("free", "demo-free"):
            await client.call(path, tool)
        for prompt in ("ask", "demo-ask"):
            await client.rpc(path, "prompts/get", {"name": prompt})
        assert upstream.ran == [("demo", "free"), ("demo", "demo-free"), ("demo", "ask"), ("demo", "demo-ask")]


@pytest.mark.asyncio
@pytest.mark.parametrize("path", _SINGLE_SERVER_PATHS)
async def test_single_server_endpoint_refuses_the_old_prefixed_names(
    path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    upstream: Final = _FakeUpstream({"demo": ("free",)}, {"demo": ("ask",)})
    async with _single_server_gateway(monkeypatch, upstream, [_http_server("demo")]) as client:
        assert "unknown tools/call demo-free" in await client.call(path, "demo-free")
        assert "error" in await client.rpc(path, "prompts/get", {"name": "demo-ask"})
        assert upstream.ran == []


@pytest.mark.asyncio
@pytest.mark.parametrize("setting", [None, False])
@pytest.mark.parametrize("path", _SINGLE_SERVER_PATHS)
async def test_single_server_endpoint_keeps_prefixes_when_the_setting_is_off(
    path: str, setting: bool | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    upstream: Final = _FakeUpstream({"demo": ("free", "demo-free")}, {"demo": ("ask",)})
    async with _single_server_gateway(monkeypatch, upstream, [_http_server("demo")], setting=setting) as client:
        assert await client.names(path, "tools") == ["demo-demo-free", "demo-free"]
        assert await client.names(path, "prompts") == ["demo-ask"]
        assert await client.names(path, "resources") == ["demo-doc"]
        assert await client.names(path, "resourceTemplates") == ["demo-page"]
        for tool in ("demo-free", "demo-demo-free"):
            await client.call(path, tool)
        await client.rpc(path, "prompts/get", {"name": "demo-ask"})
        assert upstream.ran == [("demo", "free"), ("demo", "demo-free"), ("demo", "ask")]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("path", "headers"),
    [
        pytest.param("/mcp", {}, id="aggregate"),
        pytest.param("/mcp", {"x-mcp-servers": "demo"}, id="header"),
        pytest.param("/mcp/demo,github", {}, id="comma-separated"),
        pytest.param("/mcp/demo,", {}, id="comma-separated-with-one-name"),
        pytest.param("/demo,unknown/mcp", {}, id="comma-separated-with-one-known-name"),
        pytest.param("/mcp/dev_tools", {}, id="access-group"),
    ],
)
async def test_other_endpoints_keep_prefixes_when_the_setting_is_on(
    path: str, headers: Mapping[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    upstream: Final = _FakeUpstream({"demo": ("free",)})
    servers: Final = [_http_server("demo", {"access_groups": ["dev_tools"]}), _http_server("github")]
    async with _single_server_gateway(monkeypatch, upstream, servers) as client:
        assert await client.names(path, headers=headers) == ["demo-free"]
        await client.rpc(path, "tools/call", {"name": "demo-free", "arguments": {}}, headers)
        assert upstream.ran == [("demo", "free")]


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/github/mcp", "/mcp/github"])
async def test_single_server_endpoint_runs_its_own_tool_named_after_another_server(
    path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    upstream: Final = _FakeUpstream({"github": ("slack-post",), "slack": ("post",)})
    async with _single_server_gateway(monkeypatch, upstream, [_http_server("github"), _http_server("slack")]) as client:
        await client.names("/mcp")
        assert await client.names(path) == ["slack-post"]
        await client.call(path, "slack-post")
        assert upstream.ran == [("github", "slack-post")]


@pytest.mark.asyncio
async def test_single_server_endpoint_passes_display_names_and_virtual_tools_through(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.mcp_server.tool_search import VIRTUAL_TOOL_NAMES

    upstream: Final = _FakeUpstream({"demo": ("free", "lookup", "other")}, {"demo": ("Find it",)})
    server: Final = _http_server("demo", {"tool_name_to_display_name": {"lookup": "Find it", "other": "demo-other"}})
    grant: Final = LiteLLM_ObjectPermissionTable(object_permission_id="p", mcp_tool_search_enabled=True)
    async with _single_server_gateway(monkeypatch, upstream, [server]) as client:
        assert await client.names("/mcp/demo") == ["Find it", "demo-other", "free"]
        for tool in ("Find it", "demo-other", "free"):
            await client.call("/mcp/demo", tool)
        await client.rpc("/mcp/demo", "prompts/get", {"name": "Find it"})
        assert upstream.ran == [("demo", "lookup"), ("demo", "other"), ("demo", "free"), ("demo", "Find it")]
    async with _single_server_gateway(monkeypatch, upstream, [server], grant=grant) as client:
        assert await client.names("/mcp/demo") == sorted(VIRTUAL_TOOL_NAMES)
        found: Final = await client.rpc(
            "/mcp/demo", "tools/call", {"name": "mcp_tool_search", "arguments": {"query": "free"}}
        )
        assert "demo-free" in json.dumps(found)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "listed",
    [
        pytest.param(
            {"demo-skill_search": "skill_search", "demo-demo-skill_search": "demo-skill_search", "free": "free"},
            id="beside-the-built-in-name",
        ),
        pytest.param({"demo-demo-skill_search": "demo-skill_search"}, id="prefixed-built-in-name-alone"),
    ],
)
async def test_single_server_endpoint_keeps_the_prefix_on_a_tool_named_like_a_built_in(
    listed: Mapping[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    upstream: Final = _FakeUpstream({"demo": tuple(listed.values())})
    async with _single_server_gateway(monkeypatch, upstream, [_http_server("demo")]) as client:
        assert await client.names("/mcp/demo") == sorted(listed)
        for name in listed:
            await client.call("/mcp/demo", name)
        assert upstream.ran == [("demo", tool) for tool in listed.values()]


@pytest.mark.asyncio
async def test_single_server_endpoint_keeps_the_prefix_on_a_tool_whose_name_another_tool_displays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream: Final = _FakeUpstream({"demo": ("echo", "add")})
    server: Final = _http_server("demo", {"tool_name_to_display_name": {"echo": "add"}})
    async with _single_server_gateway(monkeypatch, upstream, [server]) as client:
        assert await client.names("/mcp/demo") == ["add", "demo-add"]
        for tool in ("add", "demo-add"):
            await client.call("/mcp/demo", tool)
        assert upstream.ran == [("demo", "echo"), ("demo", "add")]


@pytest.mark.asyncio
@pytest.mark.parametrize("path", _SINGLE_SERVER_PATHS)
@pytest.mark.parametrize(
    ("by_group", "by_server", "name", "ran"),
    [
        pytest.param(True, False, "github-post", ("github", "post"), id="granted-the-group"),
        pytest.param(False, True, "demo-free", ("demo", "free"), id="granted-the-server"),
        pytest.param(True, True, "demo-free", ("demo", "free"), id="granted-both"),
    ],
)
async def test_a_url_name_shared_with_an_access_group_keeps_prefixes(
    path: str, by_group: bool, by_server: bool, name: str, ran: tuple[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    upstream: Final = _FakeUpstream({"demo": ("free",), "github": ("post",)})
    demo: Final = _http_server("demo", {"allow_all_keys": False})
    github: Final = _http_server("github", {"allow_all_keys": False, "access_groups": ["demo"]})
    grant: Final = LiteLLM_ObjectPermissionTable(
        object_permission_id="p",
        mcp_access_groups=["demo"] if by_group else [],
        mcp_servers=[demo.server_id] if by_server else [],
    )
    async with _single_server_gateway(monkeypatch, upstream, [demo, github], grant=grant) as client:
        assert await client.names(path) == [name]
        await client.call(path, name)
        assert upstream.ran == [ran]


@pytest.mark.asyncio
@pytest.mark.parametrize("path", _SINGLE_SERVER_PATHS)
async def test_an_access_group_holding_only_the_named_server_leaves_names_unprefixed(
    path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    upstream: Final = _FakeUpstream({"demo": ("free",)})
    server: Final = _http_server("demo", {"allow_all_keys": False, "access_groups": ["demo"]})
    grant: Final = LiteLLM_ObjectPermissionTable(object_permission_id="p", mcp_access_groups=["demo"])
    async with _single_server_gateway(monkeypatch, upstream, [server], grant=grant) as client:
        assert await client.names(path) == ["free"]
        await client.call(path, "free")
        assert upstream.ran == [("demo", "free")]


@pytest.mark.asyncio
@pytest.mark.parametrize("path", _SINGLE_SERVER_PATHS)
@pytest.mark.parametrize(
    ("granted", "name", "ran"),
    [
        pytest.param("crm", "crm-free", ("demo", "free"), id="granted-the-first"),
        pytest.param("ops", "ops-post", ("github", "post"), id="granted-the-second"),
    ],
)
async def test_a_url_name_that_two_servers_answer_to_keeps_prefixes(
    path: str, granted: str, name: str, ran: tuple[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    upstream: Final = _FakeUpstream({"demo": ("free",), "github": ("post",)})
    servers: Final = {
        "crm": _http_server("demo", {"alias": "crm", "allow_all_keys": False}),
        "ops": _http_server("demo", {"alias": "ops", "allow_all_keys": False, "url": "http://upstream/github/mcp"}),
    }
    grant: Final = LiteLLM_ObjectPermissionTable(object_permission_id="p", mcp_servers=[servers[granted].server_id])
    async with _single_server_gateway(monkeypatch, upstream, tuple(servers.values()), grant=grant) as client:
        assert await client.names(path) == [name]
        await client.call(path, name)
        assert upstream.ran == [ran]


@pytest.mark.asyncio
async def test_single_server_endpoint_applies_a_keys_tool_allow_list(monkeypatch: pytest.MonkeyPatch) -> None:
    upstream: Final = _FakeUpstream({"demo": ("free", "demo-free")})
    server: Final = _http_server("demo", {"allow_all_keys": False})
    grant: Final = LiteLLM_ObjectPermissionTable(
        object_permission_id="p", mcp_servers=[server.server_id], mcp_tool_permissions={server.server_id: ["demo-free"]}
    )
    async with _single_server_gateway(monkeypatch, upstream, [server], grant=grant) as client:
        assert await client.names("/mcp/demo") == ["demo-free"]
        for tool in ("free", "demo-free"):
            await client.call("/mcp/demo", tool)
        assert upstream.ran == [("demo", "demo-free")]


@pytest.mark.asyncio
async def test_single_server_endpoint_lets_an_over_budget_key_call_only_free_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream: Final = _FakeUpstream({"demo": ("free", "paid")})
    prices: Final = {"mcp_server_cost_info": {"tool_name_to_cost_per_query": {"paid": 1.0}}}
    server: Final = _http_server("demo", {"mcp_info": prices})
    async with _single_server_gateway(monkeypatch, upstream, [server], key={"max_budget": 1, "spend": 2}) as client:
        for tool in ("paid", "free"):
            await client.call("/mcp/demo", tool)
        assert upstream.ran == [("demo", "free")]


@pytest.mark.asyncio
async def test_single_server_endpoint_continues_a_call_that_asked_for_input(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", "continuation-test-salt")
    upstream: Final = _FakeUpstream({"demo": ("free",)}, asks_first=True)
    server: Final = _http_server("demo", {"protocol_version": "2026-07-28"})
    headers: Final = {"mcp-protocol-version": "2026-07-28", "mcp-method": "tools/call", "mcp-name": "free"}
    meta: Final = {
        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientCapabilities": {"elicitation": {}},
    }
    params: Final = {"name": "free", "arguments": {}, "_meta": meta}
    async with _single_server_gateway(monkeypatch, upstream, [server], key={"user_id": "u"}) as client:
        asked: Final = await client.rpc("/mcp/demo", "tools/call", params, headers)
        state: Final = asked["result"]["requestState"]
        await client.rpc("/mcp/demo", "tools/call", {**params, "requestState": state}, headers)
        assert upstream.ran == [("demo", "free")]
        read: Final = await client.rpc(
            "/mcp/demo",
            "resources/read",
            {"uri": "doc://demo", "_meta": meta},
            {**headers, "mcp-method": "resources/read", "mcp-name": "doc://demo"},
        )
        assert read["result"]["contents"][0]["text"] == "body"


@pytest.mark.asyncio
async def test_single_server_endpoint_pages_through_a_listing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", "pagination-test-salt")
    upstream: Final = _FakeUpstream({"demo": ("one", "two", "three")}, page_size=2)
    async with _single_server_gateway(monkeypatch, upstream, [_http_server("demo")]) as client:
        first: Final = (await client.rpc("/mcp/demo", "tools/list"))["result"]
        rest: Final = (await client.rpc("/mcp/demo", "tools/list", {"cursor": first["nextCursor"]}))["result"]
        assert [tool["name"] for tool in first["tools"] + rest["tools"]] == ["one", "two", "three"]
        assert "nextCursor" not in rest


_NAME_PARTS: Final = st.sampled_from(["acme", "a_b", "slack", "free", "skill_search"])
_TOOL_NAMES: Final = st.lists(_NAME_PARTS, min_size=1, max_size=3).map("-".join)


@pytest.mark.asyncio
@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    server_name=st.sampled_from(["acme", "a b"]),
    alias=st.sampled_from([None, "slack-alias"]),
    short_prefix=st.booleans(),
    tools=st.lists(_TOOL_NAMES, min_size=1, max_size=5, unique=True),
    display_name_or_tool_index=st.dictionaries(
        st.integers(0, 4), st.one_of(st.integers(0, 4), _TOOL_NAMES), max_size=2
    ),
)
async def test_every_listed_name_runs_the_tool_it_was_listed_for(
    server_name: str,
    alias: str | None,
    short_prefix: bool,
    tools: Sequence[str],
    display_name_or_tool_index: Mapping[int, int | str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.mcp_server.tool_search import VIRTUAL_TOOL_NAMES
    from litellm.proxy.mcp_server.utils import add_server_prefix_to_name, get_server_prefix

    monkeypatch.setenv("LITELLM_USE_SHORT_MCP_TOOL_PREFIX", str(short_prefix))
    shown_as: Final = {
        tools[i]: shown if isinstance(shown, str) else tools[shown % len(tools)]
        for i, shown in display_name_or_tool_index.items()
        if i < len(tools)
    }
    server: Final = _http_server(server_name, {"alias": alias, "tool_name_to_display_name": shown_as})
    prefix: Final = add_server_prefix_to_name("", get_server_prefix(server))
    taken: Final = VIRTUAL_TOOL_NAMES.union(shown_as.values())
    stacked_prefixes: Final = tuple(prefix * depth for depth in range(4))
    keeps_prefix: Final = frozenset(map("".join, itertools.product(stacked_prefixes, taken)))
    names: Final = [shown_as.get(tool, prefix + tool if tool in keeps_prefix else tool) for tool in tools]
    prefixed_undisplayed_tools: Final = frozenset(prefix + tool for tool in tools if tool not in shown_as)
    assume(len({*shown_as.values()}) == len(shown_as) and VIRTUAL_TOOL_NAMES.isdisjoint(shown_as.values()))
    assume(prefixed_undisplayed_tools.isdisjoint(shown_as.values()))
    upstream: Final = _FakeUpstream({server_name.replace(" ", "_"): tools, "slack": ("free",)})
    async with _single_server_gateway(monkeypatch, upstream, [server, _http_server("slack")]) as client:
        path: Final = f"/mcp/{alias or server_name}"
        listed: Final = (await client.rpc(path, "tools/list"))["result"]["tools"]
        assert {tool["description"]: tool["name"] for tool in listed} == dict(zip(tools, names, strict=True))
        for tool in listed:
            await client.call(path, tool["name"])
        assert [ran for _, ran in upstream.ran] == [tool["description"] for tool in listed]
