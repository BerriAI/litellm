import asyncio
import json
import random
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from itertools import chain
from types import SimpleNamespace
from typing import Final, Literal
from unittest.mock import AsyncMock, MagicMock

import httpx2
import pytest
from mcp.server.context import ServerRequestContext
from mcp.shared.exceptions import MCPError
from mcp.types import (
    ListPromptsRequest,
    ListPromptsResult,
    ListResourcesRequest,
    ListResourcesResult,
    ListResourceTemplatesRequest,
    ListResourceTemplatesResult,
    ListToolsRequest,
    ListToolsResult,
    PaginatedRequestParams,
    Tool,
)
from starlette.requests import Request
from starlette.types import Message, Receive, Scope, Send

from litellm.proxy._types import (
    LiteLLM_ObjectPermissionTable,
    LiteLLM_OrganizationTable,
    LiteLLM_TeamTable,
    UserAPIKeyAuth,
)
from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError
from litellm.proxy.mcp_server import catalog
from litellm.proxy.mcp_server import operations as mcp_operations
from litellm.proxy.mcp_server.auth_profile_selection import resolve_effective_server
from litellm.proxy.mcp_server.auth_profiles import parse_auth_profiles
from litellm.proxy.mcp_server.contracts import OperationContext
from litellm.proxy.mcp_server.exceptions import MCPUpstreamAuthError
from litellm.proxy.mcp_server.faults.list_outcomes import (
    SERVER_OUTCOMES_META_KEY,
    AggregateToolListing,
    ServerListFault,
    ServerListOk,
)
from litellm.proxy.mcp_server.mcp_context import active_mcp_request_ctx_var, mcp_gateway_server_name
from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager
from litellm.proxy.mcp_server.operations import prepare_context
from litellm.proxy.mcp_server.scope_challenge import SCOPE_RESPONSE_KEY, OAuthScopeResponse
from litellm.types.mcp import MCPAuth, MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from tests._support.mcp_auth_profiles import tickets_server
from tests.unit.proxy.rust_auth_stores import RustAuthStores, install_rust_auth_stores

CatalogKind = Literal["tools", "prompts", "resources", "templates"]
OptionalCatalogResult = ListPromptsResult | ListResourcesResult | ListResourceTemplatesResult


@pytest.mark.asyncio
async def test_tool_list_rechecks_revision_after_ingress_and_reuses_dispatch_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server import db, server

    monkeypatch.setattr(proxy_server, "prisma_client", object())
    monkeypatch.setattr(proxy_server, "should_load_db_object", lambda _: True)
    body_received: Final = asyncio.Event()
    read_revision: Final = AsyncMock(side_effect=lambda _: 2 if body_received.is_set() else 1)
    monkeypatch.setattr(db, "get_mcp_catalog_revision", read_revision)
    manager: Final = MCPServerManager()
    snapshots: Final = manager.catalog
    initial: Final = catalog._snapshot(manager, "database")
    snapshots._applied_revision = 1
    snapshots._shared_snapshot = initial

    monkeypatch.setattr(db, "get_runtime_mcp_server_rows", AsyncMock(return_value=()))
    monkeypatch.setattr(mcp_operations, "global_mcp_server_manager", manager)
    monkeypatch.setattr(server, "_SESSION_MANAGERS_INITIALIZED", True)
    monkeypatch.setattr(server, "_preflight_streamable_http_upstream_auth", AsyncMock())
    scope: Final[Scope] = {"type": "http", "method": "POST", "path": "/mcp", "headers": []}

    async def authenticate(_: Scope, __: str) -> tuple[UserAPIKeyAuth, None, None, None, None, None]:
        async with snapshots.operation() as ingress:
            assert ingress.identity == initial.identity
        return UserAPIKeyAuth(), None, None, None, None, None

    async def receive() -> Message:
        body_received.set()
        return {"type": "http.request", "body": b'{"jsonrpc":"2.0","id":1,"method":"tools/list"}'}

    async def dispatch(request_scope: Scope, _: Receive, __: Send) -> None:
        ctx: Final = ServerRequestContext(
            request_id=1,
            meta=None,
            session=SimpleNamespace(client_params=None),
            lifespan_context={},
            request=Request(request_scope),
            method="tools/list",
            params=None,
            protocol_version="2025-06-18",
        )
        result: Final = await server.handle_list_tools(ctx, PaginatedRequestParams())
        assert result.tools == []

    async def list_tools(*_: object, **__: object) -> AggregateToolListing:
        assert (current := snapshots.current()) is not None and current.identity != initial.identity
        reads_at_dispatch: Final = read_revision.await_count
        async with snapshots.operation() as nested:
            assert nested is current
        assert read_revision.await_count == reads_at_dispatch
        return AggregateToolListing(tools=[], outcomes={})

    monkeypatch.setattr(server, "extract_mcp_auth_context", authenticate)
    monkeypatch.setattr(server, "session_manager_stateless", SimpleNamespace(handle_request=dispatch))
    listing: Final = AsyncMock(side_effect=list_tools)
    monkeypatch.setattr(mcp_operations, "_list_mcp_tools", listing)
    await server.handle_streamable_http_mcp(scope, receive, AsyncMock())

    listing.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "selected,revoked,expected",
    [
        ("narrow", False, ("alpha-read_item",)),
        ("full", False, ("alpha-read_item", "alpha-write_item", "beta-read_item", "beta-write_item")),
        (None, False, ("alpha-read_item", "alpha-write_item", "beta-read_item", "beta-write_item")),
        ("narrow", True, ()),
    ],
)
async def test_catalog_refresh_keeps_selected_toolset_with_current_grants_and_contents(
    monkeypatch: pytest.MonkeyPatch,
    selected: str | None,
    revoked: bool,
    expected: tuple[str, ...],
) -> None:
    from fastapi import HTTPException

    from litellm.caching.dual_cache import DualCache
    from litellm.proxy import proxy_server
    from litellm.proxy._types import LiteLLM_ObjectPermissionTable
    from litellm.proxy.mcp_server import operations
    from litellm.proxy.mcp_server.server import apply_toolset_scope
    from litellm.proxy.mcp_server.tool_registry import global_mcp_tool_registry
    from litellm.types.mcp_server.mcp_toolset import MCPToolset, MCPToolsetTool

    grants: Final = LiteLLM_ObjectPermissionTable(
        object_permission_id="catalog-grants", mcp_toolsets=["narrow", "full"]
    )
    live_grants: Final = grants.model_copy(update={"mcp_toolsets": ["full"]}) if revoked else grants
    tools: Final[tuple[MCPToolsetTool, ...]] = (
        {"server_id": "alpha", "tool_name": "read_item"},
        {"server_id": "alpha", "tool_name": "write_item"},
        {"server_id": "beta", "tool_name": "read_item"},
        {"server_id": "beta", "tool_name": "write_item"},
    )
    toolsets: Final = (
        MCPToolset(toolset_id="narrow", toolset_name="narrow", tools=[tools[0]]),
        MCPToolset(toolset_id="full", toolset_name="full", tools=list(tools)),
    )

    async def read_toolsets(where: Mapping[str, Mapping[str, Sequence[str]]]) -> tuple[MCPToolset, ...]:
        return tuple(toolset for toolset in toolsets if toolset.toolset_id in where["toolset_id"]["in"])

    tables: Final = SimpleNamespace(litellm_mcptoolsettable=SimpleNamespace(find_many=read_toolsets))
    database: Final = SimpleNamespace(db=tables, writer_db=tables)
    stores: Final = install_rust_auth_stores(monkeypatch)
    stores.key.rows["catalog-key-hash"] = {
        "token": "catalog-key-hash",
        "object_permission_id": grants.object_permission_id,
    }
    stores.object_permission.seed(grants.object_permission_id, live_grants)
    cache: Final = DualCache()
    monkeypatch.setattr(proxy_server, "prisma_client", database)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
    monkeypatch.setattr(proxy_server, "general_settings", {"supported_db_objects": []})
    await cache.async_set_cache(key="toolset_perms:narrow", value={"alpha": ["read_item", "write_item"]})
    manager: Final = operations.global_mcp_server_manager
    for server_id in ("alpha", "beta"):
        monkeypatch.setitem(
            manager.registry,
            server_id,
            MCPServer(server_id=server_id, name=server_id, transport=MCPTransport.http, spec_path="/catalog.yaml"),
        )

    async def tool_handler() -> str:
        return "ok"

    for tool in tools:
        global_mcp_tool_registry.register_tool(
            name=f"{tool['server_id']}-{tool['tool_name']}",
            description=tool["tool_name"],
            input_schema={"type": "object"},
            handler=tool_handler,
        )
    original: Final = UserAPIKeyAuth(
        api_key="catalog-key-hash",
        object_permission=grants,
        object_permission_id=grants.object_permission_id,
    )
    original.via_virtual_key = True
    caller: Final = await apply_toolset_scope(original, selected) if selected is not None else original
    before: Final = caller.model_dump()
    context: Final = operations.prepare_context(user_api_key_auth=caller)
    if revoked:
        with pytest.raises(HTTPException, match="does not have access to toolset") as denied:
            await catalog.list_gateway_catalog(context, ListToolsRequest(), log_list_tools_to_spendlogs=False)
        assert denied.value.status_code == 403
    else:
        result: Final = await catalog.list_gateway_catalog(
            context, ListToolsRequest(), log_list_tools_to_spendlogs=False
        )
        assert isinstance(result, ListToolsResult)
        assert tuple(sorted(tool.name for tool in result.tools)) == expected
    assert caller.model_dump() == before
    assert original.object_permission == grants


def _fresh_team_and_org_caller_over_servers(
    monkeypatch: pytest.MonkeyPatch, server_ids: tuple[str, ...]
) -> tuple[RustAuthStores, UserAPIKeyAuth]:
    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server import mcp_server_manager

    grants: Final = {"mcp_servers": list(server_ids), "mcp_tool_permissions": {s: ["read"] for s in server_ids}}
    stores: Final = install_rust_auth_stores(monkeypatch)
    stores.key.rows["list-key"] = {"token": "list-key", "team_id": "listing-team", "org_id": "listing-org"}
    stores.team.rows["listing-team"] = LiteLLM_TeamTable(team_id="listing-team", object_permission_id="team-policy")
    stores.organization.rows["listing-org"] = LiteLLM_OrganizationTable(
        organization_id="listing-org",
        organization_alias="listing-org",
        budget_id="listing-budget",
        created_by="test",
        updated_by="test",
        object_permission_id="org-policy",
    )
    for permission_id in ("team-policy", "org-policy"):
        stores.object_permission.seed(
            permission_id, LiteLLM_ObjectPermissionTable(object_permission_id=permission_id, **grants)
        )
    monkeypatch.setattr(proxy_server, "prisma_client", object())
    monkeypatch.setattr(proxy_server, "general_settings", {"supported_db_objects": []})

    async def upstream(request: httpx2.Request) -> httpx2.Response:
        if request.method != "POST":
            return httpx2.Response(405)
        message: Final = json.loads(request.content)
        if message["method"] == "notifications/initialized":
            return httpx2.Response(202)
        if message["method"] == "initialize":
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": message["id"],
                    "result": {
                        "protocolVersion": message["params"]["protocolVersion"],
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "bench", "version": "1"},
                    },
                },
            )
        assert message["method"] == "tools/list"
        return httpx2.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": message["id"],
                "result": {"tools": [{"name": name, "inputSchema": {"type": "object"}} for name in ("read", "write")]},
            },
        )

    manager: Final = MCPServerManager(upstream_transport=httpx2.MockTransport(upstream))
    monkeypatch.setattr(mcp_operations, "global_mcp_server_manager", manager)
    monkeypatch.setattr(mcp_server_manager, "global_mcp_server_manager", manager)
    for server_id in server_ids:
        manager.registry[server_id] = MCPServer(
            server_id=server_id, name=server_id, url=f"https://{server_id}.test/mcp", transport=MCPTransport.http
        )
    caller: Final = UserAPIKeyAuth(api_key="list-key", team_id="listing-team", org_id="listing-org")
    caller.requires_fresh_policy = True
    caller.via_virtual_key = True
    return stores, caller


def _policy_row_reads(stores: RustAuthStores) -> tuple[int, Mapping[str, int]]:
    return len(stores.team.lookups), Counter(permission_id for permission_id, _ in stores.object_permission.lookups)


@pytest.mark.asyncio
@pytest.mark.parametrize("server_count", [2, 20])
async def test_tool_listing_reads_each_policy_row_once(monkeypatch: pytest.MonkeyPatch, server_count: int) -> None:
    server_ids: Final = tuple(f"server{index}" for index in range(server_count))
    stores, caller = _fresh_team_and_org_caller_over_servers(monkeypatch, server_ids)
    context: Final = mcp_operations.prepare_context(user_api_key_auth=caller)

    result: Final = await catalog.list_gateway_catalog(context, ListToolsRequest(), log_list_tools_to_spendlogs=False)

    assert isinstance(result, ListToolsResult)
    assert sorted(tool.name for tool in result.tools) == sorted(f"{server_id}-read" for server_id in server_ids)
    assert _policy_row_reads(stores) == (1, {"team-policy": 1, "org-policy": 1})


@pytest.mark.asyncio
@pytest.mark.parametrize("server_count", [2, 20])
async def test_proxy_tool_lookup_reads_each_policy_row_once(monkeypatch: pytest.MonkeyPatch, server_count: int) -> None:
    server_ids: Final = tuple(f"server{index}" for index in range(server_count))
    stores, caller = _fresh_team_and_org_caller_over_servers(monkeypatch, server_ids)

    tool: Final = await mcp_operations.find_mcp_proxy_tool("unknown-tool", caller, None, None, None, None, None, None)

    assert tool is None
    assert _policy_row_reads(stores) == (1, {"team-policy": 1, "org-policy": 1})


def page(name: str, cursor: str | None = None, revision: str = "stable") -> ListToolsResult:
    return ListToolsResult(
        tools=[Tool(name=name, input_schema={"type": "object"})],
        next_cursor=cursor,
        meta={"revision": revision},
    )


def rate_limit_catalog_setup(
    monkeypatch: pytest.MonkeyPatch, rejected_server_ids: frozenset[str]
) -> tuple[tuple[MCPServer, MCPServer], OperationContext, AsyncMock]:
    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server import operations

    monkeypatch.setenv("LITELLM_SALT_KEY", "catalog-rate-limit-test-key")
    servers: Final = (
        MCPServer(server_id="catalog-a", name="catalog-a", transport=MCPTransport.http),
        MCPServer(server_id="catalog-b", name="catalog-b", transport=MCPTransport.http),
    )
    caller: Final = UserAPIKeyAuth(api_key="catalog-rate-limit-key", user_id="catalog-rate-limit-user")

    async def enforce_rate_limit(_user: UserAPIKeyAuth | None, server: MCPServer) -> None:
        if server.server_id in rejected_server_ids:
            raise ProxyRateLimitError(detail=f"{server.server_id} RPM exceeded")

    limiter: Final = AsyncMock(side_effect=enforce_rate_limit)
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", SimpleNamespace(enforce_mcp_server_rate_limits=limiter))
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(
        operations.global_mcp_server_manager, "registry", {server.server_id: server for server in servers}
    )
    monkeypatch.setattr(operations, "_get_allowed_mcp_servers", AsyncMock(return_value=list(servers)))
    context: Final = operations.prepare_context(
        user_api_key_auth=caller,
        mcp_servers=[server.server_id for server in servers],
    )
    return servers, context, limiter


def optional_catalog_page(kind: CatalogKind, server_id: str, next_cursor: str | None = None) -> OptionalCatalogResult:
    from mcp import types

    if kind == "prompts":
        return types.ListPromptsResult(prompts=[types.Prompt(name=f"{server_id}-item")], next_cursor=next_cursor)
    if kind == "resources":
        return types.ListResourcesResult(
            resources=[types.Resource(name=f"{server_id}-item", uri=f"https://example.com/{server_id}")],
            next_cursor=next_cursor,
        )
    return types.ListResourceTemplatesResult(
        resource_templates=[
            types.ResourceTemplate(name=f"{server_id}-item", uri_template=f"https://example.com/{server_id}/{{name}}")
        ],
        next_cursor=next_cursor,
    )


async def run_catalog_listing(
    kind: CatalogKind,
    context: OperationContext,
    servers: Sequence[MCPServer],
    cursor: str | None = None,
) -> AggregateToolListing | OptionalCatalogResult:
    from mcp import types

    if kind == "tools":
        return await catalog.aggregate_gateway_tools(context, PaginatedRequestParams(cursor=cursor), servers, {})
    request: Final = {
        "prompts": types.ListPromptsRequest,
        "resources": types.ListResourcesRequest,
        "templates": types.ListResourceTemplatesRequest,
    }[kind](params=PaginatedRequestParams(cursor=cursor))
    return await catalog.list_gateway_catalog(context, request)


async def listing(
    fetch,
    cursor: str | None = None,
    *,
    caller_scope: str = "caller-and-scope",
    snapshot: str = "registry-generation",
    servers: Sequence[str] = ("a", "b"),
    now: int = 100,
) -> ListToolsResult:
    return await catalog.list_tools_page(
        cursor=cursor,
        caller_scope=caller_scope,
        snapshot=snapshot,
        server_ids=tuple(servers),
        fetch=fetch,
        now=now,
    )


@pytest.mark.asyncio
async def test_listing_continues_on_another_replica_and_cursor_is_reusable(monkeypatch):
    monkeypatch.setenv("LITELLM_SALT_KEY", "shared-test-key")

    async def replica_a(server_id: str, cursor: str | None) -> ListToolsResult:
        assert cursor is None
        return page(server_id + "1", "page-two" if server_id == "a" else None)

    async def replica_b(server_id: str, cursor: str | None) -> ListToolsResult:
        assert (server_id, cursor) == ("a", "page-two")
        return page("a2")

    first = await listing(replica_a, servers=("b", "a"))
    assert [tool.name for tool in first.tools] == ["a1", "b1"]
    assert first.next_cursor
    for _ in range(2):
        second = await listing(replica_b, first.next_cursor)
        assert [tool.name for tool in second.tools] == ["a2"]
        assert second.next_cursor is None


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol_version", ["2025-11-25", "2026-07-28"])
async def test_session_bound_cursor_carries_sealed_session_only_for_its_caller(
    monkeypatch: pytest.MonkeyPatch, protocol_version: str
) -> None:
    from litellm.mcp_client.client import ToolListingSession
    from litellm.proxy.mcp_server.outbound_credentials.result import Ok
    from litellm.proxy.mcp_server.state_tokens import open_state, seal_state

    monkeypatch.setenv("LITELLM_SALT_KEY", "session-bound-catalog-test")
    session_id: Final = "upstream-session-secret"
    calls: Final[list[tuple[str, str | None, str | None, str | None]]] = []

    async def fetch(server_id: str, cursor: str | None) -> ListToolsResult:
        raise AssertionError("session-aware fetch should be used")

    async def session_fetch(server_id: str, cursor: str | None, session: ToolListingSession) -> ListToolsResult:
        calls.append((server_id, cursor, session.session_id, session.protocol_version))
        if cursor is None:
            session.session_id = session_id
            session.protocol_version = protocol_version
            return page("first", "upstream-next")
        assert session.session_id == session_id
        assert session.protocol_version == protocol_version
        return page("second")

    first: Final = await catalog.list_tools_page(
        cursor=None,
        caller_scope="caller-a",
        snapshot="registry-generation",
        server_ids=("server",),
        fetch=fetch,
        session_fetch=session_fetch,
        now=100,
    )
    assert first.next_cursor is not None
    assert session_id not in first.next_cursor
    assert session_id not in first.model_dump_json()
    assert calls == [("server", None, None, None)]
    opened: Final = open_state(first.next_cursor, purpose="mcp.catalog.list.v1:tools/list", now=100)
    assert isinstance(opened, Ok)
    assert isinstance(opened.ok, dict)
    positions: Final = opened.ok.get("positions")
    assert isinstance(positions, list) and len(positions) == 1
    position: Final = positions[0]
    assert isinstance(position, dict)
    legacy_keys: Final = {
        "i": "server_id",
        "c": "cursor",
        "d": "complete",
        "f": "failed",
        "r": "revision",
        "s": "seen",
        "sid": "session_id",
        "pv": "protocol_version",
    }
    legacy_position: Final = {legacy_keys.get(key, key): value for key, value in position.items()}
    legacy_state: Final = {**opened.ok, "positions": [legacy_position]}
    legacy_cursor: Final = seal_state(
        legacy_state,
        purpose="mcp.catalog.list.v1:tools/list",
        expires_at=200,
        now=100,
    )
    assert isinstance(legacy_cursor, Ok)

    second: Final = await catalog.list_tools_page(
        cursor=legacy_cursor.ok,
        caller_scope="caller-a",
        snapshot="registry-generation",
        server_ids=("server",),
        fetch=fetch,
        session_fetch=session_fetch,
        now=101,
    )
    assert [tool.name for tool in second.tools] == ["second"]
    assert calls[1] == ("server", "upstream-next", session_id, protocol_version)

    call_count: Final = len(calls)
    with pytest.raises(MCPError):
        await catalog.list_tools_page(
            cursor=first.next_cursor,
            caller_scope="caller-b",
            snapshot="registry-generation",
            server_ids=("server",),
            fetch=fetch,
            session_fetch=session_fetch,
            now=101,
        )
    assert len(calls) == call_count
    assert second.next_cursor is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changes",
    [
        {"caller_scope": "other-caller"},
        {"snapshot": "new-registry-generation"},
        {"servers": ("b",)},
        {"now": 1000},
    ],
)
async def test_continuation_rejects_changed_binding_before_upstream_dispatch(monkeypatch, changes):
    monkeypatch.setenv("LITELLM_SALT_KEY", "shared-test-key")

    async def first_page(server_id: str, cursor: str | None) -> ListToolsResult:
        return page(server_id, "next")

    async def forbidden_dispatch(server_id: str, cursor: str | None) -> ListToolsResult:
        pytest.fail("Rejected continuation must not contact upstream")

    first = await listing(first_page)
    with pytest.raises(MCPError, match=r"fresh listing|expired"):
        await listing(forbidden_dispatch, first.next_cursor, **changes)


@pytest.mark.asyncio
async def test_complete_single_page_needs_no_key_but_continuation_does(monkeypatch):
    monkeypatch.delenv("LITELLM_SALT_KEY", raising=False)

    async def complete(server_id: str, cursor: str | None) -> ListToolsResult:
        return page(server_id)

    async def incomplete(server_id: str, cursor: str | None) -> ListToolsResult:
        return page(server_id, "next")

    result = await listing(complete)
    assert len(result.tools) == 2
    assert result.next_cursor is None
    with pytest.raises(MCPError, match="LITELLM_SALT_KEY"):
        await listing(incomplete)


@pytest.mark.asyncio
async def test_repeated_upstream_cursor_requires_restart(monkeypatch):
    monkeypatch.setenv("LITELLM_SALT_KEY", "shared-test-key")

    async def repeated(server_id: str, cursor: str | None) -> ListToolsResult:
        return page(server_id, "repeated")

    first = await listing(repeated)
    with pytest.raises(MCPError, match=r"repeated.*cursor"):
        await listing(repeated, first.next_cursor)


@pytest.mark.asyncio
async def test_changed_upstream_revision_requires_restart(monkeypatch):
    monkeypatch.setenv("LITELLM_SALT_KEY", "shared-test-key")

    async def original(server_id: str, cursor: str | None) -> ListToolsResult:
        return page(server_id, "next")

    async def revised(server_id: str, cursor: str | None) -> ListToolsResult:
        return page(server_id, revision="changed")

    first = await listing(original)
    with pytest.raises(MCPError, match="fresh listing"):
        await listing(revised, first.next_cursor)


@pytest.mark.asyncio
async def test_failed_upstream_remains_visible_when_other_sources_continue(monkeypatch):
    from litellm.proxy.mcp_server.faults.list_outcomes import SERVER_OUTCOMES_META_KEY

    monkeypatch.setenv("LITELLM_SALT_KEY", "shared-test-key")

    async def fetch(server_id: str, cursor: str | None) -> ListToolsResult:
        if server_id == "a":
            return ListToolsResult(tools=[], meta={SERVER_OUTCOMES_META_KEY: {"a": {"tag": "timeout"}}})
        return page("b2" if cursor else "b1", None if cursor else "next").model_copy(update={"ttl_ms": 9000})

    first = await listing(fetch)
    assert [tool.name for tool in first.tools] == ["b1"]
    assert first.meta[SERVER_OUTCOMES_META_KEY]["a"] == {"tag": "timeout"}
    assert first.ttl_ms == 0
    second = await listing(fetch, first.next_cursor)
    assert [tool.name for tool in second.tools] == ["b2"]
    assert second.meta[SERVER_OUTCOMES_META_KEY]["a"] == {"tag": "timeout"}
    assert second.ttl_ms == 0


@pytest.mark.asyncio
async def test_cursor_cannot_be_reused_for_a_different_catalog_kind(monkeypatch):
    monkeypatch.setenv("LITELLM_SALT_KEY", "shared-test-key")

    async def first_page(server_id: str, cursor: str | None) -> ListToolsResult:
        return page(server_id, "next")

    async def forbidden_dispatch(server_id: str, cursor: str | None) -> ListToolsResult:
        pytest.fail("Wrong-kind cursor must not contact upstream")

    first = await listing(first_page)
    with pytest.raises(MCPError, match="Invalid pagination state"):
        await catalog.paginate_catalog(
            method="resources/list",
            cursor=first.next_cursor,
            caller_scope="caller-and-scope",
            snapshot="registry-generation",
            server_ids=("a", "b"),
            fetch=forbidden_dispatch,
            now=100,
        )


@pytest.mark.asyncio
async def test_authenticated_state_with_invalid_catalog_schema_is_rejected(monkeypatch):
    from litellm.proxy.mcp_server.outbound_credentials.result import Ok
    from litellm.proxy.mcp_server.state_tokens import seal_state

    monkeypatch.setenv("LITELLM_SALT_KEY", "shared-test-key")
    token = seal_state({"not": "catalog state"}, purpose="mcp.catalog.list.v1:tools/list", expires_at=200, now=100)
    assert isinstance(token, Ok)

    async def forbidden_dispatch(server_id, cursor):
        pytest.fail("Malformed catalog state must not dispatch")

    with pytest.raises(MCPError, match="Invalid pagination state"):
        await listing(forbidden_dispatch, token.ok)


@pytest.mark.asyncio
async def test_following_page_does_not_extend_original_expiry(monkeypatch):
    monkeypatch.setenv("LITELLM_SALT_KEY", "shared-test-key")

    async def fetch(server_id, cursor):
        return page(server_id, "second" if cursor is None else "third")

    first = await listing(fetch, now=100)
    second = await listing(fetch, first.next_cursor, now=699)
    assert second.next_cursor
    with pytest.raises(MCPError, match="expired"):
        await listing(fetch, second.next_cursor, now=700)


@pytest.mark.asyncio
async def test_page_limit_rejects_an_unending_upstream(monkeypatch):
    from litellm import constants

    monkeypatch.setenv("LITELLM_SALT_KEY", "shared-test-key")
    monkeypatch.setattr(constants, "MCP_TOOL_LISTING_MAX_PAGES", 2)

    async def fetch(server_id, cursor):
        return page(server_id, "second" if cursor is None else "third")

    first = await listing(fetch)
    with pytest.raises(MCPError, match="limit"):
        await listing(fetch, first.next_cursor)


@pytest.mark.parametrize(
    "change",
    [
        {"_caller": None},
        {"mcp_auth_header": "another upstream credential"},
        {"mcp_servers": ("another-scope",)},
        {"raw_headers": {"Authorization": "another bearer"}},
        {"oauth2_headers": {"Authorization": "another upstream bearer"}},
        {"mcp_server_auth_headers": {"a": {"Authorization": "another per-server bearer"}}},
        {"protocol_version": "2024-11-05"},
        {"mcp_proxy_mode": True},
    ],
)
def test_caller_binding_covers_identity_scope_and_forwarded_credentials(change):
    from dataclasses import replace

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server.contracts import OperationContext

    original = OperationContext(_caller=UserAPIKeyAuth(api_key="synthetic-key", user_id="owner"))
    assert catalog._caller_scope(original, ()) != catalog._caller_scope(replace(original, **change), ())


def test_caller_binding_ignores_transport_headers_and_header_case():
    from dataclasses import replace

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server.contracts import OperationContext

    original = OperationContext(
        _caller=UserAPIKeyAuth(user_id="owner"), raw_headers={"Authorization": "Bearer synthetic"}
    )
    retry = replace(original, raw_headers={"authorization": "Bearer synthetic", "mcp-session-id": "replica-b-session"})
    assert catalog._caller_scope(original, ()) == catalog._caller_scope(retry, ())


@pytest.mark.asyncio
async def test_upstream_pages_overlap_and_keep_deterministic_order(monkeypatch):
    monkeypatch.setenv("LITELLM_SALT_KEY", "shared-test-key")
    both_started = asyncio.Event()
    started = set()

    async def fetch(server_id, cursor):
        started.add(server_id)
        if len(started) == 2:
            both_started.set()
        await asyncio.wait_for(both_started.wait(), timeout=1)
        return page(server_id)

    result = await listing(fetch, servers=("b", "a"))
    assert [tool.name for tool in result.tools] == ["a", "b"]


@pytest.mark.asyncio
async def test_cursor_history_allows_the_full_supported_page_count(monkeypatch):
    from litellm.constants import MCP_TOOL_LISTING_MAX_PAGES

    monkeypatch.setenv("LITELLM_SALT_KEY", "shared-test-key")

    async def fetch(server_id, cursor):
        index = int(cursor or "0")
        return page(str(index), str(index + 1) if index + 1 < MCP_TOOL_LISTING_MAX_PAGES else None)

    cursor = None
    for index in range(MCP_TOOL_LISTING_MAX_PAGES):
        result = await listing(fetch, cursor, servers=("a",))
        assert result.tools[0].name == str(index)
        cursor = result.next_cursor
        assert bool(cursor) == (index + 1 < MCP_TOOL_LISTING_MAX_PAGES)


@pytest.mark.asyncio
async def test_failed_page_cancels_and_drains_other_upstream_requests(monkeypatch):
    monkeypatch.setenv("LITELLM_SALT_KEY", "shared-test-key")
    pending_started = asyncio.Event()
    pending_closed = asyncio.Event()

    async def fetch(server_id, cursor):
        if server_id == "a":
            await asyncio.wait_for(pending_started.wait(), timeout=1)
            raise ValueError("upstream unavailable")
        pending_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            pending_closed.set()
        return page(server_id)

    with pytest.raises(ValueError, match="upstream unavailable"):
        await listing(fetch)
    assert pending_closed.is_set()


@pytest.mark.asyncio
async def test_gateway_tools_continuation_rejects_an_upstream_failure(monkeypatch):
    from unittest.mock import AsyncMock

    from mcp.types import PaginatedRequestParams

    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server import operations
    from litellm.proxy.mcp_server.faults.list_outcomes import ServerListOk, classify_list_exception
    from litellm.types.mcp import MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    monkeypatch.setenv("LITELLM_SALT_KEY", "catalog-failure-test")
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    server = MCPServer(server_id="pages", name="pages", transport=MCPTransport.http)
    monkeypatch.setattr(operations.global_mcp_server_manager, "registry", {server.server_id: server})
    fetch = AsyncMock(
        side_effect=[
            (page("first", "next"), ServerListOk(tool_count=1)),
            (ListToolsResult(tools=[]), classify_list_exception(TimeoutError("upstream secret"))),
        ]
    )
    monkeypatch.setattr(catalog, "get_filtered_server_tools", fetch)
    context = operations.prepare_context()
    first = await catalog.aggregate_gateway_tools(context, PaginatedRequestParams(), [server], {})
    assert first.next_cursor and [tool.name for tool in first.tools] == ["first"]
    with pytest.raises(MCPError, match="Upstream continuation failed; start a fresh listing") as denied:
        await catalog.aggregate_gateway_tools(context, PaginatedRequestParams(cursor=first.next_cursor), [server], {})
    assert "upstream secret" not in str(denied.value)
    assert fetch.await_count == 2
    assert fetch.await_args.kwargs["params"].cursor == "next"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_name,result_name,field",
    [
        ("ListPromptsRequest", "ListPromptsResult", "prompts"),
        ("ListResourcesRequest", "ListResourcesResult", "resources"),
        ("ListResourceTemplatesRequest", "ListResourceTemplatesResult", "resource_templates"),
    ],
)
async def test_optional_gateway_catalog_reports_initial_failure_and_rejects_failed_continuation(
    monkeypatch, request_name, result_name, field
):
    from unittest.mock import AsyncMock

    from mcp import types

    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server import operations
    from litellm.proxy.mcp_server.faults.list_outcomes import SERVER_OUTCOMES_META_KEY
    from litellm.types.mcp import MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    monkeypatch.setenv("LITELLM_SALT_KEY", "catalog-failure-test")
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    server = MCPServer(server_id="pages", name="pages", transport=MCPTransport.http)
    monkeypatch.setattr(operations.global_mcp_server_manager, "registry", {server.server_id: server})
    monkeypatch.setattr(operations, "_get_allowed_mcp_servers", AsyncMock(return_value=[server]))
    fetch = AsyncMock(side_effect=TimeoutError("upstream secret"))
    monkeypatch.setattr(catalog, "fetch_optional_catalog_page", fetch)
    context = operations.prepare_context()
    request = getattr(types, request_name)
    failed = await catalog.list_gateway_catalog(context, request())
    assert getattr(failed, field) == [] and failed.next_cursor is None
    assert next(iter(failed.meta[SERVER_OUTCOMES_META_KEY].values()))["status"] == "timeout"
    assert "upstream secret" not in failed.model_dump_json()
    fetch.side_effect = [
        getattr(types, result_name)(**{field: [], "next_cursor": "next"}),
        TimeoutError("upstream secret"),
    ]
    first = await catalog.list_gateway_catalog(context, request())
    assert first.next_cursor
    with pytest.raises(MCPError, match="Upstream continuation failed; start a fresh listing") as denied:
        await catalog.list_gateway_catalog(
            context, request(params=types.PaginatedRequestParams(cursor=first.next_cursor))
        )
    assert "upstream secret" not in str(denied.value)
    assert fetch.await_count == 3
    assert fetch.await_args.args[-1] == "next"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["tools", "prompts", "resources", "templates"])
async def test_first_catalog_page_keeps_admitted_items_and_reports_rate_limited_servers(
    monkeypatch: pytest.MonkeyPatch, kind: CatalogKind
) -> None:
    from mcp import types

    servers, context, limiter = rate_limit_catalog_setup(monkeypatch, frozenset({"catalog-a"}))

    async def fetch_tools(server: MCPServer, **_kwargs: object) -> tuple[ListToolsResult, ServerListOk]:
        return ListToolsResult(
            tools=[types.Tool(name=f"{server.server_id}-item", inputSchema={"type": "object"})]
        ), ServerListOk(tool_count=1)

    async def fetch_optional(
        _context: OperationContext,
        _request: ListPromptsRequest | ListResourcesRequest | ListResourceTemplatesRequest,
        server: MCPServer,
        _allowed: Sequence[MCPServer],
        _cursor: str | None,
    ) -> OptionalCatalogResult:
        return optional_catalog_page(kind, server.server_id)

    if kind == "tools":
        monkeypatch.setattr(catalog, "get_filtered_server_tools", fetch_tools)
    else:
        monkeypatch.setattr(catalog, "fetch_optional_catalog_page", fetch_optional)

    result: Final = await run_catalog_listing(kind, context, servers)
    if isinstance(result, AggregateToolListing):
        assert [tool.name for tool in result.tools] == ["catalog-b-item"]
        assert result.outcomes["catalog-a"].tag == "rate_limited"
    else:
        field: Final = {
            "prompts": "prompts",
            "resources": "resources",
            "templates": "resource_templates",
        }[kind]
        assert [item.name for item in getattr(result, field)] == ["catalog-b-item"]
        assert result.meta[SERVER_OUTCOMES_META_KEY]["catalog-a"]["status"] == "rate_limited"
    assert {call.args[1].server_id for call in limiter.await_args_list} == {"catalog-a", "catalog-b"}
    assert len(limiter.await_args_list) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["tools", "prompts", "resources", "templates"])
async def test_first_catalog_page_raises_when_every_server_is_rate_limited(
    monkeypatch: pytest.MonkeyPatch, kind: CatalogKind
) -> None:
    servers, context, limiter = rate_limit_catalog_setup(monkeypatch, frozenset({"catalog-a", "catalog-b"}))
    fetch_tools: Final = AsyncMock(return_value=(ListToolsResult(tools=[]), ServerListOk(tool_count=0)))
    fetch_optional: Final = AsyncMock(return_value=optional_catalog_page(kind, "catalog-a"))
    if kind == "tools":
        monkeypatch.setattr(catalog, "get_filtered_server_tools", fetch_tools)
    else:
        monkeypatch.setattr(catalog, "fetch_optional_catalog_page", fetch_optional)

    with pytest.raises(ProxyRateLimitError, match="RPM exceeded"):
        await run_catalog_listing(kind, context, servers)

    if kind == "tools":
        fetch_tools.assert_not_awaited()
    else:
        fetch_optional.assert_not_awaited()
    assert len(limiter.await_args_list) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["tools", "prompts", "resources", "templates"])
async def test_continuation_rate_limit_raises_without_refetching_completed_servers(
    monkeypatch: pytest.MonkeyPatch, kind: CatalogKind
) -> None:
    from mcp import types

    servers, context, limiter = rate_limit_catalog_setup(monkeypatch, frozenset())

    async def fetch_tools(server: MCPServer, **kwargs: object) -> tuple[ListToolsResult, ServerListOk]:
        params: Final = PaginatedRequestParams.model_validate(kwargs["params"])
        next_cursor: Final = "next" if server.server_id == "catalog-a" and params.cursor is None else None
        return (
            ListToolsResult(
                tools=[types.Tool(name=f"{server.server_id}-item", inputSchema={"type": "object"})],
                next_cursor=next_cursor,
            ),
            ServerListOk(tool_count=1),
        )

    async def fetch_optional(
        _context: OperationContext,
        _request: ListPromptsRequest | ListResourcesRequest | ListResourceTemplatesRequest,
        server: MCPServer,
        _allowed: Sequence[MCPServer],
        cursor: str | None,
    ) -> OptionalCatalogResult:
        return optional_catalog_page(
            kind,
            server.server_id,
            "next" if server.server_id == "catalog-a" and cursor is None else None,
        )

    if kind == "tools":
        monkeypatch.setattr(catalog, "get_filtered_server_tools", fetch_tools)
    else:
        monkeypatch.setattr(catalog, "fetch_optional_catalog_page", fetch_optional)

    first_page: Final = await run_catalog_listing(kind, context, servers)
    assert first_page.next_cursor is not None
    limiter.side_effect = ProxyRateLimitError(detail="catalog-a RPM exceeded")
    with pytest.raises(ProxyRateLimitError, match="catalog-a RPM exceeded"):
        await run_catalog_listing(kind, context, servers, first_page.next_cursor)

    charged_server_ids: Final = [call.args[1].server_id for call in limiter.await_args_list]
    assert charged_server_ids.count("catalog-a") == 2
    assert charged_server_ids.count("catalog-b") == 1


def catalog_page_label(server_id: str, cursor: str | None) -> str:
    return f"{server_id}-page-{1 if cursor is None else 2}"


def next_cursor_after(cursor: str | None) -> str | None:
    return "next" if cursor is None else None


def ip_filtered_catalog_setup(monkeypatch: pytest.MonkeyPatch, kind: CatalogKind) -> AsyncMock:
    import litellm
    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server import operations

    monkeypatch.setenv("LITELLM_SALT_KEY", "catalog-ip-test-key")
    servers: Final = (
        MCPServer(
            server_id="catalog-public",
            name="catalog-public",
            transport=MCPTransport.http,
            available_on_public_internet=True,
        ),
        MCPServer(
            server_id="catalog-internal",
            name="catalog-internal",
            transport=MCPTransport.http,
            available_on_public_internet=False,
        ),
    )
    manager: Final = operations.global_mcp_server_manager
    monkeypatch.setattr(litellm, "public_mcp_servers", [])
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(
        proxy_server,
        "proxy_logging_obj",
        SimpleNamespace(enforce_mcp_server_rate_limits=AsyncMock(return_value=None)),
    )
    monkeypatch.setattr(manager, "config_mcp_servers", {})
    monkeypatch.setattr(manager, "registry", {server.server_id: server for server in servers})
    monkeypatch.setattr(
        manager, "get_allowed_mcp_servers", AsyncMock(return_value=[server.server_id for server in servers])
    )
    upstream: Final = AsyncMock(return_value=None)

    async def fetch_tools(
        server: MCPServer,
        *,
        context: OperationContext,
        allowed_mcp_servers: Sequence[MCPServer],
        prefetched_oauth_creds: Mapping[str, object],
        params: PaginatedRequestParams | None = None,
        record_listing: bool = False,
        listing_updates: ExitStack | None = None,
        use_tool_list_cache: bool = True,
        listing_session: object = None,
    ) -> tuple[ListToolsResult, ServerListOk]:
        assert server in allowed_mcp_servers
        cursor: Final = params.cursor if params is not None else None
        await upstream(server.server_id, cursor)
        return ListToolsResult(
            tools=[Tool(name=f"{catalog_page_label(server.server_id, cursor)}-item", input_schema={"type": "object"})],
            next_cursor=next_cursor_after(cursor),
        ), ServerListOk(tool_count=1)

    async def fetch_optional(
        _context: OperationContext,
        _request: ListPromptsRequest | ListResourcesRequest | ListResourceTemplatesRequest,
        server: MCPServer,
        allowed: Sequence[MCPServer],
        cursor: str | None,
    ) -> OptionalCatalogResult:
        assert server in allowed
        await upstream(server.server_id, cursor)
        return optional_catalog_page(kind, catalog_page_label(server.server_id, cursor), next_cursor_after(cursor))

    if kind == "tools":
        monkeypatch.setattr(catalog, "get_filtered_server_tools", fetch_tools)
    else:
        monkeypatch.setattr(catalog, "fetch_optional_catalog_page", fetch_optional)
    return upstream


async def list_catalog_from_ip(
    kind: CatalogKind, api_key: str, client_ip: str, cursor: str | None = None
) -> ListToolsResult | OptionalCatalogResult:
    from mcp import types

    from litellm.proxy.mcp_server import operations

    request: Final = {
        "tools": types.ListToolsRequest,
        "prompts": types.ListPromptsRequest,
        "resources": types.ListResourcesRequest,
        "templates": types.ListResourceTemplatesRequest,
    }[kind](params=PaginatedRequestParams(cursor=cursor))
    context: Final = operations.prepare_context(
        user_api_key_auth=UserAPIKeyAuth(api_key=api_key, user_id="catalog-ip-user"), client_ip=client_ip
    )
    return await catalog.list_gateway_catalog(context, request, log_list_tools_to_spendlogs=False)


def listed_names(result: ListToolsResult | OptionalCatalogResult) -> list[str]:
    if isinstance(result, ListToolsResult):
        return sorted(tool.name for tool in result.tools)
    if isinstance(result, ListPromptsResult):
        return sorted(prompt.name for prompt in result.prompts)
    if isinstance(result, ListResourcesResult):
        return sorted(resource.name for resource in result.resources)
    return sorted(template.name for template in result.resource_templates)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["tools", "prompts", "resources", "templates"])
@pytest.mark.parametrize(
    "first_ip,next_ip,visible",
    [
        ("10.0.0.5", "10.0.0.5", ("catalog-internal", "catalog-public")),
        ("10.0.0.5", "10.0.0.6", ("catalog-internal", "catalog-public")),
        ("203.0.113.5", "198.51.100.7", ("catalog-public",)),
    ],
    ids=["same-client-ip", "another-internal-ip", "another-external-ip"],
)
async def test_continuation_returns_the_next_page_while_the_client_ip_keeps_the_same_visible_servers(
    monkeypatch: pytest.MonkeyPatch, kind: CatalogKind, first_ip: str, next_ip: str, visible: tuple[str, ...]
) -> None:
    upstream: Final = ip_filtered_catalog_setup(monkeypatch, kind)

    first: Final = await list_catalog_from_ip(kind, "catalog-ip-key", first_ip)
    assert listed_names(first) == [f"{server_id}-page-1-item" for server_id in visible]
    assert first.next_cursor is not None
    second: Final = await list_catalog_from_ip(kind, "catalog-ip-key", next_ip, first.next_cursor)

    assert listed_names(second) == [f"{server_id}-page-2-item" for server_id in visible]
    assert second.next_cursor is None
    assert Counter(call.args for call in upstream.await_args_list) == Counter(
        [(server_id, None) for server_id in visible] + [(server_id, "next") for server_id in visible]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["tools", "prompts", "resources", "templates"])
@pytest.mark.parametrize(
    "next_ip,next_api_key",
    [("203.0.113.9", "catalog-ip-key"), ("10.0.0.6", "another-catalog-ip-key")],
    ids=["client-ip-hides-a-listed-server", "another-caller"],
)
async def test_continuation_rejects_lost_server_visibility_or_another_caller_before_upstream_dispatch(
    monkeypatch: pytest.MonkeyPatch, kind: CatalogKind, next_ip: str, next_api_key: str
) -> None:
    upstream: Final = ip_filtered_catalog_setup(monkeypatch, kind)
    first: Final = await list_catalog_from_ip(kind, "catalog-ip-key", "10.0.0.5")
    assert listed_names(first) == ["catalog-internal-page-1-item", "catalog-public-page-1-item"]
    assert first.next_cursor is not None
    dispatched: Final = upstream.await_count

    with pytest.raises(MCPError, match="Pagination scope or snapshot changed; start a fresh listing"):
        await list_catalog_from_ip(kind, next_api_key, next_ip, first.next_cursor)

    assert upstream.await_count == dispatched


@pytest.mark.parametrize("kind", ("prompts", "resources", "templates"))
@pytest.mark.parametrize("ttls,expected", (((9000, 4000), 4000), ((9000, 0), 0)))
def test_optional_catalog_preserves_conservative_freshness(kind: str, ttls: tuple[int, int], expected: int) -> None:
    from mcp.types import (
        ListPromptsRequest,
        ListPromptsResult,
        ListResourcesRequest,
        ListResourcesResult,
        ListResourceTemplatesRequest,
        ListResourceTemplatesResult,
    )

    request, result_type, field = {
        "prompts": (ListPromptsRequest(), ListPromptsResult, "prompts"),
        "resources": (ListResourcesRequest(), ListResourcesResult, "resources"),
        "templates": (ListResourceTemplatesRequest(), ListResourceTemplatesResult, "resource_templates"),
    }[kind]
    pages: Final = tuple(result_type(**{field: []}, ttl_ms=ttl, cache_scope="public") for ttl in ttls)
    result: Final = catalog.combine_optional_catalog(request, pages, None, None)
    assert result.ttl_ms == expected
    assert result.cache_scope == "private"


@pytest.mark.asyncio
async def test_tool_catalog_preserves_upstream_freshness() -> None:
    async def fetch(server_id: str, cursor: str | None) -> ListToolsResult:
        return page(server_id).model_copy(update={"ttl_ms": 9000, "cache_scope": "public"})

    result: Final = await listing(fetch)
    assert 0 < result.ttl_ms <= 9000
    assert result.cache_scope == "private"


@pytest.mark.asyncio
@pytest.mark.parametrize("upstream_ttl,limit,expected_ttl", [(1000, 60, 1000), (90000, 1, 1000), (0, 60, 0)])
async def test_discovery_cache_uses_upstream_freshness_and_configured_cap(
    upstream_ttl: int, limit: float, expected_ttl: int
) -> None:
    from unittest.mock import AsyncMock

    from mcp.types import ListPromptsResult, Prompt
    from pydantic import TypeAdapter

    class Clock:
        now: float = 0.0

        def __call__(self) -> float:
            return self.now

    clock: Final = Clock()
    cache: Final = catalog._DiscoveryCache(limit, clock, TypeAdapter(ListPromptsResult))
    fetch: Final = AsyncMock(return_value=ListPromptsResult(prompts=[Prompt(name="fresh")], ttl_ms=upstream_ttl))
    first: Final = await cache.get(("server", "caller"), fetch)
    assert first.prompts[0].name == "fresh"
    clock.now = 0.5  # rebind-ok: advance the injected test clock without sleeping
    second: Final = await cache.get(("server", "caller"), fetch)
    assert second.prompts[0].name == "fresh"
    if expected_ttl:
        assert fetch.await_count == 1
        assert second.ttl_ms == 500
        second.prompts[0].name = "caller edit"  # rebind-ok: prove caller mutation cannot alter retained results
    else:
        assert fetch.await_count == 2
    clock.now = 1.0  # rebind-ok: reach the exact expiry boundary without sleeping
    assert (await cache.get(("server", "caller"), fetch)).prompts[0].name == "fresh"
    assert fetch.await_count == (2 if expected_ttl else 3)


def test_partial_optional_catalog_never_advertises_freshness() -> None:
    from mcp.types import ListPromptsRequest, ListPromptsResult

    from litellm.proxy.mcp_server.faults.list_outcomes import SERVER_OUTCOMES_META_KEY

    result: Final = catalog.combine_optional_catalog(
        ListPromptsRequest(),
        [ListPromptsResult(prompts=[], ttl_ms=9000)],
        None,
        {SERVER_OUTCOMES_META_KEY: {"failed-earlier": {"tag": "timeout"}}},
    )
    assert result.ttl_ms == 0
    assert result.cache_scope == "private"


_GATEWAY: Final = "https://gateway.example"
_UNAUTHORIZED: Final = ServerListFault(tag="auth_required", status_code=401)


def _server(
    auth_type: MCPAuth,
    name: str = "docs",
    oauth2_flow: str | None = None,
    delegate_auth_to_upstream: bool = False,
    authentication_token: str | None = None,
    alias: str | None = None,
) -> MCPServer:
    return MCPServer(
        server_id=f"{name}-id",
        name=name,
        alias=alias or name,
        url="https://upstream.example/mcp",
        transport=MCPTransport.http,
        auth_type=auth_type,
        oauth2_flow=oauth2_flow,
        delegate_auth_to_upstream=delegate_auth_to_upstream,
        authentication_token=authentication_token,
    )


_VAULTED: Final = _server(MCPAuth.oauth2, oauth2_flow="authorization_code")
_PEER: Final = _server(MCPAuth.none, name="wiki")
_STATIC: Final = _server(MCPAuth.api_key, authentication_token="k")
_REAUTHORIZABLE: Final = [
    pytest.param(_VAULTED, id="vaulted-per-user-oauth"),
    pytest.param(_server(MCPAuth.true_passthrough), id="true-passthrough"),
    pytest.param(_server(MCPAuth.oauth_delegate), id="oauth-delegate"),
]
_NOT_REAUTHORIZABLE: Final = [
    pytest.param(_server(MCPAuth.none), id="no-auth"),
    pytest.param(_STATIC, id="static-api-key"),
    pytest.param(_server(MCPAuth.bearer_token, authentication_token="k"), id="static-bearer"),
    pytest.param(_server(MCPAuth.oauth2, oauth2_flow="client_credentials"), id="client-credentials"),
    pytest.param(_server(MCPAuth.oauth2, delegate_auth_to_upstream=True), id="legacy-upstream-delegate"),
]


def _request_context(gate: OAuthScopeResponse, method: str) -> ServerRequestContext:
    return ServerRequestContext(
        session=MagicMock(),
        lifespan_context={},
        protocol_version="2025-11-25",
        method=method,
        request=Request({"type": "http", SCOPE_RESPONSE_KEY: gate}),
    )


def _challenged(
    server: MCPServer,
    outcome: ServerListFault | ServerListOk,
    listed: Sequence[MCPServer] | None = None,
    reauthorize_as: str | None = "docs",
    method: str = "tools/list",
) -> bool:
    gate: Final = OAuthScopeResponse(AsyncMock(), _GATEWAY, "/docs/mcp", reauthorize_as=reauthorize_as)
    token: Final = active_mcp_request_ctx_var.set(_request_context(gate, method))
    try:
        catalog.challenge_rejected_credential(server, outcome, [server] if listed is None else listed)
    finally:
        active_mcp_request_ctx_var.reset(token)
    return not gate.pending


@pytest.mark.parametrize("server", _REAUTHORIZABLE)
def test_a_rejected_credential_the_caller_can_renew_is_challenged(server: MCPServer) -> None:
    assert _challenged(server, _UNAUTHORIZED)


@pytest.mark.parametrize("server", _NOT_REAUTHORIZABLE)
def test_a_rejected_credential_the_caller_cannot_renew_stays_absorbed(server: MCPServer) -> None:
    assert not _challenged(server, _UNAUTHORIZED)


@pytest.mark.parametrize(
    "outcome",
    [
        ServerListOk(tool_count=3),
        ServerListFault(tag="forbidden", status_code=403),
        ServerListFault(tag="upstream_error", status_code=500),
        ServerListFault(tag="unreachable"),
    ],
)
def test_only_an_unauthorized_outcome_is_challenged(outcome: ServerListFault | ServerListOk) -> None:
    assert not _challenged(_VAULTED, outcome)


def test_a_listing_that_spans_several_servers_is_not_challenged() -> None:
    assert not _challenged(_VAULTED, _UNAUTHORIZED, [_VAULTED, _PEER])


def test_a_request_that_is_not_a_single_server_listing_is_not_challenged() -> None:
    assert not _challenged(_VAULTED, _UNAUTHORIZED, reauthorize_as=None)


@pytest.mark.parametrize("method", ["tools/call", "server/discover", "initialize"])
def test_a_request_the_sdk_parsed_as_something_other_than_a_listing_is_not_challenged(method: str) -> None:
    assert not _challenged(_VAULTED, _UNAUTHORIZED, method=method)


@pytest.mark.asyncio
async def test_a_rejected_stored_token_is_answered_with_the_gateways_own_challenge() -> None:
    send: Final = AsyncMock()
    gate: Final = OAuthScopeResponse(send, _GATEWAY, "/docs/mcp", reauthorize_as="docs")
    token: Final = active_mcp_request_ctx_var.set(_request_context(gate, "tools/list"))
    try:
        started: Final = asyncio.create_task(gate({"type": "http.response.start", "status": 200, "headers": []}))
        await asyncio.sleep(0)
        catalog.challenge_rejected_credential(_VAULTED, _UNAUTHORIZED, [_VAULTED])
        await asyncio.wait_for(started, 1)
    finally:
        active_mcp_request_ctx_var.reset(token)

    start: Final = send.await_args_list[0].args[0]
    assert start["status"] == 401
    assert dict(start["headers"])[b"www-authenticate"].decode() == (
        'Bearer resource_metadata="https://gateway.example/.well-known/oauth-protected-resource/docs/mcp"'
    )


def _upstream_rejecting_the_token(_request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(401, headers={"www-authenticate": 'Bearer error="invalid_token"'})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("server", "peers", "challenged"),
    [
        pytest.param(_server(MCPAuth.true_passthrough), (), True, id="true-passthrough"),
        pytest.param(_server(MCPAuth.oauth_delegate), (), True, id="oauth-delegate"),
        pytest.param(_STATIC, (), False, id="static-api-key"),
        pytest.param(_server(MCPAuth.true_passthrough), (_PEER,), False, id="selected-group-of-two"),
    ],
)
async def test_tools_listing_challenges_a_single_server_whose_token_the_upstream_rejected(
    monkeypatch: pytest.MonkeyPatch, server: MCPServer, peers: Sequence[MCPServer], challenged: bool
) -> None:
    manager: Final = MCPServerManager(upstream_transport=httpx2.MockTransport(_upstream_rejecting_the_token))
    monkeypatch.setattr(mcp_operations, "global_mcp_server_manager", manager)
    gate: Final = OAuthScopeResponse(AsyncMock(), _GATEWAY, "/docs/mcp", reauthorize_as="docs")
    context: Final = mcp_operations.prepare_context(
        UserAPIKeyAuth(token="h", user_id="u1"), oauth2_headers={"Authorization": "Bearer rejected"}
    )
    request_token: Final = active_mcp_request_ctx_var.set(_request_context(gate, "tools/list"))
    name_token: Final = mcp_gateway_server_name.set("docs")
    try:
        listing, outcome = await catalog.get_filtered_server_tools(
            server, context=context, allowed_mcp_servers=[server, *peers], prefetched_oauth_creds={}
        )
    finally:
        mcp_gateway_server_name.reset(name_token)
        active_mcp_request_ctx_var.reset(request_token)

    assert listing.tools == []
    assert outcome.tag == "auth_required"
    assert (not gate.pending) is challenged


@pytest.mark.asyncio
@pytest.mark.parametrize("request_name", ["ListPromptsRequest", "ListResourcesRequest", "ListResourceTemplatesRequest"])
@pytest.mark.parametrize(
    ("server", "challenged"),
    [
        pytest.param(_VAULTED, True, id="vaulted-per-user-oauth"),
        pytest.param(_STATIC, False, id="static-api-key"),
    ],
)
async def test_optional_listing_challenges_a_server_whose_stored_token_was_rejected(
    monkeypatch: pytest.MonkeyPatch, request_name: str, server: MCPServer, challenged: bool
) -> None:
    from mcp import types

    from litellm.proxy import proxy_server

    monkeypatch.setenv("LITELLM_SALT_KEY", "listing-reauth-test")
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(mcp_operations.global_mcp_server_manager, "registry", {server.server_id: server})
    monkeypatch.setattr(mcp_operations, "_get_allowed_mcp_servers", AsyncMock(return_value=[server]))
    monkeypatch.setattr(
        catalog, "fetch_optional_catalog_page", AsyncMock(side_effect=MCPUpstreamAuthError(401, None, "docs"))
    )
    gate: Final = OAuthScopeResponse(AsyncMock(), _GATEWAY, "/docs/mcp", reauthorize_as="docs")
    token: Final = active_mcp_request_ctx_var.set(_request_context(gate, "prompts/list"))
    try:
        result: Final = await catalog.list_gateway_catalog(
            mcp_operations.prepare_context(), getattr(types, request_name)()
        )
    finally:
        active_mcp_request_ctx_var.reset(token)

    assert next(iter(result.meta[SERVER_OUTCOMES_META_KEY].values())) == {"status": "auth_required", "http_status": 401}
    assert (not gate.pending) is challenged


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_name", "result_name", "items"),
    [
        ("ListPromptsRequest", "ListPromptsResult", "prompts"),
        ("ListResourcesRequest", "ListResourcesResult", "resources"),
        ("ListResourceTemplatesRequest", "ListResourceTemplatesResult", "resource_templates"),
    ],
)
async def test_optional_listing_challenges_when_the_token_is_rejected_on_a_later_page(
    monkeypatch: pytest.MonkeyPatch, request_name: str, result_name: str, items: str
) -> None:
    from mcp import types

    from litellm.proxy import proxy_server

    monkeypatch.setenv("LITELLM_SALT_KEY", "listing-reauth-test")
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(mcp_operations.global_mcp_server_manager, "registry", {_VAULTED.server_id: _VAULTED})
    monkeypatch.setattr(mcp_operations, "_get_allowed_mcp_servers", AsyncMock(return_value=[_VAULTED]))
    first_page: Final = getattr(types, result_name)(**{items: [], "next_cursor": "next"})
    monkeypatch.setattr(
        catalog,
        "fetch_optional_catalog_page",
        AsyncMock(side_effect=[first_page, MCPUpstreamAuthError(401, None, "docs")]),
    )
    gate: Final = OAuthScopeResponse(AsyncMock(), _GATEWAY, "/docs/mcp", reauthorize_as="docs")
    token: Final = active_mcp_request_ctx_var.set(_request_context(gate, "prompts/list"))
    request: Final = getattr(types, request_name)
    try:
        first: Final = await catalog.list_gateway_catalog(mcp_operations.prepare_context(), request())
        assert first.next_cursor
        assert gate.pending
        with pytest.raises(MCPError, match="Upstream continuation failed"):
            await catalog.list_gateway_catalog(
                mcp_operations.prepare_context(),
                request(params=types.PaginatedRequestParams(cursor=first.next_cursor)),
            )
    finally:
        active_mcp_request_ctx_var.reset(token)

    assert not gate.pending


@pytest.mark.parametrize(
    ("request_path", "resource"),
    [("/mcp/docs", "litellm/mcp/docs"), ("/docs/mcp", "litellm/docs/mcp")],
)
def test_the_challenge_names_the_metadata_route_under_a_server_root_path(
    monkeypatch: pytest.MonkeyPatch, request_path: str, resource: str
) -> None:
    monkeypatch.setenv("SERVER_ROOT_PATH", "/litellm")

    challenge: Final = MCPUpstreamAuthError(401, None, "docs").to_http_exception(_GATEWAY, request_path)

    assert (challenge.headers or {})["www-authenticate"] == (
        f'Bearer resource_metadata="https://gateway.example/.well-known/oauth-protected-resource/{resource}"'
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_path", "addressed", "resource"),
    [
        pytest.param("/docs/mcp", "docs", "docs/mcp", id="per-server-path"),
        pytest.param("/Docs/mcp", "Docs", "Docs/mcp", id="other-case"),
        pytest.param("/docs_internal/mcp", "docs_internal", "docs_internal/mcp", id="name-not-alias"),
        pytest.param("/mcp/Docs", "Docs", "mcp/Docs", id="standard-path-other-case"),
        pytest.param("/mcp/a:b@c+d,e", "a:b@c+d,e", "mcp/a:b@c+d,e", id="path-legal-characters-stay-as-typed"),
        pytest.param("/mcp/a b%c", "a b%c", "mcp/a%20b%25c", id="path-illegal-characters-are-encoded"),
        pytest.param("/mcp/日本", "日本", "mcp/%E6%97%A5%E6%9C%AC", id="non-ascii-name"),
        pytest.param("/日本/mcp", "日本", "%E6%97%A5%E6%9C%AC/mcp", id="non-ascii-name-legacy-path"),
    ],
)
async def test_the_challenge_names_the_url_the_client_addressed(
    request_path: str, addressed: str, resource: str
) -> None:
    send: Final = AsyncMock()
    gate: Final = OAuthScopeResponse(send, _GATEWAY, request_path, reauthorize_as=addressed)
    aliased: Final = _server(MCPAuth.oauth2, name="docs_internal", oauth2_flow="authorization_code", alias="docs")
    token: Final = active_mcp_request_ctx_var.set(_request_context(gate, "tools/list"))
    try:
        started: Final = asyncio.create_task(gate({"type": "http.response.start", "status": 200, "headers": []}))
        await asyncio.sleep(0)
        catalog.challenge_rejected_credential(aliased, _UNAUTHORIZED, [aliased])
        await asyncio.wait_for(started, 1)
    finally:
        active_mcp_request_ctx_var.reset(token)

    start: Final = send.await_args_list[0].args[0]
    assert dict(start["headers"])[b"www-authenticate"].decode() == (
        f'Bearer resource_metadata="https://gateway.example/.well-known/oauth-protected-resource/{resource}"'
    )


def _server_with_profiles(profiles: Sequence[Mapping[str, object]]) -> MCPServer:
    parsed: Final = parse_auth_profiles("tickets", profiles)
    assert isinstance(parsed, tuple)
    return MCPServer(server_id="tickets", name="tickets", transport=MCPTransport.http, additional_auth=parsed)


def _profiled_server(*, token: str, second_token: str = "ops-token-1") -> MCPServer:
    return _server_with_profiles(
        [
            {"id": "build", "auth_type": "basic", "auth_value": token},
            {"id": "ops", "auth_type": "basic", "auth_value": second_token},
        ]
    )


def _bare_server(**fields: object) -> MCPServer:
    return MCPServer.model_validate(
        {"server_id": "tickets", "name": "tickets", "transport": MCPTransport.http, **fields}
    )


_OAUTH_PROFILE: Final = {
    "id": "ops",
    "auth_type": "oauth2",
    "oauth2_flow": "client_credentials",
    "client_id": "id-1",
    "client_secret": "secret-1",
    "token_url": "https://issuer.example/token",
}
_STATIC_PROFILE: Final = {"id": "build", "auth_type": "basic", "auth_value": "token-1"}
_CHANGED_SERVERS: Final[dict[str, Callable[[], MCPServer]]] = {
    "rotated secret": lambda: _profiled_server(token="token-2"),
    "rotated secret of the second profile": lambda: _profiled_server(token="token-1", second_token="ops-token-2"),
    "stored profiles became unreadable": lambda: _bare_server(auth_profiles_unreadable=True),
    "profiles removed": _bare_server,
    "rotated oauth client id": lambda: _server_with_profiles(
        [_STATIC_PROFILE, {**_OAUTH_PROFILE, "client_id": "id-2"}]
    ),
    "rotated oauth client secret": lambda: _server_with_profiles(
        [_STATIC_PROFILE, {**_OAUTH_PROFILE, "client_secret": "secret-2"}]
    ),
    "changed token url": lambda: _server_with_profiles(
        [_STATIC_PROFILE, {**_OAUTH_PROFILE, "token_url": "https://other.example/token"}]
    ),
    "changed scopes": lambda: _server_with_profiles([_STATIC_PROFILE, {**_OAUTH_PROFILE, "scopes": ["read"]}]),
    "a third profile": lambda: _server_with_profiles(
        [_STATIC_PROFILE, _OAUTH_PROFILE, {**_STATIC_PROFILE, "id": "extra"}]
    ),
}


@pytest.mark.parametrize("build_changed", _CHANGED_SERVERS.values(), ids=_CHANGED_SERVERS.keys())
def test_configuration_identity_changes_with_the_profiles_a_server_carries(
    build_changed: Callable[[], MCPServer],
) -> None:
    baseline: Final = _server_with_profiles([_STATIC_PROFILE, _OAUTH_PROFILE])
    assert catalog._configuration_identity(build_changed()) != catalog._configuration_identity(baseline)


def test_configuration_identity_of_unreadable_profiles_differs_from_a_server_without_profiles() -> None:
    unreadable: Final = catalog._configuration_identity(_bare_server(auth_profiles_unreadable=True))
    assert unreadable != catalog._configuration_identity(_bare_server())


def test_configuration_identity_never_holds_a_profile_secret() -> None:
    identity: Final = catalog._configuration_identity(_server_with_profiles([_STATIC_PROFILE, _OAUTH_PROFILE]))
    assert all(secret not in identity for secret in ("token-1", "id-1", "secret-1"))


@pytest.mark.parametrize("profiles", (None, ()), ids=("none", "empty"))
def test_configuration_identity_of_a_server_without_profiles_is_that_of_a_bare_server(
    profiles: tuple[object, ...] | None,
) -> None:
    identity: Final = catalog._configuration_identity(_bare_server(additional_auth=profiles))
    assert identity == catalog._configuration_identity(_bare_server())
    assert (
        json.loads(identity)
        .keys()
        .isdisjoint({"additional_auth", "additional_auth_secrets_digest", "auth_profiles_unreadable"})
    )


class _CountingGrantSource:
    def __init__(self) -> None:
        self.reads = 0

    async def __call__(self, caller: UserAPIKeyAuth | None) -> tuple[Mapping[str, str], ...]:
        self.reads += 1
        return ({"tickets": "bots"},)


@pytest.mark.asyncio
@pytest.mark.parametrize("nested", [False, True], ids=["one-operation", "operations-inside-an-operation"])
async def test_a_catalog_operation_reads_the_callers_grants_once_however_often_it_resolves_a_server(
    nested: bool,
) -> None:
    manager: Final = MCPServerManager()
    source: Final = _CountingGrantSource()
    server: Final = _profiled_server(token="token-1")
    caller: Final = UserAPIKeyAuth(api_key="hashed-key")

    @catalog.catalog_operation(lambda: manager)
    async def resolve_twice() -> None:
        await resolve_effective_server(server, caller, source)
        await resolve_effective_server(server, caller, source)

    @catalog.catalog_operation(lambda: manager)
    async def resolve_in_nested_operations() -> None:
        await resolve_twice()
        await resolve_twice()

    await (resolve_in_nested_operations() if nested else resolve_twice())

    assert source.reads == 1


def test_a_pagination_cursor_is_bound_to_the_profile_it_was_issued_under() -> None:
    server: Final = tickets_server()
    context: Final = OperationContext(_caller=None)

    scopes: Final = {
        catalog._caller_scope(context, [server.model_copy(update={"auth_profile_id": profile_id})])
        for profile_id in (None, "bots", "ops")
    }

    assert len(scopes) == 3


def test_a_pagination_cursor_issued_without_a_profile_stays_valid() -> None:
    server: Final = MCPServer(
        server_id="tickets",
        name="tickets",
        alias="tickets",
        transport=MCPTransport.http,
        url="https://tickets.example.com/mcp",
        auth_type=MCPAuth.bearer_token,
        authentication_token="default-credential",
        allow_all_keys=True,
    )
    caller: Final = UserAPIKeyAuth(api_key="hashed-key", user_id="alice", team_id="team-1")

    caller_token: Final = "caller"

    scope: Final = catalog._caller_scope(prepare_context(caller, mcp_auth_header=f"Bearer {caller_token}"), [server])

    assert scope == "e1a99b184ed8c6db96200ef19de63ef4378a13b1512830012c8992156862f3fb", (
        "a caller without a profile must keep the cursor scope issued before profiles existed"
    )


def _listing_items_and_outcome_status(
    kind: CatalogKind, result: AggregateToolListing | OptionalCatalogResult, server_key: str
) -> tuple[list[str], str | None]:
    if isinstance(result, AggregateToolListing):
        outcome: Final = result.outcomes.get(server_key)
        return [tool.name for tool in result.tools], outcome.tag if outcome is not None else None
    field: Final = {"prompts": "prompts", "resources": "resources", "templates": "resource_templates"}[kind]
    wire_outcomes: Final = (result.meta or {}).get(SERVER_OUTCOMES_META_KEY, {})
    entry: Final = wire_outcomes.get(server_key)
    return [item.name for item in getattr(result, field)], entry["status"] if isinstance(entry, dict) else None


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["tools", "prompts", "resources", "templates"])
async def test_aggregate_continuation_isolates_one_failing_server_across_pages(
    monkeypatch: pytest.MonkeyPatch, kind: CatalogKind
) -> None:
    from litellm.proxy.mcp_server.faults.list_outcomes import ServerOutcome, classify_list_exception

    servers, context, _ = rate_limit_catalog_setup(monkeypatch, frozenset())
    calls: Final[list[tuple[str, str | None]]] = []

    async def fetch_tools(server: MCPServer, **kwargs: object) -> tuple[ListToolsResult, ServerOutcome]:
        cursor: Final = PaginatedRequestParams.model_validate(kwargs["params"]).cursor
        calls.append((server.server_id, cursor))
        if server.server_id == "catalog-a":
            if cursor is None:
                return page("catalog-a-p1", "a2", revision="rev-a"), ServerListOk(tool_count=1)
            return ListToolsResult(tools=[]), classify_list_exception(TimeoutError("upstream secret"))
        next_c: Final = {"None": "b2", "b2": "b3", "b3": None}[str(cursor)]
        return page(f"catalog-b-{cursor or 'p1'}", next_c, revision="rev-b"), ServerListOk(tool_count=1)

    async def fetch_optional(
        _context: OperationContext,
        _request: ListPromptsRequest | ListResourcesRequest | ListResourceTemplatesRequest,
        server: MCPServer,
        _allowed: Sequence[MCPServer],
        cursor: str | None,
    ) -> OptionalCatalogResult:
        calls.append((server.server_id, cursor))
        if server.server_id == "catalog-a":
            if cursor is None:
                return optional_catalog_page(kind, "catalog-a-p1", "a2").model_copy(
                    update={"meta": {"revision": "rev-a"}}
                )
            raise TimeoutError("upstream secret")
        next_c: Final = {"None": "b2", "b2": "b3", "b3": None}[str(cursor)]
        return optional_catalog_page(kind, f"catalog-b-{cursor or 'p1'}", next_c).model_copy(
            update={"meta": {"revision": "rev-b"}}
        )

    if kind == "tools":
        monkeypatch.setattr(catalog, "get_filtered_server_tools", fetch_tools)
    else:
        monkeypatch.setattr(catalog, "fetch_optional_catalog_page", fetch_optional)

    page1: Final = await run_catalog_listing(kind, context, servers)
    assert page1.next_cursor is not None
    page2: Final = await run_catalog_listing(kind, context, servers, page1.next_cursor)
    items2, status2 = _listing_items_and_outcome_status(kind, page2, "catalog-a")
    assert items2 == [f"catalog-b-b2{'' if kind == 'tools' else '-item'}"]
    assert status2 == "timeout"
    assert page2.ttl_ms == 0
    assert page2.next_cursor is not None

    page3: Final = await run_catalog_listing(kind, context, servers, page2.next_cursor)
    items3, status3 = _listing_items_and_outcome_status(kind, page3, "catalog-a")
    assert items3 == [f"catalog-b-b3{'' if kind == 'tools' else '-item'}"]
    assert status3 == "timeout"
    assert page3.ttl_ms == 0
    assert page3.next_cursor is None
    assert calls == [
        ("catalog-a", None),
        ("catalog-b", None),
        ("catalog-a", "a2"),
        ("catalog-b", "b2"),
        ("catalog-b", "b3"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["tools", "prompts", "resources", "templates"])
async def test_aggregate_continuation_completes_when_peer_finished_on_page_one(
    monkeypatch: pytest.MonkeyPatch, kind: CatalogKind
) -> None:
    from litellm.proxy.mcp_server.faults.list_outcomes import ServerOutcome, classify_list_exception

    servers, context, _ = rate_limit_catalog_setup(monkeypatch, frozenset())
    calls: Final[list[tuple[str, str | None]]] = []

    async def fetch_tools(server: MCPServer, **kwargs: object) -> tuple[ListToolsResult, ServerOutcome]:
        cursor: Final = PaginatedRequestParams.model_validate(kwargs["params"]).cursor
        calls.append((server.server_id, cursor))
        if server.server_id == "catalog-a":
            if cursor is None:
                return page("catalog-a-p1", "a2"), ServerListOk(tool_count=1)
            return ListToolsResult(tools=[]), classify_list_exception(TimeoutError("upstream secret"))
        return page("catalog-b-p1", None), ServerListOk(tool_count=1)

    async def fetch_optional(
        _context: OperationContext,
        _request: ListPromptsRequest | ListResourcesRequest | ListResourceTemplatesRequest,
        server: MCPServer,
        _allowed: Sequence[MCPServer],
        cursor: str | None,
    ) -> OptionalCatalogResult:
        calls.append((server.server_id, cursor))
        if server.server_id == "catalog-a":
            if cursor is None:
                return optional_catalog_page(kind, "catalog-a-p1", "a2")
            raise TimeoutError("upstream secret")
        return optional_catalog_page(kind, "catalog-b-p1", None)

    if kind == "tools":
        monkeypatch.setattr(catalog, "get_filtered_server_tools", fetch_tools)
    else:
        monkeypatch.setattr(catalog, "fetch_optional_catalog_page", fetch_optional)

    page1: Final = await run_catalog_listing(kind, context, servers)
    assert page1.next_cursor is not None
    page2: Final = await run_catalog_listing(kind, context, servers, page1.next_cursor)
    items2, status2 = _listing_items_and_outcome_status(kind, page2, "catalog-a")
    assert items2 == []
    assert status2 == "timeout"
    assert page2.ttl_ms == 0
    assert page2.next_cursor is None
    assert calls == [("catalog-a", None), ("catalog-b", None), ("catalog-a", "a2")]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["tools", "prompts", "resources", "templates"])
@pytest.mark.parametrize("failure_pattern", ["both-on-continuation", "one-page1-one-page2"])
async def test_aggregate_continuation_rejects_when_every_server_fails(
    monkeypatch: pytest.MonkeyPatch, kind: CatalogKind, failure_pattern: str
) -> None:
    from litellm.proxy.mcp_server.faults.list_outcomes import ServerOutcome, classify_list_exception

    servers, context, _ = rate_limit_catalog_setup(monkeypatch, frozenset())

    async def fetch_tools(server: MCPServer, **kwargs: object) -> tuple[ListToolsResult, ServerOutcome]:
        cursor: Final = PaginatedRequestParams.model_validate(kwargs["params"]).cursor
        if cursor is None and not (failure_pattern == "one-page1-one-page2" and server.server_id == "catalog-a"):
            return page(f"{server.server_id}-p1", f"{server.server_id}-next"), ServerListOk(tool_count=1)
        return ListToolsResult(tools=[]), classify_list_exception(TimeoutError("upstream secret"))

    async def fetch_optional(
        _context: OperationContext,
        _request: ListPromptsRequest | ListResourcesRequest | ListResourceTemplatesRequest,
        server: MCPServer,
        _allowed: Sequence[MCPServer],
        cursor: str | None,
    ) -> OptionalCatalogResult:
        if cursor is None and not (failure_pattern == "one-page1-one-page2" and server.server_id == "catalog-a"):
            return optional_catalog_page(kind, f"{server.server_id}-p1", f"{server.server_id}-next")
        raise TimeoutError("upstream secret")

    if kind == "tools":
        monkeypatch.setattr(catalog, "get_filtered_server_tools", fetch_tools)
    else:
        monkeypatch.setattr(catalog, "fetch_optional_catalog_page", fetch_optional)

    page1: Final = await run_catalog_listing(kind, context, servers)
    assert page1.next_cursor is not None
    with pytest.raises(MCPError, match="Upstream continuation failed; start a fresh listing") as denied:
        await run_catalog_listing(kind, context, servers, page1.next_cursor)
    assert "upstream secret" not in str(denied.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["tools", "prompts", "resources", "templates"])
async def test_aggregate_continuation_isolates_failure_when_peers_share_prefix(
    monkeypatch: pytest.MonkeyPatch, kind: CatalogKind
) -> None:
    from litellm.proxy.mcp_server import operations
    from litellm.proxy.mcp_server.faults.list_outcomes import ServerOutcome, classify_list_exception

    servers, context, _ = rate_limit_catalog_setup(monkeypatch, frozenset())
    shared_servers: Final = [
        servers[0].model_copy(update={"alias": "shared"}),
        servers[1].model_copy(update={"alias": "shared"}),
    ]
    monkeypatch.setattr(
        operations.global_mcp_server_manager,
        "registry",
        {server.server_id: server for server in shared_servers},
    )

    async def fetch_tools(server: MCPServer, **kwargs: object) -> tuple[ListToolsResult, ServerOutcome]:
        cursor: Final = PaginatedRequestParams.model_validate(kwargs["params"]).cursor
        if server.server_id == "catalog-a":
            return ListToolsResult(tools=[]), classify_list_exception(TimeoutError("upstream secret"))
        if cursor is None:
            return page("b1", "b2"), ServerListOk(tool_count=1)
        return page("b2"), ServerListOk(tool_count=1)

    async def fetch_optional(
        _context: OperationContext,
        _request: ListPromptsRequest | ListResourcesRequest | ListResourceTemplatesRequest,
        server: MCPServer,
        _allowed: Sequence[MCPServer],
        cursor: str | None,
    ) -> OptionalCatalogResult:
        if server.server_id == "catalog-a":
            raise TimeoutError("upstream secret")
        if cursor is None:
            return optional_catalog_page(kind, "b1", "b2")
        return optional_catalog_page(kind, "b2")

    if kind == "tools":
        monkeypatch.setattr(catalog, "get_filtered_server_tools", fetch_tools)
    else:
        monkeypatch.setattr(catalog, "fetch_optional_catalog_page", fetch_optional)

    suffix: Final = "" if kind == "tools" else "-item"
    page1: Final = await run_catalog_listing(kind, context, shared_servers)
    items1, _ = _listing_items_and_outcome_status(kind, page1, "shared")
    assert items1 == [f"b1{suffix}"]
    assert page1.next_cursor is not None

    page2: Final = await run_catalog_listing(kind, context, shared_servers, page1.next_cursor)
    items2, _ = _listing_items_and_outcome_status(kind, page2, "shared")
    assert items2 == [f"b2{suffix}"]
    assert page2.next_cursor is None


def test_retention_owner_scope_ignores_caller_controlled_mcp_headers() -> None:
    server: Final = MCPServer(
        server_id="tickets",
        name="tickets",
        alias="tickets",
        transport=MCPTransport.http,
        url="https://tickets.example.com/mcp",
        auth_type=MCPAuth.none,
        allow_all_keys=True,
    )
    caller_a: Final = UserAPIKeyAuth(api_key="hashed-key-a", user_id="alice", team_id="team-1", end_user_id="eu-1")
    caller_a_spoofed_end_user: Final = UserAPIKeyAuth(
        api_key="hashed-key-a", user_id="alice", team_id="team-1", end_user_id="eu-2"
    )
    caller_b: Final = UserAPIKeyAuth(api_key="hashed-key-b", user_id="bob", team_id="team-1")

    ctx_one: Final = prepare_context(caller_a, raw_headers={"x-mcp-unused-tag": "value-1"})
    ctx_two: Final = prepare_context(caller_a_spoofed_end_user, raw_headers={"x-mcp-unused-tag": "value-2"})
    ctx_other: Final = prepare_context(caller_b, raw_headers={"x-mcp-unused-tag": "value-1"})

    assert catalog._caller_scope(ctx_one, [server]) != catalog._caller_scope(ctx_two, [server])
    assert catalog._retention_owner_scope(ctx_one) == catalog._retention_owner_scope(ctx_two)
    assert catalog._retention_owner_scope(ctx_one) != catalog._retention_owner_scope(ctx_other)

    anon_eu_1: Final = prepare_context(UserAPIKeyAuth(end_user_id="eu-1"))
    anon_eu_2: Final = prepare_context(UserAPIKeyAuth(end_user_id="eu-2"))
    assert catalog._retention_owner_scope(anon_eu_1) == catalog._retention_owner_scope(anon_eu_2)

    empty_caller: Final = UserAPIKeyAuth()
    delegated_a_1: Final = prepare_context(
        empty_caller,
        mcp_auth_header=" ".join(("Bearer", "ignored-fallback-1")),
        raw_headers={"x-mcp-unused-tag": "value-1"},
    )
    delegated_a_2: Final = prepare_context(
        empty_caller,
        mcp_auth_header=" ".join(("Bearer", "ignored-fallback-2")),
        raw_headers={"x-mcp-unused-tag": "value-2"},
    )
    per_server_a: Final = {"Authorization": " ".join(("Bearer", "per-server-a"))}
    per_server_b: Final = {"Authorization": " ".join(("Bearer", "per-server-b"))}
    assert catalog._retention_owner_scope(
        delegated_a_1,
        server_auth_header=per_server_a,
        extra_headers={"Authorization": " ".join(("Bearer", "ignored-oauth-1"))},
    ) == catalog._retention_owner_scope(
        delegated_a_2,
        server_auth_header=per_server_a,
        extra_headers={"Authorization": " ".join(("Bearer", "ignored-oauth-2"))},
    )
    assert catalog._retention_owner_scope(
        delegated_a_1,
        server_auth_header=per_server_a,
    ) != catalog._retention_owner_scope(
        delegated_a_1,
        server_auth_header=per_server_b,
    )
    assert catalog._retention_owner_scope(
        delegated_a_1,
        extra_headers={
            "Authorization": " ".join(("Bearer", "delegated-user-a")),
            "x-trace-id": "trace-1",
        },
    ) == catalog._retention_owner_scope(
        delegated_a_2,
        extra_headers={
            "Authorization": " ".join(("Bearer", "delegated-user-a")),
            "x-trace-id": "trace-2",
        },
    )
    assert catalog._retention_owner_scope(
        delegated_a_1,
        extra_headers={"Authorization": " ".join(("Bearer", "delegated-user-a"))},
    ) != catalog._retention_owner_scope(
        delegated_a_1,
        extra_headers={"Authorization": " ".join(("Bearer", "delegated-user-b"))},
    )


def test_retention_owner_scope_uses_verified_jwt_customer_claim_for_keyless_jwt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm.proxy.proxy_server as proxy_server_module
    from litellm.proxy._types import JWTIssuerConfig, LiteLLM_JWTAuth, LitellmUserRoles

    jwt_settings: Final = LiteLLM_JWTAuth(end_user_id_jwt_field="tenant.customer_id")
    monkeypatch.setattr(proxy_server_module, "litellm_jwtauth", jwt_settings)

    jwt_cust_1: Final = prepare_context(
        UserAPIKeyAuth(
            api_key=None,
            user_id=None,
            team_id="team-shared",
            org_id="org-1",
            user_role=LitellmUserRoles.INTERNAL_USER,
            end_user_id="spoofed-header-a",
            jwt_claims={"tenant": {"customer_id": "cust-1"}, "sub": "sub-1"},
        )
    )
    jwt_cust_1_other_header: Final = prepare_context(
        UserAPIKeyAuth(
            api_key=None,
            user_id=None,
            team_id="team-shared",
            org_id="org-1",
            user_role=LitellmUserRoles.INTERNAL_USER,
            end_user_id="spoofed-header-b",
            jwt_claims={"tenant": {"customer_id": "cust-1"}, "sub": "sub-1"},
        )
    )
    jwt_cust_2: Final = prepare_context(
        UserAPIKeyAuth(
            api_key=None,
            user_id=None,
            team_id="team-shared",
            org_id="org-1",
            user_role=LitellmUserRoles.INTERNAL_USER,
            end_user_id="spoofed-header-a",
            jwt_claims={"tenant": {"customer_id": "cust-2"}, "sub": "sub-2"},
        )
    )
    assert catalog._retention_owner_scope(jwt_cust_1) == catalog._retention_owner_scope(jwt_cust_1_other_header)
    assert catalog._retention_owner_scope(jwt_cust_1) != catalog._retention_owner_scope(jwt_cust_2)

    monkeypatch.setattr(
        proxy_server_module,
        "litellm_jwtauth",
        LiteLLM_JWTAuth(
            end_user_id_jwt_field=r"metadata.org\.example.customer_id",
            issuers=[
                JWTIssuerConfig(
                    issuer="https://idp-override",
                    disable_audience_validation=True,
                    end_user_id_jwt_field="issuer_customer",
                )
            ],
        ),
    )
    escaped_a: Final = prepare_context(
        UserAPIKeyAuth(
            api_key=None,
            user_id=None,
            team_id="team-shared",
            jwt_claims={"org.example": {"customer_id": "cust-a"}, "sub": "shared-sub"},
        )
    )
    escaped_b: Final = prepare_context(
        UserAPIKeyAuth(
            api_key=None,
            user_id=None,
            team_id="team-shared",
            jwt_claims={"org.example": {"customer_id": "cust-b"}, "sub": "shared-sub"},
        )
    )
    # A portable listing has the same scope hash as the pre-upgrade worker.
    legacy_context: Final = prepare_context(UserAPIKeyAuth(api_key=None, user_id=None, team_id="team-shared"))
    assert catalog._caller_scope(escaped_a, ()) == catalog._caller_scope(legacy_context, ())
    assert catalog._caller_scope(escaped_a, (), session_bound=True) != catalog._caller_scope(
        escaped_b, (), session_bound=True
    )
    assert catalog._retention_owner_scope(escaped_a) != catalog._retention_owner_scope(escaped_b)

    issuer_cust_a: Final = prepare_context(
        UserAPIKeyAuth(
            api_key=None,
            user_id=None,
            team_id="team-shared",
            jwt_claims={"iss": "https://idp-override", "sub": "shared-sub", "issuer_customer": "ic-a"},
        )
    )
    issuer_cust_b: Final = prepare_context(
        UserAPIKeyAuth(
            api_key=None,
            user_id=None,
            team_id="team-shared",
            jwt_claims={"iss": "https://idp-override", "sub": "shared-sub", "issuer_customer": "ic-b"},
        )
    )
    assert catalog._caller_scope(issuer_cust_a, (), session_bound=True) != catalog._caller_scope(
        issuer_cust_b, (), session_bound=True
    )
    assert catalog._retention_owner_scope(issuer_cust_a) != catalog._retention_owner_scope(issuer_cust_b)

    monkeypatch.setattr(proxy_server_module, "litellm_jwtauth", LiteLLM_JWTAuth(end_user_id_jwt_field=None))
    numeric_sub_1: Final = prepare_context(
        UserAPIKeyAuth(api_key=None, user_id=None, team_id="team-shared", jwt_claims={"sub": 101})
    )
    numeric_sub_2: Final = prepare_context(
        UserAPIKeyAuth(api_key=None, user_id=None, team_id="team-shared", jwt_claims={"sub": 202})
    )
    assert catalog._caller_scope(numeric_sub_1, (), session_bound=True) != catalog._caller_scope(
        numeric_sub_2, (), session_bound=True
    )

    iss_only_a: Final = prepare_context(
        UserAPIKeyAuth(api_key=None, user_id=None, team_id="team-shared", jwt_claims={"iss": "https://idp-a"})
    )
    iss_only_b: Final = prepare_context(
        UserAPIKeyAuth(api_key=None, user_id=None, team_id="team-shared", jwt_claims={"iss": "https://idp-b"})
    )
    assert catalog._caller_scope(iss_only_a, (), session_bound=True) != catalog._caller_scope(
        iss_only_b, (), session_bound=True
    )
    assert catalog._retention_owner_scope(iss_only_a) != catalog._retention_owner_scope(iss_only_b)

    from types import MappingProxyType

    anon_ctx: Final = prepare_context(None)
    assert catalog._retention_owner_scope(
        anon_ctx,
        server_auth_header=MappingProxyType({"X-Delegated-Header": "stub-value"}),
    ) == catalog._retention_owner_scope(
        anon_ctx,
        server_auth_header={"x-delegated-header": "stub-value"},
    )
    jwt_sub_1: Final = prepare_context(
        UserAPIKeyAuth(api_key=None, user_id=None, team_id="team-shared", jwt_claims={"sub": "sub-a"})
    )
    jwt_sub_2: Final = prepare_context(
        UserAPIKeyAuth(api_key=None, user_id=None, team_id="team-shared", jwt_claims={"sub": "sub-b"})
    )
    assert catalog._retention_owner_scope(jwt_sub_1) != catalog._retention_owner_scope(jwt_sub_2)

    mapped_user_1: Final = prepare_context(
        UserAPIKeyAuth(
            api_key=None,
            user_id="alice",
            team_id="team-shared",
            jwt_claims={"sub": "sub-a"},
        )
    )
    mapped_user_2: Final = prepare_context(
        UserAPIKeyAuth(
            api_key=None,
            user_id="alice",
            team_id="team-shared",
            jwt_claims={"sub": "sub-b"},
        )
    )
    assert catalog._retention_owner_scope(mapped_user_1) == catalog._retention_owner_scope(mapped_user_2)

    x_key_sub_a: Final = prepare_context(
        UserAPIKeyAuth(
            api_key=None, user_id=None, team_id="team-shared", jwt_claims={"iss": "https://idp-a", "sub": "sub-a"}
        ),
        raw_headers={"x-litellm-api-key": "fake-jwt-a"},
    )
    x_key_sub_b: Final = prepare_context(
        UserAPIKeyAuth(
            api_key=None, user_id=None, team_id="team-shared", jwt_claims={"iss": "https://idp-a", "sub": "sub-b"}
        ),
        raw_headers={"x-litellm-api-key": "fake-jwt-b"},
    )
    x_key_other_iss: Final = prepare_context(
        UserAPIKeyAuth(
            api_key=None, user_id=None, team_id="team-shared", jwt_claims={"iss": "https://idp-b", "sub": "sub-a"}
        ),
        raw_headers={"x-litellm-api-key": "fake-jwt-c"},
    )
    assert catalog._caller_scope(x_key_sub_a, (), session_bound=True) != catalog._caller_scope(
        x_key_sub_b, (), session_bound=True
    )
    assert catalog._caller_scope(x_key_sub_a, (), session_bound=True) != catalog._caller_scope(
        x_key_other_iss, (), session_bound=True
    )


@pytest.mark.asyncio
async def test_first_catalog_page_isolates_single_server_session_limit_and_raises_when_all_hit_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    import json

    import httpx2

    from litellm.mcp_client import client as mcp_client_module
    from litellm.mcp_client.client import MCPToolListingSessionLimitError
    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server import mcp_server_manager, operations
    from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager

    monkeypatch.setenv("LITELLM_SALT_KEY", "catalog-session-limit-test-key")
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", None)
    full_tracker: Final = mcp_client_module._ToolListingSessionTracker(
        asyncio.get_running_loop(), max_per_owner=0, max_total=0
    )
    monkeypatch.setattr(mcp_client_module, "listing_session_tracker", lambda: full_tracker)

    def upstream(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            return httpx2.Response(204)
        message: Final = json.loads(request.content)
        if message["method"] == "notifications/initialized":
            return httpx2.Response(202)
        if message["method"] == "initialize":
            headers: Final = {"mcp-session-id": "sess-a"} if request.url.path == "/a" else {}
            return httpx2.Response(
                200,
                headers=headers,
                json={
                    "jsonrpc": "2.0",
                    "id": message["id"],
                    "result": {
                        "protocolVersion": message["params"]["protocolVersion"],
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "upstream", "version": "1"},
                    },
                },
            )
        assert message["method"] == "tools/list"
        if request.url.path == "/a":
            return httpx2.Response(
                200,
                headers={"mcp-session-id": "sess-a"},
                json={
                    "jsonrpc": "2.0",
                    "id": message["id"],
                    "result": {
                        "tools": [{"name": "catalog-a-item", "inputSchema": {"type": "object"}}],
                        "nextCursor": "page-2",
                    },
                },
            )
        return httpx2.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": message["id"],
                "result": {
                    "tools": [{"name": "item", "inputSchema": {"type": "object"}}],
                },
            },
        )

    manager: Final = MCPServerManager(upstream_transport=httpx2.MockTransport(upstream))
    monkeypatch.setattr(operations, "global_mcp_server_manager", manager)
    monkeypatch.setattr(mcp_server_manager, "global_mcp_server_manager", manager)
    servers: Final = (
        MCPServer(server_id="catalog-a", name="catalog-a", url="https://tools.test/a", transport=MCPTransport.http),
        MCPServer(server_id="catalog-b", name="catalog-b", url="https://tools.test/b", transport=MCPTransport.http),
    )
    for server in servers:
        manager.registry[server.server_id] = server
    caller: Final = UserAPIKeyAuth(api_key="catalog-session-limit-key", user_id="catalog-session-limit-user")
    context: Final = operations.prepare_context(
        user_api_key_auth=caller,
        mcp_servers=[server.server_id for server in servers],
    )

    portable: Final = await catalog.aggregate_gateway_tools(context, PaginatedRequestParams(), servers, {})
    assert [tool.name for tool in portable.tools] == ["catalog-a-catalog-a-item", "catalog-b-item"]
    assert portable.next_cursor is not None
    monkeypatch.setenv("LITELLM_MCP_SESSION_BOUND_LISTING_SERVERS", "catalog-a")
    aggregate: Final = await catalog.aggregate_gateway_tools(context, PaginatedRequestParams(), servers, {})
    assert [tool.name for tool in aggregate.tools] == ["catalog-b-item"]
    assert aggregate.outcomes["catalog-a"].tag != "ok"

    with pytest.raises(MCPToolListingSessionLimitError):
        await catalog.aggregate_gateway_tools(context, PaginatedRequestParams(), [servers[0]], {})


@pytest.mark.asyncio
async def test_redis_listing_session_lease_coordinator_preserves_overlapping_active_hold_and_releases_after_idle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now: Final[list[float]] = [1000.0]
    monkeypatch.setattr(catalog.time, "time", lambda: now[0])

    class _FakeZSetRedisClient:
        def __init__(self) -> None:
            self.zsets: dict[str, dict[str, float]] = {}
            self.ttls: dict[str, int] = {}

        async def zremrangebyscore(self, name: str, _min: float | str, max_score: float | str) -> int:
            bucket: Final = self.zsets.get(name, {})
            cutoff: Final = float(max_score)
            expired: Final = [member for member, score in bucket.items() if float(_min) <= score <= cutoff]
            for member in expired:
                bucket.pop(member, None)
            return len(expired)

        async def zrevrange(
            self,
            name: str,
            start: int,
            end: int,
            *,
            withscores: bool = False,
        ) -> list[tuple[bytes, float]]:
            items: Final = sorted(self.zsets.get(name, {}).items(), key=lambda pair: pair[1], reverse=True)
            sliced: Final = items[start : end + 1]
            return [(member.encode(), score) for member, score in sliced] if withscores else []

        async def eval(self, script: str, numkeys: int, *keys_and_args: str) -> int:
            assert numkeys == 1
            key: Final = keys_and_args[0]
            cutoff: Final = float(keys_and_args[1])
            bucket: Final = self.zsets.setdefault(key, {})
            if script == catalog._HOLD_ACTIVE_LUA:
                await self.zremrangebyscore(key, 0, cutoff)
                if not any(member.startswith("active:") for member in bucket):
                    await self.zremrangebyscore(key, "-inf", 0)
                    if "idle" in bucket:
                        bucket["prior"] = bucket.pop("idle")
                bucket[keys_and_args[3]] = float(keys_and_args[2])
            else:
                if script == catalog._RELEASE_ACTIVE_LUA:
                    bucket.pop("prior", None)
                    bucket.pop(keys_and_args[5], None)
                    if float(keys_and_args[2]) > 0:
                        bucket[keys_and_args[4]] = -float(keys_and_args[3])
                elif script == catalog._SHORTEN_IDLE_LUA:
                    if keys_and_args[3] not in bucket:
                        return 0
                    bucket[keys_and_args[3]] = max(bucket[keys_and_args[3]], -float(keys_and_args[2]))
                else:
                    raise AssertionError(f"Unexpected Lua script: {script}")
                await self.zremrangebyscore(key, -cutoff, cutoff)
                bucket.pop("idle", None)
                latest: Final = -min(bucket.values(), default=0.0)
                if latest > cutoff:
                    bucket["idle"] = latest
            top: Final = await self.zrevrange(key, 0, 0, withscores=True)
            if not top or top[0][1] - cutoff <= 0:
                self.zsets.pop(key, None)
                self.ttls.pop(key, None)
                return 0
            self.ttls[key] = max(1, int(top[0][1] - cutoff) + 6)
            return 1

        async def set(self, name: str, value: str, *, ex: int) -> bool:
            self.ttls[name] = ex
            self.zsets[name] = {value: float(ex)}
            return True

    fake_client: Final = _FakeZSetRedisClient()

    class _FakeRedisCache:
        def init_async_client(self) -> _FakeZSetRedisClient:
            return fake_client

        def check_and_fix_namespace(self, key: str) -> str:
            return f"gateway:{key}"

        async def async_batch_get_counts(self, key_list: list[str]) -> tuple[int | None, ...]:
            return tuple(1 if self.check_and_fix_namespace(key) in fake_client.zsets else None for key in key_list)

    coordinator: Final = catalog._RedisToolListingSessionLeaseCoordinator(_FakeRedisCache())
    url: Final = "https://example.com/mcp"
    sid: Final = "overlap-session"
    key: Final = coordinator._key(url, sid)
    assert key.startswith("gateway:mcp:listing_session_lease:")

    await coordinator.hold_active(url, sid, "retry-1", 65.0)
    now[0] += 1.0
    await coordinator.hold_active(url, sid, "retry-2", 65.0)

    now[0] += 1.0
    await coordinator.release_active(url, sid, "retry-2", 2.0)
    now[0] += 2.5
    assert await coordinator.remaining_hold_seconds(url, sid) == pytest.approx(60.5)
    assert fake_client.ttls[key] >= 65

    now[0] += 1.0
    await coordinator.release_active(url, sid, "retry-1", 2.0)
    assert await coordinator.remaining_hold_seconds(url, sid) == pytest.approx(2.0)
    now[0] += 2.1
    assert await coordinator.remaining_hold_seconds(url, sid) == 0.0

    await coordinator.hold_active(url, sid, "original", 65.0)
    await coordinator.hold_active(url, sid, "retry", 65.0)
    await coordinator.release_active(url, sid, "retry", 600.0)
    await coordinator.release_active(url, sid, "original", 600.0)
    await coordinator.shorten_idle(url, sid, "original", 30.0)
    assert await coordinator.remaining_hold_seconds(url, sid) == pytest.approx(600.0)
    await coordinator.shorten_idle(url, sid, "retry", 30.0)
    assert await coordinator.remaining_hold_seconds(url, sid) == pytest.approx(30.0)

    await coordinator.hold_active(url, sid, "page-1", 65.0)
    await coordinator.release_active(url, sid, "page-1", 600.0)
    assert await coordinator.remaining_hold_seconds(url, sid) == pytest.approx(600.0)
    await coordinator.hold_active(url, sid, "page-final", 65.0)
    await coordinator.release_active(url, sid, "page-final", 5.0)
    assert await coordinator.remaining_hold_seconds(url, sid) == pytest.approx(5.0)
    await coordinator.hold_active(url, sid, "page-close", 65.0)
    await coordinator.release_active(url, sid, "page-close", 0.0)
    assert await coordinator.remaining_hold_seconds(url, sid) == 0.0

    await coordinator.release_active(url, sid, "abandoned", 600.0)
    await coordinator.shorten_idle(url, sid, "abandoned", 30.0)
    assert await coordinator.remaining_hold_seconds(url, sid) == pytest.approx(30.0)
    await coordinator.release_active(url, sid, "renewed", 600.0)
    await coordinator.shorten_idle(url, sid, "abandoned", 0.0)
    assert await coordinator.remaining_hold_seconds(url, sid) == pytest.approx(600.0)
    await coordinator.shorten_idle(url, sid, "renewed", 0.0)
    assert await coordinator.remaining_hold_seconds(url, sid) == 0.0

    assert await coordinator.filter_closed(()) == frozenset()
    await coordinator.mark_closed(url, sid, 0.0)
    assert await coordinator.filter_closed(((url, sid), (url, "other-session"))) == frozenset()
    await coordinator.mark_closed(url, sid, 30.0)
    assert await coordinator.filter_closed(((url, sid), (url, "other-session"))) == frozenset({(url, sid)})

    import litellm.proxy.proxy_server as proxy_server_module

    monkeypatch.setattr(proxy_server_module, "redis_usage_cache", None)
    assert catalog._runtime_listing_session_lease_coordinator() is None
    monkeypatch.setattr(proxy_server_module, "redis_usage_cache", _FakeRedisCache())
    assert isinstance(
        catalog._runtime_listing_session_lease_coordinator(),
        catalog._RedisToolListingSessionLeaseCoordinator,
    )


@pytest.mark.asyncio
async def test_partial_continuation_failure_releases_abandoned_upstream_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", "shared-test-key")
    monkeypatch.setattr(catalog, "_runtime_listing_session_lease_coordinator", lambda: None)
    released: list[tuple[str, float]] = []

    async def session_fetch(
        server_id: str, cursor: str | None, listing_session: catalog.ToolListingSession
    ) -> ListToolsResult:
        if cursor is None:
            listing_session.session_id = f"sid-{server_id}"
            listing_session.protocol_version = "2025-03-26"
            return page(f"{server_id}-p1", f"{server_id}-c2")
        listing_session.set_release_retained(
            lambda delay, sid=listing_session.session_id or "": released.append((sid, delay))
        )
        if server_id == "srv-a":
            return ListToolsResult(
                tools=[],
                meta={
                    SERVER_OUTCOMES_META_KEY: {
                        "srv-a": {"tag": "timeout"},
                    }
                },
            )
        return page(f"{server_id}-p2", None)

    async def unused_fetch(server_id: str, cursor: str | None) -> ListToolsResult:
        return page(server_id, cursor)

    _, first_cursor, _ = await catalog.paginate_catalog(
        method="tools/list",
        cursor=None,
        caller_scope="caller-scope",
        snapshot="snap-1",
        server_ids=("srv-a", "srv-b"),
        fetch=unused_fetch,
        session_fetch=session_fetch,
        now=100,
    )
    assert first_cursor is not None
    second_pages, _, _ = await catalog.paginate_catalog(
        method="tools/list",
        cursor=first_cursor,
        caller_scope="caller-scope",
        snapshot="snap-1",
        server_ids=("srv-a", "srv-b"),
        fetch=unused_fetch,
        session_fetch=session_fetch,
        now=101,
    )
    assert [tool.name for page_result in second_pages for tool in page_result.tools] == ["srv-b-p2"]
    assert released == [("sid-srv-a", catalog.ToolListingSession().final_page_retry_window_seconds)]

    released.clear()
    await catalog.paginate_catalog(
        method="tools/list",
        cursor=first_cursor,
        caller_scope="caller-scope",
        snapshot="snap-1",
        server_ids=("srv-a", "srv-b"),
        fetch=unused_fetch,
        session_fetch=session_fetch,
        now=100 + int(catalog.ToolListingSession().ttl_seconds) - 2,
    )
    assert len(released) == 1 and released[0][0] == "sid-srv-a" and 0.0 <= released[0][1] <= 2.0

    released.clear()
    _, single_cursor, _ = await catalog.paginate_catalog(
        method="tools/list",
        cursor=None,
        caller_scope="caller-scope",
        snapshot="snap-1",
        server_ids=("srv-a",),
        fetch=unused_fetch,
        session_fetch=session_fetch,
        now=100,
    )
    assert single_cursor is not None
    with pytest.raises(MCPError, match="Upstream continuation failed; start a fresh listing"):
        await catalog.paginate_catalog(
            method="tools/list",
            cursor=single_cursor,
            caller_scope="caller-scope",
            snapshot="snap-1",
            server_ids=("srv-a",),
            fetch=unused_fetch,
            session_fetch=session_fetch,
            now=101,
        )
    assert released == [("sid-srv-a", catalog.ToolListingSession().final_page_retry_window_seconds)]

    released.clear()

    async def repeated_cursor_fetch(
        server_id: str, upstream_cursor: str | None, listing_session: catalog.ToolListingSession
    ) -> ListToolsResult:
        listing_session.session_id = f"sid-{server_id}"
        listing_session.set_release_retained(lambda delay, sid=f"sid-{server_id}": released.append((sid, delay)))
        return ListToolsResult(tools=[], nextCursor="same-cursor")

    _, repeat_cursor, _ = await catalog.paginate_catalog(
        method="tools/list",
        cursor=None,
        caller_scope="caller-scope",
        snapshot="snap-1",
        server_ids=("srv-a",),
        fetch=unused_fetch,
        session_fetch=repeated_cursor_fetch,
        now=100,
    )
    assert repeat_cursor is not None
    with pytest.raises(MCPError, match="Upstream repeated a pagination cursor; start a fresh listing"):
        await catalog.paginate_catalog(
            method="tools/list",
            cursor=repeat_cursor,
            caller_scope="caller-scope",
            snapshot="snap-1",
            server_ids=("srv-a",),
            fetch=unused_fetch,
            session_fetch=repeated_cursor_fetch,
            now=101,
        )
    assert released == [("sid-srv-a", catalog.ToolListingSession().final_page_retry_window_seconds)]

    released.clear()

    async def first_page_partial_boom(
        server_id: str, upstream_cursor: str | None, listing_session: catalog.ToolListingSession
    ) -> ListToolsResult:
        if server_id == "srv-b":
            raise MCPError(code=-32602, message="rate limited")
        listing_session.session_id = f"sid-{server_id}"
        listing_session.set_release_retained(lambda delay, sid=f"sid-{server_id}": released.append((sid, delay)))
        return ListToolsResult(tools=[], nextCursor="p2")

    with pytest.raises(MCPError, match="rate limited"):
        await catalog.paginate_catalog(
            method="tools/list",
            cursor=None,
            caller_scope="caller-scope",
            snapshot="snap-1",
            server_ids=("srv-a", "srv-b"),
            fetch=unused_fetch,
            session_fetch=first_page_partial_boom,
            now=100,
        )
    assert released == [("sid-srv-a", 0.0)]

    released.clear()
    monkeypatch.delenv("LITELLM_SALT_KEY", raising=False)
    monkeypatch.delenv("LITELLM_MASTER_KEY", raising=False)

    async def unsealable_cursor_fetch(
        server_id: str, upstream_cursor: str | None, listing_session: catalog.ToolListingSession
    ) -> ListToolsResult:
        listing_session.session_id = f"sid-{server_id}"
        listing_session.set_release_retained(lambda delay, sid=f"sid-{server_id}": released.append((sid, delay)))
        return ListToolsResult(tools=[], nextCursor="next-page")

    with pytest.raises(MCPError):
        await catalog.paginate_catalog(
            method="tools/list",
            cursor=None,
            caller_scope="caller-scope",
            snapshot="snap-1",
            server_ids=("srv-a",),
            fetch=unused_fetch,
            session_fetch=unsealable_cursor_fetch,
            now=100,
        )
    assert released == [("sid-srv-a", 0.0)]


@pytest.mark.asyncio
@pytest.mark.parametrize("initially_bound", [False, True])
async def test_keyless_jwt_listing_survives_a_retention_policy_change(
    monkeypatch: pytest.MonkeyPatch, initially_bound: bool
) -> None:
    import json

    import httpx2

    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server import mcp_server_manager, operations

    def upstream(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            return httpx2.Response(204)
        message: Final = json.loads(request.content)
        if message["method"] == "notifications/initialized":
            return httpx2.Response(202)
        if message["method"] == "initialize":
            return httpx2.Response(
                200,
                headers={"mcp-session-id": "test-session"},
                json={
                    "jsonrpc": "2.0",
                    "id": message["id"],
                    "result": {
                        "protocolVersion": message["params"]["protocolVersion"],
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "test", "version": "1"},
                    },
                },
            )
        continuation: Final = (message.get("params") or {}).get("cursor") == "next"
        result: Final = page("last") if continuation else page("first", "next")
        return httpx2.Response(
            200,
            json={"jsonrpc": "2.0", "id": message["id"], "result": result.model_dump(by_alias=True, exclude_none=True)},
        )

    monkeypatch.setenv("LITELLM_SALT_KEY", "shared-test-key")
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", None)
    manager: Final = mcp_server_manager.MCPServerManager(upstream_transport=httpx2.MockTransport(upstream))
    monkeypatch.setattr(operations, "global_mcp_server_manager", manager)
    monkeypatch.setattr(mcp_server_manager, "global_mcp_server_manager", manager)
    server: Final = MCPServer(server_id="peer", name="peer", url="https://tools.test/mcp", transport=MCPTransport.http)
    manager.registry[server.server_id] = server
    context: Final = prepare_context(UserAPIKeyAuth(api_key=None, user_id=None, jwt_claims={"sub": "test-user"}))
    setting: Final = "LITELLM_MCP_SESSION_BOUND_LISTING_SERVERS"
    monkeypatch.setenv(setting, "peer" if initially_bound else "")
    first: Final = await catalog.aggregate_gateway_tools(context, PaginatedRequestParams(), [server], {})
    assert first.next_cursor
    monkeypatch.setenv(setting, "" if initially_bound else "peer")
    params: Final = PaginatedRequestParams(cursor=first.next_cursor)
    if initially_bound:
        other: Final = prepare_context(UserAPIKeyAuth(api_key=None, user_id=None, jwt_claims={"sub": "other-user"}))
        with pytest.raises(MCPError, match="Pagination scope"):
            await catalog.aggregate_gateway_tools(other, params, [server], {})
    last: Final = await catalog.aggregate_gateway_tools(context, params, [server], {})
    assert [tool.name for tool in last.tools] == ["peer-last"]
    assert last.next_cursor is None


@pytest.mark.asyncio
async def test_rolling_upgrade_finishes_portable_walks_without_adding_session_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.mcp_client.client import ToolListingSession
    from litellm.proxy.mcp_server.outbound_credentials.result import Ok
    from litellm.proxy.mcp_server.state_tokens import open_state

    monkeypatch.setenv("LITELLM_SALT_KEY", "shared-test-key")

    async def portable(server: str, cursor: str | None) -> ListToolsResult:
        return page("portable", "more" if cursor is None else None)

    async def bound(server: str, cursor: str | None, session: ToolListingSession) -> ListToolsResult:
        if cursor is None:
            session.session_id = "test-session"
            return page("bound", "more")
        assert session.session_id == "test-session"
        return page("finished")

    async def read(cursor: str | None, *, upgraded: bool = True) -> ListToolsResult:
        return await catalog.list_tools_page(
            cursor=cursor,
            caller_scope="caller",
            snapshot="snapshot",
            server_ids=("one",),
            fetch=portable,
            session_fetch=bound if upgraded else None,
            now=100,
        )

    first: Final = await read(None)
    assert first.next_cursor is not None
    finished: Final = await read(first.next_cursor)
    assert [tool.name for tool in finished.tools] == ["finished"]
    fresh: Final = await read(None, upgraded=False)
    assert fresh.next_cursor is not None
    portable_state: Final = open_state(fresh.next_cursor, purpose="mcp.catalog.list.v1:tools/list", now=100)
    assert isinstance(portable_state, Ok)
    assert isinstance(portable_state.ok, dict)
    positions: Final = portable_state.ok.get("positions")
    assert isinstance(positions, list) and len(positions) == 1
    portable_position: Final = positions[0]
    assert isinstance(portable_position, dict)
    assert portable_position.get("server_id") == "one" and portable_position.get("cursor") == "more"
    assert not portable_position.keys() & {"i", "c", "d", "f", "r", "s", "sid", "pv"}
    last: Final = await read(fresh.next_cursor)
    assert [tool.name for tool in (*fresh.tools, *last.tools)] == ["portable", "portable"]


@pytest.mark.asyncio
async def test_realistic_session_cursors_fit_and_walk_all_catalog_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.mcp_client.client import ToolListingSession

    monkeypatch.setenv("LITELLM_SALT_KEY", "realistic-session-cursor-test")
    server_ids: Final = tuple(f"server-{index:02d}" for index in range(40))
    page_count: Final = 24
    protocol_version: Final = "2025-11-25"
    alphabet: Final = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

    def session_id_for(server_id: str) -> str:
        index: Final = int(server_id.rsplit("-", 1)[1])
        return f"{index:08d}-0000-4000-8000-{index:012d}"

    def cursor_for(server_id: str, page_index: int) -> str:
        session_id: Final = session_id_for(server_id)
        opaque: Final = "".join(random.Random(f"{session_id}:{page_index}").choices(alphabet, k=100))
        return f"{session_id}:{page_index:03d}:{opaque}"

    async def fetch(server_id: str, cursor: str | None) -> ListToolsResult:
        raise AssertionError("session-aware fetch should be used")

    async def session_fetch(server_id: str, cursor: str | None, session: ToolListingSession) -> ListToolsResult:
        session_id: Final = session_id_for(server_id)
        page_index: Final = int(cursor.split(":", 2)[1]) if cursor is not None else 0
        if cursor is None:
            session.session_id = session_id
            session.protocol_version = protocol_version
        else:
            assert cursor == cursor_for(server_id, page_index)
            assert session.session_id == session_id
            assert session.protocol_version == protocol_version
        following: Final = cursor_for(server_id, page_index + 1) if page_index + 1 < page_count else None
        return page(f"{server_id}-{page_index}", following)

    cursor: str | None = None
    cursor_lengths: list[int] = []
    names: list[str] = []
    for page_index in range(page_count):
        result: Final = await catalog.list_tools_page(
            cursor=cursor,
            caller_scope="realistic-session-cursor-caller",
            snapshot="catalog-snapshot-realistic-cursors",
            server_ids=server_ids,
            fetch=fetch,
            session_fetch=session_fetch,
            now=1_700_000_000,
        )
        names.extend(tool.name for tool in result.tools)
        cursor = result.next_cursor
        assert bool(cursor) == (page_index < page_count - 1)
        if cursor is not None:
            cursor_lengths.append(len(cursor))
            assert len(cursor) <= 65536, f"catalog cursor length was {len(cursor)}"

    expected: Final = tuple(
        chain.from_iterable(
            tuple(f"{server_id}-{page_index}" for server_id in server_ids) for page_index in range(page_count)
        )
    )
    assert tuple(names) == expected
    assert len(names) == len(set(names)) == 960
    assert cursor_lengths and max(cursor_lengths) <= 65536


@pytest.mark.asyncio
@pytest.mark.parametrize("closed_during_fetch", (False, True), ids=("closed-before-start", "closed-in-flight"))
async def test_closed_unfinished_catalog_peer_expires_the_whole_request(
    monkeypatch: pytest.MonkeyPatch, closed_during_fetch: bool
) -> None:
    from litellm.mcp_client.client import MCPToolListingSessionExpired, ToolListingSession, listing_session_tracker

    closed_markers: Final[set[str]] = set()
    namespace: Final = "catalog-marker-test:"

    class _MarkerRedisClient:
        async def set(self, name: str, value: str, *, ex: int) -> bool:
            closed_markers.add(name)
            return True

    class _MarkerRedisCache:
        def check_and_fix_namespace(self, key: str) -> str:
            return namespace + key

        def init_async_client(self) -> _MarkerRedisClient:
            return _MarkerRedisClient()

        async def async_batch_get_counts(self, keys: Sequence[str]) -> tuple[int | None, ...]:
            return tuple(1 if namespace + key in closed_markers else None for key in keys)

    monkeypatch.setenv("LITELLM_SALT_KEY", "closed-unfinished-catalog-test")
    coordinator: Final = catalog._RedisToolListingSessionLeaseCoordinator(_MarkerRedisCache())
    monkeypatch.setattr(catalog, "_runtime_listing_session_lease_coordinator", lambda: coordinator)
    server_ids: Final = ("server-x", "server-y")
    server_urls: Final = {server_id: f"https://{server_id}.example/mcp" for server_id in server_ids}
    session_ids: Final = {"server-x": "catalog-session-x", "server-y": "catalog-session-y"}
    fetch_started: Final = asyncio.Event()
    resume_fetch: Final = asyncio.Event()

    async def fetch(server_id: str, cursor: str | None) -> ListToolsResult:
        raise AssertionError("session-aware fetch should be used")

    async def session_fetch(server_id: str, cursor: str | None, session: ToolListingSession) -> ListToolsResult:
        session_id: Final = session_ids[server_id]
        if cursor is None:
            session.session_id = session_id
            session.protocol_version = "2025-11-25"
            return page(f"{server_id}-first", f"{server_id}-cursor-2")

        key: Final = (server_urls[server_id], session_id)
        session.pause_expiration(key)
        try:
            if server_id == "server-x" and closed_during_fetch:
                fetch_started.set()
                await resume_fetch.wait()
            session.retain_for_page(had_cursor=True, has_next_cursor=server_id == "server-x")
            following: Final = "server-x-cursor-3" if server_id == "server-x" else None
            return page(f"{server_id}-second", following)
        finally:
            listing_session_tracker().release_active(key)

    initial: Final = await catalog.paginate_catalog(
        method="tools/list",
        cursor=None,
        caller_scope="closed-peer-caller",
        snapshot="closed-peer-snapshot",
        server_ids=server_ids,
        fetch=fetch,
        session_fetch=session_fetch,
        now=100,
    )
    assert initial[1] is not None

    server_x_key: Final = (server_urls["server-x"], session_ids["server-x"])
    if not closed_during_fetch:
        await coordinator.mark_closed(*server_x_key, 60.0)

    async def resume() -> None:
        await catalog.paginate_catalog(
            method="tools/list",
            cursor=initial[1],
            caller_scope="closed-peer-caller",
            snapshot="closed-peer-snapshot",
            server_ids=server_ids,
            fetch=fetch,
            session_fetch=session_fetch,
            now=101,
        )

    request: Final = asyncio.create_task(resume())
    if closed_during_fetch:
        await asyncio.wait_for(fetch_started.wait(), 2.0)
        await coordinator.mark_closed(*server_x_key, 60.0)
        resume_fetch.set()
    with pytest.raises(MCPToolListingSessionExpired):
        await request
    assert await coordinator.filter_closed((server_x_key,)) == frozenset({server_x_key})


@pytest.mark.asyncio
async def test_session_bound_large_listing_returns_every_tool_before_cursor_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.mcp_client.client import ToolListingSession

    monkeypatch.setenv("LITELLM_SALT_KEY", "session-bound-large-catalog-test")
    server_ids: Final = tuple(f"00000000-0000-4000-8000-{index:012d}" for index in range(40))
    page_count: Final = 24

    async def fetch(server_id: str, cursor: str | None) -> ListToolsResult:
        raise AssertionError("session-aware fetch should be used")

    async def session_fetch(server_id: str, cursor: str | None, session: ToolListingSession) -> ListToolsResult:
        if session.session_id is None:
            session.session_id = f"session-{server_id}"
            session.protocol_version = "2025-11-25"
        page_index: Final = int(cursor or "0")
        next_cursor: Final = str(page_index + 1) if page_index + 1 < page_count else None
        return page(f"{server_id}-{page_index}", next_cursor)

    async def walk(cursor: str | None, page_index: int) -> tuple[str, ...]:
        result: Final = await catalog.list_tools_page(
            cursor=cursor,
            caller_scope="c" * 64,
            snapshot="s" * 64,
            server_ids=server_ids,
            fetch=fetch,
            session_fetch=session_fetch,
            now=1_700_000_000,
        )
        names: Final = tuple(tool.name for tool in result.tools)
        if result.next_cursor is None:
            assert page_index == page_count - 1
            return names
        assert page_index < page_count - 1
        following: Final = await walk(result.next_cursor, page_index + 1)
        return names + following

    names: Final = await walk(None, 0)
    expected: Final = tuple(
        chain.from_iterable(
            tuple(f"{server_id}-{page_index}" for server_id in server_ids) for page_index in range(page_count)
        )
    )
    assert names == expected
    assert len(names) == len(set(names)) == len(server_ids) * page_count


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["revision", "cycle"])
async def test_compact_listing_rejects_a_changed_revision_or_earlier_cursor(
    monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", "shared-test-key")
    first_cursor: Final = "a" * 50000
    second_cursor: Final = "b" * 50000
    revision: Final = "original-revision" * 6

    async def fetch(server_id: str, cursor: str | None) -> ListToolsResult:
        if cursor is None:
            return page("first", first_cursor, revision)
        if cursor == first_cursor:
            return page("second", second_cursor, revision)
        assert cursor == second_cursor
        if change == "revision":
            return page("third", None, revision[:-1] + "x")
        return page("third", first_cursor, revision)

    async def retained(server_id: str, cursor: str | None, session: catalog.ToolListingSession) -> ListToolsResult:
        session.session_id = "test-session"
        return await fetch(server_id, cursor)

    async def listing_page(cursor: str | None) -> ListToolsResult:
        return await catalog.list_tools_page(
            cursor=cursor,
            caller_scope="caller",
            snapshot="snapshot",
            server_ids=("server",),
            fetch=fetch,
            session_fetch=retained,
            now=100,
        )

    first: Final = await listing_page(None)
    assert first.next_cursor
    second: Final = await listing_page(first.next_cursor)
    assert second.next_cursor
    with pytest.raises(MCPError, match="snapshot changed" if change == "revision" else "repeated a pagination cursor"):
        await listing_page(second.next_cursor)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("padding", "session_length", "pages", "session_fill"),
    [
        (0, 32, 50, "s"),
        (0, 64, 24, "s"),
        (256, 32, 24, "s"),
        (256, 64, 24, "s"),
        (989, 128, 2, "s"),
        (989, 128, 4, "s"),
        (989, 128, 5, "s"),
        (989, 128, 24, "s"),
        (989, 128, 24, "printable"),
        (989, 128, 24, "escaped"),
        (989, 128, 24, "punctuation"),
        (989, 128, 24, "mixed"),
        (989, 128, 24, "uneven"),
        (989, 128, 24, "portable"),
        (989, 128, 24, "long_revision"),
        (604, 64, 24, "x"),
        (1032, 64, 4, "x"),
    ],
)
async def test_session_bound_listing_fits_40_servers(
    monkeypatch: pytest.MonkeyPatch, padding: int, session_length: int, pages: int, session_fill: str
) -> None:
    from litellm.mcp_client.client import ToolListingSession

    monkeypatch.setenv("LITELLM_SALT_KEY", "shared-test-key")
    servers: Final = tuple(f"00000000-0000-4000-8000-{index:012d}" for index in range(40))
    portable: Final = {"mixed": servers[-4:], "uneven": servers[1:], "portable": servers}.get(session_fill, ())
    random_values: Final = session_fill not in ("s", "x")
    finishes_early: Final = servers[:1] if session_fill == "uneven" else ()

    def opaque(seed: str, length: int) -> str:
        printable: Final = "".join(map(chr, range(33, 127)))
        alphabet: Final = {"escaped": '"\\', "punctuation": printable + '"\\' * 4}.get(session_fill, printable)
        return "".join(random.Random(seed).choices(alphabet, k=length))

    def upstream_cursor(server_id: str, offset: int) -> str:
        if random_values:
            return f"{opaque(f'{server_id}:{offset}', 1020)}:{offset:03d}"
        return f"{server_id.replace('-', '')}{'x' * padding}:{offset}"

    async def fetch(server_id: str, cursor: str | None) -> ListToolsResult:
        offset: Final = int(cursor.rsplit(":", 1)[1]) if cursor else 0
        assert cursor == (upstream_cursor(server_id, offset) if offset else None)
        page_count: Final = pages - 1 if server_id in finishes_early else pages
        following: Final = upstream_cursor(server_id, offset + 10) if offset < (page_count - 1) * 10 else None
        revision: Final = (
            opaque(f"revision:{server_id}", 96) if session_fill in ("long_revision", "uneven", "portable") else "stable"
        )
        return page(f"tool-{server_id}-{offset}", following, revision)

    async def session_fetch(server_id: str, cursor: str | None, session: ToolListingSession) -> ListToolsResult:
        if server_id in portable:
            assert cursor is None
            return await fetch(server_id, cursor)
        expected: Final = (
            opaque(server_id, session_length)
            if random_values
            else server_id.replace("-", "").ljust(session_length, session_fill)
        )
        if cursor is None:
            session.session_id = expected
            session.protocol_version = "2025-11-25"
        assert session.session_id == expected
        assert session.protocol_version == "2025-11-25"
        return await fetch(server_id, cursor)

    cursor: str | None = None
    for index in range(pages):
        result = await catalog.list_tools_page(
            cursor=cursor,
            caller_scope="a" * 64,
            snapshot="b" * 64,
            server_ids=servers,
            fetch=fetch,
            session_fetch=session_fetch,
            now=100,
        )
        assert len(result.tools) == (len(servers) - len(finishes_early) if index == pages - 1 else len(servers))
        cursor = result.next_cursor
        assert bool(cursor) == (index < pages - 1)
