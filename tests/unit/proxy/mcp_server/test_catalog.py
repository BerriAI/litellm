import asyncio
import contextvars
import gc
import json
import socket
import weakref
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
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
async def test_context_copied_inside_operation_releases_server_copies_on_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "prisma_client", None)
    manager: Final = MCPServerManager()
    manager.registry["catalog-a"] = MCPServer(
        server_id="catalog-a", name="catalog-a", url="https://catalog-a.test/mcp", transport=MCPTransport.http
    )
    snapshots: Final = manager.catalog

    async with snapshots.operation() as snapshot:
        copied_server: Final = weakref.ref(snapshot.servers["catalog-a"])
        session_context: Final = contextvars.copy_context()
        assert session_context.run(snapshots.current) is snapshot

    del snapshot
    gc.collect()
    assert session_context.run(snapshots.current) is None
    assert copied_server() is None
    assert set(await snapshots.list()) == {"catalog-a"}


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
@pytest.mark.parametrize(
    ("changes", "logged"),
    [
        ({"caller_scope": "other-caller"}, ("failed checks: caller_scope;", "caller_scope caller-a -> other-ca")),
        ({"snapshot": "new-registry-generation"}, ("failed checks: snapshot;", "snapshot registry -> new-regi")),
        ({"servers": ("b", "c")}, ("failed checks: server_ids;", "server_ids removed ['a'] added ['c']")),
        ({"now": 1000}, ("failed checks: expired",)),
        (
            {"caller_scope": "other-caller", "snapshot": "new-registry-generation", "servers": ("b",)},
            ("failed checks: caller_scope, snapshot, server_ids;", "server_ids removed ['a'] added []"),
        ),
    ],
)
async def test_continuation_rejects_changed_binding_before_upstream_dispatch(monkeypatch, caplog, changes, logged):
    monkeypatch.setenv("LITELLM_SALT_KEY", "shared-test-key")

    async def first_page(server_id: str, cursor: str | None) -> ListToolsResult:
        return page(server_id, "next")

    async def forbidden_dispatch(server_id: str, cursor: str | None) -> ListToolsResult:
        pytest.fail("Rejected continuation must not contact upstream")

    first = await listing(first_page)
    caplog.clear()
    with caplog.at_level("WARNING", logger="LiteLLM"), pytest.raises(MCPError, match=r"fresh listing|expired"):
        await listing(forbidden_dispatch, first.next_cursor, **changes)
    (rejection,) = (record.getMessage() for record in caplog.records if "cursor rejected" in record.getMessage())
    assert socket.gethostname() in rejection
    assert "tools/list" in rejection
    assert all(part in rejection for part in logged)
    assert first.next_cursor not in rejection
    assert not any(full in rejection for full in ("caller-and-scope", "registry-generation", "other-caller"))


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


def test_configuration_identity_of_a_server_without_profiles_is_that_of_a_bare_server() -> None:
    identity: Final = catalog._configuration_identity(_bare_server(additional_auth=None))
    assert identity == catalog._configuration_identity(_bare_server())
    assert (
        json.loads(identity)
        .keys()
        .isdisjoint({"additional_auth", "additional_auth_secrets_digest", "auth_profiles_unreadable"})
    )


def test_configuration_identity_keeps_that_every_account_was_removed() -> None:
    removed: Final = catalog._configuration_identity(_bare_server(additional_auth=()))
    assert removed != catalog._configuration_identity(_bare_server())
    assert json.loads(removed)["additional_auth"] == []


@pytest.mark.asyncio
async def test_configuration_identity_of_an_empty_yaml_account_list_is_that_of_no_list(
    config_only_mcp_manager_factory: Callable[[], MCPServerManager],
) -> None:
    entry: Final = {"url": "https://upstream.invalid/mcp", "transport": "http", "server_id": "tickets"}
    listed, unlisted = config_only_mcp_manager_factory(), config_only_mcp_manager_factory()
    await listed.load_servers_from_config({"tickets": {**entry, "additional_auth": []}})
    await unlisted.load_servers_from_config({"tickets": entry})
    server: Final = listed.config_mcp_servers["tickets"]

    assert server.additional_auth is None
    assert catalog._configuration_identity(server) == catalog._configuration_identity(
        unlisted.config_mcp_servers["tickets"]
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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        {"upstream_resource_metadata_url": "https://docs.example.com/metadata?client_id=second"},
        {"use_litellm_resource_url": True},
        {"resource_metadata_cache_ttl_seconds": 5},
    ],
)
async def test_delegate_discovery_rejects_changed_configuration(change: dict[str, object]) -> None:
    from fastapi import HTTPException

    manager: Final = MCPServerManager()
    server: Final = MCPServer(
        server_id="docs",
        name="docs",
        url="https://docs.example.com/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth_delegate,
        upstream_resource_metadata_url="https://docs.example.com/metadata?client_id=first",
    )
    manager.config_mcp_servers["docs"] = server
    async with manager.catalog.operation():
        manager.config_mcp_servers["docs"] = server.model_copy(update=change)
        resolve: Final = AsyncMock(return_value=server)
        with pytest.raises(HTTPException) as error:
            await manager.catalog.resolve_oauth_metadata(server, resolve)
        assert error.value.status_code == 503
        resolve.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit_metadata", [True, False])
async def test_scheduled_reload_retries_only_background_oauth_discovery(
    monkeypatch: pytest.MonkeyPatch, explicit_metadata: bool
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server import db

    no_accounts: Final = SimpleNamespace(query_raw=AsyncMock(return_value=()))
    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace(writer_db=no_accounts))
    reads: Final = AsyncMock(return_value=())
    monkeypatch.setattr(db, "get_runtime_mcp_server_rows", reads)
    monkeypatch.setattr(db, "get_mcp_server_oauth_client_credentials_by_id", AsyncMock(return_value={}))
    monkeypatch.setattr(db, "get_mcp_catalog_revision", AsyncMock(side_effect=[1, 1, 2]))
    manager: Final = MCPServerManager()
    manager.config_mcp_servers["docs"] = MCPServer(
        server_id="docs",
        name="docs",
        url="https://docs.example.com/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth_delegate,
        upstream_resource_metadata_url="https://docs.example.com/metadata" if explicit_metadata else None,
    )

    await manager.catalog.reload()
    reads.reset_mock()
    await manager.catalog.reload(skip_unchanged=True)
    assert reads.await_count == (0 if explicit_metadata else 1)

    reads.reset_mock()
    await manager.catalog.reload(skip_unchanged=True)
    reads.assert_awaited_once()


def _setup_null_ts_reload(
    monkeypatch: pytest.MonkeyPatch,
    rows_provider: object,
) -> tuple[MCPServerManager, MagicMock, list[str]]:
    from litellm.proxy._types import LiteLLM_MCPServerTable
    from litellm.proxy.management_endpoints import mcp_management_endpoints
    from litellm.proxy.mcp_server import db as mcp_db

    manager: Final = MCPServerManager()
    fake_prisma: Final = MagicMock()
    monkeypatch.setattr(mcp_management_endpoints, "get_prisma_client_or_throw", lambda _msg="": fake_prisma)
    monkeypatch.setattr(mcp_db, "get_runtime_mcp_server_rows", AsyncMock(side_effect=rows_provider))

    build_calls: list[str] = []
    real_build: Final = manager.build_mcp_server_from_table

    async def spy_build(
        mcp_server: LiteLLM_MCPServerTable,
        *,
        credentials_are_encrypted: bool = True,
        env_vars_are_encrypted: bool | None = None,
        register_oauth_discovery: bool = True,
    ) -> MCPServer:
        build_calls.append(f"{mcp_server.server_id}:{mcp_server.url}:{mcp_server.updated_at}")
        return await real_build(
            mcp_server,
            credentials_are_encrypted=credentials_are_encrypted,
            env_vars_are_encrypted=env_vars_are_encrypted,
            register_oauth_discovery=register_oauth_discovery,
        )

    monkeypatch.setattr(manager, "build_mcp_server_from_table", spy_build)
    return manager, fake_prisma, build_calls


@pytest.mark.asyncio
async def test_reload_reuses_unchanged_stdio_server_when_updated_at_is_null(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy._types import LiteLLM_MCPServerTable

    monkeypatch.setenv("LITELLM_ENABLE_MCP_STDIO", "true")
    row: Final = LiteLLM_MCPServerTable(
        server_id="stdio-null-ts",
        server_name="gitlab",
        transport="stdio",
        command="npx",
        args=["-y", "@modelcontextprotocol/server-gitlab"],
        auth_type="none",
        updated_at=None,
        approval_status="active",
    )
    manager, _fake_prisma, build_calls = _setup_null_ts_reload(monkeypatch, lambda _client: [row])

    await manager.reload_servers_from_database()
    first_instance: Final = manager.registry["stdio-null-ts"]
    manager.tool_name_to_mcp_server_name_mapping["gitlab-list_issues"] = first_instance.name

    await manager.reload_servers_from_database()
    await manager.reload_servers_from_database()

    assert len(build_calls) == 1
    assert manager.registry["stdio-null-ts"] is first_instance
    assert manager.tool_name_to_mcp_server_name_mapping["gitlab-list_issues"] == first_instance.name


@pytest.mark.asyncio
async def test_reload_null_updated_at_reuses_http_and_rebuilds_on_row_or_timestamp_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from datetime import datetime, timezone

    from litellm.proxy._types import LiteLLM_MCPServerTable

    current_rows: list[LiteLLM_MCPServerTable] = [
        LiteLLM_MCPServerTable(
            server_id="http-null-ts",
            server_name="remote",
            transport="http",
            url="https://mcp.example.com/v1",
            auth_type="none",
            updated_at=None,
            approval_status="active",
        )
    ]
    manager, _fake_prisma, build_calls = _setup_null_ts_reload(monkeypatch, lambda _client: list(current_rows))

    await manager.reload_servers_from_database()
    first_http: Final = manager.registry["http-null-ts"]
    await manager.reload_servers_from_database()
    assert manager.registry["http-null-ts"] is first_http
    assert len(build_calls) == 1

    # Editing the DB row while updated_at stays NULL must trigger a rebuild, then reuse again.
    current_rows[0] = current_rows[0].model_copy(update={"url": "https://mcp.example.com/v2"})
    await manager.reload_servers_from_database()
    second_http: Final = manager.registry["http-null-ts"]
    assert second_http is not first_http
    assert second_http.url == "https://mcp.example.com/v2"
    await manager.reload_servers_from_database()
    assert manager.registry["http-null-ts"] is second_http
    assert len(build_calls) == 2

    # Transitioning from NULL to a concrete timestamp rebuilds once, then reuses via timestamp.
    ts: Final = datetime(2026, 11, 25, 12, 0, tzinfo=timezone.utc)
    current_rows[0] = current_rows[0].model_copy(update={"updated_at": ts})
    await manager.reload_servers_from_database()
    third_http: Final = manager.registry["http-null-ts"]
    assert third_http is not second_http
    await manager.reload_servers_from_database()
    assert manager.registry["http-null-ts"] is third_http
    assert len(build_calls) == 3


@pytest.mark.asyncio
async def test_reload_null_updated_at_oauth2_preserves_resolved_and_retries_unresolved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy._types import LiteLLM_MCPServerTable

    row: Final = LiteLLM_MCPServerTable(
        server_id="oauth-null-ts",
        server_name="oauth_srv",
        transport="http",
        url="https://oauth.example.com/mcp",
        auth_type="oauth2",
        oauth2_flow="authorization_code",
        updated_at=None,
        approval_status="active",
    )
    manager, _fake_prisma, build_calls = _setup_null_ts_reload(monkeypatch, lambda _client: [row])
    monkeypatch.setattr(manager, "prime_oauth_metadata_discovery_for_servers", lambda _servers: None)

    # Initial build leaves OAuth endpoints unresolved and registers a deferred discovery slot.
    await manager.reload_servers_from_database()
    slot: Final = manager.oauth_discovery_slot("oauth-null-ts")
    assert slot is not None
    assert len(build_calls) == 1

    # While discovery fails and drops the slot without resolving endpoints, reload must retry.
    manager._remove_oauth_discovery_slot("oauth-null-ts")
    await manager.reload_servers_from_database()
    assert len(build_calls) == 2

    # Once discovery resolves endpoints and publishes the copy, reload reuses it instead of wiping them.
    second_slot: Final = manager.oauth_discovery_slot("oauth-null-ts")
    assert second_slot is not None
    resolved: Final = manager.registry["oauth-null-ts"].model_copy(
        update={
            "authorization_url": "https://auth.example.com/authorize",
            "token_url": "https://auth.example.com/token",
            "registration_url": "https://auth.example.com/register",
        }
    )
    published: Final = manager._publish_resolved_oauth_server(resolved, second_slot.generation)
    assert published is resolved
    await manager.reload_servers_from_database()
    assert len(build_calls) == 2
    assert manager.registry["oauth-null-ts"] is resolved


@pytest.mark.asyncio
async def test_reload_null_updated_at_respects_openapi_spec_path_and_registry_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy._types import LiteLLM_MCPServerTable
    from litellm.proxy.mcp_server import db as mcp_db

    row: Final = LiteLLM_MCPServerTable(
        server_id="openapi-null-ts",
        server_name="openapi_srv",
        transport="http",
        url="https://api.example.com",
        spec_path="/tmp/spec.yaml",
        auth_type="none",
        updated_at=None,
        approval_status="active",
    )
    manager, fake_prisma, build_calls = _setup_null_ts_reload(monkeypatch, lambda _client: [row])
    monkeypatch.setattr(proxy_server, "prisma_client", fake_prisma)
    monkeypatch.setattr(proxy_server, "should_load_db_object", lambda _name: True)
    monkeypatch.setattr(mcp_db, "get_mcp_catalog_revision", AsyncMock(return_value=None))
    monkeypatch.setattr(manager, "maybe_register_openapi_tools", AsyncMock())

    # OpenAPI spec_path servers still rebuild on explicit reload(reuse_unchanged=False).
    await manager.reload_servers_from_database()
    first_openapi: Final = manager.registry["openapi-null-ts"]
    await manager.reload_servers_from_database()
    second_openapi: Final = manager.registry["openapi-null-ts"]
    assert second_openapi is not first_openapi
    assert len(build_calls) == 2

    # Request-time snapshot refresh passes reuse_unchanged=True and reuses the unchanged OpenAPI server.
    await manager.catalog._fresh_snapshot()
    assert manager.registry["openapi-null-ts"] is second_openapi
    assert len(build_calls) == 2

    # Out-of-band in-memory registry drift invalidates the identity check and triggers a rebuild.
    manager.registry["openapi-null-ts"] = second_openapi.model_copy(update={"url": "https://stale.example.com"})
    await manager.catalog._fresh_snapshot()
    assert len(build_calls) == 3
    assert manager.registry["openapi-null-ts"].url == "https://api.example.com"


@pytest.mark.asyncio
async def test_reload_null_updated_at_ignores_non_config_row_metadata_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from datetime import datetime, timezone

    from litellm.proxy._types import LiteLLM_MCPServerTable

    current_rows: list[LiteLLM_MCPServerTable] = [
        LiteLLM_MCPServerTable(
            server_id="http-null-ts-meta",
            server_name="remote_meta",
            transport="http",
            url="https://mcp.example.com/v1",
            auth_type="none",
            updated_at=None,
            approval_status="active",
        )
    ]
    manager, _fake_prisma, build_calls = _setup_null_ts_reload(monkeypatch, lambda _client: list(current_rows))

    await manager.reload_servers_from_database()
    first_instance: Final = manager.registry["http-null-ts-meta"]
    assert len(build_calls) == 1

    # Non-config health/audit/review metadata changes must not invalidate NULL-timestamp reuse.
    current_rows[0] = current_rows[0].model_copy(
        update={
            "status": "healthy",
            "last_health_check": datetime(2026, 11, 27, 4, 0, tzinfo=timezone.utc),
            "health_check_error": "transient timeout",
            "updated_by": "health-worker",
            "review_notes": "checked",
        }
    )
    await manager.reload_servers_from_database()

    assert len(build_calls) == 1
    assert manager.registry["http-null-ts-meta"] is first_instance
