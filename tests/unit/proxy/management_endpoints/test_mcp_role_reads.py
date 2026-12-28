import json
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Final

import httpx2
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import litellm
from litellm.proxy import proxy_server
from litellm.proxy._types import (
    LiteLLM_MCPServerTable,
    LiteLLM_ObjectPermissionTable,
    LitellmUserRoles,
    UserAPIKeyAuth,
)
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.management.roles.authorize import held
from litellm.proxy.management.roles.permissions import Permission
from litellm.proxy.management_endpoints import mcp_management_endpoints as endpoints
from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
from litellm.proxy.mcp_server.memory_tools import MEMORY_ID, BuiltinMemoryServer
from litellm.types.mcp import MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from tests.unit.proxy.management.roles.role_switch import switch_roles

pytestmark = pytest.mark.usefixtures("row_stores")

SECRET: Final = "zq-stored-secret"
READ: Final = frozenset({Permission.MCP_SERVER_READ})
TOOLS: Final = "/v1/mcp/server/other/tools"
# Main already lists this built-in server to every caller.
BUILT_IN: Final = "a7f1c3d2-8e4b-4a9e-9c2f-3b5d7e1f4a8c"
NOT_HERS: Final = "User does not have permission to view mcp server with id other. You can only view mcp servers that you have access to."


class NoRows:
    async def find_unique(self, **_query: object) -> None:  # kwargs-ok: stands in for Prisma's query arguments
        return None


def _server(server_id: str, url: str = "https://upstream.example/mcp", **fields: object) -> MCPServer:
    return MCPServer(
        server_id=server_id,
        name=server_id,
        server_name=server_id,
        url=f"{url}?key={SECRET}",
        transport=MCPTransport.http,
        static_headers={"X-Token": SECRET},
        mcp_info={"server_name": server_id, "private_note": SECRET},
        **fields,
    )


class Upstream:
    """The MCP server behind the gateway, faked at the network. It serves two tools and records what it was asked."""

    def __init__(self) -> None:
        self.asked: list[str] = []
        self.refuses: int | None = None
        self.times_out = False

    async def respond(self, request: httpx2.Request) -> httpx2.Response:
        if self.times_out:
            raise httpx2.ReadTimeout("timed out", request=request)
        if self.refuses is not None:
            return httpx2.Response(self.refuses, text=SECRET)
        if request.method != "POST":
            return httpx2.Response(200 if request.method == "DELETE" else 405)
        payload: Final = json.loads(request.content)
        if "id" not in payload:
            return httpx2.Response(202)
        self.asked.append(payload["method"])
        result: Final = (
            {"tools": [{"name": name, "inputSchema": {"type": "object"}} for name in ("kept", "off")]}
            if payload["method"] == "tools/list"
            else {
                "protocolVersion": "2025-03-26",
                "serverInfo": {"name": "upstream", "version": "1"},
                "capabilities": {"tools": {}},
            }
        )
        return httpx2.Response(200, json={"jsonrpc": "2.0", "id": payload["id"], "result": result})


@pytest.fixture(autouse=True)
def upstream(monkeypatch: pytest.MonkeyPatch) -> Upstream:
    fake: Final = Upstream()
    monkeypatch.setattr(global_mcp_server_manager, "_upstream_transport", httpx2.MockTransport(fake.respond))
    return fake


@pytest.fixture(autouse=True)
def _registry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(global_mcp_server_manager, "registry", {"other": _server("other")})
    monkeypatch.setattr(global_mcp_server_manager, "config_mcp_servers", {})
    monkeypatch.setattr(
        proxy_server, "prisma_client", SimpleNamespace(db=SimpleNamespace(litellm_mcpservertable=NoRows()))
    )
    monkeypatch.setattr(proxy_server, "general_settings", {"supported_db_objects": []})  # no catalog reload
    switch_roles(monkeypatch, True)


def _caller(*permissions: Permission, **fields: object) -> UserAPIKeyAuth:
    caller: Final = UserAPIKeyAuth(
        **{"user_id": "someone", "user_role": LitellmUserRoles.INTERNAL_USER, "token": "hashed", **fields}
    )
    return caller.with_role_permissions(frozenset(permissions))


def _as(caller: UserAPIKeyAuth, client: tuple[str, int] = ("testclient", 50000)) -> Iterator[TestClient]:
    app: Final = FastAPI()
    app.include_router(endpoints.router)
    app.dependency_overrides[user_api_key_auth] = lambda: caller
    with TestClient(app, client=client) as test_client:
        yield test_client


def _get(caller: UserAPIKeyAuth, path: str, **where: tuple[str, int]) -> tuple[int, object]:
    for client in _as(caller, **where):
        response: Final = client.get(path)
        return response.status_code, response.json()
    raise AssertionError("no client")


@pytest.mark.parametrize(
    "path, without, reads, runs_health",
    [
        ("/v1/mcp/server/other", 403, 200, 403),
        (TOOLS, 403, 200, 403),
        ("/v1/mcp/server", 200, 200, 200),
        ("/v1/mcp/server/health", 200, 200, 200),
    ],
)
def test_each_route_answers_by_what_the_role_holds(path: str, without: int, reads: int, runs_health: int) -> None:
    callers: Final = (_caller(), _caller(Permission.MCP_SERVER_READ), _caller(Permission.MCP_SERVER_HEALTH_RUN))
    assert tuple(_get(caller, path)[0] for caller in callers) == (without, reads, runs_health)


def test_held_is_only_what_roles_gave() -> None:
    assert held(_caller(Permission.MCP_SERVER_READ)) == {Permission.MCP_SERVER_READ}
    assert held(_caller()) == frozenset()
    assert held(_caller(user_role=LitellmUserRoles.PROXY_ADMIN)) == frozenset()


def _marks(caller: UserAPIKeyAuth) -> dict[str, object]:
    status, servers = _get(caller, "/v1/mcp/server")
    assert status == 200
    return {server["server_id"]: server["can_add_to_toolset"] for server in servers if "can_add_to_toolset" in server}


class Rows:
    """The server table and the accounts query as a save reads them, counting each read."""

    def __init__(self) -> None:
        self.reads: list[str] = []
        self.fails = False

    async def find_many(self, **_query: object) -> list[object]:  # kwargs-ok: stands in for Prisma's query arguments
        self.reads.append("servers")
        if self.fails:
            raise RuntimeError("database down")
        return []

    async def query_raw(self, *_query: object) -> list[object]:
        self.reads.append("accounts")
        return []


@pytest.fixture
def rows(monkeypatch: pytest.MonkeyPatch) -> Rows:
    fake: Final = Rows()
    table: Final = SimpleNamespace(find_unique=NoRows().find_unique, find_many=fake.find_many)
    database: Final = SimpleNamespace(litellm_mcpservertable=table, query_raw=fake.query_raw)
    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace(db=database, writer_db=database))
    monkeypatch.setattr(global_mcp_server_manager, "config_mcp_servers", {"other": _server("other")})
    return fake


@pytest.mark.parametrize("sees", [frozenset[Permission](), READ])
@pytest.mark.parametrize("saves", [Permission.MCP_TOOLSET_CREATE, Permission.MCP_TOOLSET_UPDATE])
def test_a_role_that_saves_toolsets_is_told_which_listed_servers_it_may_add(
    saves: Permission, sees: frozenset[Permission], rows: Rows
) -> None:
    marks: Final = _marks(_caller(saves, *sees))

    assert marks == ({"other": True, BUILT_IN: False} if sees else {BUILT_IN: False})


def test_a_view_only_admin_gets_the_accounts_and_the_mark(rows: Rows, monkeypatch: pytest.MonkeyPatch) -> None:
    account: Final = {
        "id": "build",
        "auth_type": "oauth2",
        "oauth2_flow": "client_credentials",
        "client_id": "app",
        "client_secret": "account-stub",
        "token_url": "https://issuer.example/token",
    }
    monkeypatch.setattr(
        global_mcp_server_manager, "config_mcp_servers", {"other": _server("other", auth_profiles=[account])}
    )
    caller: Final = _caller(Permission.MCP_TOOLSET_UPDATE, user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY)

    status, servers = _get(caller, "/v1/mcp/server")

    shown: Final = {server["server_id"]: server for server in servers}["other"]
    assert (status, shown["can_add_to_toolset"]) == (200, False)  # a role adds no tool of a server with accounts
    assert [each["id"] for each in shown["auth_profiles"]] == ["build"]
    assert "account-stub" not in str(servers)


@pytest.mark.parametrize(
    "caller",
    [
        _caller(),
        _caller(Permission.MCP_SERVER_READ),
        _caller(Permission.MCP_TOOLSET_DELETE),
        _caller(user_role=LitellmUserRoles.PROXY_ADMIN),
    ],
    ids=["no-role", "other-permission", "only-deletes", "proxy-admin"],
)
def test_nobody_else_gets_the_mark_or_an_extra_read(caller: UserAPIKeyAuth, rows: Rows) -> None:
    assert _marks(caller) == {}
    assert rows.reads.count("servers") == 1  # the list's own read. A mark would read the table again.


def test_a_list_whose_marks_cannot_be_read_is_answered_without_them(rows: Rows) -> None:
    rows.fails = True

    assert _marks(_caller(Permission.MCP_TOOLSET_CREATE)) == {}


def test_the_list_shows_every_server_to_server_read_without_its_secrets() -> None:
    assert [server["server_id"] for server in _get(_caller(), "/v1/mcp/server")[1]] == [BUILT_IN]
    status, servers = _get(_caller(Permission.MCP_SERVER_READ), "/v1/mcp/server")
    shown: Final = {server["server_id"]: server for server in servers}
    assert (status, set(shown) - {BUILT_IN}) == (200, {"other"})
    assert (shown["other"]["url"], shown["other"]["static_headers"]) == (None, None)
    assert SECRET not in str(servers)


@pytest.mark.parametrize("query", ["user_id=someone", "connected_app_view=true"])
def test_a_filtered_list_is_the_same_with_and_without_the_role(query: str, monkeypatch: pytest.MonkeyPatch) -> None:
    async def no_team(_user_id: str) -> None:
        return None

    monkeypatch.setattr(endpoints, "_get_user_scoped_mcp_server_list", no_team, raising=False)
    path: Final = f"/v1/mcp/server?{query}"
    status, without = _get(_caller(), path)
    assert (status, [server["server_id"] for server in without]) == (200, [BUILT_IN])
    assert _get(_caller(Permission.MCP_SERVER_READ), path) == (200, without)


@pytest.mark.parametrize(
    "permissions, listed",
    [
        ((), []),
        ((Permission.MCP_SERVER_READ,), []),
        ((Permission.MCP_SERVER_HEALTH_RUN,), [{"server_id": "other", "status": "healthy"}]),
    ],
)
def test_health_checks_every_server_only_for_health_run(
    permissions: tuple[Permission, ...], listed: list[dict[str, str]]
) -> None:
    status, statuses = _get(_caller(*permissions), "/v1/mcp/server/health")
    assert (status, [each for each in statuses if each["server_id"] != BUILT_IN]) == (200, listed)


def test_health_run_keeps_a_granted_server_that_is_not_loaded() -> None:
    grant: Final = LiteLLM_ObjectPermissionTable(object_permission_id="p", mcp_servers=["ghost"])
    status, statuses = _get(_caller(Permission.MCP_SERVER_HEALTH_RUN, object_permission=grant), "/v1/mcp/server/health")
    assert status == 200
    assert {each["server_id"]: each["status"] for each in statuses if each["server_id"] != BUILT_IN} == {
        "other": "healthy",
        "ghost": "unknown",
    }


def test_a_server_opened_by_a_role_is_checked_only_with_health_run(upstream: Upstream) -> None:
    assert _get(_caller(), "/v1/mcp/server/other") == (403, {"detail": {"error": NOT_HERS}})

    status, server = _get(_caller(Permission.MCP_SERVER_READ), "/v1/mcp/server/other")
    assert status == 200
    assert (server["status"], server["last_health_check"], server["health_check_error"]) == ("unknown", None, None)
    assert (SECRET not in str(server), upstream.asked) == (True, [])

    upstream.refuses = 500
    status, server = _get(_caller(Permission.MCP_SERVER_READ, Permission.MCP_SERVER_HEALTH_RUN), "/v1/mcp/server/other")
    assert (status, server["status"]) == (200, "unhealthy")
    assert server["health_check_error"] == "The server answered with HTTP status 500."
    assert server["last_health_check"] is not None
    assert SECRET not in str(server)


@pytest.mark.parametrize(
    "permissions, caller_fields, refusal",
    [
        ((), {}, "You do not have permission to view this MCP server's tools."),
        ((Permission.MCP_SERVER_CONFIG_READ,), {}, "You do not have permission to view this MCP server's tools."),
        (
            (Permission.MCP_SERVER_READ,),
            {"allowed_routes": ["/v1/mcp"]},
            "Restricted keys cannot list management tools.",
        ),
    ],
)
def test_the_tools_route_refuses(
    permissions: tuple[Permission, ...], caller_fields: dict[str, object], refusal: str
) -> None:
    assert _get(_caller(*permissions, **caller_fields), TOOLS) == (403, {"detail": {"error": refusal}})


@pytest.mark.parametrize(
    "caller",
    [
        _caller(Permission.MCP_SERVER_READ),
        _caller(user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY),
        _caller(user_role=LitellmUserRoles.PROXY_ADMIN),
    ],
    ids=["viewer-role", "view-only-admin", "proxy-admin"],
)
def test_an_upstream_that_does_not_list_answers_in_our_words(caller: UserAPIKeyAuth, upstream: Upstream) -> None:
    upstream.refuses = 500
    status, body = _get(caller, TOOLS)
    assert status == 502
    assert SECRET not in str(body)
    assert body["detail"]["error"].startswith("The MCP server did not list its tools.")


def test_tools_of_an_unknown_server_is_not_found() -> None:
    assert _get(_caller(Permission.MCP_SERVER_READ), "/v1/mcp/server/nothing/tools") == (
        404,
        {"detail": {"error": "MCP server 'nothing' not found."}},
    )


def test_the_tools_route_does_not_exist_while_roles_are_off(monkeypatch: pytest.MonkeyPatch) -> None:
    switch_roles(monkeypatch, False)
    assert _get(_caller(user_role=LitellmUserRoles.PROXY_ADMIN), TOOLS) == (404, {"detail": "Not Found"})


@pytest.fixture
def _allowlist(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(global_mcp_server_manager.registry["other"], "allowed_tools", ["kept"])


@pytest.mark.parametrize(
    "caller, info_is_whole",
    [
        (_caller(Permission.MCP_SERVER_READ), False),
        (_caller(user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY), False),
        (_caller(user_role=LitellmUserRoles.PROXY_ADMIN), True),
    ],
)
@pytest.mark.usefixtures("_allowlist")
def test_tools_are_listed_with_server_info_cut_down_for_all_but_a_proxy_admin(
    caller: UserAPIKeyAuth, info_is_whole: bool, upstream: Upstream
) -> None:
    status, body = _get(caller, TOOLS)

    assert (status, [tool["name"] for tool in body["tools"]]) == (200, ["kept"])
    assert (SECRET in str(body)) is info_is_whole
    assert body["tools"][0]["mcp_info"]["server_name"] == "other"
    assert "tools/list" in upstream.asked


@pytest.mark.usefixtures("_allowlist")
def test_turned_off_tools_are_listed_on_request() -> None:
    status, body = _get(_caller(Permission.MCP_SERVER_READ), f"{TOOLS}?include_disabled_tools=true")
    assert (status, [tool["name"] for tool in body["tools"]]) == (200, ["kept", "off"])


@pytest.mark.parametrize(
    "refuses, times_out, expected",
    [
        (401, False, (401, "The MCP server did not authorize the tool listing.")),
        (None, True, (504, "The MCP server did not list its tools.")),
    ],
)
def test_a_listing_that_fails_keeps_the_faults_status(
    refuses: int | None, times_out: bool, expected: tuple[int, str], upstream: Upstream
) -> None:
    upstream.refuses, upstream.times_out = refuses, times_out
    status, body = _get(_caller(Permission.MCP_SERVER_READ), TOOLS)
    assert (status, body["detail"]["error"].startswith(expected[1])) == (expected[0], True)


def test_listing_a_server_for_management_leaves_tool_routing_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    routes: Final = {"kept": "first", "first-kept": "first"}
    monkeypatch.setattr(global_mcp_server_manager, "tool_name_to_mcp_server_name_mapping", dict(routes))

    status, _ = _get(_caller(Permission.MCP_SERVER_READ), TOOLS)

    assert (status, global_mcp_server_manager.tool_name_to_mcp_server_name_mapping) == (200, routes)


def test_the_knowledge_server_lists_every_definition_whatever_the_caller_may_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    knowledge: Final = BuiltinMemoryServer(server_id=MEMORY_ID, name="knowledge", transport=MCPTransport.http)
    monkeypatch.setattr(global_mcp_server_manager, "registry", {MEMORY_ID: knowledge})
    monkeypatch.setattr(litellm, "beta_memory_features_enabled", True)
    grant: Final = LiteLLM_ObjectPermissionTable(
        object_permission_id="p", mcp_tool_permissions={MEMORY_ID: ["search_knowledge"]}
    )

    status, body = _get(
        _caller(Permission.MCP_SERVER_READ, object_permission=grant), f"/v1/mcp/server/{MEMORY_ID}/tools"
    )

    assert (status, sorted(tool["name"] for tool in body["tools"])) == (
        200,
        ["delete_knowledge", "save_knowledge", "search_knowledge", "update_knowledge"],
    )


@pytest.mark.parametrize(
    "loaded_from, path, status",
    [
        ("registry", TOOLS, 200),
        ("registry", "/v1/mcp/server/other", 200),
        ("config_mcp_servers", TOOLS, 404),
        ("config_mcp_servers", "/v1/mcp/server/other", 404),
    ],
)
def test_an_outside_address_gets_the_tools_of_exactly_the_servers_it_can_open(
    loaded_from: str, path: str, status: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    inside_only: Final = _server("other", available_on_public_internet=False)
    stored: Final = loaded_from == "registry"
    monkeypatch.setattr(global_mcp_server_manager, "registry", {"other": inside_only} if stored else {})
    monkeypatch.setattr(global_mcp_server_manager, "config_mcp_servers", {} if stored else {"other": inside_only})

    class Row:
        async def find_unique(self, **_query: object) -> LiteLLM_MCPServerTable | None:  # kwargs-ok: Prisma's query
            return global_mcp_server_manager.build_mcp_server_table(inside_only) if stored else None

    monkeypatch.setattr(
        proxy_server, "prisma_client", SimpleNamespace(db=SimpleNamespace(litellm_mcpservertable=Row()))
    )

    assert _get(_caller(Permission.MCP_SERVER_READ), path, client=("8.8.8.8", 40000))[0] == status


class PendingRow:
    async def find_unique(self, **_query: object) -> LiteLLM_MCPServerTable:  # kwargs-ok: Prisma's query arguments
        return LiteLLM_MCPServerTable(server_id="other", transport=MCPTransport.http, approval_status="pending_review")


@pytest.mark.parametrize("server_id, row", [("nothing", NoRows()), ("other", PendingRow())])
def test_a_role_opens_only_a_usable_server(server_id: str, row: object, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace(db=SimpleNamespace(litellm_mcpservertable=row)))
    path: Final = f"/v1/mcp/server/{server_id}"

    status, body = _get(_caller(Permission.MCP_SERVER_READ), path)
    assert (status, body) == _get(_caller(), path)
    assert status in (403, 404)


def test_a_role_adds_to_a_server_the_caller_already_reaches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(global_mcp_server_manager.registry["other"], "allow_all_keys", True)
    status, without = _get(_caller(), "/v1/mcp/server/other")
    with_status, shown = _get(_caller(Permission.MCP_SERVER_READ), "/v1/mcp/server/other")

    assert (status, with_status) == (200, 200)
    assert shown["server_name"] == "other"
    assert [
        name for name, value in without.items() if value not in (None, [], {}) and shown[name] in (None, [], {})
    ] == []
    assert {name for name, value in shown.items() if SECRET in str(value)} == {
        name for name, value in without.items() if SECRET in str(value)
    }


def test_an_empty_filter_is_no_filter() -> None:
    status, servers = _get(_caller(Permission.MCP_SERVER_READ), "/v1/mcp/server?team_id=")
    assert (status, {server["server_id"] for server in servers}) == (200, {BUILT_IN, "other"})
