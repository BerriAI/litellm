from collections.abc import Iterator
from types import SimpleNamespace
from typing import Final

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from mcp.types import Tool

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
from litellm.proxy.mcp_server import rest_endpoints
from litellm.proxy.mcp_server.exceptions import MCPUpstreamAuthError
from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
from litellm.types.mcp import MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer

SECRET: Final = "zq-stored-secret"
READ: Final = frozenset({Permission.MCP_SERVER_READ})
TOOLS: Final = "/v1/mcp/server/other/tools"
# Main already lists this built-in server to every caller.
BUILT_IN: Final = "a7f1c3d2-8e4b-4a9e-9c2f-3b5d7e1f4a8c"
NOT_HERS: Final = "User does not have permission to view mcp server with id other. You can only view mcp servers that you have access to."


class NoRows:
    async def find_unique(self, **_query: object) -> None:  # kwargs-ok: stands in for Prisma's query arguments
        return None


def _server(server_id: str, url: str = "http://127.0.0.1:1/mcp") -> MCPServer:
    return MCPServer(
        server_id=server_id,
        name=server_id,
        server_name=server_id,
        url=f"{url}?key={SECRET}",
        transport=MCPTransport.http,
        static_headers={"X-Token": SECRET},
        mcp_info={"server_name": server_id, "private_note": SECRET},
    )


@pytest.fixture(autouse=True)
def _registry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_ENABLE_ROLES", "true")
    monkeypatch.setattr(global_mcp_server_manager, "registry", {"other": _server("other")})
    monkeypatch.setattr(global_mcp_server_manager, "config_mcp_servers", {})
    monkeypatch.setattr(
        proxy_server, "prisma_client", SimpleNamespace(db=SimpleNamespace(litellm_mcpservertable=NoRows()))
    )
    monkeypatch.setattr(proxy_server, "general_settings", {"supported_db_objects": []})  # no catalog reload


def _caller(*permissions: Permission, **fields: object) -> UserAPIKeyAuth:
    caller: Final = UserAPIKeyAuth(
        **{"user_id": "someone", "user_role": LitellmUserRoles.INTERNAL_USER, "token": "hashed", **fields}
    )
    return caller.with_role_permissions(frozenset(permissions))


def _as(caller: UserAPIKeyAuth) -> Iterator[TestClient]:
    app: Final = FastAPI()
    app.include_router(endpoints.router)
    app.dependency_overrides[user_api_key_auth] = lambda: caller
    with TestClient(app) as client:
        yield client


def _get(caller: UserAPIKeyAuth, path: str) -> tuple[int, object]:
    for client in _as(caller):
        response: Final = client.get(path)
        return response.status_code, response.json()
    raise AssertionError("no client")


def test_the_four_read_endpoints_are_the_marked_mcp_ones() -> None:
    marked: Final = {
        route.path: sorted(permission.value for permission in route.endpoint.litellm_opened_by.permissions)
        for route in endpoints.router.routes
        if hasattr(route.endpoint, "litellm_opened_by")
    }
    assert marked == {
        "/v1/mcp/server": ["mcp.server.read"],
        "/v1/mcp/server/health": ["mcp.server.health.run"],
        "/v1/mcp/server/{server_id}": ["mcp.server.read"],
        "/v1/mcp/server/{server_id}/tools": ["mcp.server.read"],
    }


def test_held_is_only_what_roles_gave() -> None:
    assert held(_caller(Permission.MCP_SERVER_READ)) == {Permission.MCP_SERVER_READ}
    assert held(_caller()) == frozenset()
    assert held(_caller(user_role=LitellmUserRoles.PROXY_ADMIN)) == frozenset()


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
        ((Permission.MCP_SERVER_HEALTH_RUN,), [{"server_id": "other", "status": "unhealthy"}]),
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
        "other": "unhealthy",
        "ghost": "unknown",
    }


def test_a_server_opened_by_a_role_is_checked_only_with_health_run() -> None:
    assert _get(_caller(), "/v1/mcp/server/other") == (403, {"detail": {"error": NOT_HERS}})

    status, server = _get(_caller(Permission.MCP_SERVER_READ), "/v1/mcp/server/other")
    assert status == 200
    assert (server["status"], server["last_health_check"], server["health_check_error"]) == ("unknown", None, None)
    assert SECRET not in str(server)

    status, server = _get(_caller(Permission.MCP_SERVER_READ, Permission.MCP_SERVER_HEALTH_RUN), "/v1/mcp/server/other")
    assert (status, server["status"]) == (200, "unhealthy")
    assert server["health_check_error"] in {
        "The server could not be reached.",
        "Something went wrong with this server. A proxy admin can see the details.",
    }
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
def test_an_upstream_that_does_not_list_answers_in_our_words(caller: UserAPIKeyAuth) -> None:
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
    monkeypatch.setenv("LITELLM_ENABLE_ROLES", "false")
    assert _get(_caller(user_role=LitellmUserRoles.PROXY_ADMIN), TOOLS) == (404, {"detail": "Not Found"})


@pytest.fixture
def upstream(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    """The server answers with two tools, one of which its allowlist turns off. Returns how it was asked."""
    asked: Final[list[dict[str, object]]] = []

    async def listing(*args: object, **options: object) -> list[Tool]:  # kwargs-ok: records how listing was asked
        asked.append({"server": args[0], "caller": args[3], **options})
        return [Tool(name=name, inputSchema={"type": "object"}) for name in ("kept", "off")]

    monkeypatch.setattr(rest_endpoints, "_list_server_tools", listing)
    monkeypatch.setattr(global_mcp_server_manager.registry["other"], "allowed_tools", ["kept"])
    return asked


@pytest.mark.parametrize(
    "caller, info_is_whole",
    [
        (_caller(Permission.MCP_SERVER_READ), False),
        (_caller(user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY), False),
        (_caller(user_role=LitellmUserRoles.PROXY_ADMIN), True),
    ],
)
def test_tools_are_listed_with_server_info_cut_down_for_all_but_a_proxy_admin(
    caller: UserAPIKeyAuth, info_is_whole: bool, upstream: list[dict[str, object]]
) -> None:
    status, body = _get(caller, TOOLS)

    assert (status, [tool["name"] for tool in body["tools"]]) == (200, ["kept"])
    assert (SECRET in str(body)) is info_is_whole
    assert body["tools"][0]["mcp_info"]["server_name"] == "other"
    assert [(each["caller"], each["record_listing"], each["use_tool_list_cache"]) for each in upstream] == [
        (caller, False, False)
    ]


def test_turned_off_tools_are_listed_on_request(upstream: list[dict[str, object]]) -> None:
    status, body = _get(_caller(Permission.MCP_SERVER_READ), f"{TOOLS}?include_disabled_tools=true")
    assert (status, [tool["name"] for tool in body["tools"]]) == (200, ["kept", "off"])


@pytest.mark.parametrize(
    "failure, expected",
    [
        (
            MCPUpstreamAuthError(status_code=401, www_authenticate=None, server_name="other"),
            (401, "The MCP server did not authorize the tool listing."),
        ),
        (TimeoutError(), (504, "The MCP server did not list its tools.")),
    ],
)
def test_a_listing_that_fails_keeps_the_faults_status(
    failure: Exception, expected: tuple[int, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def listing(*_args: object, **_options: object) -> list[Tool]:  # kwargs-ok: stands in for listing
        raise failure

    monkeypatch.setattr(rest_endpoints, "_list_server_tools", listing)
    status, body = _get(_caller(Permission.MCP_SERVER_READ), TOOLS)
    assert (status, body["detail"]["error"]) == expected


def test_a_health_runner_sees_the_checked_status_of_a_server_a_role_opened() -> None:
    status, server = _get(_caller(Permission.MCP_SERVER_READ, Permission.MCP_SERVER_HEALTH_RUN), "/v1/mcp/server/other")
    assert (status, server["status"]) == (200, "unhealthy")
    assert server["last_health_check"] is not None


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
