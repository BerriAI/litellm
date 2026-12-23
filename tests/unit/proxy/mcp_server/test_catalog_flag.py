from __future__ import annotations

from typing import Final

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.routing import Match

from litellm.models.mcp_server import LiteLLM_MCPServerTable
from litellm.proxy.management_endpoints.mcp_management_endpoints import router
from litellm.proxy.mcp_server.catalog_flag import mcp_catalog_enabled
from litellm.proxy.mcp_server.mcp_catalog import load_mcp_catalog
from litellm.proxy.pass_through_endpoints.pass_through_endpoints import SafeRouteAdder

_VARIABLE: Final = "LITELLM_ENABLE_MCP_CATALOG"


@pytest.mark.parametrize("value", [None, "", "false", "1", "yes"])
def test_the_shipped_catalog_is_served_unless_the_variable_says_true(
    monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    if value is None:
        monkeypatch.delenv(_VARIABLE, raising=False)
    else:
        monkeypatch.setenv(_VARIABLE, value)

    servers: Final = load_mcp_catalog()["servers"]

    assert mcp_catalog_enabled() is False
    assert len(servers) == 36
    assert not any(server.get("preview") or server.get("oauth_client") for server in servers)


def test_the_switch_serves_the_preview_entries_once_each(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(_VARIABLE, "true")

    names: Final = [server["name"] for server in load_mcp_catalog()["servers"]]

    assert len(names) == len(set(names)) > 36


@pytest.mark.parametrize(("value", "expected"), [("false", Match.NONE), ("true", Match.FULL)])
def test_the_install_route_exists_only_while_the_switch_is_on(
    monkeypatch: pytest.MonkeyPatch, value: str, expected: Match
) -> None:
    monkeypatch.setenv(_VARIABLE, value)
    route: Final = next(route for route in router.routes if getattr(route, "path", "") == "/v1/mcp/server/install")

    app: Final = FastAPI()
    app.include_router(router)

    assert "/v1/mcp/server/install" not in app.openapi()["paths"]
    assert route.matches({"type": "http", "method": "POST", "path": "/v1/mcp/server/install"})[0] is expected


def test_a_pass_through_at_the_install_address_works_while_the_switch_is_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(_VARIABLE, raising=False)
    app: Final = FastAPI()
    app.include_router(router)

    added: Final = SafeRouteAdder.add_api_route_if_not_exists(app, "/v1/mcp/server/install", lambda: "theirs", ["POST"])

    assert added
    assert TestClient(app).post("/v1/mcp/server/install").json() == "theirs"


def test_a_server_with_nothing_missing_reads_as_it_did_before() -> None:
    server: Final = LiteLLM_MCPServerTable(server_id="s", transport="http")

    assert "needs_oauth_client" not in server.model_dump()
    assert "needs_oauth_client" not in LiteLLM_MCPServerTable.model_json_schema(mode="serialization")["properties"]
