import asyncio
from collections.abc import Callable
from typing import Final
from uuid import uuid4

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from litellm.proxy._lazy_features import attach_lazy_features
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_discovery.database import Store
from litellm.proxy.agent_discovery.records import Unavailable
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.discovery_endpoints.ui_discovery_endpoints import router as ui_config_router
from litellm.proxy.pass_through_endpoints.pass_through_endpoints import SafeRouteAdder
from tests.unit.proxy.agent_endpoints.discovery_switch import switch_discovery

SOURCE: Final = "sources/00000000-0000-4000-8000-000000000001"
ROUTES: Final = (
    ("GET", "inventory"),
    ("GET", "sources"),
    ("POST", "sources"),
    ("PATCH", SOURCE),
    ("POST", SOURCE + "/sync"),
    ("POST", "stop"),
    ("POST", "resume"),
)


def anonymous() -> UserAPIKeyAuth:
    raise HTTPException(401)


def member() -> UserAPIKeyAuth:
    return UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="member", team_id="team")


def admin() -> UserAPIKeyAuth:
    return UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="operator")


async def no_credential(name: str) -> None:
    return None


def proxy(caller: Callable[[], UserAPIKeyAuth]) -> FastAPI:
    app: Final = FastAPI()
    app.include_router(ui_config_router)
    attach_lazy_features(app)
    app.dependency_overrides[user_api_key_auth] = caller
    return app


@pytest.mark.parametrize("disable_lazy_routes", ("false", "true"))
@pytest.mark.parametrize("caller", (anonymous, member, admin))
def test_off_is_absent(
    monkeypatch: pytest.MonkeyPatch, disable_lazy_routes: str, caller: Callable[[], UserAPIKeyAuth]
) -> None:
    monkeypatch.setenv("LITELLM_DISABLE_LAZY_ROUTES", disable_lazy_routes)
    with TestClient(proxy(caller)) as client:
        for method, path in ROUTES:
            response = client.request(method, "/v1/agents/discovery/" + path)
            assert (response.status_code, response.json()) == (404, {"detail": "Not Found"}), (method, path)
        assert "agent_discovery_enabled" not in client.get("/.well-known/litellm-ui-config").json()


@pytest.mark.parametrize("disable_lazy_routes", ("false", "true"))
@pytest.mark.parametrize("path", ("/v1/agents/discovery/inventory", "/v1/agents/discovery/sources"))
def test_first_discovery_request_is_authenticated_and_reaches_discovery(
    monkeypatch: pytest.MonkeyPatch, disable_lazy_routes: str, path: str
) -> None:
    monkeypatch.setenv("LITELLM_DISABLE_LAZY_ROUTES", disable_lazy_routes)
    switch_discovery(monkeypatch, True)

    def unreachable() -> tuple[str, str | None]:
        raise Unavailable

    for caller, expected in ((anonymous, (401, None)), (member, (403, "forbidden")), (admin, (503, "unavailable"))):
        app = proxy(caller)
        app.state.discovery = Store(unreachable, asyncio.Semaphore(2), no_credential)
        with TestClient(app) as client:
            response = client.get(path)
        detail = response.json()["detail"]
        assert (response.status_code, detail["code"] if isinstance(detail, dict) else None) == expected


@pytest.mark.parametrize("disable_lazy_routes", ("false", "true"))
def test_off_leaves_its_path_to_a_customer_pass_through(
    monkeypatch: pytest.MonkeyPatch, disable_lazy_routes: str
) -> None:
    monkeypatch.setenv("LITELLM_DISABLE_LAZY_ROUTES", disable_lazy_routes)
    switch_discovery(monkeypatch, False)
    app: Final = proxy(admin)
    path: Final = "/v1/agents/discovery/sources"

    def upstream() -> str:
        return "upstream"

    with TestClient(app) as client:
        assert SafeRouteAdder.add_api_route_if_not_exists(app, path, upstream, ["GET"])
        assert client.get(path).json() == "upstream"


def test_other_agent_routes_are_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "prisma_client", None)
    with TestClient(proxy(admin)) as client:
        response: Final = client.get("/v1/agents/discovery")
    assert (response.status_code, response.json()["detail"]) == (500, "Prisma client not initialized")
