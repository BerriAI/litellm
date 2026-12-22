from __future__ import annotations

from typing import Final

import pytest
from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.testclient import TestClient
from pydantic import BaseModel

from litellm.proxy import proxy_server
from litellm.proxy._types import ConfigGeneralSettings
from litellm.proxy.agent_endpoints.change_request_flag import change_requests_enabled
from litellm.proxy.agent_endpoints.change_request_route import ChangeRequestGatedRoute


_VARIABLE: Final = "LITELLM_ENABLE_AGENT_CHANGE_REQUESTS"
_OFF_VALUES: Final = (None, "", "false", "FALSE", "0", "1", "yes", "on", "enabled", "truthy")


def _set_flag(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv(_VARIABLE, raising=False)
    else:
        monkeypatch.setenv(_VARIABLE, value)


@pytest.mark.parametrize("value", _OFF_VALUES)
def test_change_requests_are_off_unless_the_variable_says_true(
    monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    _set_flag(monkeypatch, value)

    assert change_requests_enabled() is False


@pytest.mark.parametrize("value", ["true", "TRUE", " True "])
def test_change_requests_follow_the_variable_without_a_restart(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    _set_flag(monkeypatch, None)
    assert change_requests_enabled() is False

    _set_flag(monkeypatch, value)

    assert change_requests_enabled() is True


def test_the_old_general_setting_turns_nothing_on(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_flag(monkeypatch, None)
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings_view", lambda: {"enable_change_requests": True})

    assert change_requests_enabled() is False
    assert _client([]).get("/v1/change_requests").status_code == 404
    assert "enable_change_requests" not in ConfigGeneralSettings.model_fields


class _SamplePayload(BaseModel, frozen=True):
    version: int


_ROUTES: Final = (
    ("POST", "/v1/change_requests"),
    ("GET", "/v1/change_requests"),
    ("GET", "/v1/change_requests/cr-1"),
    ("POST", "/v1/change_requests/cr-1/decide"),
    ("POST", "/v1/change_requests/cr-1/withdraw"),
    ("POST", "/v1/agents/agent-1/rollback"),
)


def _client(lookups: list[str]) -> TestClient:
    """An app with one route per path above. Every request that gets through is added to ``lookups``."""

    def look_up(request: Request) -> None:
        lookups.append(request.url.path)

    router: Final = APIRouter(route_class=ChangeRequestGatedRoute, dependencies=[Depends(look_up)])

    @router.post("/v1/change_requests")
    @router.post("/v1/change_requests/{id}/decide")
    @router.post("/v1/change_requests/{id}/withdraw")
    @router.post("/v1/agents/{id}/rollback")
    async def _write(body: _SamplePayload) -> dict[str, int]:
        return {"answer": body.version}

    @router.get("/v1/change_requests")
    @router.get("/v1/change_requests/{id}")
    async def _read(limit: int = 50) -> dict[str, int]:
        return {"answer": limit}

    app: Final = FastAPI()
    app.include_router(router)
    return TestClient(app)


@pytest.mark.parametrize("value", [None, "false"])
@pytest.mark.parametrize("valid", [True, False])
@pytest.mark.parametrize(("method", "path"), _ROUTES)
def test_a_route_that_is_off_answers_like_one_that_does_not_exist(
    monkeypatch: pytest.MonkeyPatch, value: str | None, valid: bool, method: str, path: str
) -> None:
    _set_flag(monkeypatch, value)
    lookups: Final[list[str]] = []
    client: Final = _client(lookups)
    query: Final = {"limit": "1" if valid else "not-an-int"}
    body: Final = b'{"version": 1}' if valid else b"{not-json"
    answer: Final = client.request(method, path, params=query, content=body if method == "POST" else None)
    unknown: Final = client.request(method, "/v1/does_not_exist_control")
    assert answer.status_code == unknown.status_code == 404
    assert answer.json() == unknown.json() == {"detail": "Not Found"}
    assert lookups == []


@pytest.mark.parametrize(("method", "path"), _ROUTES)
def test_a_route_that_is_on_answers(monkeypatch: pytest.MonkeyPatch, method: str, path: str) -> None:
    _set_flag(monkeypatch, "true")
    lookups: Final[list[str]] = []
    answer: Final = _client(lookups).request(
        method, path, params={"limit": "7"}, json={"version": 7} if method == "POST" else None
    )
    assert (answer.status_code, answer.json()) == (200, {"answer": 7})
    assert lookups == [path]


def test_gated_route_off_does_not_leak_405_or_307(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_flag(monkeypatch, None)
    test_app: Final = FastAPI()
    router: Final = APIRouter(route_class=ChangeRequestGatedRoute)

    @router.post("/v1/change_requests")
    async def _propose() -> dict[str, str]:
        return {"ok": "yes"}

    @router.post("/v1/agents/{id}/rollback")
    async def _rollback(id: str) -> dict[str, str]:
        return {"id": id}

    test_app.include_router(router)
    client: Final = TestClient(test_app)

    wrong_method: Final = client.request("DELETE", "/v1/change_requests", follow_redirects=False)
    assert wrong_method.status_code == 404
    assert "allow" not in wrong_method.headers
    assert wrong_method.json() == {"detail": "Not Found"}

    trailing_slash: Final = client.request("POST", "/v1/change_requests/", follow_redirects=False)
    assert trailing_slash.status_code == 404
    assert "location" not in trailing_slash.headers
    assert trailing_slash.json() == {"detail": "Not Found"}

    rollback_wrong_method: Final = client.request("PATCH", "/v1/agents/agent-1/rollback", follow_redirects=False)
    assert rollback_wrong_method.status_code == 404
    assert "allow" not in rollback_wrong_method.headers
    assert rollback_wrong_method.json() == {"detail": "Not Found"}


@pytest.mark.parametrize("value", [None, "true"])
@pytest.mark.parametrize("includes", [0, 1, 2])
def test_no_api_docs_list_a_gated_route(monkeypatch: pytest.MonkeyPatch, value: str | None, includes: int) -> None:
    _set_flag(monkeypatch, value)
    router: Final = APIRouter(route_class=ChangeRequestGatedRoute)

    @router.get("/v1/gated", include_in_schema=True)
    async def _gated() -> dict[str, str]:
        return {"ok": "yes"}

    app: Final = FastAPI()

    @app.get("/v1/open")
    async def _open() -> dict[str, str]:
        return {"ok": "yes"}

    if includes == 0:
        app.router.routes.extend(router.routes)
    elif includes == 1:
        app.include_router(router)
    else:
        outer: Final = APIRouter()
        outer.include_router(router)
        app.include_router(outer)

    client: Final = TestClient(app)
    assert client.get("/v1/gated").status_code == (200 if value else 404)
    assert list(client.get("/openapi.json").json()["paths"]) == ["/v1/open"]


@pytest.mark.asyncio
async def test_the_route_list_leaves_out_a_gated_route(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_flag(monkeypatch, "true")

    async def _gated() -> dict[str, str]:
        return {"ok": "yes"}

    before: Final = await proxy_server.get_routes()
    gated: Final = ChangeRequestGatedRoute("/v1/gated", _gated)
    monkeypatch.setattr(proxy_server.app.router, "routes", [*proxy_server.app.router.routes, gated])

    assert await proxy_server.get_routes() == before
