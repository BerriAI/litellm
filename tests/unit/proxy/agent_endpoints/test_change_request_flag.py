from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping
from typing import Final

import pytest
from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.testclient import TestClient
from pydantic import BaseModel

from litellm.proxy._types import ConfigGeneralSettings
from litellm.proxy.agent_endpoints.change_request_flag import ChangeRequestGatedRoute, change_requests_enabled
from litellm.proxy.config_resolvers.settings_store import SettingsStore


class _UnreadableMapping(Mapping[str, object]):
    def __getitem__(self, key: str) -> object:
        raise RuntimeError("settings store unavailable")

    def __iter__(self) -> Iterator[str]:
        raise RuntimeError("settings store unavailable")

    def __len__(self) -> int:
        raise RuntimeError("settings store unavailable")


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        (True, True),
        (1, True),
        ("1", True),
        ("true", True),
        ("True", True),
        ("TRUE", True),
        ("t", True),
        ("T", True),
        ("yes", True),
        ("Yes", True),
        ("y", True),
        ("Y", True),
        ("on", True),
        ("On", True),
        ("ON", True),
        (False, False),
        (0, False),
        ("0", False),
        ("false", False),
        ("False", False),
        ("FALSE", False),
        ("f", False),
        ("F", False),
        ("no", False),
        ("No", False),
        ("n", False),
        ("N", False),
        ("off", False),
        ("Off", False),
        ("OFF", False),
    ],
)
def test_boolean_aliases_match_config_general_settings(raw_value: object, expected: bool) -> None:
    validated: Final = ConfigGeneralSettings.model_validate({"enable_change_requests": raw_value})
    assert validated.enable_change_requests is expected
    assert change_requests_enabled({"enable_change_requests": raw_value}) is expected


@pytest.mark.parametrize("invalid_value", [None, "", " on ", "maybe", 2, -1, [], {}])
def test_invalid_or_unreadable_flag_values_fail_closed(invalid_value: object) -> None:
    assert change_requests_enabled({"enable_change_requests": invalid_value}) is False


def test_default_off_and_unreadable_settings_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    assert ConfigGeneralSettings().enable_change_requests is False
    assert change_requests_enabled({}) is False
    assert change_requests_enabled(_UnreadableMapping()) is False

    def _raise_unreadable() -> Mapping[str, object]:
        raise RuntimeError("corrupt settings")

    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings_view", _raise_unreadable)
    assert change_requests_enabled() is False


def test_yaml_and_db_settings_store_aliases_and_precedence() -> None:
    store: Final = SettingsStore("general_settings", managed_db_keys=frozenset({"enable_change_requests"}))
    assert change_requests_enabled(store) is False

    store.apply_db_row("general_settings", {"enable_change_requests": True})
    assert change_requests_enabled(store) is True

    store.load_yaml({"enable_change_requests": "off"})
    assert change_requests_enabled(store) is False

    store.load_yaml({"enable_change_requests": "on"})
    store.apply_db_row("general_settings", {"enable_change_requests": False})
    assert change_requests_enabled(store) is True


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


def _unreadable_settings() -> Mapping[str, object]:
    raise RuntimeError("unreadable")


@pytest.mark.parametrize("settings", [dict, _unreadable_settings])
@pytest.mark.parametrize("valid", [True, False])
@pytest.mark.parametrize(("method", "path"), _ROUTES)
def test_a_route_that_is_off_answers_like_one_that_does_not_exist(
    monkeypatch: pytest.MonkeyPatch, settings: Callable[[], Mapping[str, object]], valid: bool, method: str, path: str
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings_view", settings)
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
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings_view", lambda: {"enable_change_requests": True})
    lookups: Final[list[str]] = []
    answer: Final = _client(lookups).request(
        method, path, params={"limit": "7"}, json={"version": 7} if method == "POST" else None
    )
    assert (answer.status_code, answer.json()) == (200, {"answer": 7})
    assert lookups == [path]


def test_gated_route_off_does_not_leak_405_or_307(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings_view", lambda: {})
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


@pytest.mark.parametrize("enabled", [False, True])
def test_the_served_schema_lists_change_requests_only_while_they_exist(
    monkeypatch: pytest.MonkeyPatch, enabled: bool
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "general_settings", {"enable_change_requests": enabled})
    schema: Final = json.dumps(proxy_server._build_openapi_schema(proxy_server._openapi_inputs()))
    documented: Final = {name: name in schema for name in ("/v1/change_requests", "/rollback", "AgentChangeDetail")}
    assert documented == dict.fromkeys(documented, enabled)


def test_bind_general_settings_store_invalidates_openapi_cache_on_flag_flip() -> None:
    from litellm.proxy import proxy_server

    previous_store: Final = proxy_server.general_settings
    previous_schema: Final = proxy_server.app.openapi_schema
    previous_flag: Final[object] = getattr(proxy_server.app.state, "_change_requests_enabled", False)
    try:
        store: Final = SettingsStore("general_settings", managed_db_keys=frozenset({"enable_change_requests"}))
        proxy_server._bind_general_settings_store(store)
        proxy_server.app.openapi_schema = {"openapi": "3.1.0", "paths": {}}

        proxy_server._bind_general_settings_store(store)
        assert proxy_server.app.openapi_schema is not None

        store.apply_db_row("general_settings", {"enable_change_requests": True})
        proxy_server._bind_general_settings_store(store)
        assert proxy_server.app.openapi_schema is None
    finally:
        proxy_server.general_settings = previous_store
        proxy_server.app.openapi_schema = previous_schema
        proxy_server.app.state._change_requests_enabled = previous_flag


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.asyncio
async def test_the_route_listing_only_names_routes_that_exist(monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.agent_endpoints.change_request_routes import router

    listed_app: Final = FastAPI()
    listed_app.include_router(router)
    monkeypatch.setattr(proxy_server, "app", listed_app)
    monkeypatch.setitem(proxy_server.general_settings, "enable_change_requests", enabled)
    listed: Final = {route["path"] for route in (await proxy_server.get_routes())["routes"]}
    assert "/openapi.json" in listed
    assert ("/v1/agents/{agent_id}/rollback" in listed, "/v1/change_requests" in listed) == (enabled, enabled)


@pytest.mark.asyncio
async def test_nonempty_forms_are_rejected_at_the_first_chunk() -> None:
    from fastapi import HTTPException
    from starlette.types import Message

    async def receive() -> Message:
        nonlocal delivered
        assert not delivered, "the server tried to buffer the rest of a form it cannot accept"
        delivered = True
        return {"type": "http.request", "body": b"--boundary", "more_body": True}

    async def endpoint() -> None:
        pytest.fail("a form must never reach proposal creation")

    delivered = False
    route: Final = ChangeRequestGatedRoute("/v1/change_requests", endpoint, methods=["POST"])
    request: Final = Request(
        {"type": "http", "method": "POST", "headers": [(b"content-type", b"multipart/form-data; boundary=boundary")]},
        receive=receive,
    )
    with pytest.raises(HTTPException) as error:
        await route.get_route_handler()(request)
    assert error.value.status_code == 400
    assert error.value.detail["code"] == "invalid_body"
