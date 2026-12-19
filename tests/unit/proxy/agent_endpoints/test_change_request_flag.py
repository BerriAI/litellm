from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from typing import Final

import pytest
from fastapi import APIRouter, Depends, FastAPI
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


@pytest.mark.parametrize("gate_mode", ["off", "unreadable", "off_bad_input"])
@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/v1/change_requests"),
        ("GET", "/v1/change_requests"),
        ("GET", "/v1/change_requests/cr-1"),
        ("POST", "/v1/change_requests/cr-1/decide"),
        ("POST", "/v1/change_requests/cr-1/withdraw"),
        ("POST", "/v1/agents/agent-1/rollback"),
    ],
)
def test_gated_route_f_vectors_return_generic_404_with_zero_db_lookups(
    monkeypatch: pytest.MonkeyPatch, gate_mode: str, method: str, path: str
) -> None:
    db_calls: Final[list[str]] = []

    def _feature_db_dep() -> str:
        db_calls.append("db_lookup")
        return "row"

    if gate_mode == "unreadable":

        def _broken_settings() -> Mapping[str, object]:
            raise RuntimeError("unreadable")

        monkeypatch.setattr("litellm.proxy.proxy_server.general_settings_view", _broken_settings)
    else:
        monkeypatch.setattr("litellm.proxy.proxy_server.general_settings_view", lambda: {})

    test_app: Final = FastAPI()
    router: Final = APIRouter(route_class=ChangeRequestGatedRoute)

    @router.post("/v1/change_requests")
    async def _propose(body: _SamplePayload, _db: str = Depends(_feature_db_dep)) -> dict[str, int]:
        return {"v": body.version}

    @router.get("/v1/change_requests")
    async def _list(limit: int = 50, _db: str = Depends(_feature_db_dep)) -> dict[str, int]:
        return {"limit": limit}

    @router.get("/v1/change_requests/{id}")
    async def _get(id: str, _db: str = Depends(_feature_db_dep)) -> dict[str, str]:
        return {"id": id}

    @router.post("/v1/change_requests/{id}/decide")
    async def _decide(id: str, body: _SamplePayload, _db: str = Depends(_feature_db_dep)) -> dict[str, object]:
        return {"id": id, "v": body.version}

    @router.post("/v1/change_requests/{id}/withdraw")
    async def _withdraw(id: str, _db: str = Depends(_feature_db_dep)) -> dict[str, str]:
        return {"id": id}

    @router.post("/v1/agents/{id}/rollback")
    async def _rollback(id: str, body: _SamplePayload, _db: str = Depends(_feature_db_dep)) -> dict[str, object]:
        return {"id": id, "v": body.version}

    test_app.include_router(router)
    client: Final = TestClient(test_app)

    if gate_mode == "off_bad_input":
        if method == "POST":
            resp = client.request(method, path, content=b"{not-json", headers={"content-type": "application/json"})
        else:
            resp = client.request(method, f"{path}?limit=not-an-int")
    else:
        resp = client.request(method, path, json={"version": 1} if method == "POST" else None)

    unknown_resp: Final = client.request(method, "/v1/does_not_exist_control")
    assert resp.status_code == 404
    assert resp.json() == unknown_resp.json() == {"detail": "Not Found"}
    assert db_calls == []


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
