from __future__ import annotations

import copy
from collections.abc import Iterator, Mapping
from typing import Final

import pytest
from fastapi import APIRouter, Depends, FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel

from litellm.proxy._types import ConfigGeneralSettings
from litellm.proxy.agent_endpoints.change_request_flag import (
    ENABLE_CHANGE_REQUESTS_SETTING,
    ChangeRequestGatedRoute,
    ChangeRequestOperation,
    change_requests_enabled,
    classify_change_request_route,
    filter_change_request_openapi_schema,
    is_change_request_path,
    is_change_request_route,
    parse_enable_change_requests,
    require_change_requests_enabled,
)
from litellm.proxy.common_utils.custom_openapi_spec import JsonObject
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
    validated: Final = ConfigGeneralSettings.model_validate({ENABLE_CHANGE_REQUESTS_SETTING: raw_value})
    assert validated.enable_change_requests is expected
    assert parse_enable_change_requests(raw_value) is expected
    assert change_requests_enabled({ENABLE_CHANGE_REQUESTS_SETTING: raw_value}) is expected


@pytest.mark.parametrize("invalid_value", [None, "", " on ", "maybe", 2, -1, [], {}])
def test_invalid_or_unreadable_flag_values_fail_closed(invalid_value: object) -> None:
    assert parse_enable_change_requests(invalid_value) is False
    assert change_requests_enabled({ENABLE_CHANGE_REQUESTS_SETTING: invalid_value}) is False


def test_default_off_and_unreadable_settings_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    assert ConfigGeneralSettings().enable_change_requests is False
    assert change_requests_enabled({}) is False
    assert change_requests_enabled(_UnreadableMapping()) is False

    def _raise_unreadable() -> Mapping[str, object]:
        raise RuntimeError("corrupt settings")

    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings_view", _raise_unreadable)
    assert change_requests_enabled() is False
    with pytest.raises(HTTPException) as exc_info:
        require_change_requests_enabled()
    assert exc_info.value.status_code == 404
    assert exc_info.value.detail == "Not Found"


def test_yaml_and_db_settings_store_aliases_and_precedence() -> None:
    store: Final = SettingsStore("general_settings", managed_db_keys=frozenset({ENABLE_CHANGE_REQUESTS_SETTING}))
    assert change_requests_enabled(store) is False

    store.apply_db_row("general_settings", {ENABLE_CHANGE_REQUESTS_SETTING: True})
    assert change_requests_enabled(store) is True

    store.load_yaml({ENABLE_CHANGE_REQUESTS_SETTING: "off"})
    assert change_requests_enabled(store) is False

    store.load_yaml({ENABLE_CHANGE_REQUESTS_SETTING: "on"})
    store.apply_db_row("general_settings", {ENABLE_CHANGE_REQUESTS_SETTING: False})
    assert change_requests_enabled(store) is True


@pytest.mark.parametrize(
    ("path", "method", "expected"),
    [
        ("/v1/change_requests", "POST", "propose"),
        ("/v1/change_requests/", "post", "propose"),
        ("/v1/change_requests", "GET", "list"),
        ("/v1/change_requests/{id}", "GET", "get"),
        ("/v1/change_requests/cr-123", "GET", "get"),
        ("/v1/change_requests/{id}/decide", "POST", "decide"),
        ("/v1/change_requests/cr-123/decide", "post", "decide"),
        ("/v1/change_requests/{id}/withdraw", "POST", "withdraw"),
        ("/v1/change_requests/cr-123/withdraw", "POST", "withdraw"),
        ("/v1/agents/{id}/rollback", "POST", "rollback"),
        ("/v1/agents/agent-1/rollback", "POST", "rollback"),
        ("/v1/change_requests", "DELETE", None),
        ("/v1/change_requests/cr-123", "POST", None),
        ("/v1/change_requests/cr-123/decide", "GET", None),
        ("/v1/change_requests/cr-123/withdraw", "GET", None),
        ("/v1/change_requests//decide", "POST", None),
        ("/v1/change_requests/./decide", "POST", None),
        ("/v1/change_requests/../decide", "POST", None),
        ("/v1/agents/agent-1/rollback", "GET", None),
        ("/v1/agents/agent-1", "GET", None),
        ("/v1/agents", "POST", None),
        ("v1/change_requests", "GET", None),
        ("//v1/change_requests", "GET", None),
    ],
)
def test_classify_change_request_route(path: str, method: str, expected: ChangeRequestOperation | None) -> None:
    assert classify_change_request_route(path, method) == expected
    assert is_change_request_route(path, method) is (expected is not None)


def test_is_change_request_path() -> None:
    for path in (
        "/v1/change_requests",
        "/v1/change_requests/{id}",
        "/v1/change_requests/{id}/decide",
        "/v1/change_requests/{id}/withdraw",
        "/v1/agents/{id}/rollback",
    ):
        assert is_change_request_path(path) is True
    for path in ("/v1/agents", "/v1/agents/{id}", "/v1/chat/completions", "/v1/change_requests//decide"):
        assert is_change_request_path(path) is False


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


def _sample_openapi_schema() -> JsonObject:
    return {
        "openapi": "3.1.0",
        "info": {"title": "LiteLLM", "version": "1.0"},
        "tags": [
            {"name": "agents", "description": "Agents"},
            {"name": "change_requests", "description": "Agent change requests"},
        ],
        "paths": {
            "/v1/agents": {
                "get": {
                    "tags": ["agents"],
                    "responses": {
                        "200": {"content": {"application/json": {"schema": {"$ref": "#/components/schemas/Agent"}}}},
                        "422": {
                            "content": {
                                "application/json": {"schema": {"$ref": "#/components/schemas/HTTPValidationError"}}
                            }
                        },
                    },
                }
            },
            "/v1/change_requests": {
                "post": {
                    "tags": ["change_requests"],
                    "requestBody": {
                        "content": {"application/json": {"schema": {"$ref": "#/components/schemas/ProposeRequest"}}}
                    },
                    "responses": {
                        "201": {"content": {"application/json": {"schema": {"$ref": "#/components/schemas/Proposal"}}}},
                        "422": {
                            "content": {
                                "application/json": {"schema": {"$ref": "#/components/schemas/HTTPValidationError"}}
                            }
                        },
                    },
                },
                "get": {
                    "tags": ["change_requests"],
                    "responses": {
                        "200": {"content": {"application/json": {"schema": {"$ref": "#/components/schemas/Proposal"}}}},
                    },
                },
            },
            "/v1/change_requests/{id}": {
                "get": {
                    "tags": ["change_requests"],
                    "responses": {"200": {"description": "OK"}},
                }
            },
            "/v1/change_requests/{id}/decide": {
                "post": {
                    "tags": ["change_requests"],
                    "requestBody": {
                        "content": {"application/json": {"schema": {"$ref": "#/components/schemas/DecideRequest"}}}
                    },
                    "responses": {"200": {"description": "OK"}},
                }
            },
            "/v1/change_requests/{id}/withdraw": {
                "post": {
                    "tags": ["change_requests"],
                    "responses": {"200": {"description": "OK"}},
                }
            },
            "/v1/agents/{id}/rollback": {
                "post": {
                    "tags": ["change_requests"],
                    "requestBody": {
                        "content": {"application/json": {"schema": {"$ref": "#/components/schemas/RollbackRequest"}}}
                    },
                    "responses": {"200": {"description": "OK"}},
                }
            },
        },
        "components": {
            "schemas": {
                "Agent": {"type": "object"},
                "HTTPValidationError": {
                    "type": "object",
                    "properties": {"detail": {"$ref": "#/components/schemas/ValidationError"}},
                },
                "ValidationError": {"type": "object"},
                "ProposeRequest": {
                    "type": "object",
                    "properties": {"change": {"$ref": "#/components/schemas/AgentChangeInput"}},
                },
                "AgentChangeInput": {
                    "type": "object",
                    "properties": {"nested": {"$ref": "#/components/schemas/AgentChangeInput"}},
                },
                "Proposal": {"type": "object"},
                "DecideRequest": {"type": "object"},
                "RollbackRequest": {"type": "object"},
            }
        },
    }


def test_filter_openapi_schema_omits_paths_orphaned_components_and_tags_when_off() -> None:
    original: Final = _sample_openapi_schema()
    snapshot: Final = copy.deepcopy(original)

    filtered: Final = filter_change_request_openapi_schema(original, enabled=False)

    assert original == snapshot
    paths: Final = filtered["paths"]
    assert isinstance(paths, Mapping)
    assert list(paths.keys()) == ["/v1/agents"]
    components: Final = filtered["components"]
    assert isinstance(components, Mapping)
    schemas: Final = components["schemas"]
    assert isinstance(schemas, Mapping)
    assert set(schemas.keys()) == {"Agent", "HTTPValidationError", "ValidationError"}
    assert filtered["tags"] == [{"name": "agents", "description": "Agents"}]

    passthrough: Final = filter_change_request_openapi_schema(original, enabled=True)
    assert passthrough is original


def test_bind_general_settings_store_invalidates_openapi_cache_on_flag_flip() -> None:
    from litellm.proxy import proxy_server

    previous_store: Final = proxy_server.general_settings
    previous_schema: Final = proxy_server.app.openapi_schema
    previous_flag: Final[object] = getattr(proxy_server.app.state, "_change_requests_enabled", False)
    try:
        store: Final = SettingsStore("general_settings", managed_db_keys=frozenset({ENABLE_CHANGE_REQUESTS_SETTING}))
        proxy_server._bind_general_settings_store(store)
        proxy_server.app.openapi_schema = {"openapi": "3.1.0", "paths": {}}

        proxy_server._bind_general_settings_store(store)
        assert proxy_server.app.openapi_schema is not None

        store.apply_db_row("general_settings", {ENABLE_CHANGE_REQUESTS_SETTING: True})
        proxy_server._bind_general_settings_store(store)
        assert proxy_server.app.openapi_schema is None
        assert proxy_server._openapi_inputs().change_requests_enabled is True
    finally:
        proxy_server.general_settings = previous_store
        proxy_server.app.openapi_schema = previous_schema
        proxy_server.app.state._change_requests_enabled = previous_flag
