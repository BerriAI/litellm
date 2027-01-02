import asyncio
from typing import Final
from uuid import uuid4

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_discovery.api import router
from litellm.proxy.agent_discovery.database import Store
from litellm.proxy.agent_discovery.records import Conflict, Unavailable, Unconfigured
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from tests.unit.proxy.agent_endpoints.discovery_switch import switch_discovery

SOURCE: Final = "/v1/agents/discovery/sources/00000000-0000-4000-8000-000000000001"


async def no_credential(name: str) -> None:
    return None


@pytest.fixture(autouse=True)
def discovery_on(monkeypatch: pytest.MonkeyPatch) -> None:
    switch_discovery(monkeypatch, True)


def client(role: LitellmUserRoles, failure: Exception) -> TestClient:
    def connection() -> tuple[str, str | None]:
        raise failure

    app: Final = FastAPI()
    app.include_router(router)
    app.state.discovery = Store(connection, asyncio.Semaphore(2), no_credential)
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_role=role)
    return TestClient(app)


@pytest.mark.parametrize(
    ("failure", "status", "code"),
    [
        (ValueError(), 400, "invalid_input"),
        (KeyError(), 404, "unknown_source"),
        (Unconfigured(), 404, "unknown_source"),
        (Conflict("duplicate_source"), 409, "duplicate_source"),
        (Conflict("source_changed"), 409, "source_changed"),
        (Conflict("scanning_stopped"), 409, "scanning_stopped"),
        (Conflict("source_inactive"), 409, "source_inactive"),
        (Conflict("inventory_changed"), 409, "inventory_changed"),
        (Unavailable(), 503, "unavailable"),
        (OSError(), 503, "unavailable"),
    ],
)
def test_each_refusal_has_a_code(failure: Exception, status: int, code: str) -> None:
    response: Final = client(LitellmUserRoles.PROXY_ADMIN, failure).post(SOURCE + "/sync")
    assert (response.status_code, response.json()["detail"]["code"]) == (status, code)
    assert response.json()["detail"].keys() == {"code", "message"}
    assert response.headers["cache-control"] == "no-store"


@pytest.mark.parametrize(
    ("role", "path", "status", "code"),
    [
        (LitellmUserRoles.INTERNAL_USER, SOURCE + "/sync", 403, "forbidden"),
        (LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY, SOURCE + "/sync", 403, "forbidden"),
        (LitellmUserRoles.PROXY_ADMIN, "/v1/agents/discovery/sources/not-a-uuid/sync", 400, "invalid_input"),
    ],
)
def test_a_refusal_before_the_database_has_a_code(role: LitellmUserRoles, path: str, status: int, code: str) -> None:
    response: Final = client(role, Unavailable()).post(path)
    assert (response.status_code, response.json()["detail"]["code"]) == (status, code)
    assert response.headers["cache-control"] == "no-store"


def test_an_authentication_failure_keeps_its_own_shape() -> None:
    def refuse() -> UserAPIKeyAuth:
        raise HTTPException(401, "who")

    app: Final = FastAPI()
    app.include_router(router)
    app.state.discovery = Store(lambda: ("", None), asyncio.Semaphore(2), no_credential)
    app.dependency_overrides[user_api_key_auth] = refuse
    response: Final = TestClient(app).post(SOURCE + "/sync")
    assert (response.status_code, response.json()) == (401, {"detail": "who"})
    assert response.headers["cache-control"] == "no-store"
