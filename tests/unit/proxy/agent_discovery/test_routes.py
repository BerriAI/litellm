from typing import Final

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from litellm.proxy._lazy_features import attach_lazy_features
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth


@pytest.mark.parametrize("disable_lazy_routes", ("false", "true"))
@pytest.mark.parametrize("path", ("/v1/agents/discovery/inventory", "/v1/agents/discovery/sources"))
def test_first_discovery_request_is_authenticated_and_reaches_discovery(
    monkeypatch: pytest.MonkeyPatch, disable_lazy_routes: str, path: str
) -> None:
    monkeypatch.setenv("LITELLM_DISABLE_LAZY_ROUTES", disable_lazy_routes)

    def refuse() -> UserAPIKeyAuth:
        raise HTTPException(401)

    def admin() -> UserAPIKeyAuth:
        return UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="operator")

    def member() -> UserAPIKeyAuth:
        return UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="member")

    for caller, expected in (
        (refuse, (401, "Unauthorized")),
        (member, (403, "Proxy administrator required")),
        (admin, (404, "Discovery disabled")),
    ):
        app = FastAPI()
        attach_lazy_features(app)
        app.dependency_overrides[user_api_key_auth] = caller
        with TestClient(app) as client:
            response = client.get(path)
        assert (response.status_code, response.json()["detail"]) == expected


def test_an_agent_named_discovery_still_reaches_the_agents_routes(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "prisma_client", None)
    app: Final = FastAPI()
    attach_lazy_features(app)
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
    with TestClient(app) as client:
        response: Final = client.get("/v1/agents/discovery")
    assert (response.status_code, response.json()["detail"]) == (500, "Prisma client not initialized")
