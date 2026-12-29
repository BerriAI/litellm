import time
from typing import Any

import jwt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from litellm.proxy._types import LitellmUserRoles, SpecialHeaders, UserAPIKeyAuth
from litellm.proxy.middleware.public_endpoints_auth_middleware import (
    PublicAccessPolicy,
    PublicEndpointsAuthMiddleware,
    resolve_public_access_policies,
)

TEST_MASTER_KEY = "sk-master-test-secret-key-1234567890"


def _mint_ui_cookie(
    *,
    secret: str = TEST_MASTER_KEY,
    user_id: str = "user-1",
    user_role: str = LitellmUserRoles.INTERNAL_USER.value,
    login_method: str = "username_password",
    exp_offset: int = 3600,
    include_exp: bool = True,
    token_type: str | None = None,
    session_key: str | None = "sk-session-123",
) -> str:
    payload: dict[str, Any] = {
        "user_id": user_id,
        "user_role": user_role,
        "login_method": login_method,
    }
    if include_exp:
        payload["exp"] = int(time.time()) + exp_offset
    if token_type is not None:
        payload["type"] = token_type
    if session_key is not None:
        payload["key"] = session_key
    return jwt.encode(payload, secret, algorithm="HS256")


def _build_app(settings: dict[str, object], master_key: str | None = TEST_MASTER_KEY) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(
        PublicEndpointsAuthMiddleware,
        general_settings_getter=lambda: settings,
        master_key_getter=lambda: master_key,
    )

    @app.get("/")
    async def scalar_docs():
        return {"surface": "docs"}

    @app.get("/swagger")
    async def swagger_docs():
        return {"surface": "swagger"}

    @app.get("/openapi.json")
    async def openapi_schema():
        return {"openapi": "3.1.0"}

    @app.get("/routes")
    async def routes_list():
        return {"routes": []}

    @app.get("/public/litellm_model_cost_map")
    async def cost_map():
        return {"models": {}}

    @app.post("/public/artifact/upload")
    async def artifact_upload():
        return {"uploaded": True}

    @app.options("/public/litellm_model_cost_map")
    async def cost_map_options():
        return {"ok": True}

    @app.get("/health/liveliness")
    async def health():
        return {"status": "alive"}

    @app.get("/ui")
    async def ui():
        return {"ui": True}

    return app


def test_default_policy_allows_anyone(monkeypatch):
    monkeypatch.delenv("LITELLM_PUBLIC_ENDPOINTS_ACCESS", raising=False)
    monkeypatch.delenv("LITELLM_API_DOCS_ACCESS", raising=False)
    client = TestClient(_build_app({}))

    for path in ("/", "/swagger", "/openapi.json", "/routes", "/public/litellm_model_cost_map"):
        resp = client.get(path)
        assert resp.status_code == 200, f"Expected 200 on {path}, got {resp.status_code}"


@pytest.mark.parametrize("policy_value", ["disabled", "nobody"])
def test_disabled_policy_returns_404_and_preserves_health_and_ui(policy_value, monkeypatch):
    monkeypatch.delenv("LITELLM_PUBLIC_ENDPOINTS_ACCESS", raising=False)
    monkeypatch.delenv("LITELLM_API_DOCS_ACCESS", raising=False)
    client = TestClient(_build_app({"public_endpoints_access": policy_value}))

    for path in ("/", "/swagger", "/openapi.json", "/routes", "/public/litellm_model_cost_map"):
        resp = client.get(path)
        assert resp.status_code == 404, f"Expected 404 on {path}, got {resp.status_code}"

    assert client.get("/health/liveliness").status_code == 200
    assert client.get("/ui").status_code == 200


def test_invalid_policy_fails_closed_to_disabled(monkeypatch):
    monkeypatch.delenv("LITELLM_PUBLIC_ENDPOINTS_ACCESS", raising=False)
    monkeypatch.delenv("LITELLM_API_DOCS_ACCESS", raising=False)
    public_policy, docs_policy = resolve_public_access_policies({"public_endpoints_access": "typo_open"})
    assert public_policy == PublicAccessPolicy.DISABLED
    assert docs_policy == PublicAccessPolicy.DISABLED

    client = TestClient(_build_app({"public_endpoints_access": "typo_open"}))
    assert client.get("/routes").status_code == 404
    assert client.get("/openapi.json").status_code == 404


def test_authenticated_policy_blocks_unauthenticated_and_allows_master_key_and_virtual_key(monkeypatch):
    monkeypatch.delenv("LITELLM_PUBLIC_ENDPOINTS_ACCESS", raising=False)
    monkeypatch.delenv("LITELLM_API_DOCS_ACCESS", raising=False)
    seen_paths: list[str] = []

    async def fake_user_api_key_auth(request, api_key, **kwargs):
        await request.body()
        seen_paths.append(request.url.path)
        if api_key == "Bearer sk-valid-user":
            return UserAPIKeyAuth(
                api_key="sk-valid-user",
                user_id="u-1",
                user_role=LitellmUserRoles.INTERNAL_USER,
            )
        raise ValueError("Invalid API key")

    monkeypatch.setattr(
        "litellm.proxy.middleware.public_endpoints_auth_middleware.user_api_key_auth",
        fake_user_api_key_auth,
    )

    client = TestClient(_build_app({"public_endpoints_access": "authenticated"}))

    # Unauthenticated requests get 401 with WWW-Authenticate
    for path in ("/", "/openapi.json", "/routes", "/public/litellm_model_cost_map"):
        resp = client.get(path)
        assert resp.status_code == 401
        assert resp.headers.get("www-authenticate") == "Bearer"

    # Master key succeeds
    assert client.get("/routes", headers={"Authorization": f"Bearer {TEST_MASTER_KEY}"}).status_code == 200
    assert (
        client.get(
            "/public/litellm_model_cost_map",
            headers={SpecialHeaders.custom_litellm_api_key.value: TEST_MASTER_KEY},
        ).status_code
        == 200
    )

    # Valid virtual key succeeds, uses non-public probe path, and replays body on POST
    assert client.get("/openapi.json", headers={"Authorization": "Bearer sk-valid-user"}).status_code == 200
    assert (
        client.post(
            "/public/artifact/upload",
            headers={"Authorization": "Bearer sk-valid-user"},
            json={"hello": "world"},
        ).status_code
        == 200
    )
    assert seen_paths and all(p == "/v1/models" for p in seen_paths)

    # Invalid key gets 401
    assert client.get("/routes", headers={"Authorization": "Bearer sk-invalid"}).status_code == 401

    # CORS preflight passes through
    assert client.options("/public/litellm_model_cost_map").status_code == 200

    # Health probe remains public
    assert client.get("/health/liveliness").status_code == 200


def test_authenticated_and_admin_only_ui_session_cookies(monkeypatch):
    monkeypatch.delenv("LITELLM_PUBLIC_ENDPOINTS_ACCESS", raising=False)
    monkeypatch.delenv("LITELLM_API_DOCS_ACCESS", raising=False)

    async def fake_live(session_key, request):
        return session_key != "sk-revoked"

    monkeypatch.setattr(
        "litellm.proxy.mcp_server.byok_oauth_endpoints._session_key_is_live",
        fake_live,
    )

    auth_client = TestClient(_build_app({"public_endpoints_access": "authenticated"}))

    # Valid non-admin UI cookie works under authenticated
    user_cookie = _mint_ui_cookie(user_role=LitellmUserRoles.INTERNAL_USER.value)
    assert auth_client.get("/", cookies={"token": user_cookie}).status_code == 200
    assert auth_client.get("/public/litellm_model_cost_map", cookies={"token": user_cookie}).status_code == 200

    # Expired, forged, missing-exp, byok_session, and revoked cookies are rejected (401)
    assert auth_client.get("/", cookies={"token": _mint_ui_cookie(exp_offset=-10)}).status_code == 401
    assert auth_client.get("/", cookies={"token": _mint_ui_cookie(secret="wrong-secret")}).status_code == 401
    assert auth_client.get("/", cookies={"token": _mint_ui_cookie(include_exp=False)}).status_code == 401
    assert auth_client.get("/", cookies={"token": _mint_ui_cookie(token_type="byok_session")}).status_code == 401
    assert auth_client.get("/", cookies={"token": _mint_ui_cookie(session_key="sk-revoked")}).status_code == 401

    # Under admin_only, non-admin cookie gets 403 while admin cookie gets 200
    admin_client = TestClient(_build_app({"public_endpoints_access": "admin_only"}))
    assert admin_client.get("/", cookies={"token": user_cookie}).status_code == 403

    admin_cookie = _mint_ui_cookie(user_role=LitellmUserRoles.PROXY_ADMIN.value)
    assert admin_client.get("/", cookies={"token": admin_cookie}).status_code == 200
    assert admin_client.get("/routes", cookies={"token": admin_cookie}).status_code == 200


def test_admin_only_policy_with_api_keys(monkeypatch):
    monkeypatch.delenv("LITELLM_PUBLIC_ENDPOINTS_ACCESS", raising=False)
    monkeypatch.delenv("LITELLM_API_DOCS_ACCESS", raising=False)

    async def fake_user_api_key_auth(request, api_key, **kwargs):
        if api_key == "Bearer sk-internal":
            return UserAPIKeyAuth(
                api_key="sk-internal",
                user_id="u-internal",
                user_role=LitellmUserRoles.INTERNAL_USER,
            )
        if api_key == "Bearer sk-admin":
            return UserAPIKeyAuth(
                api_key="sk-admin",
                user_id="u-admin",
                user_role=LitellmUserRoles.PROXY_ADMIN,
            )
        raise ValueError("Invalid API key")

    monkeypatch.setattr(
        "litellm.proxy.middleware.public_endpoints_auth_middleware.user_api_key_auth",
        fake_user_api_key_auth,
    )

    client = TestClient(_build_app({"public_endpoints_access": "admin_only"}))

    assert client.get("/routes").status_code == 401
    assert client.get("/routes", headers={"Authorization": "Bearer sk-internal"}).status_code == 403
    assert client.get("/routes", headers={"Authorization": "Bearer sk-admin"}).status_code == 200
    assert client.get("/routes", headers={"Authorization": f"Bearer {TEST_MASTER_KEY}"}).status_code == 200


def test_separate_api_docs_access_override_and_env_vars(monkeypatch):
    monkeypatch.setenv("LITELLM_PUBLIC_ENDPOINTS_ACCESS", "authenticated")
    monkeypatch.setenv("LITELLM_API_DOCS_ACCESS", "disabled")

    client = TestClient(_build_app({}))

    # Docs are disabled (404) even with master key
    assert client.get("/", headers={"Authorization": f"Bearer {TEST_MASTER_KEY}"}).status_code == 404
    assert client.get("/openapi.json", headers={"Authorization": f"Bearer {TEST_MASTER_KEY}"}).status_code == 404
    assert client.get("/swagger", headers={"Authorization": f"Bearer {TEST_MASTER_KEY}"}).status_code == 404

    # Public endpoints require authentication (401 without key, 200 with master key)
    assert client.get("/public/litellm_model_cost_map").status_code == 401
    assert (
        client.get("/public/litellm_model_cost_map", headers={"Authorization": f"Bearer {TEST_MASTER_KEY}"}).status_code
        == 200
    )
    assert client.get("/routes").status_code == 401
    assert client.get("/routes", headers={"Authorization": f"Bearer {TEST_MASTER_KEY}"}).status_code == 200
