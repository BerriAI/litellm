from datetime import datetime, timezone

import jwt
import pytest
from starlette.datastructures import FormData
from starlette.requests import Request

from litellm.constants import LITELLM_PROXY_ADMIN_NAME
from litellm.proxy import proxy_server
from litellm.proxy._types import hash_token
from litellm.proxy.auth import connected_app_browser
from litellm.proxy.auth.connected_app_oauth import (
    InvalidRequest,
    _form_spec,
    advertised_capability,
    capability,
    initialize_local_qualification,
)
from litellm.proxy.mcp_server.byok_oauth_endpoints import session_identity_from_cookie


@pytest.mark.parametrize(
    ("claims", "connected_ok", "byok_ok"),
    [
        pytest.param({}, True, True, id="sso"),
        pytest.param({"login_method": "username_password"}, True, True, id="password"),
        pytest.param({"login_method": "SSO"}, False, False, id="invalid-method"),
        pytest.param({"user_id": LITELLM_PROXY_ADMIN_NAME}, False, True, id="built-in-admin"),
        pytest.param({"key": None}, False, True, id="missing-key"),
        pytest.param({"key": "<EXPERIMENTAL_SESSION>"}, False, True, id="experimental-key"),
        pytest.param({"password_reset_required": True}, False, True, id="reset-required"),
        pytest.param({"type": "byok_session"}, False, False, id="byok-token"),
        pytest.param({"type": "other"}, False, True, id="typed-token"),
        pytest.param({"exp": 0}, False, False, id="expired"),
        pytest.param({"exp": "4070908800"}, False, True, id="non-integer-expiry"),
        pytest.param({"exp": None}, False, False, id="missing-expiry"),
    ],
)
def test_connected_and_byok_share_ui_cookie_decoder_without_sharing_policy(monkeypatch, claims, connected_ok, byok_ok):
    signing_key = "browser-session-test-signing-material"
    monkeypatch.setattr(proxy_server, "master_key", signing_key)
    payload = {
        "user_id": "named-user",
        "key": "".join(("sk", "-", "dashboard-session")),
        "login_method": "sso",
        "exp": 4070908800,
        **claims,
    }
    if payload["exp"] is None:
        del payload["exp"]
    token = jwt.encode(payload, signing_key, algorithm="HS256")
    request = Request({"type": "http", "headers": [(b"cookie", f"token={token}".encode())]})

    assert session_identity_from_cookie(request) == ((payload["user_id"], payload["key"]) if byok_ok else (None, None))
    assert connected_app_browser._browser_identity(request) == (
        (
            payload["user_id"],
            hash_token(payload["key"]),
            payload["login_method"],
            datetime.fromtimestamp(payload["exp"], timezone.utc),
        )
        if connected_ok
        else None
    )


@pytest.mark.asyncio
async def test_connected_discovery_stays_unadvertised_when_enabled_before_release(monkeypatch):
    monkeypatch.delenv("LITELLM_CONNECTED_APPS_QUALIFICATION_MODE", raising=False)
    monkeypatch.setattr(proxy_server, "general_settings", {"enable_connected_apps": True})
    assert await advertised_capability() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("host", ["gateway.example", "localhost.example", "127.0.0.2"])
async def test_connected_local_qualification_refuses_non_loopback_startup(monkeypatch, host):
    monkeypatch.setenv("LITELLM_CONNECTED_APPS_QUALIFICATION_MODE", "local")
    monkeypatch.setenv("PROXY_BASE_URL", f"https://{host}:45443")
    monkeypatch.setattr(proxy_server, "general_settings", {"enable_connected_apps": True})
    with pytest.raises(RuntimeError, match="requires an HTTPS loopback PROXY_BASE_URL"):
        await initialize_local_qualification("startup-digest")
    assert await advertised_capability() is None


def test_connected_pairing_does_not_mark_qualification_without_startup_opt_in(monkeypatch):
    issuer = "https://localhost:45443"
    monkeypatch.setenv("LITELLM_CONNECTED_APPS_QUALIFICATION_MODE", "local")
    assert "qualification" not in capability(issuer, "gateway")


@pytest.mark.asyncio
async def test_connected_local_qualification_cannot_enable_the_feature(monkeypatch):
    monkeypatch.setenv("LITELLM_CONNECTED_APPS_QUALIFICATION_MODE", "local")
    monkeypatch.setenv("PROXY_BASE_URL", "https://localhost:45443")
    monkeypatch.setattr(proxy_server, "general_settings", {"enable_connected_apps": False})
    await initialize_local_qualification(None)
    assert await advertised_capability() is None


@pytest.mark.asyncio
async def test_connected_local_qualification_requires_startup_fingerprint(monkeypatch):
    monkeypatch.setenv("LITELLM_CONNECTED_APPS_QUALIFICATION_MODE", "local")
    monkeypatch.setenv("PROXY_BASE_URL", "https://localhost:45443")
    monkeypatch.setattr(proxy_server, "general_settings", {"enable_connected_apps": True})
    with pytest.raises(RuntimeError, match="requires a fingerprinted startup configuration"):
        await initialize_local_qualification(None)
    assert await advertised_capability() is None


@pytest.mark.parametrize("invalid_field", [("scope", "identity:read"), ("resource", "https://other.example")])
def test_connected_refresh_rejects_scope_override_and_duplicate_resource(invalid_field):
    fields = [
        ("grant_type", "refresh_token"),
        ("resource", "https://gateway.example"),
        ("refresh_token", "llmca_rt_" + "A" * 43),
        ("client_id", "llmca_client_" + "A" * 43),
        ("client_assertion", "assertion"),
        ("client_assertion_type", "urn:ietf:params:oauth:client-assertion-type:jwt-bearer"),
    ]
    assert _form_spec(FormData(fields), "token") == dict(fields)
    with pytest.raises(InvalidRequest):
        _form_spec(FormData([*fields, invalid_field]), "token")
