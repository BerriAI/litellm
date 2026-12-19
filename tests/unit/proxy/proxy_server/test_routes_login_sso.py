"""Pin tests for proxy_server.py login/SSO routes (PR3).

Routes covered:
- GET /fallback/login
- POST /login
- POST /v2/login
- POST /v3/login
- POST /v3/login/exchange
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi.testclient import TestClient

from .conftest import normalize

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _install_login_mocks(monkeypatch, raise_on_auth: bool = False) -> None:
    """Patch authenticate_user + create_ui_token_object at their import paths.

    Both /login, /v2/login and /v3/login do a *local* (in-function) import of
    these helpers, so we patch the module they live in.
    """
    from litellm.proxy import proxy_server as ps

    async def _fake_auth(username, password, master_key, prisma_client, throttle=None, general_settings=None):
        if raise_on_auth:
            raise Exception("boom-auth-failure")
        fake = MagicMock()
        fake.user_id = "u-1"
        fake.user_email = "test@example.invalid"
        fake.user_role = "proxy_admin"
        fake.key = "sk-fake-ui-key"
        return fake

    def _fake_token_object(login_result, general_settings, premium_user):
        return {
            "user_id": "u-1",
            "user_email": "test@example.invalid",
            "user_role": "proxy_admin",
            "premium_user": premium_user,
            "key": "sk-fake-ui-key",
        }

    monkeypatch.setattr("litellm.proxy.auth.login_utils.authenticate_user", _fake_auth)
    monkeypatch.setattr("litellm.proxy.auth.login_utils.create_ui_token_object", _fake_token_object)
    monkeypatch.setattr(ps, "master_key", "sk-test-master")
    monkeypatch.setattr(ps, "general_settings", {})
    monkeypatch.setattr(ps, "premium_user", False)


# ---------------------------------------------------------------------------
# GET /fallback/login
# ---------------------------------------------------------------------------


def test_fallback_login_opens_the_dashboard_login_page_with_the_sso_redirect_off(client):
    response = client.get("/fallback/login", follow_redirects=False)
    client.cookies.clear()
    assert response.status_code == 303
    assert response.headers["location"].endswith("/ui/login")
    assert "litellm_sso_fallback=1" in response.headers["set-cookie"]


@pytest.mark.parametrize(
    ("cookies", "expected"),
    [pytest.param({}, True, id="normal_visit"), pytest.param({"litellm_sso_fallback": "1"}, False, id="fallback")],
)
def test_ui_config_only_auto_redirects_to_sso_outside_a_fallback_visit(client, monkeypatch, cookies, expected):
    monkeypatch.setenv("AUTO_REDIRECT_UI_LOGIN_TO_SSO", "true")
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "client-id")
    client.cookies.clear()
    response = client.get(
        "/.well-known/litellm-ui-config",
        headers={"cookie": "; ".join(f"{name}={value}" for name, value in cookies.items())} if cookies else {},
    )
    assert response.status_code == 200
    assert response.json()["auto_redirect_to_sso"] is expected


def test_fallback_login_invalid_method_405(client):
    """POST against the GET-only /fallback/login is rejected (error path)."""
    response = client.post("/fallback/login")
    assert response.status_code == 405
    body = response.json() if response.headers.get("content-type", "").startswith("application/json") else {}
    assert isinstance(body, dict)


# ---------------------------------------------------------------------------
# POST /login
# ---------------------------------------------------------------------------


def test_login_form_success_redirects_with_token_cookie(client, monkeypatch):
    """Pin: POST /login with valid form returns a 303 redirect to /ui and
    sets the 'token' cookie."""
    _install_login_mocks(monkeypatch)
    response = client.post(
        "/login",
        data={"username": "admin", "password": "password"},
        follow_redirects=False,
    )
    location = response.headers.get("location", "")
    set_cookie = response.headers.get("set-cookie", "")
    shape = {
        "status": response.status_code,
        "location_has_ui": "/ui" in location,
        "location_has_login_success": "login=success" in location,
        "has_token_cookie": "token=" in set_cookie,
    }
    assert shape == {
        "status": 303,
        "location_has_ui": True,
        "location_has_login_success": True,
        "has_token_cookie": True,
    }


def test_login_form_authenticate_raises_500(client, monkeypatch):
    """Error path: authenticate_user raising causes a 500 (handler has no try/except)."""
    _install_login_mocks(monkeypatch, raise_on_auth=True)
    response = client.post(
        "/login",
        data={"username": "admin", "password": "wrong"},
        follow_redirects=False,
    )
    # raise_server_exceptions=False -> TestClient returns 500 with body
    assert response.status_code == 500
    # Body must be non-empty so a future refactor that drops the error body
    # would trip this gate.
    assert len(response.content) > 0
    assert response.headers.get("content-type") is not None


# ---------------------------------------------------------------------------
# POST /v2/login
# ---------------------------------------------------------------------------


def test_v2_login_success_returns_token_and_redirect(client, monkeypatch):
    """Pin: POST /v2/login returns JSON {redirect_url, token} + sets token cookie."""
    _install_login_mocks(monkeypatch)
    response = client.post(
        "/v2/login",
        json={"username": "admin", "password": "password"},
    )
    assert response.status_code == 200
    assert normalize(response.json(), volatile=frozenset({"token", "redirect_url"})) == {
        "redirect_url": "<VOLATILE>",
        "token": "<VOLATILE>",
    }
    body = response.json()
    set_cookie = response.headers.get("set-cookie", "")
    shape = {
        "redirect_url_has_ui": "/ui" in body.get("redirect_url", ""),
        "redirect_url_has_login_success": "login=success" in body.get("redirect_url", ""),
        "token_in_body": bool(body.get("token")),
        "token_cookie_set": "token=" in set_cookie,
    }
    assert shape == {
        "redirect_url_has_ui": True,
        "redirect_url_has_login_success": True,
        "token_in_body": True,
        "token_cookie_set": True,
    }


def test_v2_login_authenticate_failure_500(client, monkeypatch):
    """Error path: authenticate_user raising -> ProxyException -> 500 with structured error."""
    _install_login_mocks(monkeypatch, raise_on_auth=True)
    response = client.post(
        "/v2/login",
        json={"username": "admin", "password": "wrong"},
    )
    assert response.status_code == 500
    body = response.json()
    # Non-status assertion: response shape should carry an error
    assert "error" in body or "detail" in body
    assert isinstance(body, dict)


# ---------------------------------------------------------------------------
# POST /v3/login
# ---------------------------------------------------------------------------


def test_v3_login_without_control_plane_url_404(client, monkeypatch):
    """Pin: /v3/login is gated on general_settings['control_plane_url'] — 404 when absent."""
    _install_login_mocks(monkeypatch)
    # _install_login_mocks sets general_settings to {} — re-affirm
    from litellm.proxy import proxy_server as ps

    monkeypatch.setattr(ps, "general_settings", {})

    response = client.post(
        "/v3/login",
        json={"username": "admin", "password": "password"},
    )
    assert response.status_code == 404
    body = response.json()
    # Detail carries the structured ProxyException error
    detail = body.get("detail", {})
    if isinstance(detail, dict):
        message = detail.get("error", {})
        if isinstance(message, dict):
            message_str = message.get("message", "")
        else:
            message_str = str(message)
    else:
        message_str = str(detail)
    assert "control_plane_url" in str(body)


def test_v3_login_success_returns_code(client, monkeypatch):
    """Pin: /v3/login with control_plane_url returns {code, expires_in}."""
    from litellm.proxy import proxy_server as ps

    _install_login_mocks(monkeypatch)
    monkeypatch.setattr(ps, "general_settings", {"control_plane_url": "https://cp.example.invalid"})
    # Force the local (non-redis) cache path
    monkeypatch.setattr(ps, "redis_usage_cache", None)
    fake_cache = MagicMock()
    fake_cache.async_set_cache = AsyncMock()
    monkeypatch.setattr(ps, "sso_flow_cache", fake_cache)

    response = client.post(
        "/v3/login",
        json={"username": "admin", "password": "password"},
    )
    assert response.status_code == 200
    body = response.json()
    # Strong assertion via normalize with extended volatile set ("code" is volatile)
    assert normalize(body, volatile=frozenset({"code", "expires_in"})) == {
        "code": "<VOLATILE>",
        "expires_in": "<VOLATILE>",
    }
    shape = {
        "has_code": isinstance(body.get("code"), str) and len(body["code"]) > 0,
        "expires_in_60": body.get("expires_in") == 60,
        "cache_set_called": fake_cache.async_set_cache.await_count == 1,
    }
    assert shape == {
        "has_code": True,
        "expires_in_60": True,
        "cache_set_called": True,
    }


def test_v3_login_authenticate_failure_500(client, monkeypatch):
    """Error path: with control_plane_url set, authenticate_user raises -> 500."""
    from litellm.proxy import proxy_server as ps

    _install_login_mocks(monkeypatch, raise_on_auth=True)
    monkeypatch.setattr(ps, "general_settings", {"control_plane_url": "https://cp.example.invalid"})

    response = client.post(
        "/v3/login",
        json={"username": "admin", "password": "wrong"},
    )
    assert response.status_code == 500
    body = response.json()
    assert isinstance(body, dict)
    assert "error" in body or "detail" in body


# ---------------------------------------------------------------------------
# POST /v3/login/exchange
# ---------------------------------------------------------------------------


def test_v3_login_exchange_without_control_plane_url_404(client, monkeypatch):
    """Pin: /v3/login/exchange gated on control_plane_url — 404 when absent."""
    from litellm.proxy import proxy_server as ps

    monkeypatch.setattr(ps, "general_settings", {})

    response = client.post("/v3/login/exchange", json={"code": "abc"})
    assert response.status_code == 404
    body = response.json()
    assert "control_plane_url" in str(body)
    assert isinstance(body, dict)


def test_v3_login_exchange_missing_code_400(client, monkeypatch):
    """Error path: missing 'code' in body -> 400 with 'Missing' message."""
    from litellm.proxy import proxy_server as ps

    monkeypatch.setattr(ps, "general_settings", {"control_plane_url": "https://cp.example.invalid"})

    response = client.post("/v3/login/exchange", json={})
    assert response.status_code == 400
    body = response.json()
    assert isinstance(body, dict)
    assert "Missing" in str(body) or "code" in str(body)


def test_v3_login_exchange_invalid_code_401(client, monkeypatch):
    """Error path: code that isn't in cache -> 401 'Invalid or expired'."""
    from litellm.proxy import proxy_server as ps

    monkeypatch.setattr(ps, "general_settings", {"control_plane_url": "https://cp.example.invalid"})
    monkeypatch.setattr(ps, "redis_usage_cache", None)
    fake_cache = MagicMock()
    fake_cache.async_get_cache = AsyncMock(return_value=None)
    fake_cache.async_delete_cache = AsyncMock()
    monkeypatch.setattr(ps, "sso_flow_cache", fake_cache)

    response = client.post("/v3/login/exchange", json={"code": "nope"})
    assert response.status_code == 401
    body = response.json()
    assert isinstance(body, dict)
    assert "Invalid" in str(body) or "expired" in str(body)


def test_v3_login_exchange_success_returns_token_and_redirect(client, monkeypatch):
    """Pin: valid code -> JSON {token, redirect_url} + token cookie + cache deleted (single-use)."""
    from litellm.proxy import proxy_server as ps

    monkeypatch.setattr(ps, "general_settings", {"control_plane_url": "https://cp.example.invalid"})
    monkeypatch.setattr(ps, "redis_usage_cache", None)

    cached_payload = {
        "token": "jwt-token-xyz",
        "redirect_url": "https://litellm.example.invalid/ui?login=success",
    }
    fake_cache = MagicMock()
    fake_cache.async_get_cache = AsyncMock(return_value=cached_payload)
    fake_cache.async_delete_cache = AsyncMock()
    monkeypatch.setattr(ps, "sso_flow_cache", fake_cache)

    response = client.post("/v3/login/exchange", json={"code": "valid-code"})
    assert response.status_code == 200
    assert normalize(response.json(), volatile=frozenset({"token", "redirect_url"})) == {
        "token": "<VOLATILE>",
        "redirect_url": "<VOLATILE>",
    }
    body = response.json()
    set_cookie = response.headers.get("set-cookie", "")
    shape = {
        "token": body.get("token"),
        "redirect_url": body.get("redirect_url"),
        "token_cookie_set": "token=" in set_cookie,
        "cache_deleted_once": fake_cache.async_delete_cache.await_count == 1,
    }
    assert shape == {
        "token": "jwt-token-xyz",
        "redirect_url": "https://litellm.example.invalid/ui?login=success",
        "token_cookie_set": True,
        "cache_deleted_once": True,
    }


def _sealed_return_to(return_to: str) -> str:
    """The cookie value /sso/key/generate writes: return_to sealed under the master key, never plaintext."""
    from litellm.constants import CP_RETURN_TO_COOKIE_PREFIX
    from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_bearer_token

    return encrypt_bearer_token(return_to, prefix=CP_RETURN_TO_COOKIE_PREFIX)


def test_login_form_ignores_a_plaintext_return_to_cookie(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """A return_to the proxy did not seal (a client-planted or pre-upgrade plaintext cookie) is not
    honored: /login lands on the dashboard and clears the cookie."""
    _install_login_mocks(monkeypatch)
    response: Final = client.post(
        "/login",
        data={"username": "admin", "password": "password"},
        cookies={"litellm_cp_return_to": "/mcp/authorize?client_id=llm_dcrc_abc"},
        follow_redirects=False,
    )
    assert response.status_code == 303
    assert "/ui" in response.headers.get("location", "")
    assert 'litellm_cp_return_to=""' in response.headers.get("set-cookie", "")


def test_login_form_honors_same_origin_return_to_cookie(client, monkeypatch):
    """The aggregate DCR connect flow preserves a same-origin return_to in the litellm_cp_return_to
    cookie; /login must RESUME there after password sign-in instead of dead-ending at the dashboard."""
    _install_login_mocks(monkeypatch)
    return_to = "/mcp/authorize?client_id=llm_dcrc_abc&response_type=code"
    response = client.post(
        "/login",
        data={"username": "admin", "password": "password"},
        cookies={"litellm_cp_return_to": _sealed_return_to(return_to)},
        follow_redirects=False,
    )
    assert response.status_code == 303
    assert response.headers.get("location", "") == return_to  # resumed the connect flow, not the dashboard
    assert "token=" in response.headers.get("set-cookie", "")


def test_login_form_honors_control_plane_return_to_cookie(client, monkeypatch):
    """/login resumes through the SAME resumer the SSO callback uses, so it honors BOTH shapes
    _persist_return_to_cookie is willing to store. Honoring only the relative one silently dropped
    a control-plane return_to and landed the user on the dashboard."""
    import litellm.proxy.proxy_server as ps

    _install_login_mocks(monkeypatch)
    monkeypatch.setitem(ps.general_settings, "control_plane_url", "https://cp.example.com")
    response = client.post(
        "/login",
        data={"username": "admin", "password": "password"},
        cookies={"litellm_cp_return_to": _sealed_return_to("https://cp.example.com/console")},
        follow_redirects=False,
    )
    location = response.headers.get("location", "")
    assert response.status_code == 303
    assert location.startswith("https://cp.example.com/console")
    # Cross-origin arm hands the JWT off via a one-time code rather than a cookie.
    assert "code=" in location and "login=success" in location
    assert "token=" not in response.headers.get("set-cookie", "")


def test_login_form_survives_stale_control_plane_return_to(client, monkeypatch):
    """A stale one-shot cookie must NEVER fail a completed sign-in. The resumer rejects a return_to
    that no longer matches control_plane_url (a config change between the cookie's write and this
    read); the user has already authenticated, so land on the dashboard instead of erroring."""
    import litellm.proxy.proxy_server as ps

    _install_login_mocks(monkeypatch)
    monkeypatch.setitem(ps.general_settings, "control_plane_url", "https://new-cp.example.com")
    response = client.post(
        "/login",
        data={"username": "admin", "password": "password"},
        cookies={"litellm_cp_return_to": _sealed_return_to("https://old-cp.example.com/console")},
        follow_redirects=False,
    )
    assert response.status_code == 303, "login must not break on a stale return_to cookie"
    location = response.headers.get("location", "")
    assert "old-cp.example.com" not in location
    assert "/ui" in location


def test_login_form_ignores_open_redirect_return_to(client, monkeypatch):
    """A non-same-origin return_to (open-redirect attempt) is rejected — /login falls back to the
    dashboard rather than honoring an absolute/foreign URL."""
    _install_login_mocks(monkeypatch)
    response = client.post(
        "/login",
        data={"username": "admin", "password": "password"},
        cookies={"litellm_cp_return_to": _sealed_return_to("https://evil.example.com/steal")},
        follow_redirects=False,
    )
    assert response.status_code == 303
    location = response.headers.get("location", "")
    assert "evil.example.com" not in location
    assert "/ui" in location  # dashboard fallback


# ---------------------------------------------------------------------------
# Failed-login accounting across the login routes (LIT-5285)
# ---------------------------------------------------------------------------


def _set_throttle_clock(monkeypatch: pytest.MonkeyPatch, now: float) -> None:
    from litellm.proxy.auth import login_throttle

    monkeypatch.setattr(login_throttle, "time", SimpleNamespace(time=lambda: now))


def _install_real_auth(monkeypatch, **settings):
    """Run the real authenticate_user so the throttle inside it is exercised.

    prisma_client stays None, so every guess falls through to the credential rejection.
    """
    from litellm.proxy import proxy_server as ps

    monkeypatch.setenv("UI_USERNAME", "admin")
    monkeypatch.setenv("UI_PASSWORD", "right-password")
    monkeypatch.setattr(ps, "master_key", "sk-test-master")
    monkeypatch.setattr(ps, "prisma_client", None)
    monkeypatch.setattr(ps, "premium_user", False)
    monkeypatch.setattr(ps, "general_settings", dict(settings))


def _form_login(client, username="admin", password="wrong"):
    return client.post("/login", data={"username": username, "password": password}, follow_redirects=False).status_code


def _json_login(client, path, username="admin", password="wrong"):
    return client.post(path, json={"username": username, "password": password}).status_code


def _db_user(monkeypatch, email: str):
    """A database user with a stored hash, faked so the route reaches the known-user branch without Postgres."""
    from unittest.mock import AsyncMock, MagicMock

    from litellm.proxy import proxy_server as ps

    user = MagicMock()
    user.user_id = "u-1"
    user.user_email = email
    user.user_role = "internal_user"
    user.password = "scrypt:stored"
    user.password_reset_required = None
    user.last_breach_check_at = datetime.now(timezone.utc)
    repo = MagicMock()
    repo.return_value.table.find_first = AsyncMock(return_value=user)
    monkeypatch.setattr(ps, "prisma_client", MagicMock())
    monkeypatch.setattr("litellm.proxy.auth.login_utils.UserRepository", repo)
    monkeypatch.setattr("litellm.proxy.auth.login_utils._rehash_password_if_needed", AsyncMock())
    monkeypatch.setattr(
        "litellm.proxy.auth.login_utils.verify_password", lambda given, stored: given == "right-db-password"
    )
    monkeypatch.setattr(
        "litellm.proxy.auth.login_utils.generate_key_helper_fn", AsyncMock(return_value={"token": "sk-ui"})
    )
    monkeypatch.setenv("DATABASE_URL", "postgresql://stub")


def test_budget_is_shared_across_every_login_endpoint(client, monkeypatch, reset_login_throttle):
    """The endpoint is not part of the key, so spending the budget on one route blocks the rest.

    Partitioning the counter per endpoint would silently triple the real allowance.
    """
    _install_real_auth(
        monkeypatch,
        max_failed_login_attempts_per_source=20,
        control_plane_url="https://cp.example.com",
    )

    assert [_form_login(client) for _ in range(5)] == [401] * 5
    assert [_json_login(client, "/v2/login") for _ in range(5)] == [401] * 5

    assert _json_login(client, "/v3/login") == 401, "the eleventh failure crosses the limit and installs the block"
    assert _json_login(client, "/v3/login") == 429, "the twelfth attempt must be refused on a third route"


def test_budget_is_shared_across_username_casing(client, monkeypatch, reset_login_throttle):
    """The database lookup is case-insensitive, so casing must not partition the counter."""
    _install_real_auth(monkeypatch, max_failed_login_attempts_per_source=6)

    assert [_json_login(client, "/v2/login", username="admin@corp.com") for _ in range(2)] == [401] * 2
    assert [_json_login(client, "/v2/login", username="ADMIN@corp.com") for _ in range(2)] == [401] * 2

    assert _json_login(client, "/v2/login", username="Admin@corp.com") == 429


def test_a_refused_attempt_carries_retry_after(client, monkeypatch, reset_login_throttle):
    """The 429 tells the caller how long the block has left, rounded up to whole seconds."""
    _set_throttle_clock(monkeypatch, 1_000.0)
    _install_real_auth(monkeypatch, max_failed_login_attempts_per_source=2, failed_login_block_seconds=77)
    assert [_json_login(client, "/v2/login") for _ in range(2)] == [401, 401]

    _set_throttle_clock(monkeypatch, 1_000.6)
    refused = client.post("/v2/login", json={"username": "admin", "password": "wrong"})
    assert refused.status_code == 429
    assert refused.headers.get("retry-after") == "77"


def test_the_form_returns_a_human_readable_lockout_page(client, monkeypatch, reset_login_throttle):
    """The no-JavaScript form must render a wait page when its POST is throttled."""
    _set_throttle_clock(monkeypatch, 1_000.0)
    _install_real_auth(monkeypatch, max_failed_login_attempts_per_source=2, failed_login_block_seconds=77)
    assert [_form_login(client) for _ in range(2)] == [401, 401]

    _set_throttle_clock(monkeypatch, 1_000.6)
    refused = client.post("/login", data={"username": "admin", "password": "wrong"})
    assert refused.status_code == 429
    assert refused.headers.get("content-type", "").startswith("text/html")
    assert "Try again in about 77 seconds" in refused.text
    assert refused.headers.get("retry-after") == "77"


def test_a_second_username_from_the_same_source_still_gets_through(client, monkeypatch, reset_login_throttle):
    """The pair block is per username, so one account's block cannot take the office down with it."""
    _install_real_auth(monkeypatch, max_failed_login_attempts_per_source=2)

    assert [_json_login(client, "/v2/login", username="admin") for _ in range(3)] == [401, 401, 429]

    assert _json_login(client, "/v2/login", username="someone-else@example.com") == 401


def test_a_spray_across_usernames_is_blocked_on_the_source_when_the_source_is_attributable(
    client, monkeypatch, reset_login_throttle
):
    """A fresh username per guess keeps every pair at one, so the address is what stops it."""
    _install_real_auth(monkeypatch, trusted_proxy_ranges=["10.0.0.0/8"], max_failed_login_attempts_per_source=4)

    sprayed = [_json_login(client, "/v2/login", username=f"sprayed-{i}@corp.com") for i in range(5)]
    assert sprayed == [401] * 5

    assert _json_login(client, "/v2/login", username="sprayed-6@corp.com") == 429


def test_a_spray_across_usernames_is_not_blocked_without_trusted_proxy_ranges(
    client, monkeypatch, reset_login_throttle
):
    """Without a configured proxy range the peer address is whoever fronts the proxy, shared by every
    client, so a source-wide block would block them all and the source scope stays off."""
    _install_real_auth(monkeypatch, max_failed_login_attempts_per_source=4)

    sprayed = [_json_login(client, "/v2/login", username=f"sprayed-{i}@corp.com") for i in range(8)]
    assert sprayed == [401] * 8


def test_a_spray_across_usernames_is_blocked_on_the_source_with_an_empty_trusted_proxy_ranges(
    client, monkeypatch, reset_login_throttle
):
    """An explicit empty list says nothing fronts the proxy, so the peer address is the client and the
    source scope is on. A forwarded header from an untrusted peer is ignored rather than trusted."""
    _install_real_auth(monkeypatch, trusted_proxy_ranges=[], max_failed_login_attempts_per_source=4)

    sprayed = [
        client.post(
            "/v2/login",
            json={"username": f"sprayed-{i}@corp.com", "password": "wrong"},
            headers={"x-forwarded-for": f"203.0.113.{i}"},
        ).status_code
        for i in range(5)
    ]
    assert sprayed == [401] * 5

    assert _json_login(client, "/v2/login", username="sprayed-6@corp.com") == 429


def test_the_configured_admin_password_is_refused_while_blocked(client, monkeypatch, reset_login_throttle):
    """The env credentials get no bypass: a bypass would make them the one password worth guessing without
    limit. An operator who is blocked administers the proxy with the master key over the API meanwhile."""
    from unittest.mock import AsyncMock, patch

    _install_real_auth(monkeypatch, max_failed_login_attempts_per_source=2)
    monkeypatch.setenv("DATABASE_URL", "postgresql://stub")

    assert [_json_login(client, "/v2/login") for _ in range(3)] == [401, 401, 429]

    with (
        patch(  # test-quality-ok: the admin sign-in upserts the admin row; faked so no DB is needed
            "litellm.proxy.auth.login_utils.user_update", new=AsyncMock()
        ),
        patch(  # test-quality-ok: success mints a UI key and persists the user; faked so no DB is needed
            "litellm.proxy.auth.login_utils.generate_key_helper_fn", new=AsyncMock(return_value={"token": "sk-ui"})
        ),
    ):
        assert _json_login(client, "/v2/login", password="right-password") == 429
        reset_login_throttle()
        assert _json_login(client, "/v2/login", password="right-password") == 200


def test_the_master_key_as_a_bearer_token_still_works_while_the_ui_password_is_blocked(
    client, monkeypatch, reset_login_throttle
):
    """Lockout recovery: the API path with the master key never enters the sign-in throttle."""
    _install_real_auth(monkeypatch, max_failed_login_attempts_per_source=2)

    assert [_json_login(client, "/v2/login") for _ in range(3)] == [401, 401, 429]

    assert client.get("/models", headers={"Authorization": "Bearer sk-not-the-master"}).status_code >= 400
    assert client.get("/models", headers={"Authorization": "Bearer sk-test-master"}).status_code == 200
    assert _json_login(client, "/v2/login", password="right-password") == 429, "the UI block is unaffected"


def test_a_database_users_correct_password_is_refused_while_blocked(client, monkeypatch, reset_login_throttle):
    """The block is hard: while it lasts, nothing from that source signs in as that user, right password or not,
    and the block is not extended by the refused attempts."""
    _set_throttle_clock(monkeypatch, 1_000.0)
    _install_real_auth(monkeypatch, max_failed_login_attempts_per_source=2, failed_login_block_seconds=64)
    _db_user(monkeypatch, "user@corp.com")

    assert [_json_login(client, "/v2/login", username="user@corp.com") for _ in range(3)] == [401, 401, 429]

    refused = client.post("/v2/login", json={"username": "user@corp.com", "password": "right-db-password"})
    assert refused.status_code == 429
    assert refused.headers.get("retry-after") == "64"

    reset_login_throttle()
    assert _json_login(client, "/v2/login", username="user@corp.com", password="right-db-password") == 200


def test_sign_in_succeeds_again_once_the_block_is_cleared(client, monkeypatch, reset_login_throttle):
    """A cleared store lets the same username straight back to a plain credential check."""
    _install_real_auth(monkeypatch, max_failed_login_attempts_per_source=2)

    assert [_json_login(client, "/v2/login") for _ in range(3)] == [401, 401, 429]

    reset_login_throttle()
    assert _json_login(client, "/v2/login") == 401


# ---------------------------------------------------------------------------
# Dashboard login page resuming a stored return_to
# ---------------------------------------------------------------------------


def _session_cookie(master_key: str = "sk-test-master") -> str:
    import jwt

    return jwt.encode(
        {"user_id": "u-1", "key": "sk-fake-ui-key", "login_method": "username_password", "exp": 4102444800},
        master_key,
        algorithm="HS256",
    )


@pytest.mark.parametrize(
    ("cookies", "expected"),
    [
        pytest.param({}, "/ui?login=success", id="no_return_to"),
        pytest.param({"litellm_cp_return_to": "sealed"}, "/login/resume", id="stored_return_to"),
    ],
)
def test_v2_login_sends_a_stored_return_to_through_the_resume_route(client, monkeypatch, cookies, expected):
    _install_login_mocks(monkeypatch)
    sealed: Final = {name: _sealed_return_to("/mcp/authorize?client_id=abc") for name in cookies}
    client.cookies.clear()
    response = client.post(
        "/v2/login",
        json={"username": "admin", "password": "password"},
        headers={"cookie": "; ".join(f"{name}={value}" for name, value in sealed.items())} if sealed else {},
    )
    client.cookies.clear()
    assert response.status_code == 200, response.text
    assert response.json()["redirect_url"].endswith(expected)


def test_login_resume_returns_a_signed_in_browser_to_a_same_origin_return_to(client, monkeypatch):
    import litellm.proxy.proxy_server as ps

    monkeypatch.setattr(ps, "master_key", "sk-test-master")
    client.cookies.clear()
    response = client.get(
        "/login/resume",
        headers={
            "cookie": f"token={_session_cookie()}; litellm_cp_return_to={_sealed_return_to('/mcp/authorize?client_id=abc')}"
        },
        follow_redirects=False,
    )
    client.cookies.clear()
    assert response.status_code == 303
    assert response.headers["location"] == "/mcp/authorize?client_id=abc"


def test_login_resume_hands_a_control_plane_return_to_a_one_time_code(client, monkeypatch):
    import litellm.proxy.proxy_server as ps

    monkeypatch.setattr(ps, "master_key", "sk-test-master")
    monkeypatch.setattr(ps, "general_settings", {"control_plane_url": "https://cp.example.com"})
    session: Final = _session_cookie()
    client.cookies.clear()
    response = client.get(
        "/login/resume",
        headers={
            "cookie": f"token={session}; litellm_cp_return_to={_sealed_return_to('https://cp.example.com/console')}"
        },
        follow_redirects=False,
    )
    client.cookies.clear()
    location: Final = response.headers["location"]
    assert response.status_code == 303
    assert location.startswith("https://cp.example.com/console")
    assert "code=" in location
    assert session not in location


@pytest.mark.parametrize(
    "session",
    [
        pytest.param(None, id="no_session"),
        pytest.param(_session_cookie("another-master-key"), id="session_signed_by_another_key"),
    ],
)
def test_login_resume_ignores_a_return_to_without_a_valid_dashboard_session(client, monkeypatch, session):
    import litellm.proxy.proxy_server as ps

    monkeypatch.setattr(ps, "master_key", "sk-test-master")
    monkeypatch.setattr(ps, "general_settings", {"control_plane_url": "https://cp.example.com"})
    cookie: Final = f"litellm_cp_return_to={_sealed_return_to('https://cp.example.com/console')}"
    client.cookies.clear()
    response = client.get(
        "/login/resume",
        headers={"cookie": cookie if session is None else f"token={session}; {cookie}"},
        follow_redirects=False,
    )
    client.cookies.clear()
    assert response.status_code == 303
    assert response.headers["location"].endswith("/ui?login=success")


_CROSS_SITE_NAVIGATE: Final = {"sec-fetch-site": "cross-site", "sec-fetch-mode": "navigate"}
_OTHER_SITE: Final = "http://other.example"
_CONTROL_PLANE_ORIGIN: Final = "https://cp.example.invalid"
_PORTAL_ORIGIN: Final = "https://portal.example.invalid:8443"
_JSON_BODY: Final = '{"username":"admin","password":"password","code":"valid-code","x":"="}'
_FORM: Final = {"data": {"username": "admin", "password": "password"}}
_JSON_PAYLOAD: Final = {"json": {"username": "admin", "password": "p", "code": "valid-code"}}


def _install_sign_in(
    monkeypatch: pytest.MonkeyPatch,
    *,
    extra_settings: Mapping[str, object] | None = None,
) -> MagicMock:
    from litellm.proxy import proxy_server as ps

    _install_login_mocks(monkeypatch)
    settings: Final[dict[str, object]] = {
        "control_plane_url": _CONTROL_PLANE_ORIGIN,
        **(extra_settings or {}),
    }
    monkeypatch.setattr(ps, "general_settings", settings)
    monkeypatch.setattr(ps, "redis_usage_cache", None)
    cache: Final = MagicMock()
    cache.async_get_cache = AsyncMock(
        return_value={"token": "jwt-token-xyz", "redirect_url": "https://litellm.example.invalid/ui?login=success"}
    )
    cache.async_set_cache = AsyncMock()
    cache.async_delete_cache = AsyncMock()
    monkeypatch.setattr(ps, "user_api_key_cache", cache)
    monkeypatch.setattr(ps, "sso_flow_cache", cache)
    return cache


def _post(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, path: str, request: Mapping[str, object], base_url: str | None
) -> httpx.Response:
    monkeypatch.delenv("PROXY_BASE_URL", raising=False)
    if base_url is not None:
        monkeypatch.setenv("PROXY_BASE_URL", base_url)
    return client.post(path, follow_redirects=False, **request)


def _signed_in(response: httpx.Response, path: str) -> bool:
    if path == "/v3/login":
        return response.status_code == 200 and bool(response.json()["code"])
    return response.status_code == (303 if path == "/login" else 200) and "token=" in response.headers.get(
        "set-cookie", ""
    )


def _disallowed_origin_params_for_json_path(path: str) -> tuple[object, ...]:
    return (
        pytest.param(
            path,
            {"content": _JSON_BODY, "headers": {**_CROSS_SITE_NAVIGATE, "content-type": "text/plain"}},
            None,
            None,
            id=f"{path}-text-plain-navigate",
        ),
        pytest.param(
            path,
            {
                **_JSON_PAYLOAD,
                "headers": {"origin": _OTHER_SITE, "sec-fetch-site": "cross-site", "sec-fetch-mode": "cors"},
            },
            None,
            None,
            id=f"{path}-unlisted-origin-cors-json",
        ),
        pytest.param(
            path,
            {**_JSON_PAYLOAD, "headers": {"sec-fetch-site": "same-site", "origin": "http://ui.testserver"}},
            None,
            None,
            id=f"{path}-same-site-unlisted-origin",
        ),
        pytest.param(
            path,
            {**_JSON_PAYLOAD, "headers": {"sec-fetch-site": "same-site"}},
            None,
            None,
            id=f"{path}-same-site-no-origin",
        ),
        pytest.param(
            path,
            {**_JSON_PAYLOAD, "headers": {"sec-fetch-site": "cross-site", "sec-fetch-mode": "no-cors"}},
            None,
            None,
            id=f"{path}-cross-site-no-cors",
        ),
    )


_DISALLOWED_ORIGINS: Final = [
    pytest.param("/login", {**_FORM, "headers": _CROSS_SITE_NAVIGATE}, None, None, id="login-urlencoded-navigate"),
    pytest.param(
        "/login",
        {**_FORM, "headers": {"sec-fetch-site": "cross-site", "sec-fetch-mode": "no-cors"}},
        None,
        None,
        id="login-urlencoded-no-cors",
    ),
    pytest.param(
        "/login",
        {"files": {"username": (None, "admin"), "password": (None, "password")}, "headers": _CROSS_SITE_NAVIGATE},
        None,
        None,
        id="login-multipart-navigate",
    ),
    *[
        pytest.param(
            "/login", {**_FORM, "headers": {"sec-fetch-site": site}}, None, None, id=f"login-fetch-site-{site}"
        )
        for site in ("same-site", "none", "unknown", "")
    ],
    pytest.param(
        "/login",
        {**_FORM, "headers": {"sec-fetch-mode": "navigate"}},
        None,
        None,
        id="login-partial-fetch-metadata",
    ),
    *[
        pytest.param("/login", {**_FORM, "headers": {"origin": origin}}, None, None, id=f"login-origin-{origin}")
        for origin in (
            _OTHER_SITE,
            "null",
            "http://[",
            "https://testserver",
            "https://testserver:8443",
            "http://testserver:8080",
            "http://testserver/path",
            "http://user@testserver",
        )
    ],
    pytest.param(
        "/login",
        {**_FORM, "headers": {"origin": "http://pub.example"}},
        "https://pub.example",
        None,
        id="login-scheme-downgrade-vs-proxy-base-url",
    ),
    pytest.param(
        "/login",
        {
            **_FORM,
            "headers": {
                "host": "litellm.corp.example",
                "sec-fetch-site": "same-site",
                "sec-fetch-mode": "navigate",
                "origin": "http://ui.corp.example",
            },
        },
        "http://litellm.corp.example",
        None,
        id="login-same-site-subdomain-rejected",
    ),
    pytest.param(
        "/login",
        {
            **_FORM,
            "headers": {
                "origin": "https://pub.example",
                "x-forwarded-host": "pub.example",
                "x-forwarded-proto": "https",
            },
        },
        None,
        None,
        id="login-untrusted-forwarded-host-rejected",
    ),
    pytest.param(
        "/login",
        {
            **_FORM,
            "headers": {
                "origin": "https://pub.example",
                "x-forwarded-host": "pub.example",
                "x-forwarded-proto": "https",
            },
        },
        None,
        {"trusted_proxy_ranges": ["10.0.0.0/8"]},
        id="login-forwarded-host-outside-trusted-ranges-rejected",
    ),
    pytest.param(
        "/login",
        {**_FORM, "headers": {"origin": _OTHER_SITE}},
        None,
        {"ui_login_allowed_origins": ["*"]},
        id="login-wildcard-allowlist-ignored",
    ),
    pytest.param(
        "/login",
        {**_FORM, "headers": {"origin": "https://portal.example.invalid"}},
        None,
        {"ui_login_allowed_origins": [_PORTAL_ORIGIN]},
        id="login-allowlist-port-mismatch-rejected",
    ),
    *_disallowed_origin_params_for_json_path("/v2/login"),
    *_disallowed_origin_params_for_json_path("/v3/login/exchange"),
]


@pytest.mark.parametrize(("path", "request_kwargs", "base_url", "extra_settings"), _DISALLOWED_ORIGINS)
def test_disallowed_origin_sign_in_is_refused(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    request_kwargs: Mapping[str, object],
    base_url: str | None,
    extra_settings: Mapping[str, object] | None,
) -> None:
    cache: Final = _install_sign_in(monkeypatch, extra_settings=extra_settings)

    response: Final = _post(client, monkeypatch, path, request_kwargs, base_url)

    assert response.status_code == 403
    assert response.json()["error"] == {
        "message": "Sign-in was submitted from an untrusted origin. Open this proxy's login page and sign in there.",
        "type": "auth_error",
        "param": "origin",
        "code": "403",
    }
    assert "token=" not in response.headers.get("set-cookie", "")
    cache.async_delete_cache.assert_not_awaited()


@pytest.mark.parametrize("path", ["/v2/login", "/v3/login/exchange"])
@pytest.mark.parametrize(
    "headers",
    [
        pytest.param({"content-type": "text/plain"}, id="text-plain-headerless"),
        pytest.param({"content-type": "TEXT/PLAIN; charset=UTF-8"}, id="text-plain-upper"),
        pytest.param({"content-type": "application/x-www-form-urlencoded"}, id="form-urlencoded"),
        pytest.param({"content-type": "multipart/form-data; boundary=x"}, id="multipart"),
        pytest.param({}, id="missing-content-type"),
        pytest.param(
            {"origin": _CONTROL_PLANE_ORIGIN, "sec-fetch-site": "cross-site", "content-type": "text/plain"},
            id="allowed-origin-text-plain",
        ),
    ],
)
def test_json_session_endpoints_reject_non_json_media_type(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    headers: Mapping[str, str],
) -> None:
    cache: Final = _install_sign_in(monkeypatch)

    response: Final = _post(client, monkeypatch, path, {"content": _JSON_BODY, "headers": headers}, None)

    assert response.status_code == 415
    assert response.json()["error"] == {
        "message": "Sign-in requests to this endpoint require Content-Type: application/json.",
        "type": "auth_error",
        "param": "content-type",
        "code": "415",
    }
    assert "token=" not in response.headers.get("set-cookie", "")
    cache.async_delete_cache.assert_not_awaited()


_ALLOWED_SIGN_IN: Final = [
    pytest.param("/login", {**_FORM, "headers": {}}, None, None, id="login-headerless"),
    pytest.param(
        "/login",
        {**_FORM, "headers": {"sec-fetch-site": "same-origin", "sec-fetch-mode": "navigate"}},
        None,
        None,
        id="login-same-origin-fetch-metadata",
    ),
    pytest.param("/login", {**_FORM, "headers": {"origin": "http://testserver"}}, None, None, id="login-own-origin"),
    pytest.param(
        "/login",
        {**_FORM, "headers": {"origin": "http://TESTSERVER:80"}},
        None,
        None,
        id="login-own-origin-case-and-default-port",
    ),
    pytest.param(
        "/login",
        {**_FORM, "headers": {"origin": "https://pub.example"}},
        "https://pub.example/litellm",
        None,
        id="login-proxy-base-url",
    ),
    pytest.param(
        "/login",
        {**_FORM, "headers": {"origin": _PORTAL_ORIGIN, "sec-fetch-site": "cross-site", "sec-fetch-mode": "navigate"}},
        None,
        {"ui_login_allowed_origins": [_PORTAL_ORIGIN]},
        id="login-explicit-allowed-origin",
    ),
    pytest.param("/v2/login", {**_JSON_PAYLOAD, "headers": {}}, None, None, id="v2-headerless-json"),
    pytest.param(
        "/v2/login",
        {**_JSON_PAYLOAD, "headers": {"sec-fetch-site": "same-origin", "origin": "http://testserver"}},
        None,
        None,
        id="v2-same-origin-json",
    ),
    *[
        pytest.param(
            "/v2/login",
            {
                "content": '{"username":"admin","password":"p"}',
                "headers": {"origin": _PORTAL_ORIGIN, "sec-fetch-site": "cross-site", "content-type": ct},
            },
            None,
            {"ui_login_allowed_origins": [_PORTAL_ORIGIN]},
            id=f"v2-allowed-origin-{ct}",
        )
        for ct in ("application/json", "application/json; charset=utf-8")
    ],
    pytest.param("/v3/login/exchange", {**_JSON_PAYLOAD, "headers": {}}, None, None, id="exchange-headerless-json"),
    pytest.param(
        "/v3/login/exchange",
        {
            "json": {"code": "valid-code"},
            "headers": {"origin": _CONTROL_PLANE_ORIGIN, "sec-fetch-site": "cross-site", "sec-fetch-mode": "cors"},
        },
        None,
        None,
        id="exchange-from-control-plane-origin",
    ),
    pytest.param(
        "/v3/login",
        {
            "content": '{"username":"admin","password":"p"}',
            "headers": {**_CROSS_SITE_NAVIGATE, "content-type": "text/plain"},
        },
        None,
        None,
        id="v3-login-non-session-unchanged",
    ),
]


@pytest.mark.parametrize(("path", "request_kwargs", "base_url", "extra_settings"), _ALLOWED_SIGN_IN)
def test_allowed_sign_in_requests_succeed(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    request_kwargs: Mapping[str, object],
    base_url: str | None,
    extra_settings: Mapping[str, object] | None,
) -> None:
    _install_sign_in(monkeypatch, extra_settings=extra_settings)

    assert _signed_in(_post(client, monkeypatch, path, request_kwargs, base_url), path)


@pytest.mark.parametrize(
    ("extra_settings", "headers", "expected_status"),
    [
        pytest.param(
            {"trusted_proxy_ranges": ["10.0.0.0/8"]},
            {
                "origin": "https://pub.example",
                "x-forwarded-proto": "https",
                "x-forwarded-host": "pub.example, inner.local",
            },
            303,
            id="trusted-proxy-forwarded-host-and-proto",
        ),
        pytest.param(
            {"trusted_proxy_ranges": ["10.0.0.0/8"]},
            {"origin": "https://pub.example", "host": "pub.example", "x-forwarded-proto": "https"},
            303,
            id="trusted-proxy-tls-termination-host-only",
        ),
        pytest.param(
            {"trusted_proxy_ranges": ["10.0.0.0/8"]},
            {
                "origin": "https://pub.example:8443",
                "x-forwarded-proto": "https",
                "x-forwarded-host": "pub.example",
                "x-forwarded-port": "8443",
            },
            303,
            id="trusted-proxy-forwarded-port",
        ),
        pytest.param(
            {"use_x_forwarded_for": True, "mcp_trusted_proxy_ranges": ["10.0.0.0/8"]},
            {"origin": "https://pub.example", "x-forwarded-proto": "https", "x-forwarded-host": "pub.example"},
            303,
            id="mcp-trusted-proxy-ranges-compatible",
        ),
        pytest.param(
            {"trusted_proxy_ranges": ["10.0.0.0/8"]},
            {"origin": "http://pub.example", "x-forwarded-proto": "https", "x-forwarded-host": "pub.example"},
            403,
            id="trusted-proxy-scheme-mismatch-rejected",
        ),
    ],
)
def test_trusted_reverse_proxy_forwarded_origin_matching(
    monkeypatch: pytest.MonkeyPatch,
    extra_settings: Mapping[str, object],
    headers: Mapping[str, str],
    expected_status: int,
) -> None:
    from litellm.proxy.proxy_server import app

    _install_sign_in(monkeypatch, extra_settings=extra_settings)
    trusted_client: Final = TestClient(app, base_url="http://testserver", client=("10.0.0.5", 50000))

    response: Final = _post(trusted_client, monkeypatch, "/login", {**_FORM, "headers": headers}, None)

    assert response.status_code == expected_status
    if expected_status == 303:
        assert "token=" in response.headers.get("set-cookie", "")
    else:
        assert "token=" not in response.headers.get("set-cookie", "")


def test_login_exchange_without_control_plane_url_stays_404_for_another_site_navigation(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy import proxy_server as ps

    monkeypatch.setattr(ps, "general_settings", {})

    response: Final = client.post(
        "/v3/login/exchange",
        content='{"code":"abc","x":"="}',
        headers={**_CROSS_SITE_NAVIGATE, "content-type": "text/plain"},
    )

    assert response.status_code == 404
    assert "control_plane_url" in str(response.json())


@pytest.mark.parametrize(
    ("cross_site_post", "same_origin_login"),
    [
        pytest.param(
            lambda client: client.post(
                "/login", data={"username": "admin", "password": "wrong"}, headers=_CROSS_SITE_NAVIGATE
            ),
            lambda client: _form_login(client),
            id="login",
        ),
        pytest.param(
            lambda client: client.post(
                "/v2/login",
                content='{"username":"admin","password":"wrong","x":"="}',
                headers={**_CROSS_SITE_NAVIGATE, "content-type": "text/plain"},
            ),
            lambda client: _json_login(client, "/v2/login"),
            id="v2_login",
        ),
    ],
)
def test_refused_cross_site_attempts_do_not_spend_the_failed_login_budget(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    reset_login_throttle: Callable[[], None],
    cross_site_post: Callable[[TestClient], httpx.Response],
    same_origin_login: Callable[[TestClient], int],
) -> None:
    from types import SimpleNamespace

    from litellm.proxy.auth import login_throttle

    frozen_now: Final = login_throttle.time.time()
    monkeypatch.setattr(login_throttle, "time", SimpleNamespace(time=lambda: frozen_now))
    _install_real_auth(monkeypatch, max_failed_login_attempts_per_source=2)
    monkeypatch.delenv("PROXY_BASE_URL", raising=False)

    assert [cross_site_post(client).status_code for _ in range(4)] == [403] * 4
    assert same_origin_login(client) == 401


@pytest.mark.asyncio
async def test_db_backed_allowed_origins_is_loaded_and_scoped_to_configured_origins(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import ConfigGeneralSettings

    assert ConfigGeneralSettings().ui_login_allowed_origins is None
    assert ConfigGeneralSettings.model_validate(
        {"ui_login_allowed_origins": [_PORTAL_ORIGIN]}
    ).ui_login_allowed_origins == (_PORTAL_ORIGIN,)

    async def _fake_get_config_param(_prisma_client: object, section: str) -> object:
        if section == "general_settings":
            return SimpleNamespace(
                param_name="general_settings",
                param_value={"ui_login_allowed_origins": [_PORTAL_ORIGIN]},
                reload_revision=None,
            )
        return None

    monkeypatch.setattr(ps, "get_config_param", _fake_get_config_param)
    config: Final = ps.ProxyConfig()
    file_config: Final[dict[str, object]] = {"general_settings": {}}
    config._load_yaml_settings_stores(file_config)
    merged: Final = await config._update_config_from_db(
        prisma_client=object(),  # pyright: ignore[reportArgumentType]  # stub passed straight to fake get_config_param
        config=file_config,
        store_model_in_db=True,
    )
    resolved: Final = config._config_with_resolved_settings(merged)
    loaded_general_settings: Final = resolved["general_settings"]
    assert isinstance(loaded_general_settings, Mapping)
    assert loaded_general_settings.get("ui_login_allowed_origins") == [_PORTAL_ORIGIN]

    _install_sign_in(monkeypatch)
    monkeypatch.setattr(ps, "general_settings", loaded_general_settings)
    allowed_response: Final = _post(
        client,
        monkeypatch,
        "/login",
        {**_FORM, "headers": {**_CROSS_SITE_NAVIGATE, "origin": _PORTAL_ORIGIN}},
        None,
    )
    assert _signed_in(allowed_response, "/login")

    denied_response: Final = _post(
        client,
        monkeypatch,
        "/login",
        {**_FORM, "headers": {**_CROSS_SITE_NAVIGATE, "origin": _OTHER_SITE}},
        None,
    )
    assert denied_response.status_code == 403
