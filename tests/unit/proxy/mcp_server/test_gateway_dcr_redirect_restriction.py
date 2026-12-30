"""Tests for general_settings.mcp_restrict_client_redirect_uris on gateway DCR /register and /authorize."""

from __future__ import annotations

import hashlib
import json
from base64 import urlsafe_b64encode
from typing import Final

import pytest
from starlette.requests import Request

from litellm.proxy import proxy_server
from litellm.proxy._types import ConfigGeneralSettings
from litellm.proxy.mcp_server.gateway_dcr_flow import (
    MOYAI_SIGN_IN_CALLBACK_PATH,
    ConsentTeam,
    aggregate_authorize,
    native_client_authorize,
    register_aggregate_client,
)

MASTER_KEY: Final = "sk-gateway-dcr-redirect-restriction-tests"
CODE_VERIFIER: Final = "verifier-" + "v" * 43
CODE_CHALLENGE: Final = (
    urlsafe_b64encode(hashlib.sha256(CODE_VERIFIER.encode("ascii")).digest()).rstrip(b"=").decode("ascii")
)
UNTRUSTED_REDIRECT: Final = "https://untrusted.example.net/cb"
TRUSTED_REDIRECT: Final = "https://trusted.example.com/cb"
LOOPBACK_REDIRECT: Final = "http://localhost:33418/callback"
SAME_ORIGIN_REDIRECT: Final = "https://llm.example.com/oauth/callback"
NATIVE_CALLBACK_REDIRECT: Final = "cursor://anysphere.cursor-mcp/oauth/callback"
CONNECTED_APP_ORIGIN: Final = "https://moyai.example.org"
CONNECTED_APP_CALLBACK: Final = f"{CONNECTED_APP_ORIGIN}{MOYAI_SIGN_IN_CALLBACK_PATH}"


@pytest.fixture(autouse=True)
def _salt_and_clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", MASTER_KEY)
    monkeypatch.delenv("MCP_TRUSTED_REDIRECT_ORIGINS", raising=False)
    monkeypatch.delenv("PROXY_BASE_URL", raising=False)
    monkeypatch.setattr(proxy_server, "general_settings", {})


def _request(path: str = "/authorize", method: str = "GET", host: str = "llm.example.com") -> Request:
    return Request(
        {
            "type": "http",
            "method": method,
            "scheme": "https",
            "path": path,
            "query_string": b"",
            "headers": [(b"host", host.encode("ascii"))],
        }
    )


async def _connected_moyai() -> str | None:
    return CONNECTED_APP_ORIGIN


async def _lookup_teams(user_id: str) -> tuple[ConsentTeam, ...]:
    return (ConsentTeam(team_id="team-1", team_alias="Team One"),)


def test_config_general_settings_accepts_mcp_restrict_client_redirect_uris() -> None:
    assert ConfigGeneralSettings().mcp_restrict_client_redirect_uris is None
    assert ConfigGeneralSettings(mcp_restrict_client_redirect_uris=True).mcp_restrict_client_redirect_uris is True
    assert ConfigGeneralSettings(mcp_restrict_client_redirect_uris=False).mcp_restrict_client_redirect_uris is False


@pytest.mark.asyncio
async def test_default_off_preserves_open_https_dcr_registration_and_authorize(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MCP_TRUSTED_REDIRECT_ORIGINS", "trusted.example.com")

    reg_resp: Final = await register_aggregate_client(
        request=_request(path="/register", method="POST"),
        request_body={"redirect_uris": [UNTRUSTED_REDIRECT]},
        token_exchange_available=True,
    )
    assert reg_resp.status_code == 201
    client_id: Final = json.loads(reg_resp.body)["client_id"]

    auth_resp: Final = aggregate_authorize(
        request=_request(path="/authorize"),
        client_id=client_id,
        redirect_uri=UNTRUSTED_REDIRECT,
        state="xyz",
        code_challenge=CODE_CHALLENGE,
        code_challenge_method="S256",
        response_type="code",
        session_user_id=None,
    )
    assert auth_resp.status_code == 303
    assert "/sso/key/generate" in auth_resp.headers["location"]


@pytest.mark.asyncio
@pytest.mark.parametrize("trusted_origins_env", [None, "", "   "])
async def test_restriction_on_with_empty_or_unset_allowlist_refuses_untrusted_and_allows_local_or_native(
    monkeypatch: pytest.MonkeyPatch,
    trusted_origins_env: str | None,
) -> None:
    monkeypatch.setattr(proxy_server, "general_settings", {"mcp_restrict_client_redirect_uris": True})
    if trusted_origins_env is not None:
        monkeypatch.setenv("MCP_TRUSTED_REDIRECT_ORIGINS", trusted_origins_env)

    # Untrusted external HTTPS origin is refused even when allowlist is unset/empty.
    rejected: Final = await register_aggregate_client(
        request=_request(path="/register", method="POST"),
        request_body={"redirect_uris": [UNTRUSTED_REDIRECT]},
        token_exchange_available=True,
    )
    assert rejected.status_code == 400
    assert json.loads(rejected.body)["error"] == "invalid_redirect_uri"

    # Mixed list containing one untrusted URI is refused as a whole.
    mixed_rejected: Final = await register_aggregate_client(
        request=_request(path="/register", method="POST"),
        request_body={"redirect_uris": [LOOPBACK_REDIRECT, UNTRUSTED_REDIRECT]},
        token_exchange_available=True,
    )
    assert mixed_rejected.status_code == 400
    assert json.loads(mixed_rejected.body)["error"] == "invalid_redirect_uri"

    # Loopback, same-origin, and allowlisted native callbacks remain accepted.
    for allowed_uri in (LOOPBACK_REDIRECT, SAME_ORIGIN_REDIRECT, NATIVE_CALLBACK_REDIRECT):
        ok: Final = await register_aggregate_client(
            request=_request(path="/register", method="POST"),
            request_body={"redirect_uris": [allowed_uri]},
            token_exchange_available=True,
        )
        assert ok.status_code == 201, f"Expected 201 for {allowed_uri}, got {ok.status_code}: {ok.body!r}"


@pytest.mark.asyncio
async def test_restriction_on_with_trusted_origins_allows_listed_https_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(proxy_server, "general_settings", {"mcp_restrict_client_redirect_uris": True})
    monkeypatch.setenv("MCP_TRUSTED_REDIRECT_ORIGINS", "trusted.example.com")

    ok: Final = await register_aggregate_client(
        request=_request(path="/register", method="POST"),
        request_body={"redirect_uris": [TRUSTED_REDIRECT]},
        token_exchange_available=True,
    )
    assert ok.status_code == 201

    untrusted: Final = await register_aggregate_client(
        request=_request(path="/register", method="POST"),
        request_body={"redirect_uris": [UNTRUSTED_REDIRECT]},
        token_exchange_available=True,
    )
    assert untrusted.status_code == 400
    assert json.loads(untrusted.body)["error"] == "invalid_redirect_uri"

    # Non-loopback HTTP is rejected even when the hostname is in MCP_TRUSTED_REDIRECT_ORIGINS.
    downgraded_http: Final = await register_aggregate_client(
        request=_request(path="/register", method="POST"),
        request_body={"redirect_uris": ["http://trusted.example.com/cb"]},
        token_exchange_available=True,
    )
    assert downgraded_http.status_code == 400
    assert json.loads(downgraded_http.body)["error"] == "invalid_redirect_uri"


@pytest.mark.asyncio
async def test_authorize_rejects_previously_issued_untrusted_client_before_sign_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Step 1: Register an untrusted client before the restriction is enabled.
    reg_untrusted: Final = await register_aggregate_client(
        request=_request(path="/register", method="POST"),
        request_body={"redirect_uris": [UNTRUSTED_REDIRECT]},
        token_exchange_available=True,
    )
    assert reg_untrusted.status_code == 201
    untrusted_client_id: Final = json.loads(reg_untrusted.body)["client_id"]

    reg_trusted: Final = await register_aggregate_client(
        request=_request(path="/register", method="POST"),
        request_body={"redirect_uris": [TRUSTED_REDIRECT]},
        token_exchange_available=True,
    )
    assert reg_trusted.status_code == 201
    trusted_client_id: Final = json.loads(reg_trusted.body)["client_id"]

    # Step 2: Turn restriction on with only trusted.example.com allowlisted.
    monkeypatch.setattr(proxy_server, "general_settings", {"mcp_restrict_client_redirect_uris": True})
    monkeypatch.setenv("MCP_TRUSTED_REDIRECT_ORIGINS", "trusted.example.com")

    # Aggregate /authorize rejects the pre-existing untrusted client BEFORE redirecting to sign-in.
    agg_unauth: Final = aggregate_authorize(
        request=_request(path="/authorize"),
        client_id=untrusted_client_id,
        redirect_uri=UNTRUSTED_REDIRECT,
        state="xyz",
        code_challenge=CODE_CHALLENGE,
        code_challenge_method="S256",
        response_type="code",
        session_user_id=None,
    )
    assert agg_unauth.status_code == 400
    assert json.loads(agg_unauth.body)["error"] == "invalid_redirect_uri"

    # Signed-in aggregate /authorize also refuses it.
    agg_signed_in: Final = aggregate_authorize(
        request=_request(path="/authorize"),
        client_id=untrusted_client_id,
        redirect_uri=UNTRUSTED_REDIRECT,
        state="xyz",
        code_challenge=CODE_CHALLENGE,
        code_challenge_method="S256",
        response_type="code",
        session_user_id="user-1",
    )
    assert agg_signed_in.status_code == 400
    assert json.loads(agg_signed_in.body)["error"] == "invalid_redirect_uri"

    # Native proxy-API /authorize rejects the untrusted client BEFORE redirecting to sign-in.
    native_unauth: Final = await native_client_authorize(
        request=_request(path="/authorize"),
        client_id=untrusted_client_id,
        redirect_uri=UNTRUSTED_REDIRECT,
        state="xyz",
        code_challenge=CODE_CHALLENGE,
        code_challenge_method="S256",
        response_type="code",
        session_user_id=None,
        lookup_consent_teams=_lookup_teams,
        lookup_teams_from_database=_lookup_teams,
    )
    assert native_unauth.status_code == 400
    assert json.loads(native_unauth.body)["error"] == "invalid_redirect_uri"

    # Trusted client continues to reach sign-in normally.
    trusted_auth: Final = aggregate_authorize(
        request=_request(path="/authorize"),
        client_id=trusted_client_id,
        redirect_uri=TRUSTED_REDIRECT,
        state="xyz",
        code_challenge=CODE_CHALLENGE,
        code_challenge_method="S256",
        response_type="code",
        session_user_id=None,
    )
    assert trusted_auth.status_code == 303
    assert "/sso/key/generate" in trusted_auth.headers["location"]


@pytest.mark.asyncio
async def test_restriction_preserves_connected_hosted_app_callback_on_register_and_native_authorize(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(proxy_server, "general_settings", {"mcp_restrict_client_redirect_uris": True})

    # Admin-connected Moyai app callback passes registration even when MCP_TRUSTED_REDIRECT_ORIGINS is unset.
    reg_ok: Final = await register_aggregate_client(
        request=_request(path="/register", method="POST"),
        request_body={"redirect_uris": [CONNECTED_APP_CALLBACK]},
        token_exchange_available=True,
        lookup_hosted_redirect_origin=_connected_moyai,
    )
    assert reg_ok.status_code == 201
    client_id: Final = json.loads(reg_ok.body)["client_id"]

    # Another path on the same origin is NOT the connected app callback and is rejected.
    reg_other_path: Final = await register_aggregate_client(
        request=_request(path="/register", method="POST"),
        request_body={"redirect_uris": [f"{CONNECTED_APP_ORIGIN}/other"]},
        token_exchange_available=True,
        lookup_hosted_redirect_origin=_connected_moyai,
    )
    assert reg_other_path.status_code == 400
    assert json.loads(reg_other_path.body)["error"] == "invalid_redirect_uri"

    # Native authorize allows the connected hosted app callback.
    native_ok: Final = await native_client_authorize(
        request=_request(path="/authorize"),
        client_id=client_id,
        redirect_uri=CONNECTED_APP_CALLBACK,
        state="xyz",
        code_challenge=CODE_CHALLENGE,
        code_challenge_method="S256",
        response_type="code",
        session_user_id="user-1",
        lookup_consent_teams=_lookup_teams,
        lookup_teams_from_database=_lookup_teams,
        lookup_hosted_redirect_origin=_connected_moyai,
    )
    assert native_ok.status_code == 303
    assert native_ok.headers["location"].startswith(f"{CONNECTED_APP_CALLBACK}?")
