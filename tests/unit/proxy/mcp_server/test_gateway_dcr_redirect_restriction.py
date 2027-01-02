"""Tests for general_settings.mcp_restrict_client_redirect_uris on gateway DCR /register and /authorize."""

from __future__ import annotations

import hashlib
import json
from base64 import urlsafe_b64encode
from typing import Final

import pytest
from pydantic import TypeAdapter
from starlette.requests import Request
from starlette.responses import Response

from litellm.proxy import proxy_server
from litellm.proxy._types import ConfigGeneralSettings
from litellm.proxy.mcp_server import discoverable_endpoints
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
DISCONNECTED_APP_CALLBACK: Final = f"https://other-moyai.example.net{MOYAI_SIGN_IN_CALLBACK_PATH}"


class _HostedOriginSpy:
    def __init__(self, origin: str | None) -> None:
        self.origin = origin
        self.calls = 0

    async def __call__(self) -> str | None:
        self.calls += 1
        return self.origin


@pytest.fixture(autouse=True)
def salt_and_clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", MASTER_KEY)
    monkeypatch.delenv("MCP_TRUSTED_REDIRECT_ORIGINS", raising=False)
    monkeypatch.delenv("PROXY_BASE_URL", raising=False)
    monkeypatch.setattr(proxy_server, "general_settings", {})


def _request(
    path: str = "/authorize",
    method: str = "GET",
    host: str = "llm.example.com",
    scheme: str = "https",
    json_body: dict[str, object] | None = None,
) -> Request:
    headers: list[tuple[bytes, bytes]] = [(b"host", host.encode("ascii"))]
    body_bytes = b""
    if json_body is not None:
        body_bytes = json.dumps(json_body).encode("utf-8")
        headers.append((b"content-type", b"application/json"))

    sent = False

    async def _receive() -> dict[str, object]:
        nonlocal sent
        if sent:
            return {"type": "http.request", "body": b"", "more_body": False}
        sent = True
        return {"type": "http.request", "body": body_bytes, "more_body": False}

    return Request(
        {
            "type": "http",
            "method": method,
            "scheme": scheme,
            "path": path,
            "query_string": b"",
            "headers": headers,
        },
        receive=_receive,
    )


_JSON_OBJECT_ADAPTER: Final = TypeAdapter(dict[str, object])


def _json_body(response: Response) -> dict[str, object]:
    return _JSON_OBJECT_ADAPTER.validate_json(bytes(response.body))


async def _connected_moyai() -> str | None:
    return CONNECTED_APP_ORIGIN


async def _lookup_teams(user_id: str) -> tuple[ConsentTeam, ...]:
    return (ConsentTeam(team_id="team-1", team_alias="Team One"),)


def test_config_general_settings_accepts_mcp_restrict_client_redirect_uris() -> None:
    assert ConfigGeneralSettings.model_validate({}).mcp_restrict_client_redirect_uris is None
    assert (
        ConfigGeneralSettings.model_validate(
            {"mcp_restrict_client_redirect_uris": True}
        ).mcp_restrict_client_redirect_uris
        is True
    )
    assert (
        ConfigGeneralSettings.model_validate(
            {"mcp_restrict_client_redirect_uris": False}
        ).mcp_restrict_client_redirect_uris
        is False
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("general_settings_value", [{}, {"mcp_restrict_client_redirect_uris": False}])
async def test_default_off_or_explicit_false_preserves_open_https_dcr_registration_and_authorize(
    monkeypatch: pytest.MonkeyPatch,
    general_settings_value: dict[str, object],
) -> None:
    monkeypatch.setattr(proxy_server, "general_settings", general_settings_value)
    monkeypatch.setenv("MCP_TRUSTED_REDIRECT_ORIGINS", "trusted.example.com")

    reg_resp: Final = await register_aggregate_client(
        request=_request(path="/register", method="POST"),
        request_body={"redirect_uris": [UNTRUSTED_REDIRECT]},
        token_exchange_available=True,
    )
    assert reg_resp.status_code == 201
    client_id: Final = str(_json_body(reg_resp)["client_id"])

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
    assert _json_body(rejected)["error"] == "invalid_redirect_uri"

    # Mixed list containing one untrusted URI is refused as a whole.
    mixed_rejected: Final = await register_aggregate_client(
        request=_request(path="/register", method="POST"),
        request_body={"redirect_uris": [LOOPBACK_REDIRECT, UNTRUSTED_REDIRECT]},
        token_exchange_available=True,
    )
    assert mixed_rejected.status_code == 400
    assert _json_body(mixed_rejected)["error"] == "invalid_redirect_uri"

    # Loopback, same-origin, and allowlisted native callbacks remain accepted.
    for allowed_uri in (LOOPBACK_REDIRECT, SAME_ORIGIN_REDIRECT, NATIVE_CALLBACK_REDIRECT):
        ok = await register_aggregate_client(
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
    assert _json_body(untrusted)["error"] == "invalid_redirect_uri"

    # Non-loopback HTTP is rejected even when the hostname is in MCP_TRUSTED_REDIRECT_ORIGINS.
    downgraded_http: Final = await register_aggregate_client(
        request=_request(path="/register", method="POST"),
        request_body={"redirect_uris": ["http://trusted.example.com/cb"]},
        token_exchange_available=True,
    )
    assert downgraded_http.status_code == 400
    assert _json_body(downgraded_http)["error"] == "invalid_redirect_uri"


@pytest.mark.asyncio
async def test_restriction_on_supports_wildcard_trusted_origins_and_proxy_base_url_same_origin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(proxy_server, "general_settings", {"mcp_restrict_client_redirect_uris": True})
    monkeypatch.setenv("MCP_TRUSTED_REDIRECT_ORIGINS", "*.example.com")
    monkeypatch.setenv("PROXY_BASE_URL", "https://gateway.corp.internal")

    # Wildcard matches strictly deeper HTTPS subdomains, not bare suffix or lookalike host.
    sub_ok: Final = await register_aggregate_client(
        request=_request(path="/register", method="POST", host="localhost:4000", scheme="http"),
        request_body={"redirect_uris": ["https://app.example.com/cb"]},
        token_exchange_available=True,
    )
    assert sub_ok.status_code == 201

    for bad_uri in ("https://example.com/cb", "https://evil-example.com/cb"):
        bad_resp = await register_aggregate_client(
            request=_request(path="/register", method="POST", host="localhost:4000", scheme="http"),
            request_body={"redirect_uris": [bad_uri]},
            token_exchange_available=True,
        )
        assert bad_resp.status_code == 400
        assert _json_body(bad_resp)["error"] == "invalid_redirect_uri"

    # PROXY_BASE_URL determines same-origin even behind TLS-terminating ingress on HTTP localhost,
    # overriding the inbound Host header.
    proxy_same_origin: Final = await register_aggregate_client(
        request=_request(path="/register", method="POST", host="other-host.internal", scheme="http"),
        request_body={"redirect_uris": ["https://gateway.corp.internal/oauth/callback"]},
        token_exchange_available=True,
    )
    assert proxy_same_origin.status_code == 201

    different_origin: Final = await register_aggregate_client(
        request=_request(path="/register", method="POST", host="other-host.internal", scheme="http"),
        request_body={"redirect_uris": ["https://other-host.internal/oauth/callback"]},
        token_exchange_available=True,
    )
    assert different_origin.status_code == 400
    assert _json_body(different_origin)["error"] == "invalid_redirect_uri"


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
    untrusted_client_id: Final = str(_json_body(reg_untrusted)["client_id"])

    reg_trusted: Final = await register_aggregate_client(
        request=_request(path="/register", method="POST"),
        request_body={"redirect_uris": [TRUSTED_REDIRECT]},
        token_exchange_available=True,
    )
    assert reg_trusted.status_code == 201
    trusted_client_id: Final = str(_json_body(reg_trusted)["client_id"])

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
    assert _json_body(agg_unauth)["error"] == "invalid_redirect_uri"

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
    assert _json_body(agg_signed_in)["error"] == "invalid_redirect_uri"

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
    assert _json_body(native_unauth)["error"] == "invalid_redirect_uri"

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
async def test_restriction_preserves_connected_hosted_app_callback_on_register_and_native_authorize_only(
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
    client_id: Final = str(_json_body(reg_ok)["client_id"])

    # Another path on the same origin is NOT the connected app callback and is rejected.
    reg_other_path: Final = await register_aggregate_client(
        request=_request(path="/register", method="POST"),
        request_body={"redirect_uris": [f"{CONNECTED_APP_ORIGIN}/other"]},
        token_exchange_available=True,
        lookup_hosted_redirect_origin=_connected_moyai,
    )
    assert reg_other_path.status_code == 400
    assert _json_body(reg_other_path)["error"] == "invalid_redirect_uri"

    # Aggregate MCP-session /authorize STILL rejects the connected Moyai callback when Moyai is not
    # in MCP_TRUSTED_REDIRECT_ORIGINS (connected hosted app callback is scoped to proxy-API grants).
    for session_user_id in (None, "user-1"):
        agg_rejected = aggregate_authorize(
            request=_request(path="/authorize"),
            client_id=client_id,
            redirect_uri=CONNECTED_APP_CALLBACK,
            state="xyz",
            code_challenge=CODE_CHALLENGE,
            code_challenge_method="S256",
            response_type="code",
            session_user_id=session_user_id,
        )
        assert agg_rejected.status_code == 400
        assert _json_body(agg_rejected)["error"] == "invalid_redirect_uri"

    # Signed-out native proxy-API /authorize allows the connected Moyai callback to reach login.
    native_signed_out_ok: Final = await native_client_authorize(
        request=_request(path="/authorize"),
        client_id=client_id,
        redirect_uri=CONNECTED_APP_CALLBACK,
        state="xyz",
        code_challenge=CODE_CHALLENGE,
        code_challenge_method="S256",
        response_type="code",
        session_user_id=None,
        lookup_consent_teams=_lookup_teams,
        lookup_teams_from_database=_lookup_teams,
        lookup_hosted_redirect_origin=_connected_moyai,
    )
    assert native_signed_out_ok.status_code == 303
    assert "/sso/key/generate" in native_signed_out_ok.headers["location"]

    # Signed-out native proxy-API /authorize rejects a disconnected Moyai callback BEFORE login.
    disconnected_spy: Final = _HostedOriginSpy(None)
    native_signed_out_disconnected: Final = await native_client_authorize(
        request=_request(path="/authorize"),
        client_id=client_id,
        redirect_uri=CONNECTED_APP_CALLBACK,
        state="xyz",
        code_challenge=CODE_CHALLENGE,
        code_challenge_method="S256",
        response_type="code",
        session_user_id=None,
        lookup_consent_teams=_lookup_teams,
        lookup_teams_from_database=_lookup_teams,
        lookup_hosted_redirect_origin=disconnected_spy,
    )
    assert native_signed_out_disconnected.status_code == 400
    assert _json_body(native_signed_out_disconnected)["error"] == "invalid_redirect_uri"
    assert disconnected_spy.calls == 1

    # Signed-in native authorize allows the connected hosted app callback.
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


@pytest.mark.asyncio
async def test_register_and_native_authorize_avoid_unnecessary_hosted_origin_lookups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Register a pre-existing untrusted non-Moyai client and a Moyai-shaped client while restriction is OFF.
    untrusted_reg: Final = await register_aggregate_client(
        request=_request(path="/register", method="POST"),
        request_body={"redirect_uris": [UNTRUSTED_REDIRECT]},
        token_exchange_available=True,
    )
    untrusted_client_id: Final = str(_json_body(untrusted_reg)["client_id"])

    disconnected_moyai_reg: Final = await register_aggregate_client(
        request=_request(path="/register", method="POST"),
        request_body={"redirect_uris": [DISCONNECTED_APP_CALLBACK]},
        token_exchange_available=True,
    )
    disconnected_moyai_client_id: Final = str(_json_body(disconnected_moyai_reg)["client_id"])

    monkeypatch.setattr(proxy_server, "general_settings", {"mcp_restrict_client_redirect_uris": True})
    monkeypatch.setenv("MCP_TRUSTED_REDIRECT_ORIGINS", "trusted.example.com")

    # 1. register_aggregate_client performs ZERO DB lookups for loopback, native, same-origin,
    # trusted-origin, non-Moyai untrusted, multi-URI lists, and query-bearing Moyai paths.
    reg_spy: Final = _HostedOriginSpy(CONNECTED_APP_ORIGIN)
    zero_lookup_accepts: Final = (
        [LOOPBACK_REDIRECT],
        [NATIVE_CALLBACK_REDIRECT],
        [SAME_ORIGIN_REDIRECT],
        [TRUSTED_REDIRECT],
        [f"http://localhost:33418{MOYAI_SIGN_IN_CALLBACK_PATH}"],
    )
    for uris in zero_lookup_accepts:
        resp = await register_aggregate_client(
            request=_request(path="/register", method="POST"),
            request_body={"redirect_uris": uris},
            token_exchange_available=True,
            lookup_hosted_redirect_origin=reg_spy,
        )
        assert resp.status_code == 201, f"Expected 201 for {uris}, got {resp.status_code}"
    assert reg_spy.calls == 0

    zero_lookup_rejects: Final = (
        [UNTRUSTED_REDIRECT],
        [f"{CONNECTED_APP_ORIGIN}/other"],
        [CONNECTED_APP_CALLBACK, LOOPBACK_REDIRECT],
        [CONNECTED_APP_CALLBACK, UNTRUSTED_REDIRECT],
        [f"{CONNECTED_APP_CALLBACK}?x=1"],
        [f"{CONNECTED_APP_CALLBACK}?"],
        [f"{CONNECTED_APP_CALLBACK};x=1"],
        [f"{CONNECTED_APP_CALLBACK};"],
    )
    for uris in zero_lookup_rejects:
        resp = await register_aggregate_client(
            request=_request(path="/register", method="POST"),
            request_body={"redirect_uris": uris},
            token_exchange_available=True,
            lookup_hosted_redirect_origin=reg_spy,
        )
        assert resp.status_code == 400, f"Expected 400 for {uris}, got {resp.status_code}"
        assert _json_body(resp)["error"] == "invalid_redirect_uri"
    assert reg_spy.calls == 0

    # Only a sole Moyai-shaped callback that failed validate_trusted_redirect_uri queries the DB (once).
    moyai_reg: Final = await register_aggregate_client(
        request=_request(path="/register", method="POST"),
        request_body={"redirect_uris": [CONNECTED_APP_CALLBACK]},
        token_exchange_available=True,
        lookup_hosted_redirect_origin=reg_spy,
    )
    assert moyai_reg.status_code == 201
    assert reg_spy.calls == 1
    moyai_client_id: Final = str(_json_body(moyai_reg)["client_id"])

    # Register loopback and trusted clients for native_client_authorize checks.
    loopback_client_id: Final = str(
        _json_body(
            await register_aggregate_client(
                request=_request(path="/register", method="POST"),
                request_body={"redirect_uris": [LOOPBACK_REDIRECT]},
                token_exchange_available=True,
            )
        )["client_id"]
    )
    trusted_client_id: Final = str(
        _json_body(
            await register_aggregate_client(
                request=_request(path="/register", method="POST"),
                request_body={"redirect_uris": [TRUSTED_REDIRECT]},
                token_exchange_available=True,
            )
        )["client_id"]
    )

    # 2. native_client_authorize performs ZERO DB lookups for invalid client_id, unregistered
    # redirect_uri, missing PKCE, loopback, trusted-origin, and non-Moyai untrusted requests.
    auth_spy: Final = _HostedOriginSpy(CONNECTED_APP_ORIGIN)
    zero_lookup_cases: Final = (
        # Invalid client_id even with Moyai callback path
        ("llm_dcrc_bogus", CONNECTED_APP_CALLBACK, CODE_CHALLENGE, "S256", "code", None, 400, "invalid_client"),
        # Unregistered Moyai callback path on a valid client
        (loopback_client_id, CONNECTED_APP_CALLBACK, CODE_CHALLENGE, "S256", "code", None, 400, "invalid_request"),
        # Missing PKCE on Moyai callback client
        (moyai_client_id, CONNECTED_APP_CALLBACK, None, None, "code", None, 400, "invalid_request"),
        # Bad response_type on Moyai callback client
        (
            moyai_client_id,
            CONNECTED_APP_CALLBACK,
            CODE_CHALLENGE,
            "S256",
            "token",
            None,
            400,
            "unsupported_response_type",
        ),
        # Untrusted non-Moyai pre-existing client
        (untrusted_client_id, UNTRUSTED_REDIRECT, CODE_CHALLENGE, "S256", "code", None, 400, "invalid_redirect_uri"),
        # Loopback signed-out and signed-in
        (loopback_client_id, LOOPBACK_REDIRECT, CODE_CHALLENGE, "S256", "code", None, 303, None),
        (loopback_client_id, LOOPBACK_REDIRECT, CODE_CHALLENGE, "S256", "code", "user-1", 200, None),
        # Trusted non-Moyai signed-out and signed-in (hosted check short-circuits on non-Moyai path)
        (trusted_client_id, TRUSTED_REDIRECT, CODE_CHALLENGE, "S256", "code", None, 303, None),
        (trusted_client_id, TRUSTED_REDIRECT, CODE_CHALLENGE, "S256", "code", "user-1", 400, "invalid_request"),
    )
    for cid, uri, challenge, method, resp_type, uid, expected_status, expected_error in zero_lookup_cases:
        resp = await native_client_authorize(
            request=_request(path="/authorize"),
            client_id=cid,
            redirect_uri=uri,
            state="xyz",
            code_challenge=challenge,
            code_challenge_method=method,
            response_type=resp_type,
            session_user_id=uid,
            lookup_consent_teams=_lookup_teams,
            lookup_teams_from_database=_lookup_teams,
            lookup_hosted_redirect_origin=auth_spy,
        )
        assert resp.status_code == expected_status
        if expected_error is not None:
            assert _json_body(resp)["error"] == expected_error
    assert auth_spy.calls == 0

    # 3. Signed-in connected Moyai request queries the DB AT MOST ONCE (reusing the resolved check).
    signed_in_moyai: Final = await native_client_authorize(
        request=_request(path="/authorize"),
        client_id=moyai_client_id,
        redirect_uri=CONNECTED_APP_CALLBACK,
        state="xyz",
        code_challenge=CODE_CHALLENGE,
        code_challenge_method="S256",
        response_type="code",
        session_user_id="user-1",
        lookup_consent_teams=_lookup_teams,
        lookup_teams_from_database=_lookup_teams,
        lookup_hosted_redirect_origin=auth_spy,
    )
    assert signed_in_moyai.status_code == 303
    assert signed_in_moyai.headers["location"].startswith(f"{CONNECTED_APP_CALLBACK}?")
    assert auth_spy.calls == 1

    # 4. Signed-out disconnected Moyai callback queries once and fails with 400 invalid_redirect_uri.
    disconnected_check: Final = await native_client_authorize(
        request=_request(path="/authorize"),
        client_id=disconnected_moyai_client_id,
        redirect_uri=DISCONNECTED_APP_CALLBACK,
        state="xyz",
        code_challenge=CODE_CHALLENGE,
        code_challenge_method="S256",
        response_type="code",
        session_user_id=None,
        lookup_consent_teams=_lookup_teams,
        lookup_teams_from_database=_lookup_teams,
        lookup_hosted_redirect_origin=auth_spy,
    )
    assert disconnected_check.status_code == 400
    assert _json_body(disconnected_check)["error"] == "invalid_redirect_uri"
    assert auth_spy.calls == 2


@pytest.mark.asyncio
async def test_discoverable_endpoints_routes_enforce_restriction_and_wire_connected_moyai(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Step 1: Register an untrusted client through discoverable_endpoints.register_client while OFF.
    untrusted_reg_resp: Final = await discoverable_endpoints.register_client(
        request=_request(
            path="/register",
            method="POST",
            json_body={"redirect_uris": [UNTRUSTED_REDIRECT], "token_endpoint_auth_method": "none"},
        )
    )
    assert isinstance(untrusted_reg_resp, Response)
    assert untrusted_reg_resp.status_code == 201
    untrusted_client_id: Final = str(_json_body(untrusted_reg_resp)["client_id"])

    # Step 2: Enable restriction and wire a spy for discoverable_endpoints._connected_moyai_url.
    monkeypatch.setattr(proxy_server, "general_settings", {"mcp_restrict_client_redirect_uris": True})
    monkeypatch.setenv("MCP_TRUSTED_REDIRECT_ORIGINS", "trusted.example.com")
    moyai_spy: Final = _HostedOriginSpy(CONNECTED_APP_ORIGIN)
    monkeypatch.setattr(discoverable_endpoints, "_connected_moyai_url", moyai_spy)

    async def _no_session(request: Request) -> str | None:
        return None

    monkeypatch.setattr(discoverable_endpoints, "_session_cookie_user_id", _no_session)

    # POST /register via route handler rejects untrusted external URI with 0 Moyai lookups.
    reg_rejected: Final = await discoverable_endpoints.register_client(
        request=_request(
            path="/register",
            method="POST",
            json_body={"redirect_uris": [UNTRUSTED_REDIRECT], "token_endpoint_auth_method": "none"},
        )
    )
    assert isinstance(reg_rejected, Response)
    assert reg_rejected.status_code == 400
    assert _json_body(reg_rejected)["error"] == "invalid_redirect_uri"
    assert moyai_spy.calls == 0

    # POST /register via route handler accepts connected Moyai callback via _connected_moyai_url wiring.
    reg_moyai: Final = await discoverable_endpoints.register_client(
        request=_request(
            path="/register",
            method="POST",
            json_body={"redirect_uris": [CONNECTED_APP_CALLBACK], "token_endpoint_auth_method": "none"},
        )
    )
    assert isinstance(reg_moyai, Response)
    assert reg_moyai.status_code == 201
    assert moyai_spy.calls == 1
    moyai_client_id: Final = str(_json_body(reg_moyai)["client_id"])

    # POST /register via route handler accepts trusted origin with 0 additional Moyai lookups.
    reg_trusted: Final = await discoverable_endpoints.register_client(
        request=_request(
            path="/register",
            method="POST",
            json_body={"redirect_uris": [TRUSTED_REDIRECT], "token_endpoint_auth_method": "none"},
        )
    )
    assert isinstance(reg_trusted, Response)
    assert reg_trusted.status_code == 201
    assert moyai_spy.calls == 1
    trusted_client_id: Final = str(_json_body(reg_trusted)["client_id"])

    # GET /authorize (aggregate MCP flow) rejects pre-existing untrusted client and connected Moyai client.
    auth_agg_untrusted: Final = await discoverable_endpoints.authorize(
        request=_request(path="/authorize"),
        redirect_uri=UNTRUSTED_REDIRECT,
        client_id=untrusted_client_id,
        state="xyz",
        code_challenge=CODE_CHALLENGE,
        code_challenge_method="S256",
        response_type="code",
    )
    assert auth_agg_untrusted.status_code == 400
    assert _json_body(auth_agg_untrusted)["error"] == "invalid_redirect_uri"

    auth_agg_moyai: Final = await discoverable_endpoints.authorize(
        request=_request(path="/authorize"),
        redirect_uri=CONNECTED_APP_CALLBACK,
        client_id=moyai_client_id,
        state="xyz",
        code_challenge=CODE_CHALLENGE,
        code_challenge_method="S256",
        response_type="code",
    )
    assert auth_agg_moyai.status_code == 400
    assert _json_body(auth_agg_moyai)["error"] == "invalid_redirect_uri"

    # GET /authorize (native proxy-API flow: resource matches proxy base URL) rejects untrusted
    # client and allows connected Moyai callback to proceed to login.
    auth_native_untrusted: Final = await discoverable_endpoints.authorize(
        request=_request(path="/authorize"),
        redirect_uri=UNTRUSTED_REDIRECT,
        client_id=untrusted_client_id,
        state="xyz",
        code_challenge=CODE_CHALLENGE,
        code_challenge_method="S256",
        response_type="code",
        resource="https://llm.example.com",
    )
    assert auth_native_untrusted.status_code == 400
    assert _json_body(auth_native_untrusted)["error"] == "invalid_redirect_uri"
    assert moyai_spy.calls == 1

    auth_native_moyai: Final = await discoverable_endpoints.authorize(
        request=_request(path="/authorize"),
        redirect_uri=CONNECTED_APP_CALLBACK,
        client_id=moyai_client_id,
        state="xyz",
        code_challenge=CODE_CHALLENGE,
        code_challenge_method="S256",
        response_type="code",
        resource="https://llm.example.com",
    )
    assert auth_native_moyai.status_code == 303
    assert "/sso/key/generate" in auth_native_moyai.headers["location"]
    assert moyai_spy.calls == 2

    # GET /authorize/mcp-session enforces restriction for both untrusted and connected-Moyai clients,
    # while allowing allowlisted trusted origins.
    mcp_sess_untrusted: Final = await discoverable_endpoints.authorize_mcp_session(
        request=_request(path="/authorize/mcp-session"),
        redirect_uri=UNTRUSTED_REDIRECT,
        client_id=untrusted_client_id,
        state="xyz",
        code_challenge=CODE_CHALLENGE,
        code_challenge_method="S256",
        response_type="code",
    )
    assert mcp_sess_untrusted.status_code == 400
    assert _json_body(mcp_sess_untrusted)["error"] == "invalid_redirect_uri"

    mcp_sess_moyai: Final = await discoverable_endpoints.authorize_mcp_session(
        request=_request(path="/authorize/mcp-session"),
        redirect_uri=CONNECTED_APP_CALLBACK,
        client_id=moyai_client_id,
        state="xyz",
        code_challenge=CODE_CHALLENGE,
        code_challenge_method="S256",
        response_type="code",
    )
    assert mcp_sess_moyai.status_code == 400
    assert _json_body(mcp_sess_moyai)["error"] == "invalid_redirect_uri"

    mcp_sess_trusted: Final = await discoverable_endpoints.authorize_mcp_session(
        request=_request(path="/authorize/mcp-session"),
        redirect_uri=TRUSTED_REDIRECT,
        client_id=trusted_client_id,
        state="xyz",
        code_challenge=CODE_CHALLENGE,
        code_challenge_method="S256",
        response_type="code",
    )
    assert mcp_sess_trusted.status_code == 303
    assert "/sso/key/generate" in mcp_sess_trusted.headers["location"]
