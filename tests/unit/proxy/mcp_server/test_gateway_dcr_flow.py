"""Tests for the aggregate gateway DCR flow (register, authorize, complete, token)."""

import hashlib
import json
import logging
import re
import secrets
import time
from base64 import urlsafe_b64encode
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from http.cookies import SimpleCookie
from typing import Final
from urllib.parse import parse_qs, urlparse

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from starlette.requests import Request
from starlette.responses import Response

from litellm.caching.caching import DualCache
from litellm.llms.base_llm.auth.jwt_signing import rfc7638_thumbprint
from litellm.proxy.auth.dpop import access_token_hash
from litellm.proxy.common_utils.encrypt_decrypt_utils import (
    decrypt_bearer_token,
    encrypt_bearer_token,
    encrypt_value_helper,
)
from litellm.proxy.mcp_server.gateway_dcr_flow import (
    _AUTH_CODE_DEBUG_KEY,
    ACCESS_TOKEN_TOKEN_TYPE,
    CONNECT_FLOW_COOKIE_PREFIX,
    GATEWAY_AUTH_CODE_PREFIX,
    GATEWAY_AUTH_CODE_TTL_SECONDS,
    HOSTED_CLIENT_ROUTES,
    HOSTED_CREDENTIAL_TTL_SECONDS,
    JWT_BEARER_GRANT_TYPE,
    MANUAL_DELIVERY_AUTH_CODE_TTL_SECONDS,
    MAX_CLIENT_ID_LENGTH,
    SUBJECT_TOKEN_TYPES,
    TOKEN_EXCHANGE_GRANT_TYPE,
    AssertionIdentity,
    ClaimOutcome,
    ConsentTeam,
    LookupServerReachability,
    MintedProxyCredential,
    ProxyCredentialMintFailure,
    ReloadUserFailure,
    SubjectIdentity,
    SubjectTokenRefusal,
    VendorCredentialState,
    _claim_refusal,
    _ConnectFlow,
    _GatewayAuthCode,
    _oauth_error,
    _open_sealed,
    _seal,
    aggregate_authorize,
    aggregate_token,
    complete_connect_flow,
    describe_connect_flow,
    introspect_gateway_token,
    is_gateway_dcr_client_id,
    is_proxy_api_resource,
    native_client_auth_contract,
    native_client_authorize,
    open_gateway_dcr_client,
    register_aggregate_client,
    require_dpop_proof,
    revoke_refresh_token,
    supported_grant_types,
)
from litellm.proxy.mcp_server.outbound_credentials.session_credentials import (
    SessionBearerAdmitted,
    SessionRefreshOpened,
    open_session_refresh_bearer,
    resolve_session_bearer,
    session_keys_from_master_key,
)
from litellm.proxy.mcp_server.outbound_credentials.session_token import (
    SESSION_ISSUER,
    SESSION_REFRESH_PREFIX,
    SessionPrincipal,
    mint_session_refresh_token,
    mint_session_token,
)
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from litellm.types.proxy.agent_identity import AgentStamp

MASTER_KEY = "sk-gateway-dcr-flow-tests"
REDIRECT_URI = "https://claude.ai/api/mcp/auth_callback"
VSCODE_REDIRECT_URIS: Final = (
    "https://insiders.vscode.dev/redirect",
    "https://vscode.dev/redirect",
    "http://127.0.0.1/",
    "http://127.0.0.1:33418/",
)
MAX_LENGTH_REDIRECT_URIS: Final = tuple(f"https://client.example/{index}/".ljust(256, "a") for index in range(4))
CODE_VERIFIER = "verifier-" + "v" * 43
CODE_CHALLENGE = urlsafe_b64encode(hashlib.sha256(CODE_VERIFIER.encode("ascii")).digest()).rstrip(b"=").decode("ascii")


@pytest.fixture(autouse=True)
def _salt_key(monkeypatch):
    monkeypatch.setenv("LITELLM_SALT_KEY", MASTER_KEY)


def _request(path="/authorize", query="", cookies=None, method="GET", headers=()):
    cookie_header = []
    if cookies:
        cookie = SimpleCookie()
        for name, value in cookies.items():
            cookie[name] = value
        cookie_header = [(b"cookie", cookie.output(header="", sep="; ").strip().encode())]
    return Request(
        {
            "type": "http",
            "method": method,
            "scheme": "https",
            "path": path,
            "query_string": query.encode(),
            "headers": [(b"host", b"llm.example.com"), *cookie_header, *headers],
        }
    )


async def _register(redirect_uris, token_exchange_available=True) -> dict:
    response = await register_aggregate_client(
        request=_request(path="/register", method="POST"),
        request_body={"redirect_uris": redirect_uris},
        token_exchange_available=token_exchange_available,
    )
    return json.loads(response.body)


async def _reload_user_active(user_id: str):
    return None


@pytest.mark.asyncio
async def test_register_mints_stateless_public_client():
    body = await _register([REDIRECT_URI])
    assert body["token_endpoint_auth_method"] == "none"
    assert body["grant_types"] == ["authorization_code", "refresh_token", TOKEN_EXCHANGE_GRANT_TYPE]
    assert "client_secret" not in body
    assert body["redirect_uris"] == [REDIRECT_URI]
    assert is_gateway_dcr_client_id(body["client_id"])
    record = open_gateway_dcr_client(body["client_id"])
    assert record is not None
    assert record.redirect_uris == (REDIRECT_URI,)


@pytest.mark.asyncio
async def test_register_omits_the_exchange_grant_where_the_gateway_cannot_serve_it():
    body = await _register([REDIRECT_URI], token_exchange_available=False)
    assert body["grant_types"] == ["authorization_code", "refresh_token"]


@pytest.mark.asyncio
@pytest.mark.parametrize("redirect_uris", [VSCODE_REDIRECT_URIS, MAX_LENGTH_REDIRECT_URIS])
async def test_register_four_callbacks_preserves_metadata(redirect_uris: tuple[str, ...]) -> None:
    response: Final = await register_aggregate_client(
        request=_request(path="/register", method="POST"),
        token_exchange_available=True,
        request_body={
            "client_name": "Visual Studio Code",
            "client_uri": "https://code.visualstudio.com",
            "grant_types": ["authorization_code", "refresh_token"],
            "response_types": ["code"],
            "redirect_uris": list(redirect_uris),
            "token_endpoint_auth_method": "none",
            "application_type": "native",
        },
    )
    assert response.status_code == 201
    body: Final = json.loads(response.body)
    assert body["redirect_uris"] == list(redirect_uris)
    assert body["token_endpoint_auth_method"] == "none"
    assert "client_secret" not in body
    assert len(body["client_id"]) <= MAX_CLIENT_ID_LENGTH
    record: Final = open_gateway_dcr_client(body["client_id"])
    assert record is not None
    assert record.redirect_uris == redirect_uris


@pytest.mark.asyncio
async def test_register_rejects_five_valid_callbacks() -> None:
    response: Final = await register_aggregate_client(
        request=_request(path="/register", method="POST"),
        token_exchange_available=True,
        request_body={"redirect_uris": [*VSCODE_REDIRECT_URIS, "http://127.0.0.1:33419/"]},
    )
    assert response.status_code == 400
    assert json.loads(response.body) == {
        "error": "invalid_redirect_uri",
        "error_description": "redirect_uris must be a list of 1 to 4 URIs",
    }


@pytest.mark.asyncio
async def test_register_four_callbacks_preserves_encoded_size_guard() -> None:
    response: Final = await register_aggregate_client(
        request=_request(path="/register", method="POST"),
        token_exchange_available=True,
        request_body={"redirect_uris": [f"https://client.example/{index}/".ljust(256, "é") for index in range(4)]},
    )
    assert response.status_code == 400
    assert json.loads(response.body) == {
        "error": "invalid_client_metadata",
        "error_description": "registered metadata is too large",
    }


@pytest.mark.asyncio
async def test_register_allows_loopback_http_for_dev_clients():
    body = await _register(["http://localhost:6274/oauth/callback"])
    assert is_gateway_dcr_client_id(body["client_id"])


@pytest.mark.parametrize(
    "code_challenge",
    ["short", "", "p" * 300, "ünïcode-challenge", "AAAA" * 20],
)
def test_pkce_mismatched_challenge_returns_false_never_raises(code_challenge):
    """A wrong-length or non-ASCII code_challenge must VERIFY FALSE, not raise.

    Pins the reason this compares bytes rather than str: hmac.compare_digest raises TypeError on
    two str with non-ASCII content, but on bytes of unequal length it simply returns False. A
    review flagged this as an unhandled 500 on length mismatch; encoding both sides to bytes is
    exactly what makes that impossible, so the claim is pinned here rather than in a comment."""
    from litellm.proxy.mcp_server.gateway_dcr_flow import _pkce_verifier_matches

    assert _pkce_verifier_matches("a" * 43, code_challenge) is False


@pytest.mark.asyncio
async def test_register_allows_allowlisted_native_callback():
    """Native MCP clients register a private-use scheme, not https. Registration shares
    the one redirect-URI shape owner with /authorize, so the callback the allowlist
    already trusts there is registrable here rather than rejected as non-https."""
    body = await _register(["cursor://anysphere.cursor-mcp/oauth/callback"])
    assert is_gateway_dcr_client_id(body["client_id"])
    record = open_gateway_dcr_client(body["client_id"])
    assert record is not None
    assert record.redirect_uris == ("cursor://anysphere.cursor-mcp/oauth/callback",)


@pytest.mark.asyncio
async def test_register_rejects_userinfo_spoofed_origin():
    """``https://claude.ai@attacker.example/cb`` parses with netloc
    ``claude.ai@attacker.example``, so a naive origin display on the consent screen reads
    as claude.ai while the code would be delivered to attacker.example. Rejected at
    registration, which is the only way such a URI could enter a sealed client."""
    response = await register_aggregate_client(
        request=_request(path="/register", method="POST"),
        request_body={"redirect_uris": ["https://claude.ai@attacker.example/callback"]},
        token_exchange_available=True,
    )
    assert response.status_code == 400
    assert json.loads(response.body)["error"] == "invalid_redirect_uri"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "redirect_uris",
    [
        [],
        "not-a-list",
        ["http://evil.example.com/callback"],
        ["https://claude.ai/cb#fragment"],
        ["ftp://claude.ai/cb"],
        ["https://a.example.com/" + "p" * 300],
        [12345],
    ],
)
async def test_register_rejects_bad_redirect_uris(redirect_uris):
    response = await register_aggregate_client(
        request=_request(path="/register", method="POST"),
        request_body={"redirect_uris": redirect_uris},
        token_exchange_available=True,
    )
    assert response.status_code == 400
    assert json.loads(response.body)["error"] in ("invalid_redirect_uri", "invalid_client_metadata")


@pytest.mark.asyncio
async def test_tampered_client_id_does_not_open():
    body = await _register([REDIRECT_URI])
    tampered = body["client_id"][:-4] + "AAAA"
    assert open_gateway_dcr_client(tampered) is None
    assert open_gateway_dcr_client("llm_dcrc_garbage") is None
    assert open_gateway_dcr_client("other_prefix") is None


def _authorize(
    client_id,
    session_user_id,
    redirect_uri=REDIRECT_URI,
    challenge=CODE_CHALLENGE,
    method="S256",
    response_type="code",
    scope: str | None = None,
):
    query: Final = f"client_id={client_id}" if scope is None else f"client_id={client_id}&scope={scope}"
    return aggregate_authorize(
        request=_request(query=query),
        client_id=client_id,
        redirect_uri=redirect_uri,
        state="client-state-123",
        code_challenge=challenge,
        code_challenge_method=method,
        response_type=response_type,
        session_user_id=session_user_id,
        scope=scope,
    )


@pytest.mark.asyncio
async def test_authorize_validation_failures_never_redirect_to_client():
    client_id = (await _register([REDIRECT_URI]))["client_id"]
    for response, expected_error in (
        (_authorize("llm_dcrc_bogus", "u1"), "invalid_client"),
        (_authorize(client_id, "u1", redirect_uri="https://attacker.example.com/cb"), "invalid_request"),
        (_authorize(client_id, "u1", response_type="token"), "unsupported_response_type"),
        (_authorize(client_id, "u1", challenge=None), "invalid_request"),
        (_authorize(client_id, "u1", method="plain"), "invalid_request"),
    ):
        assert response.status_code == 400
        assert json.loads(response.body)["error"] == expected_error


@pytest.mark.asyncio
async def test_authorize_without_session_redirects_to_login_with_return_to():
    client_id = (await _register([REDIRECT_URI]))["client_id"]
    response = _authorize(client_id, session_user_id=None, scope="litellm:mcp_server:missing")
    assert response.status_code == 303
    location = response.headers["location"]
    assert location.startswith("https://llm.example.com/sso/key/generate?return_to=")
    assert "return_to=%2Fauthorize" in location
    assert "scope=litellm:mcp_server:missing" in parse_qs(urlparse(location).query)["return_to"][0]


@pytest.mark.asyncio
async def test_authorize_with_session_hands_browser_to_connect_page_with_flow_cookie():
    client_id = (await _register([REDIRECT_URI]))["client_id"]
    response = _authorize(client_id, session_user_id="u1")
    assert response.status_code == 303
    location = urlparse(response.headers["location"])
    assert location.path == "/ui/connect/"
    params = parse_qs(location.query)
    handle = params["connect_flow"][0]
    assert set(params) == {"connect_flow"}
    set_cookie = response.headers["set-cookie"]
    assert f"{CONNECT_FLOW_COOKIE_PREFIX}{handle}" in set_cookie
    assert "HttpOnly" in set_cookie
    return handle, set_cookie


def _flow_cookie_from(response) -> tuple:
    location = urlparse(response.headers["location"])
    handle = parse_qs(location.query)["connect_flow"][0]
    cookie = SimpleCookie()
    cookie.load(response.headers["set-cookie"])
    name = f"{CONNECT_FLOW_COOKIE_PREFIX}{handle}"
    return handle, {name: cookie[name].value}


@pytest.mark.asyncio
@pytest.mark.parametrize("redirect_uris", [(REDIRECT_URI,), VSCODE_REDIRECT_URIS, MAX_LENGTH_REDIRECT_URIS])
async def test_full_walk_register_authorize_complete_token_and_replay(redirect_uris: tuple[str, ...]):
    """The whole front door on one deterministic walk: register -> authorize ->
    complete -> token, then the security edges on the same artifacts (user mismatch,
    PKCE mismatch, single-use replay, refresh rotation, cross-client refresh)."""
    redirect_uri: Final = redirect_uris[-1]
    client_id = (await _register(list(redirect_uris)))["client_id"]
    authorize_response = _authorize(client_id, session_user_id="u1", redirect_uri=redirect_uri)
    handle, cookies = _flow_cookie_from(authorize_response)

    denied = await complete_connect_flow(
        request=_request("/authorize/complete", cookies=cookies, method="POST"),
        flow_handle=handle,
        session_user_id="attacker",
        cache=DualCache(),
    )
    assert denied.status_code == 403

    anonymous = await complete_connect_flow(
        request=_request("/authorize/complete", cookies=cookies, method="POST"),
        flow_handle=handle,
        session_user_id=None,
        cache=DualCache(),
    )
    assert anonymous.status_code == 401

    completed = await complete_connect_flow(
        request=_request("/authorize/complete", cookies=cookies, method="POST"),
        flow_handle=handle,
        session_user_id="u1",
        cache=DualCache(),
    )
    assert completed.status_code == 303
    redirect = urlparse(completed.headers["location"])
    assert f"{redirect.scheme}://{redirect.netloc}{redirect.path}" == redirect_uri
    params = parse_qs(redirect.query)
    assert params["state"] == ["client-state-123"]
    code = params["code"][0]
    assert code.startswith(GATEWAY_AUTH_CODE_PREFIX)

    cache = DualCache()

    async def _token(**overrides):
        arguments = {
            "request": _request("/token", method="POST"),
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": redirect_uri,
            "client_id": client_id,
            "code_verifier": CODE_VERIFIER,
            "refresh_token": None,
            "master_key": MASTER_KEY,
            "reload_user": _reload_user_active,
            "cache": cache,
        }
        return await aggregate_token(**{**arguments, **overrides})

    wrong_verifier = await _token(code_verifier="wrong-" + "w" * 43)
    assert json.loads(wrong_verifier.body)["error"] == "invalid_grant"

    wrong_client = await _token(client_id=(await _register([REDIRECT_URI]))["client_id"])
    assert json.loads(wrong_client.body)["error"] == "invalid_grant"

    token_response = await _token()
    assert token_response.status_code == 200
    payload = json.loads(token_response.body)
    assert payload["token_type"] == "Bearer"
    assert 0 < payload["expires_in"] <= 3600

    keys = session_keys_from_master_key(MASTER_KEY)
    admitted = resolve_session_bearer(f"Bearer {payload['access_token']}", keys, datetime.now(timezone.utc))
    assert isinstance(admitted, SessionBearerAdmitted)
    assert admitted.principal.user_id == "u1"
    assert admitted.principal.client_id == client_id

    replay = await _token()
    assert json.loads(replay.body)["error"] == "invalid_grant"

    refreshed = await _token(grant_type="refresh_token", code=None, refresh_token=payload["refresh_token"])
    assert refreshed.status_code == 200
    rotated = json.loads(refreshed.body)
    assert rotated["refresh_token"] != payload["refresh_token"]

    # Rotation is single-use: replaying the now-consumed refresh token cannot mint a second pair
    # (a captured token is dead once the legitimate holder has rotated).
    replayed = await _token(grant_type="refresh_token", code=None, refresh_token=payload["refresh_token"])
    assert json.loads(replayed.body)["error"] == "invalid_grant"
    assert "already used" in json.loads(replayed.body).get("error_description", "")

    cross_client = await _token(
        grant_type="refresh_token",
        code=None,
        refresh_token=payload["refresh_token"],
        client_id=(await _register([REDIRECT_URI]))["client_id"],
    )
    assert json.loads(cross_client.body)["error"] == "invalid_grant"


@pytest.mark.asyncio
async def test_complete_rejects_missing_tampered_and_expired_flows():
    missing = await complete_connect_flow(
        request=_request("/authorize/complete", method="POST"),
        flow_handle="nope",
        session_user_id="u1",
        cache=DualCache(),
    )
    assert missing.status_code == 400

    tampered = await complete_connect_flow(
        request=_request("/authorize/complete", cookies={f"{CONNECT_FLOW_COOKIE_PREFIX}h1": "garbage"}, method="POST"),
        flow_handle="h1",
        session_user_id="u1",
        cache=DualCache(),
    )
    assert tampered.status_code == 400


@pytest.mark.asyncio
async def test_token_rejects_expired_code_and_missing_configuration():
    expired_code = _seal(
        GATEWAY_AUTH_CODE_PREFIX,
        _GatewayAuthCode(
            user_id="u1",
            client_id="llm_dcrc_x",
            redirect_uri=REDIRECT_URI,
            code_challenge=CODE_CHALLENGE,
            jti="jti-1",
            iat=int((datetime.now(timezone.utc) - timedelta(seconds=500)).timestamp()),
            exp=int((datetime.now(timezone.utc) - timedelta(seconds=500 - GATEWAY_AUTH_CODE_TTL_SECONDS)).timestamp()),
        ),
    )
    response = await aggregate_token(
        request=_request("/token", method="POST"),
        grant_type="authorization_code",
        code=expired_code,
        redirect_uri=REDIRECT_URI,
        client_id="llm_dcrc_x",
        code_verifier=CODE_VERIFIER,
        refresh_token=None,
        master_key=MASTER_KEY,
        reload_user=_reload_user_active,
        cache=DualCache(),
    )
    assert json.loads(response.body)["error"] == "invalid_grant"

    no_master_key = await aggregate_token(
        request=_request("/token", method="POST"),
        grant_type="authorization_code",
        code="llm_gcode_x",
        redirect_uri=REDIRECT_URI,
        client_id="llm_dcrc_x",
        code_verifier=CODE_VERIFIER,
        refresh_token=None,
        master_key=None,
        reload_user=_reload_user_active,
        cache=DualCache(),
    )
    assert no_master_key.status_code == 500
    assert json.loads(no_master_key.body)["error"] == "server_error"

    unsupported = await aggregate_token(
        request=_request("/token", method="POST"),
        grant_type="password",
        code=None,
        redirect_uri=None,
        client_id="llm_dcrc_x",
        code_verifier=None,
        refresh_token=None,
        master_key=MASTER_KEY,
        reload_user=_reload_user_active,
        cache=DualCache(),
    )
    assert json.loads(unsupported.body)["error"] == "unsupported_grant_type"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure,expected_status,expected_error",
    [
        ("no_active_key", 400, "invalid_grant"),
        ("unavailable", 503, "temporarily_unavailable"),
        ("faulted", 503, "temporarily_unavailable"),
        ("unresolvable", 500, "server_error"),
    ],
)
async def test_token_gates_on_live_user_revalidation(failure, expected_status, expected_error):
    client_id = (await _register([REDIRECT_URI]))["client_id"]
    authorize_response = _authorize(client_id, session_user_id="deactivated-user")
    handle, cookies = _flow_cookie_from(authorize_response)
    completed = await complete_connect_flow(
        request=_request("/authorize/complete", cookies=cookies, method="POST"),
        flow_handle=handle,
        session_user_id="deactivated-user",
        cache=DualCache(),
    )
    code = parse_qs(urlparse(completed.headers["location"]).query)["code"][0]

    async def _reload_user_failing(user_id: str):
        return failure

    response = await aggregate_token(
        request=_request("/token", method="POST"),
        grant_type="authorization_code",
        code=code,
        redirect_uri=REDIRECT_URI,
        client_id=client_id,
        code_verifier=CODE_VERIFIER,
        refresh_token=None,
        master_key=MASTER_KEY,
        reload_user=_reload_user_failing,
        cache=DualCache(),
    )
    assert response.status_code == expected_status
    assert json.loads(response.body)["error"] == expected_error


def test_permanent_db_fault_503_does_not_promise_a_retry_will_help():
    """Both DB failures are 503 temporarily_unavailable (the only OAuth error a client reads as a
    server-side outage), so the description is the one place the two are told apart: a transient outage
    says retry, a fault that never heals must say retrying will not help and point at the deployment."""
    from litellm.proxy.mcp_server.gateway_dcr_flow import (
        _consent_lookup_failure_response,
        _mint_failure_response,
        _reload_failure_response,
    )

    for render in (_reload_failure_response, _consent_lookup_failure_response, _mint_failure_response):
        transient = json.loads(render("unavailable").body)["error_description"]
        faulted = json.loads(render("faulted").body)["error_description"]
        assert transient == "the gateway database is unavailable; retry"
        assert "retry" not in faulted.replace("retrying will not help", "")
        assert "not a transient outage" in faulted
        assert "retrying will not help" in faulted


@pytest.mark.asyncio
async def test_flow_is_single_use_shared_cache_rejects_second_complete():
    """A double-submit of the finish step mints only ONE code: the second complete over the
    same cache fails invalid_request (atomic flow claim), so one sign-in cannot yield two codes."""
    cache = DualCache()
    client_id = (await _register([REDIRECT_URI]))["client_id"]
    handle, cookies = _flow_cookie_from(_authorize(client_id, session_user_id="u1"))

    first = await complete_connect_flow(
        request=_request("/authorize/complete", cookies=cookies, method="POST"),
        flow_handle=handle,
        session_user_id="u1",
        cache=cache,
    )
    assert first.status_code == 303
    second = await complete_connect_flow(
        request=_request("/authorize/complete", cookies=cookies, method="POST"),
        flow_handle=handle,
        session_user_id="u1",
        cache=cache,
    )
    assert second.status_code == 400
    assert json.loads(second.body)["error"] == "invalid_request"


@pytest.mark.asyncio
async def test_token_rejects_out_of_range_code_verifier():
    """RFC 7636: a code_verifier outside 43-128 chars is invalid_request, not a confusing
    invalid_grant PKCE-mismatch."""
    for bad in ["short", "x" * 200]:
        response = await aggregate_token(
            request=_request("/token", method="POST"),
            grant_type="authorization_code",
            code="llm_gcode_whatever",
            redirect_uri=REDIRECT_URI,
            client_id="llm_dcrc_x",
            code_verifier=bad,
            refresh_token=None,
            master_key=MASTER_KEY,
            reload_user=_reload_user_active,
            cache=DualCache(),
        )
        assert response.status_code == 400
        assert json.loads(response.body)["error"] == "invalid_request"


@pytest.mark.asyncio
async def test_authorize_rejects_over_long_state():
    client_id = (await _register([REDIRECT_URI]))["client_id"]
    response = aggregate_authorize(
        request=_request(query=f"client_id={client_id}"),
        client_id=client_id,
        redirect_uri=REDIRECT_URI,
        state="s" * 2000,
        code_challenge=CODE_CHALLENGE,
        code_challenge_method="S256",
        response_type="code",
        session_user_id="u1",
    )
    assert response.status_code == 400
    assert json.loads(response.body)["error"] == "invalid_request"


@pytest.mark.asyncio
async def test_non_ascii_code_challenge_fails_grant_not_500():
    """A non-ASCII code_challenge (unvalidated from the client) must yield a clean
    invalid_grant, never a TypeError-driven 500 (bytes comparison, not str)."""
    client_id = (await _register([REDIRECT_URI]))["client_id"]
    # Seal a code carrying a non-ASCII challenge directly (authorize requires S256 shape,
    # but the challenge charset is not validated there, so this state is reachable).
    from datetime import datetime, timezone

    code = _seal(
        GATEWAY_AUTH_CODE_PREFIX,
        _GatewayAuthCode(
            user_id="u1",
            client_id=client_id,
            redirect_uri=REDIRECT_URI,
            code_challenge="challenge-with-€-non-ascii",
            jti="jti-x",
            iat=int(datetime.now(timezone.utc).timestamp()),
            exp=int(datetime.now(timezone.utc).timestamp()) + 120,
        ),
    )
    response = await aggregate_token(
        request=_request("/token", method="POST"),
        grant_type="authorization_code",
        code=code,
        redirect_uri=REDIRECT_URI,
        client_id=client_id,
        code_verifier=CODE_VERIFIER,
        refresh_token=None,
        master_key=MASTER_KEY,
        reload_user=_reload_user_active,
        cache=DualCache(),
    )
    assert response.status_code == 400
    assert json.loads(response.body)["error"] == "invalid_grant"


@pytest.mark.asyncio
async def test_single_use_guard_in_memory_is_single_use_within_process():
    """No Redis configured (single-replica): the in-memory increment is authoritative — the first claim
    wins, a replay of the same id loses."""
    from litellm.proxy.mcp_server.gateway_dcr_flow import _SingleUseGuard

    guard = _SingleUseGuard(DualCache())  # redis_cache is None
    assert await guard.claim("jti-inmem", 60) == "first"
    assert await guard.claim("jti-inmem", 60) == "replayed"


@pytest.mark.asyncio
async def test_single_use_guard_uses_redis_as_sole_authority_when_configured():
    """With Redis configured it is the SOLE authority: the shared INCR result decides the claim (1 →
    first caller, >1 → replay), and the per-worker in-memory count is never consulted."""
    from unittest.mock import AsyncMock, MagicMock

    from litellm.proxy.mcp_server.gateway_dcr_flow import _SingleUseGuard

    cache = DualCache()
    cache.redis_cache = MagicMock()
    cache.redis_cache.async_increment = AsyncMock(return_value=1)
    # in-memory must NOT be consulted when Redis is configured — poison it so any fallback is visible.
    cache.async_increment_cache = AsyncMock(side_effect=AssertionError("must not fall back to in-memory"))

    guard = _SingleUseGuard(cache)
    assert await guard.claim("jti-redis", 60) == "first"
    cache.redis_cache.async_increment = AsyncMock(return_value=2)
    assert await guard.claim("jti-redis", 60) == "replayed"


@pytest.mark.asyncio
async def test_single_use_guard_fails_closed_when_redis_errors():
    """A Redis fault must fail the claim CLOSED (refuse the id) rather than fall back to the per-worker
    in-memory count — which would let each replica observe count==1 and replay the one-time id (the
    Cursor/Veria replay-across-workers finding)."""
    from unittest.mock import AsyncMock, MagicMock

    from litellm.proxy.mcp_server.gateway_dcr_flow import _SingleUseGuard

    cache = DualCache()
    cache.redis_cache = MagicMock()
    cache.redis_cache.async_increment = AsyncMock(side_effect=ConnectionError("redis down"))
    cache.async_increment_cache = AsyncMock(return_value=1)  # would fail OPEN if the guard fell back

    guard = _SingleUseGuard(cache)
    assert await guard.claim("jti-fault", 60) == "unavailable"  # fail closed, not a fallback count of 1


@pytest.mark.asyncio
async def test_single_use_guard_peek_fails_closed_when_redis_errors():
    """The peek that gates a refresh on its chain's revocation marker must read the Redis client
    itself: the cache wrapper's get swallows a fault into ``None``, which would make a revoked chain
    look unclaimed for exactly as long as Redis is down."""
    from unittest.mock import AsyncMock, MagicMock

    from litellm.proxy.mcp_server.gateway_dcr_flow import _SingleUseGuard

    cache = DualCache()
    cache.redis_cache = MagicMock()
    cache.redis_cache.async_get_cache = AsyncMock(return_value=None)
    cache.redis_cache.check_and_fix_namespace = MagicMock(side_effect=lambda key: key)
    cache.redis_cache.init_async_client.return_value.get = AsyncMock(side_effect=ConnectionError("redis down"))

    guard = _SingleUseGuard(cache)
    assert await guard.peek("family-fault") == "unavailable"

    cache.redis_cache.init_async_client.return_value.get = AsyncMock(return_value=b"1")
    assert await guard.peek("family-fault") == "claimed"


@pytest.mark.asyncio
async def test_single_use_guard_peek_reads_the_key_under_the_namespace_claim_wrote():
    """A configured ``redis_namespace`` prefixes every key the cache wrapper writes, so the raw client
    read behind peek must ask for the same prefixed key: a revocation written under ``ns:...`` and
    peeked at the bare key would never be seen, and the revoked chain would keep renewing."""
    from unittest.mock import AsyncMock, MagicMock

    from litellm.proxy.mcp_server.gateway_dcr_flow import _SingleUseGuard

    stored: dict[str, int] = {}  # mutable-ok: the fake Redis store the test inspects

    def namespaced(key: str) -> str:
        return f"ns:{key}"

    async def increment(key: str, value: int, ttl: int) -> int:
        stored[namespaced(key)] = stored.get(namespaced(key), 0) + value
        return stored[namespaced(key)]

    async def raw_get(key: str) -> bytes | None:
        return None if key not in stored else str(stored[key]).encode()

    cache = DualCache()
    cache.redis_cache = MagicMock()
    cache.redis_cache.check_and_fix_namespace = MagicMock(side_effect=namespaced)
    cache.redis_cache.async_increment = AsyncMock(side_effect=increment)
    cache.redis_cache.init_async_client.return_value.get = AsyncMock(side_effect=raw_get)

    guard = _SingleUseGuard(cache)
    assert await guard.peek("family-ns") == "unclaimed"
    assert await guard.claim("family-ns", 60) == "first"
    assert set(stored) == {"ns:family-ns"}
    assert await guard.peek("family-ns") == "claimed"


LOOPBACK_REDIRECT_URI = "http://localhost:3118/callback"


async def _complete(redirect_uri: str, delivery, cookies=None, handle=None, session_user_id="u1"):
    client_id = (await _register([redirect_uri]))["client_id"]
    if cookies is None:
        handle, cookies = _flow_cookie_from(_authorize(client_id, session_user_id="u1", redirect_uri=redirect_uri))
    response = await complete_connect_flow(
        request=_request("/authorize/complete", cookies=cookies, method="POST"),
        flow_handle=handle,
        session_user_id=session_user_id,
        cache=DualCache(),
        delivery=delivery,
    )
    return client_id, response


def _callback_url_from_page(response) -> str:
    import html as html_lib
    import re

    match = re.search(r'value="([^"]+)"', response.body.decode())
    assert match is not None
    return html_lib.unescape(match.group(1))


@pytest.mark.asyncio
async def test_manual_delivery_renders_pasteable_callback_url_for_loopback_client():
    """The LIT-4863 headless path: a loopback client on another machine gets the callback
    URL on a page instead of a dead 303, and the code on that page is a full-fidelity
    authorization code (PKCE-bound, single-use, redeemable at /token)."""
    client_id, response = await _complete(LOOPBACK_REDIRECT_URI, delivery="manual")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert response.headers["cache-control"] == "no-store"
    assert f"{CONNECT_FLOW_COOKIE_PREFIX}" in response.headers["set-cookie"]

    callback_url = _callback_url_from_page(response)
    parsed = urlparse(callback_url)
    assert f"{parsed.scheme}://{parsed.netloc}{parsed.path}" == LOOPBACK_REDIRECT_URI
    params = parse_qs(parsed.query)
    assert params["state"] == ["client-state-123"]
    code = params["code"][0]
    assert code.startswith(GATEWAY_AUTH_CODE_PREFIX)

    cache = DualCache()
    token_response = await aggregate_token(
        request=_request("/token", method="POST"),
        grant_type="authorization_code",
        code=code,
        redirect_uri=LOOPBACK_REDIRECT_URI,
        client_id=client_id,
        code_verifier=CODE_VERIFIER,
        refresh_token=None,
        master_key=MASTER_KEY,
        reload_user=_reload_user_active,
        cache=cache,
    )
    assert token_response.status_code == 200

    replay = await aggregate_token(
        request=_request("/token", method="POST"),
        grant_type="authorization_code",
        code=code,
        redirect_uri=LOOPBACK_REDIRECT_URI,
        client_id=client_id,
        code_verifier=CODE_VERIFIER,
        refresh_token=None,
        master_key=MASTER_KEY,
        reload_user=_reload_user_active,
        cache=cache,
    )
    assert json.loads(replay.body)["error"] == "invalid_grant"


@pytest.mark.asyncio
async def test_manual_delivery_code_gets_the_longer_ttl_and_redirect_code_does_not():
    _, manual = await _complete(LOOPBACK_REDIRECT_URI, delivery="manual")
    manual_code = parse_qs(urlparse(_callback_url_from_page(manual)).query)["code"][0]
    opened_manual = _open_sealed(manual_code, GATEWAY_AUTH_CODE_PREFIX, _GatewayAuthCode, _AUTH_CODE_DEBUG_KEY)
    assert opened_manual is not None
    assert opened_manual.exp - opened_manual.iat == MANUAL_DELIVERY_AUTH_CODE_TTL_SECONDS

    _, redirected = await _complete(LOOPBACK_REDIRECT_URI, delivery=None)
    redirect_code = parse_qs(urlparse(redirected.headers["location"]).query)["code"][0]
    opened_redirect = _open_sealed(redirect_code, GATEWAY_AUTH_CODE_PREFIX, _GatewayAuthCode, _AUTH_CODE_DEBUG_KEY)
    assert opened_redirect is not None
    assert opened_redirect.exp - opened_redirect.iat == GATEWAY_AUTH_CODE_TTL_SECONDS


@pytest.mark.asyncio
@pytest.mark.parametrize("delivery", [None, "redirect"])
async def test_loopback_client_still_redirects_when_manual_not_requested(delivery):
    _, response = await _complete(LOOPBACK_REDIRECT_URI, delivery=delivery)
    assert response.status_code == 303
    assert response.headers["location"].startswith(LOOPBACK_REDIRECT_URI)


@pytest.mark.asyncio
async def test_manual_delivery_is_ignored_for_routable_redirect_uri():
    """A routable redirect URI works from any browser by construction, so manual is a
    no-op there and the flow keeps its normal shape."""
    _, response = await _complete(REDIRECT_URI, delivery="manual")
    assert response.status_code == 303
    assert response.headers["location"].startswith(REDIRECT_URI)


@pytest.mark.asyncio
async def test_unknown_delivery_value_is_rejected_before_the_flow_is_consumed():
    """A typo'd delivery must not burn the single-use flow: the user fixes the form and
    finishes normally."""
    client_id = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    handle, cookies = _flow_cookie_from(_authorize(client_id, session_user_id="u1", redirect_uri=LOOPBACK_REDIRECT_URI))

    rejected = await complete_connect_flow(
        request=_request("/authorize/complete", cookies=cookies, method="POST"),
        flow_handle=handle,
        session_user_id="u1",
        cache=DualCache(),
        delivery="carrier-pigeon",
    )
    assert rejected.status_code == 400
    assert json.loads(rejected.body)["error"] == "invalid_request"

    retried = await complete_connect_flow(
        request=_request("/authorize/complete", cookies=cookies, method="POST"),
        flow_handle=handle,
        session_user_id="u1",
        cache=DualCache(),
        delivery="manual",
    )
    assert retried.status_code == 200


@pytest.mark.asyncio
async def test_manual_delivery_page_escapes_client_influenced_values():
    """redirect_uri (and everything else on the page) is client-registered input; a quote
    or tag in its path must render inert."""
    hostile_uri = 'http://127.0.0.1:9/cb"><script>alert(1)</script>'
    _, response = await _complete(hostile_uri, delivery="manual")
    assert response.status_code == 200
    body = response.body.decode()
    assert "<script>alert(1)</script>" not in body
    assert "&lt;script&gt;" in body


class _TtlRecordingCache(DualCache):
    """Captures the TTL of every single-use claim recorded through the in-memory arm."""

    def __init__(self):
        super().__init__()
        self.claim_ttls: dict = {}

    async def async_increment_cache(self, key, value, ttl=None, **kwargs):
        self.claim_ttls[key] = ttl
        return await super().async_increment_cache(key, value, ttl=ttl, **kwargs)


@pytest.mark.asyncio
async def test_used_code_marker_outlives_the_manually_delivered_code():
    """Veria review finding on the LIT-4863 change: a manual code lives 300s, but the
    used-code marker was retained for the 120s redirect lifetime plus buffer, so a client
    could redeem, wait out the marker, and redeem the still-valid code again. The marker's
    TTL must cover the code's own remaining lifetime plus the claim buffer."""
    client_id, response = await _complete(LOOPBACK_REDIRECT_URI, delivery="manual")
    code = parse_qs(urlparse(_callback_url_from_page(response)).query)["code"][0]

    cache = _TtlRecordingCache()
    token_response = await aggregate_token(
        request=_request("/token", method="POST"),
        grant_type="authorization_code",
        code=code,
        redirect_uri=LOOPBACK_REDIRECT_URI,
        client_id=client_id,
        code_verifier=CODE_VERIFIER,
        refresh_token=None,
        master_key=MASTER_KEY,
        reload_user=_reload_user_active,
        cache=cache,
    )
    assert token_response.status_code == 200

    marker_ttls = [ttl for key, ttl in cache.claim_ttls.items() if key.startswith("mcp_gateway_dcr_code_used:")]
    assert len(marker_ttls) == 1
    assert marker_ttls[0] >= MANUAL_DELIVERY_AUTH_CODE_TTL_SECONDS


@pytest.mark.asyncio
@pytest.mark.parametrize("redirect_uri", [LOOPBACK_REDIRECT_URI, "http://127.0.0.1:9/cb$(whoami)&calc& rem x"])
async def test_manual_delivery_page_renders_the_url_as_data_never_as_a_shell_command(redirect_uri):
    """Two review rounds proved no single command string is safe across POSIX shells,
    cmd.exe, and PowerShell (single quotes are not quoting in cmd.exe; percent expands
    there even inside double quotes), so the page must render the callback URL as data
    only and never as a ready-to-paste command."""
    _, response = await _complete(redirect_uri, delivery="manual")
    assert response.status_code == 200
    body = response.body.decode()
    assert "<code>" not in body
    assert 'curl "' not in body
    assert "curl '" not in body
    assert 'value="' in body


def _scoped_mcp_server(name="github", auth_type="oauth2", **kw):
    from litellm.types.mcp import MCPAuth
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    return MCPServer(
        server_id=f"{name}-id",
        name=name,
        server_name=name,
        alias=name,
        url="https://upstream.example/mcp",
        transport="http",
        auth_type=MCPAuth(auth_type) if auth_type is not None else None,
        **kw,
    )


SCOPED_RESOURCE = "https://llm.example.com/mcp/github"
_MANAGER_PATCH = "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager"


def _scoped_authorize(
    client_id: str,
    resource: str | None,
    session_user_id: str | None = "u1",
    scope: str | None = None,
) -> Response:
    return aggregate_authorize(
        request=_request(query=f"client_id={client_id}"),
        client_id=client_id,
        redirect_uri=REDIRECT_URI,
        state="client-state-123",
        code_challenge=CODE_CHALLENGE,
        code_challenge_method="S256",
        response_type="code",
        session_user_id=session_user_id,
        resource=resource,
        scope=scope,
    )


async def _redeem(code, client_id, cache=None, **overrides):
    arguments = {
        "request": _request("/token", method="POST"),
        "grant_type": "authorization_code",
        "code": code,
        "redirect_uri": REDIRECT_URI,
        "client_id": client_id,
        "code_verifier": CODE_VERIFIER,
        "refresh_token": None,
        "master_key": MASTER_KEY,
        "reload_user": _reload_user_active,
        "cache": cache or DualCache(),
    }
    return await aggregate_token(**{**arguments, **overrides})


def _opened_principal(payload):
    keys = session_keys_from_master_key(MASTER_KEY)
    admitted = resolve_session_bearer(f"Bearer {payload['access_token']}", keys, datetime.now(timezone.utc))
    assert isinstance(admitted, SessionBearerAdmitted)
    return admitted.principal


class _VendorCredential:
    def __init__(self, state="present"):
        self.calls = []
        self.state = state

    async def __call__(self, user_id, server):
        self.calls.append((user_id, server.server_id))
        return self.state


class _ServerReachability:
    def __init__(self, reachable=True):
        self.calls = []
        self.reachable = reachable

    async def __call__(self, user_id, server_id):
        self.calls.append((user_id, server_id))
        return self.reachable


async def _complete_page(response, scoped_server=None, vendor=None, reachable=None, cache=None, **overrides):
    from unittest.mock import patch

    handle, cookies = _flow_cookie_from(response)
    with patch(_MANAGER_PATCH) as manager:
        manager.get_mcp_server_by_id.return_value = scoped_server
        return await complete_connect_flow(
            request=_request("/authorize/complete", cookies=cookies, method="POST"),
            flow_handle=handle,
            session_user_id="u1",
            cache=cache or DualCache(),
            lookup_vendor_credential=vendor or _VendorCredential(),
            lookup_server_reachability=reachable or _ServerReachability(),
            **overrides,
        )


async def _describe_page(response, scoped_server=None, vendor=None, reachable=None, session_user_id="u1", cookies=None):
    from unittest.mock import patch

    handle, flow_cookies = _flow_cookie_from(response)
    with patch(_MANAGER_PATCH) as manager:
        manager.get_mcp_server_by_id.return_value = scoped_server
        return await describe_connect_flow(
            request=_request("/authorize/flow", cookies=flow_cookies if cookies is None else cookies),
            flow_handle=handle,
            session_user_id=session_user_id,
            lookup_vendor_credential=vendor or _VendorCredential(),
            lookup_server_reachability=reachable or _ServerReachability(),
        )


async def _finish_connect_page(response, scoped_server=None):
    completed = await _complete_page(response, scoped_server=scoped_server)
    return parse_qs(urlparse(completed.headers["location"]).query)["code"][0]


def _sealed_wire_json(sealed, prefix, debug_key):
    from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_value_helper

    raw = (
        decrypt_bearer_token(sealed, prefix=prefix)
        if prefix == GATEWAY_AUTH_CODE_PREFIX
        else decrypt_value_helper(sealed.removeprefix(prefix), debug_key, return_original_value=False)
    )
    assert isinstance(raw, str)
    return json.loads(raw)


def test_legacy_server_scope_payloads_open_as_single_server_ids():
    flow_payload: Final = {
        "user_id": "u1",
        "client_id": "client-1",
        "redirect_uri": REDIRECT_URI,
        "state": "state",
        "code_challenge": CODE_CHALLENGE,
        "jti": "flow-jti",
        "exp": 2,
        "resource_server_id": "server-1",
    }
    encrypted_flow_payload: Final = encrypt_value_helper(json.dumps(flow_payload))
    assert isinstance(encrypted_flow_payload, str)
    opened_flow: Final = _open_sealed(encrypted_flow_payload, "", _ConnectFlow, "gateway_connect_flow")
    assert opened_flow is not None
    assert opened_flow.resource_server_ids == ("server-1",)
    rejected_flow_payload: Final = encrypt_value_helper(
        json.dumps(flow_payload | {"resource_server_ids": ["server-1"]})
    )
    assert isinstance(rejected_flow_payload, str)
    assert _open_sealed(rejected_flow_payload, "", _ConnectFlow, "gateway_connect_flow") is None

    code_payload: Final = {
        "user_id": "u1",
        "client_id": "client-1",
        "redirect_uri": REDIRECT_URI,
        "code_challenge": CODE_CHALLENGE,
        "jti": "code-jti",
        "iat": 1,
        "exp": 2,
        "resource_server_id": "server-1",
    }
    encrypted_code_payload: Final = encrypt_bearer_token(
        json.dumps(code_payload),
        prefix=GATEWAY_AUTH_CODE_PREFIX,
    )
    opened_code: Final = _open_sealed(
        encrypted_code_payload,
        GATEWAY_AUTH_CODE_PREFIX,
        _GatewayAuthCode,
        _AUTH_CODE_DEBUG_KEY,
    )
    assert opened_code is not None
    assert opened_code.resource_server_ids == ("server-1",)
    rejected_code_payload: Final = encrypt_bearer_token(
        json.dumps(code_payload | {"resource_server_ids": ["server-1"]}),
        prefix=GATEWAY_AUTH_CODE_PREFIX,
    )
    assert (
        _open_sealed(
            rejected_code_payload,
            GATEWAY_AUTH_CODE_PREFIX,
            _GatewayAuthCode,
            _AUTH_CODE_DEBUG_KEY,
        )
        is None
    )


def test_single_server_flow_and_code_payloads_keep_the_legacy_wire_key():
    flow_payload: Final = _sealed_wire_json(
        _seal(
            "",
            _ConnectFlow(
                user_id="u1",
                client_id="client-1",
                redirect_uri=REDIRECT_URI,
                state="state",
                code_challenge=CODE_CHALLENGE,
                jti="flow-jti",
                exp=2,
                resource_server_ids=("server-1",),
            ),
        ),
        "",
        "gateway_connect_flow",
    )
    assert flow_payload["resource_server_id"] == "server-1"
    assert "resource_server_ids" not in flow_payload

    code_payload: Final = _sealed_wire_json(
        _seal(
            GATEWAY_AUTH_CODE_PREFIX,
            _GatewayAuthCode(
                user_id="u1",
                client_id="client-1",
                redirect_uri=REDIRECT_URI,
                code_challenge=CODE_CHALLENGE,
                jti="code-jti",
                iat=1,
                exp=2,
                resource_server_ids=("server-1",),
            ),
        ),
        GATEWAY_AUTH_CODE_PREFIX,
        _AUTH_CODE_DEBUG_KEY,
    )
    assert code_payload["resource_server_id"] == "server-1"
    assert "resource_server_ids" not in code_payload


@pytest.mark.asyncio
async def test_scoped_authorize_runs_connect_page_with_sealed_scope():
    """LIT-4917 plus LIT-7075: a per-server RFC 8707 resource naming a gateway-managed oauth2
    server seals that server into the flow. The connect URL carries only the handle; the page
    learns the scoped server and its vendor state from describe_connect_flow, and the finish
    step refuses to mint a scoped code until that vendor credential exists, without burning
    the flow. The code minted afterwards and the session pair it redeems for are both scoped."""
    from unittest.mock import patch

    client_id = (await _register([REDIRECT_URI]))["client_id"]
    github = _scoped_mcp_server()
    with patch(_MANAGER_PATCH) as manager:
        manager.get_mcp_server_by_identifier.return_value = github
        response = _scoped_authorize(client_id, SCOPED_RESOURCE)
    assert response.status_code == 303
    location = urlparse(response.headers["location"])
    assert location.path == "/ui/connect/"
    assert set(parse_qs(location.query)) == {"connect_flow"}
    _, cookies = _flow_cookie_from(response)
    assert _sealed_wire_json(next(iter(cookies.values())), "", "gateway_connect_flow")["resource_server_id"] == (
        "github-id"
    )
    described = await _describe_page(response, scoped_server=github, vendor=_VendorCredential("absent"))
    assert json.loads(described.body) == {
        "state": "interactive",
        "client_origin": "https://claude.ai",
        "server_id": "github-id",
        "server_name": "github",
        "connected": False,
        "servers": None,
    }
    cache = DualCache()
    premature = await _complete_page(response, scoped_server=github, vendor=_VendorCredential("absent"), cache=cache)
    assert premature.status_code == 400
    assert "authorize the requested MCP server" in json.loads(premature.body)["error_description"]
    present = _VendorCredential("present")
    completed = await _complete_page(response, scoped_server=github, vendor=present, cache=cache)
    assert completed.status_code == 303
    assert present.calls == [("u1", "github-id")]
    code = parse_qs(urlparse(completed.headers["location"]).query)["code"][0]
    assert _sealed_wire_json(code, GATEWAY_AUTH_CODE_PREFIX, "gateway_authorization_code")["resource_server_id"] == (
        "github-id"
    )
    token_response = await _redeem(code, client_id)
    assert token_response.status_code == 200
    principal = _opened_principal(json.loads(token_response.body))
    assert principal.resource_server_ids == ("github-id",)
    assert principal.user_id == "u1"


@pytest.mark.asyncio
@pytest.mark.parametrize("resource", ["https://llm.example.com/mcp", "https://llm.example.com"])
async def test_aggregate_scope_seals_server_through_redemption_and_refresh(resource: str) -> None:
    from unittest.mock import patch

    client_id: Final = (await _register([REDIRECT_URI]))["client_id"]
    github: Final = _scoped_mcp_server()
    with patch(_MANAGER_PATCH) as manager:
        manager.get_mcp_server_by_identifier.return_value = github
        response: Final = _scoped_authorize(
            client_id,
            resource,
            scope="litellm:mcp_server:github",
        )
    assert response.status_code == 303
    _, cookies = _flow_cookie_from(response)
    sealed_flow: Final = _sealed_wire_json(next(iter(cookies.values())), "", "gateway_connect_flow")
    assert sealed_flow["resource_server_id"] == "github-id"

    code: Final = await _finish_connect_page(response, scoped_server=github)
    cache: Final = DualCache()
    token_response: Final = await _redeem(
        code,
        client_id,
        cache=cache,
        resource=resource,
    )
    assert token_response.status_code == 200
    payload: Final = json.loads(token_response.body)
    assert _opened_principal(payload).resource_server_ids == ("github-id",)

    rotated: Final = await _redeem(
        None,
        client_id,
        cache=cache,
        grant_type="refresh_token",
        refresh_token=payload["refresh_token"],
        resource=resource,
    )
    assert rotated.status_code == 200
    assert _opened_principal(json.loads(rotated.body)).resource_server_ids == ("github-id",)


@pytest.mark.asyncio
async def test_multi_server_scope_seals_set_through_consent_redemption_and_refresh() -> None:
    from unittest.mock import patch

    client_id: Final = (await _register([REDIRECT_URI]))["client_id"]
    alpha: Final = _scoped_mcp_server(name="alpha")
    beta: Final = _scoped_mcp_server(name="beta", oauth2_flow="client_credentials")
    servers_by_name: Final = {"alpha": alpha, "beta": beta}
    servers_by_id: Final = {alpha.server_id: alpha, beta.server_id: beta}
    with patch(_MANAGER_PATCH) as manager:
        manager.get_mcp_server_by_identifier.side_effect = servers_by_name.get
        response: Final = _scoped_authorize(
            client_id,
            "https://llm.example.com/mcp",
            scope="litellm:mcp_server:alpha litellm:mcp_server:beta",
        )
    assert response.status_code == 303
    handle, cookies = _flow_cookie_from(response)
    sealed_flow: Final = _sealed_wire_json(next(iter(cookies.values())), "", "gateway_connect_flow")
    assert sealed_flow["resource_server_ids"] == ["alpha-id", "beta-id"]

    vendor: Final = _VendorCredential("absent")
    with patch(_MANAGER_PATCH) as manager:
        manager.get_mcp_server_by_id.side_effect = servers_by_id.get
        described: Final = await describe_connect_flow(
            request=_request("/authorize/flow", cookies=cookies),
            flow_handle=handle,
            session_user_id="u1",
            lookup_vendor_credential=vendor,
            lookup_server_reachability=_ServerReachability(),
        )
    assert json.loads(described.body) == {
        "state": "multi",
        "client_origin": "https://claude.ai",
        "server_id": None,
        "server_name": None,
        "connected": None,
        "servers": [
            {"server_id": "alpha-id", "server_name": "alpha", "connected": False},
            {"server_id": "beta-id", "server_name": "beta", "connected": True},
        ],
    }
    assert vendor.calls == [("u1", "alpha-id")]

    with patch(_MANAGER_PATCH) as manager:
        manager.get_mcp_server_by_id.side_effect = servers_by_id.get
        blocked: Final = await complete_connect_flow(
            request=_request("/authorize/complete", cookies=cookies, method="POST"),
            flow_handle=handle,
            session_user_id="u1",
            cache=DualCache(),
            lookup_vendor_credential=_VendorCredential("absent"),
            lookup_server_reachability=_ServerReachability(),
        )
    assert blocked.status_code == 400
    assert "authorize the requested MCP server" in json.loads(blocked.body)["error_description"]

    with patch(_MANAGER_PATCH) as manager:
        manager.get_mcp_server_by_id.side_effect = servers_by_id.get
        completed: Final = await complete_connect_flow(
            request=_request("/authorize/complete", cookies=cookies, method="POST"),
            flow_handle=handle,
            session_user_id="u1",
            cache=DualCache(),
            lookup_vendor_credential=_VendorCredential("present"),
            lookup_server_reachability=_ServerReachability(),
        )
    assert completed.status_code == 303
    code: Final = parse_qs(urlparse(completed.headers["location"]).query)["code"][0]
    sealed_code: Final = _sealed_wire_json(code, GATEWAY_AUTH_CODE_PREFIX, "gateway_authorization_code")
    assert sealed_code["resource_server_ids"] == ["alpha-id", "beta-id"]

    with patch(_MANAGER_PATCH) as manager:
        manager.get_mcp_server_by_identifier.return_value = alpha
        conflict: Final = await _redeem(code, client_id, resource="https://llm.example.com/mcp/alpha")
    assert json.loads(conflict.body)["error"] == "invalid_target"

    cache: Final = DualCache()
    token_response: Final = await _redeem(
        code,
        client_id,
        cache=cache,
        resource="https://llm.example.com/mcp",
    )
    assert token_response.status_code == 200
    payload: Final = json.loads(token_response.body)
    assert _opened_principal(payload).resource_server_ids == ("alpha-id", "beta-id")

    with patch(_MANAGER_PATCH) as manager:
        manager.get_mcp_server_by_identifier.return_value = alpha
        refresh_conflict: Final = await _redeem(
            None,
            client_id,
            cache=cache,
            grant_type="refresh_token",
            refresh_token=payload["refresh_token"],
            resource="https://llm.example.com/mcp/alpha",
        )
    assert json.loads(refresh_conflict.body)["error"] == "invalid_target"

    refreshed: Final = await _redeem(
        None,
        client_id,
        cache=cache,
        grant_type="refresh_token",
        refresh_token=payload["refresh_token"],
        resource="https://llm.example.com/mcp",
    )
    assert refreshed.status_code == 200
    assert _opened_principal(json.loads(refreshed.body)).resource_server_ids == ("alpha-id", "beta-id")


@pytest.mark.asyncio
async def test_per_server_resource_takes_precedence_over_conflicting_scope() -> None:
    from unittest.mock import patch

    client_id: Final = (await _register([REDIRECT_URI]))["client_id"]
    github: Final = _scoped_mcp_server()
    linear: Final = _scoped_mcp_server(name="linear")
    with patch(_MANAGER_PATCH) as manager:
        manager.get_mcp_server_by_identifier.side_effect = (github, linear)
        response: Final = _scoped_authorize(
            client_id,
            SCOPED_RESOURCE,
            scope="litellm:mcp_server:linear",
        )
    _, cookies = _flow_cookie_from(response)
    sealed_flow: Final = _sealed_wire_json(next(iter(cookies.values())), "", "gateway_connect_flow")
    assert sealed_flow["resource_server_id"] == "github-id"


@pytest.mark.asyncio
async def test_unknown_server_scope_redirects_with_invalid_scope_and_state() -> None:
    from unittest.mock import patch

    client_id: Final = (await _register([REDIRECT_URI]))["client_id"]
    with patch(_MANAGER_PATCH) as manager:
        manager.get_mcp_server_by_identifier.return_value = None
        response: Final = _scoped_authorize(
            client_id,
            "https://llm.example.com/mcp",
            session_user_id="u1",
            scope="openid litellm:mcp_server:missing",
        )

    assert response.status_code == 303
    location: Final = urlparse(response.headers["location"])
    assert location.scheme == "https"
    assert location.netloc == "claude.ai"
    assert location.path == "/api/mcp/auth_callback"
    assert parse_qs(location.query) == {
        "error": ["invalid_scope"],
        "error_description": ["unknown or unsupported MCP server scope"],
        "state": ["client-state-123"],
    }


@pytest.mark.parametrize(
    ("server_name", "expected"),
    [
        ("alpha", "litellm:mcp_server:alpha"),
        ("server~name", "litellm:mcp_server:server~name"),
        ("", None),
        ("bad name", None),
        ('bad"name', None),
        ("naïve", None),
    ],
)
def test_gateway_server_scope_accepts_only_rfc6749_scope_tokens(server_name: str, expected: str | None) -> None:
    from litellm.proxy.mcp_server.gateway_dcr_flow import gateway_server_scope

    assert gateway_server_scope(server_name) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "resource, resolves",
    [
        (None, False),
        ("https://llm.example.com/mcp", False),
        ("https://other.example.com/mcp/github", False),
        ("https://llm.example.com/mcp/github,linear", False),
        ("https://llm.example.com/mcp/unknown", None),
        ("not a url", False),
    ],
)
async def test_unscoped_resources_leave_flow_and_token_byte_identical(resource, resolves):
    """Every resource shape outside 'exactly one gateway-managed server' keeps today's flow:
    the generic connect grid (describe names no server, the finish step never consults the
    vendor credential), and NONE of the minted
    artifacts carry the scope key on the wire, not the flow cookie, not the code, not the
    session JWT, so an unscoped flow started on a new pod completes on a pod whose strict
    models predate the claim."""
    import base64
    from unittest.mock import patch

    client_id = (await _register([REDIRECT_URI]))["client_id"]
    with patch(_MANAGER_PATCH) as manager:
        manager.get_mcp_server_by_identifier.return_value = None if resolves is None else _scoped_mcp_server()
        response = _scoped_authorize(client_id, resource)
    assert response.status_code == 303
    location = urlparse(response.headers["location"])
    assert location.path == "/ui/connect/"
    assert set(parse_qs(location.query)) == {"connect_flow"}
    _, cookies = _flow_cookie_from(response)
    assert "resource_server_ids" not in _sealed_wire_json(next(iter(cookies.values())), "", "gateway_connect_flow")
    vendor = _VendorCredential("absent")
    described = await _describe_page(response, vendor=vendor)
    assert json.loads(described.body)["state"] == "unscoped"
    assert json.loads(described.body)["server_id"] is None
    completed = await _complete_page(response, vendor=vendor)
    assert vendor.calls == []
    code = parse_qs(urlparse(completed.headers["location"]).query)["code"][0]
    assert "resource_server_ids" not in _sealed_wire_json(code, GATEWAY_AUTH_CODE_PREFIX, "gateway_authorization_code")
    token_response = await _redeem(code, client_id)
    payload = json.loads(token_response.body)
    assert _opened_principal(payload).resource_server_ids is None
    jwt_payload_segment = payload["access_token"].removeprefix("llm_session_").split(".")[1]
    claims = json.loads(base64.urlsafe_b64decode(jwt_payload_segment + "=" * (-len(jwt_payload_segment) % 4)))
    assert "resource_server_id" not in claims
    assert "resource_server_ids" not in claims


@pytest.mark.asyncio
async def test_scoped_authorize_delegate_server_stays_unscoped():
    """A delegate-auth oauth2 server is outside the gateway-managed set (its keyless flow is
    upstream PKCE via the relay), so a resource naming it never scopes the gateway flow and
    never narrows the connect page to it."""
    from unittest.mock import patch

    client_id = (await _register([REDIRECT_URI]))["client_id"]
    with patch(_MANAGER_PATCH) as manager:
        manager.get_mcp_server_by_identifier.return_value = _scoped_mcp_server(delegate_auth_to_upstream=True)
        response = _scoped_authorize(client_id, SCOPED_RESOURCE)
    location = urlparse(response.headers["location"])
    assert location.path == "/ui/connect/"
    assert set(parse_qs(location.query)) == {"connect_flow"}
    assert json.loads((await _describe_page(response)).body)["server_id"] is None
    code = await _finish_connect_page(response)
    token_response = await _redeem(code, client_id)
    assert _opened_principal(json.loads(token_response.body)).resource_server_ids is None


@pytest.mark.asyncio
async def test_m2m_scoped_flow_mints_without_a_user_credential():
    """A client-credentials server is already authorized by its gateway service credential, so
    a resource-scoped flow finishes without consulting the per-user vault."""
    from unittest.mock import patch

    client_id = (await _register([REDIRECT_URI]))["client_id"]
    m2m = _scoped_mcp_server(oauth2_flow="client_credentials")
    with patch(_MANAGER_PATCH) as manager:
        manager.get_mcp_server_by_identifier.return_value = m2m
        response = _scoped_authorize(client_id, SCOPED_RESOURCE)
    vendor = _VendorCredential("unavailable")
    described = await _describe_page(response, scoped_server=m2m, vendor=vendor)
    assert json.loads(described.body)["state"] == "m2m"
    assert json.loads(described.body)["connected"] is True
    assert vendor.calls == []
    completed = await _complete_page(response, scoped_server=m2m, vendor=vendor)
    assert completed.status_code == 303
    assert vendor.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("oauth2_flow", ["authorization_code", "client_credentials"])
async def test_unreachable_scoped_flow_cannot_describe_or_finish(oauth2_flow):
    from unittest.mock import patch

    client_id = (await _register([REDIRECT_URI]))["client_id"]
    server = _scoped_mcp_server(oauth2_flow=oauth2_flow)
    with patch(_MANAGER_PATCH) as manager:
        manager.get_mcp_server_by_identifier.return_value = server
        response = _scoped_authorize(client_id, SCOPED_RESOURCE)
    reachable = _ServerReachability(False)
    vendor = _VendorCredential("present")
    described = await _describe_page(response, scoped_server=server, reachable=reachable, vendor=vendor)
    assert json.loads(described.body) == {
        "state": "stale",
        "client_origin": "https://claude.ai",
        "server_id": None,
        "server_name": None,
        "connected": None,
        "servers": None,
    }
    cache = DualCache()
    refused = await _complete_page(response, scoped_server=server, reachable=reachable, vendor=vendor, cache=cache)
    assert refused.status_code == 400
    assert vendor.calls == []
    assert reachable.calls == [("u1", "github-id"), ("u1", "github-id")]
    completed = await _complete_page(response, scoped_server=server, vendor=vendor, cache=cache)
    assert completed.status_code == 303


@pytest.mark.asyncio
async def test_stale_scoped_flow_remains_distinct_from_unscoped():
    """A server removed after authorize stays a stale scoped flow, so the page cannot offer a
    broader unscoped grant or report a misleading Finish action."""
    from unittest.mock import patch

    client_id = (await _register([REDIRECT_URI]))["client_id"]
    with patch(_MANAGER_PATCH) as manager:
        manager.get_mcp_server_by_identifier.return_value = _scoped_mcp_server()
        response = _scoped_authorize(client_id, SCOPED_RESOURCE)
    described = await _describe_page(response, scoped_server=None)
    assert json.loads(described.body)["state"] == "stale"
    assert json.loads(described.body)["connected"] is None
    stale = await _complete_page(response, scoped_server=None)
    assert stale.status_code == 400
    assert json.loads(stale.body)["error_description"] == "the requested MCP server is no longer available"


@pytest.mark.asyncio
async def test_scoped_flow_deny_and_stale_server_never_need_the_vendor_credential():
    """Cancel is the escape hatch: a scoped user who cannot finish the vendor step still ends
    the flow with access_denied and no credential lookup. A scoped server that is no longer
    gateway-managed refuses to mint (nothing could serve that code) but also burns nothing."""
    from unittest.mock import patch

    client_id = (await _register([REDIRECT_URI]))["client_id"]
    github = _scoped_mcp_server()
    with patch(_MANAGER_PATCH) as manager:
        manager.get_mcp_server_by_identifier.return_value = github
        response = _scoped_authorize(client_id, SCOPED_RESOURCE)
    cache = DualCache()
    skipped_reachability = _ServerReachability(False)
    stale = await _complete_page(response, scoped_server=None, reachable=skipped_reachability, cache=cache)
    assert stale.status_code == 400
    assert skipped_reachability.calls == []
    assert json.loads(stale.body)["error_description"] == "the requested MCP server is no longer available"
    described = await _describe_page(response, scoped_server=github, vendor=_VendorCredential("unavailable"))
    assert described.status_code == 503
    vendor = _VendorCredential("absent")
    deny_reachability = _ServerReachability(False)
    denied = await _complete_page(
        response,
        scoped_server=github,
        vendor=vendor,
        reachable=deny_reachability,
        cache=cache,
        decision="deny",
    )
    assert denied.status_code == 303
    assert parse_qs(urlparse(denied.headers["location"]).query)["error"] == ["access_denied"]
    assert vendor.calls == []
    assert deny_reachability.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "session_user_id, cookies, expected_status, expected_error",
    [
        ("u1", {}, 400, "invalid_request"),
        ("u1", {"mcp_connect_flow_wrong": "garbage"}, 400, "invalid_request"),
        (None, None, 401, "login_required"),
        ("u2", None, 403, "access_denied"),
    ],
)
async def test_describe_connect_flow_refuses_exactly_like_the_finish_step(
    session_user_id, cookies, expected_status, expected_error
):
    """The page's read of the flow is gated the same way minting is: the HttpOnly cookie for
    that handle must open and the signed-in user must be the sealed one. A lure link with a
    made-up handle therefore learns nothing and starts nothing."""
    client_id = (await _register([REDIRECT_URI]))["client_id"]
    response = _authorize(client_id, session_user_id="u1")
    described = await _describe_page(response, session_user_id=session_user_id, cookies=cookies)
    assert described.status_code == expected_status
    assert json.loads(described.body)["error"] == expected_error


@pytest.mark.asyncio
async def test_token_rejects_resource_conflicting_with_sealed_scope():
    """RFC 8707 section 2.2: redeeming a scoped code (or rotating a scoped refresh token)
    for a DIFFERENT resource fails with invalid_target; an absent resource redeems fine and
    the sealed scope still binds the minted pair, surviving refresh rotation."""
    from unittest.mock import patch

    client_id = (await _register([REDIRECT_URI]))["client_id"]
    github = _scoped_mcp_server()
    linear = _scoped_mcp_server(name="linear")
    with patch(_MANAGER_PATCH) as manager:
        manager.get_mcp_server_by_identifier.return_value = github
        response = _scoped_authorize(client_id, SCOPED_RESOURCE)
    code = await _finish_connect_page(response, scoped_server=github)

    with patch(_MANAGER_PATCH) as manager:
        manager.get_mcp_server_by_identifier.return_value = linear
        mismatched = await _redeem(code, client_id, resource="https://llm.example.com/mcp/linear")
    assert json.loads(mismatched.body)["error"] == "invalid_target"

    cache = DualCache()
    token_response = await _redeem(code, client_id, cache=cache)
    payload = json.loads(token_response.body)
    assert _opened_principal(payload).resource_server_ids == ("github-id",)

    with patch(_MANAGER_PATCH) as manager:
        manager.get_mcp_server_by_identifier.return_value = linear
        refresh_mismatch = await _redeem(
            None,
            client_id,
            cache=cache,
            grant_type="refresh_token",
            refresh_token=payload["refresh_token"],
            resource="https://llm.example.com/mcp/linear",
        )
    assert json.loads(refresh_mismatch.body)["error"] == "invalid_target"

    rotated = await _redeem(
        None, client_id, cache=cache, grant_type="refresh_token", refresh_token=payload["refresh_token"]
    )
    assert rotated.status_code == 200
    assert _opened_principal(json.loads(rotated.body)).resource_server_ids == ("github-id",)


@pytest.mark.asyncio
async def test_resolve_scoped_resource_server_matrix():
    """Unit pin of the resource resolver: both per-server URL spellings resolve; the
    aggregate resource, foreign hosts, CSV paths, unknown names, and non-gateway-managed
    modes all return None so nothing outside the served set can enter the scoped flow."""
    from unittest.mock import patch

    from litellm.proxy.mcp_server.gateway_dcr_flow import resolve_scoped_resource_server

    request = _request()
    github = _scoped_mcp_server()
    for resource, resolved_server, expected in [
        ("https://llm.example.com/mcp/github", github, "github-id"),
        ("https://llm.example.com/github/mcp", github, "github-id"),
        ("https://LLM.example.com/mcp/github/", github, "github-id"),
        ("https://llm.example.com/mcp", github, None),
        ("https://other.example.com/mcp/github", github, None),
        ("https://llm.example.com/mcp/a,b", github, None),
        ("https://llm.example.com/mcp/github", None, None),
        ("https://llm.example.com/mcp/github", _scoped_mcp_server(delegate_auth_to_upstream=True), None),
        (None, github, None),
    ]:
        with patch(_MANAGER_PATCH) as manager:
            manager.get_mcp_server_by_identifier.return_value = resolved_server
            result = resolve_scoped_resource_server(request, resource)
        assert (result.server_id if result is not None else None) == expected, resource


@pytest.mark.asyncio
async def test_resource_resolution_is_identity_not_ip_filtered_access():
    """The resolver decides which server a resource NAMES; per-IP visibility filtering
    belongs to the MCP routes and grant intersection. Filtering here would mint an
    entitlement-wide unscoped bearer exactly when the caller asked to narrow, and IP drift
    between authorize and token would turn a matching redemption into invalid_target."""
    from unittest.mock import patch

    from litellm.proxy.mcp_server.gateway_dcr_flow import resolve_scoped_resource_server

    with patch(_MANAGER_PATCH) as manager:
        manager.get_mcp_server_by_identifier.return_value = _scoped_mcp_server()
        result = resolve_scoped_resource_server(_request(), SCOPED_RESOURCE)
    assert result is not None
    manager.get_mcp_server_by_identifier.assert_called_once_with("github")


LOOPBACK_REDIRECT_URI = "http://127.0.0.1:51234/callback"
PROXY_API_RESOURCE = "https://llm.example.com"
CONSENT_TEAMS = (ConsentTeam(team_id="team-a", team_alias="Team A"), ConsentTeam(team_id="team-b"))


class _Minter:
    def __init__(self, result: "MintedProxyCredential | ProxyCredentialMintFailure | None" = None) -> None:
        self.calls: Final[list[tuple[str, str | None]]] = []
        self.allowed_routes: Final[list[Sequence[str] | None]] = []
        self.server_held: Final[list[tuple[int | None, str | None]]] = []
        self.agents: Final[list[AgentStamp | None]] = []
        self.result: Final = result

    async def __call__(
        self,
        user_id: str,
        team_id: str | None,
        allowed_routes: Sequence[str] | None = None,
        expires_in: int | None = None,
        dpop_jkt: str | None = None,
        agent: AgentStamp | None = None,
    ) -> "MintedProxyCredential | ProxyCredentialMintFailure":
        self.calls.append((user_id, team_id))
        self.allowed_routes.append(allowed_routes)
        self.server_held.append((expires_in, dpop_jkt))
        self.agents.append(agent)
        if self.result is not None:
            return self.result
        return MintedProxyCredential(
            key=f"sk-cli-{user_id}",
            expires_in=3600,
            user_id=user_id,
            team_id=team_id,
            user_role="proxy_admin",
            user_email=f"{user_id}@example.com",
            user_alias="Ada Lovelace",
        )


class _ConsentTeams:
    def __init__(self, result=CONSENT_TEAMS):
        self.calls = []
        self.result = result

    async def __call__(self, user_id):
        self.calls.append(user_id)
        return self.result


async def _native_authorize(client_id, session_user_id="u1", lookup=None, **overrides):
    arguments = {
        "request": _request(query=f"resource={PROXY_API_RESOURCE}"),
        "client_id": client_id,
        "redirect_uri": LOOPBACK_REDIRECT_URI,
        "state": "client-state-123",
        "code_challenge": CODE_CHALLENGE,
        "code_challenge_method": "S256",
        "response_type": "code",
        "session_user_id": session_user_id,
        "lookup_consent_teams": lookup if lookup is not None else _ConsentTeams(),
        "lookup_teams_from_database": lookup if lookup is not None else _ConsentTeams(),
    }
    return await native_client_authorize(**{**arguments, **overrides})


def _consent_cookie_from(response) -> tuple:
    match = re.search(r'name="flow" value="([^"]+)"', response.body.decode())
    assert match is not None
    handle = match.group(1)
    cookie = SimpleCookie()
    cookie.load(response.headers["set-cookie"])
    name = f"{CONNECT_FLOW_COOKIE_PREFIX}{handle}"
    return handle, {name: cookie[name].value}


async def _complete_consent(consent, cache=None, session_user_id="u1", **overrides):
    handle, cookies = _consent_cookie_from(consent)
    return await complete_connect_flow(
        request=_request("/authorize/complete", cookies=cookies, method="POST"),
        flow_handle=handle,
        session_user_id=session_user_id,
        cache=cache or DualCache(),
        **overrides,
    )


def _code_from(response) -> str:
    return parse_qs(urlparse(response.headers["location"]).query)["code"][0]


async def _native_code(client_id, team_id="team-b", cache=None) -> str:
    approved = await _complete_consent(
        await _native_authorize(client_id), cache=cache, decision="approve", team_id=team_id
    )
    assert approved.status_code == 303
    return _code_from(approved)


async def _redeem_native(code, client_id, minter, cache=None, resource=PROXY_API_RESOURCE, **overrides):
    return await _redeem(
        code,
        client_id,
        cache=cache,
        redirect_uri=LOOPBACK_REDIRECT_URI,
        resource=resource,
        mint_proxy_credential=minter,
        **overrides,
    )


async def _refresh_native(refresh_token, client_id, minter, cache, **overrides):
    return await _redeem_native(
        None, client_id, minter, cache=cache, grant_type="refresh_token", refresh_token=refresh_token, **overrides
    )


def _opened_refresh(refresh_token, client_id):
    opened = open_session_refresh_bearer(
        refresh_token,
        session_keys_from_master_key(MASTER_KEY),
        datetime.now(timezone.utc),
        expected_client_id=client_id,
    )
    assert isinstance(opened, SessionRefreshOpened)
    return opened.principal


@pytest.mark.asyncio
async def test_native_authorize_renders_consent_page_and_sets_flow_cookie():
    """A native client (RFC 8707 resource = the proxy itself) gets the server-rendered consent
    page instead of the MCP connect-page redirect: the flow handle rides only in the hidden
    field, the sealed flow in an HttpOnly cookie, and the page can never be framed or cached."""
    client_id = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    lookup = _ConsentTeams()
    response = await _native_authorize(client_id, lookup=lookup)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["content-security-policy"] == "frame-ancestors 'none'"
    assert lookup.calls == ["u1"]
    body = response.body.decode()
    assert "http://127.0.0.1:51234" in body
    assert "/callback" not in body
    assert "<strong>u1</strong>" in body
    assert '<option value="team-a">Team A</option>' in body
    assert '<option value="team-b">team-b</option>' in body
    assert 'action="https://llm.example.com/authorize/complete"' in body
    handle, cookies = _consent_cookie_from(response)
    assert "httponly" in response.headers["set-cookie"].lower()
    flow = _sealed_wire_json(next(iter(cookies.values())), "", "gateway_connect_flow")
    assert flow["audience"] == "proxy_api"
    assert flow["client_id"] == client_id
    assert flow["redirect_uri"] == LOOPBACK_REDIRECT_URI
    assert flow["user_id"] == "u1"
    assert "resource_server_ids" not in flow
    assert handle not in body.replace(f'value="{handle}"', "")


HINT_TEAMS = (
    ConsentTeam(team_id="team-c", team_alias="team-a"),
    ConsentTeam(team_id="team-a", team_alias="Team A"),
    ConsentTeam(team_id="team-b", team_alias="Shared"),
    ConsentTeam(team_id="team-d", team_alias="Shared"),
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("team_hint", "preselected"),
    [
        ("team-b", ["team-b"]),
        ("Team A", ["team-a"]),
        ("team-a", ["team-a"]),
        ("Shared", []),
        ("team a", []),
        ("team-not-mine", []),
        ("", []),
        (None, []),
    ],
)
async def test_native_authorize_preselects_the_hinted_team_only_when_it_names_one_of_the_users_teams(
    team_hint, preselected
):
    client_id = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    hinted = await _native_authorize(client_id, lookup=_ConsentTeams(HINT_TEAMS), team_hint=team_hint)
    assert hinted.status_code == 200
    body = hinted.body.decode()
    assert re.findall(r'<option value="([^"]*)" selected>', body) == preselected
    assert re.findall(r'<option value="([^"]*)"', body) == ["team-c", "team-a", "team-b", "team-d"]
    if not preselected:
        unhinted = await _native_authorize(client_id, lookup=_ConsentTeams(HINT_TEAMS))
        handles = [re.search(r'name="flow" value="([^"]+)"', page).group(1) for page in (body, unhinted.body.decode())]
        assert body.replace(handles[0], "") == unhinted.body.decode().replace(handles[1], "")


@pytest.mark.asyncio
async def test_native_authorize_never_writes_the_team_hint_into_the_consent_page():
    client_id = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    response = await _native_authorize(client_id, team_hint='"><script>alert(1)</script>')
    assert response.status_code == 200
    assert "script>alert" not in response.body.decode()


@pytest.mark.asyncio
async def test_native_authorize_without_session_redirects_to_login_before_any_lookup():
    client_id = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    lookup = _ConsentTeams()
    response = await _native_authorize(client_id, session_user_id=None, lookup=lookup)
    assert response.status_code == 303
    location = response.headers["location"]
    assert location.startswith("https://llm.example.com/sso/key/generate?return_to=")
    assert "return_to=%2Fauthorize%3Fresource%3D" in location
    assert lookup.calls == []
    assert "set-cookie" not in response.headers


@pytest.mark.asyncio
async def test_a_signed_out_caller_is_sent_to_login_before_the_moyai_connection_is_looked_up():
    """Anyone can register a client, so a request with no session must cost no connection lookup,
    whether or not a Moyai deployment is connected."""
    callback = "https://moyai.example/auth/litellm/callback"
    client_id = (await _register([callback]))["client_id"]
    looked_up = []

    async def lookup():
        looked_up.append(1)
        return "https://moyai.example"

    response = await _native_authorize(
        client_id, session_user_id=None, redirect_uri=callback, lookup_hosted_redirect_origin=lookup
    )
    assert response.status_code == 303
    assert response.headers["location"].startswith("https://llm.example.com/sso/key/generate?return_to=")
    assert looked_up == []


@pytest.mark.asyncio
async def test_native_authorize_validation_failures_never_reach_consent():
    client_id = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    lookup = _ConsentTeams()
    for presented_client_id, overrides, expected_error in (
        ("llm_dcrc_bogus", {}, "invalid_client"),
        (client_id, {"redirect_uri": "http://127.0.0.1:51235/callback"}, "invalid_request"),
        (client_id, {"response_type": "token"}, "unsupported_response_type"),
        (client_id, {"code_challenge": None}, "invalid_request"),
        (client_id, {"code_challenge_method": "plain"}, "invalid_request"),
    ):
        response = await _native_authorize(presented_client_id, lookup=lookup, **overrides)
        assert response.status_code == 400
        assert json.loads(response.body)["error"] == expected_error
        assert "set-cookie" not in response.headers
    assert lookup.calls == []


def _connected(moyai_url):
    async def lookup():
        return moyai_url

    return lookup


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("hosted", "connected_moyai_url"),
    [
        ("https://evil.example/cb", None),
        ("https://evil.example/cb", "https://moyai.example"),
        ("https://evil.example/cb", "https://evil.example.attacker.test"),
        ("https://moyai.example/auth/litellm/callback", "https://moyai.example/next"),
        ("https://moyai.example/cb", "https://moyai.example"),
        ("https://moyai.example/ui?tab=1/auth/litellm/callback", "https://moyai.example/ui?tab=1"),
    ],
)
async def test_native_authorize_refuses_a_hosted_redirect_for_the_proxy_api(hosted, connected_moyai_url):
    """Registration accepts any https redirect because MCP clients can be hosted, but a
    proxy-API grant hands out the user's personal key, so it only goes back to loopback or to
    the sign-in callback of the one Moyai deployment an admin connected. Another deployment on the
    same host is not that deployment, and neither is any other address on it."""
    client_id = (await _register([hosted]))["client_id"]
    lookup = _ConsentTeams()
    response = await _native_authorize(
        client_id, redirect_uri=hosted, lookup=lookup, lookup_hosted_redirect_origin=_connected(connected_moyai_url)
    )
    assert response.status_code == 400
    assert json.loads(response.body) == {
        "error": "invalid_request",
        "error_description": (
            "a proxy-API grant may only redirect to a loopback address or the Moyai deployment an admin connected"
        ),
    }
    assert "set-cookie" not in response.headers
    assert lookup.calls == []


@pytest.mark.asyncio
async def test_a_moyai_deployment_served_under_a_path_signs_in_at_its_own_callback():
    """Moyai builds its callback from its public URL, so a deployment an admin connected under a path
    signs in at the callback under that path."""
    callback = "https://moyai.example/next/auth/litellm/callback"
    client_id = (await _register([callback]))["client_id"]
    returned = await _native_authorize(
        client_id,
        redirect_uri=callback,
        lookup=_ConsentTeams(()),
        lookup_hosted_redirect_origin=_connected("https://moyai.example/next/"),
    )
    assert returned.status_code == 303
    assert returned.headers["location"].startswith(f"{callback}?code=")


MOYAI_KEY = ec.generate_private_key(ec.SECP256R1())
MOYAI_JKT = rfc7638_thumbprint(MOYAI_KEY.public_key())


def _token_request(key=MOYAI_KEY, **claims):
    """A token request carrying an RFC 9449 proof signed by ``key``, or none at all."""
    if key is None:
        return _request("/token", method="POST")
    proof = jwt.encode(
        {
            "jti": secrets.token_urlsafe(8),
            "htm": "POST",
            "htu": "https://llm.example.com/token",
            "iat": int(time.time()),
            **claims,
        },
        key,
        algorithm="ES256",
        headers={"typ": "dpop+jwt", "jwk": json.loads(jwt.algorithms.ECAlgorithm.to_jwk(key.public_key()))},
    )
    return _request("/token", method="POST", headers=[(b"dpop", proof.encode())])


async def _moyai_code(cache, also_registered=()):
    """A hosted Moyai client, its approved authorization code, and the rest of its token request."""
    callback = "https://moyai.example/auth/litellm/callback"
    client_id = (await _register([callback, *also_registered]))["client_id"]
    consent = await _native_authorize(
        client_id, redirect_uri=callback, lookup_hosted_redirect_origin=_connected("https://moyai.example/")
    )
    assert consent.status_code == 200
    approved = await _complete_consent(consent, cache=cache, team_id="team-b")
    assert approved.status_code == 303
    assert approved.headers["location"].startswith(f"{callback}?code=")
    return (
        client_id,
        _code_from(approved),
        {
            "redirect_uri": callback,
            "resource": PROXY_API_RESOURCE,
            "lookup_hosted_redirect_origin": _connected("https://moyai.example/"),
        },
    )


@pytest.mark.asyncio
async def test_a_store_that_cannot_record_a_proof_answers_unavailable_and_leaves_the_grant_usable():
    """A shared store outage is a 503 on the token endpoint and the API alike, never a bad-proof
    refusal, so the client retries with its still-valid code instead of sending the user to sign in."""
    from unittest.mock import AsyncMock, MagicMock

    from fastapi import HTTPException

    cache, minter, down = DualCache(), _Minter(), DualCache()
    down.redis_cache = MagicMock()
    down.redis_cache.async_increment = AsyncMock(side_effect=ConnectionError("redis down"))
    client_id, code, grant = await _moyai_code(cache)
    grant = {**grant, "mint_proxy_credential": minter}
    outage = await _redeem(code, client_id, request=_token_request(), cache=down, **grant)
    assert (outage.status_code, json.loads(outage.body)["error"]) == (503, "temporarily_unavailable")
    assert (await _redeem(code, client_id, request=_token_request(), cache=cache, **grant)).status_code == 200
    proven = _token_request(ath=access_token_hash("credential"))
    with pytest.raises(HTTPException) as unavailable:
        await require_dpop_proof(proven, "/token", "credential", MOYAI_JKT, down)
    assert unavailable.value.status_code == 503
    assert await require_dpop_proof(proven, "/token", "credential", MOYAI_JKT, cache) is None


@pytest.mark.asyncio
async def test_connected_moyai_login_mints_a_short_lived_key_bound_team_credential_for_inference_routes():
    """The Moyai deployment an admin connected signs a user in through the same consent flow as
    ``lite login``. Its credential lives on Moyai's server, so it is minted for the inference routes
    only, for ten minutes, and bound to the key Moyai proves at the token endpoint. A refresh keeps the
    team, the limits and the key, and neither grant is answered without a proof from that key."""
    cache, minter = DualCache(), _Minter()
    client_id, code, grant = await _moyai_code(cache)
    grant = {**grant, "cache": cache, "mint_proxy_credential": minter}

    unproven = await _redeem(code, client_id, request=_token_request(None), **grant)
    assert (unproven.status_code, json.loads(unproven.body)["error"]) == (400, "invalid_dpop_proof")
    redeemed = await _redeem(code, client_id, request=_token_request(), **grant)
    assert redeemed.status_code == 200
    payload = json.loads(redeemed.body)
    assert (payload["token_type"], payload["user_id"], payload["team_id"]) == ("DPoP", "u1", "team-b")
    assert payload["user_role"] == "proxy_admin"
    assert (payload["user_email"], payload["user_alias"]) == ("u1@example.com", "Ada Lovelace")

    renewal = {**grant, "grant_type": "refresh_token", "refresh_token": payload["refresh_token"]}
    for stranger in (None, ec.generate_private_key(ec.SECP256R1())):
        refused = await _redeem(None, client_id, request=_token_request(stranger), **renewal)
        assert (refused.status_code, json.loads(refused.body)["error"]) == (400, "invalid_dpop_proof")
    proven = _token_request()
    refreshed = await _redeem(None, client_id, request=proven, **renewal)
    assert refreshed.status_code == 200
    assert json.loads(refreshed.body)["token_type"] == "DPoP"
    replayed = await _redeem(
        None, client_id, request=proven, **{**renewal, "refresh_token": json.loads(refreshed.body)["refresh_token"]}
    )
    assert (replayed.status_code, json.loads(replayed.body)["error"]) == (400, "invalid_dpop_proof")
    assert minter.calls == [("u1", "team-b"), ("u1", "team-b")]
    assert minter.allowed_routes == [HOSTED_CLIENT_ROUTES, HOSTED_CLIENT_ROUTES]
    assert minter.server_held == [(HOSTED_CREDENTIAL_TTL_SECONDS, MOYAI_JKT)] * 2


MOYAI_CALLBACK = "https://moyai.example/auth/litellm/callback"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "teams, team_id",
    [((), None), ((ConsentTeam(team_id="team-b"),), "team-b")],
    ids=["no team", "one team"],
)
async def test_a_user_returns_to_the_connected_moyai_without_an_approval_page(teams, team_id):
    """The admin approved Moyai's sign-in callback by connecting it, so someone with nothing to choose
    goes straight back with a code for their team, and that code buys the same key-bound credential."""
    client_id = (await _register([MOYAI_CALLBACK]))["client_id"]
    returned = await _native_authorize(
        client_id,
        redirect_uri=MOYAI_CALLBACK,
        lookup=_ConsentTeams(teams),
        lookup_hosted_redirect_origin=_connected("https://moyai.example/"),
    )
    assert returned.status_code == 303
    assert returned.headers["location"].startswith(f"{MOYAI_CALLBACK}?code=")
    assert "state=client-state-123" in returned.headers["location"]
    assert returned.headers["cache-control"] == "no-store"
    assert "set-cookie" not in returned.headers
    minter = _Minter()
    redeemed = await _redeem(
        _code_from(returned),
        client_id,
        request=_token_request(),
        redirect_uri=MOYAI_CALLBACK,
        resource=PROXY_API_RESOURCE,
        mint_proxy_credential=minter,
        lookup_hosted_redirect_origin=_connected("https://moyai.example/"),
    )
    assert (redeemed.status_code, json.loads(redeemed.body)["token_type"]) == (200, "DPoP")
    assert minter.calls == [("u1", team_id)]


@pytest.mark.asyncio
async def test_a_user_with_several_teams_only_chooses_one_for_the_connected_moyai():
    client_id = (await _register([MOYAI_CALLBACK]))["client_id"]
    chooser = await _native_authorize(
        client_id, redirect_uri=MOYAI_CALLBACK, lookup_hosted_redirect_origin=_connected("https://moyai.example")
    )
    page = chooser.body.decode()
    assert chooser.status_code == 200
    assert "Choose a team for Moyai" in page
    assert '<select id="team_id" name="team_id" required>' in page
    assert '<button type="submit" class="approve">Continue</button>' in page
    assert 'name="decision"' not in page
    continued = await _complete_consent(chooser, team_id="team-a")
    assert continued.status_code == 303
    assert continued.headers["location"].startswith(f"{MOYAI_CALLBACK}?code=")


@pytest.mark.asyncio
async def test_the_connected_moyai_sign_in_picks_from_the_teams_in_the_database():
    """Nobody reviews a team picked without an approval page, so it comes from the database row the
    minter re-checks: a user the cache still shows with no team returns with the team they just joined,
    and one it shows with a single team is asked which of their two to use. Every other sign-in keeps
    reading the cached user."""
    client_id = (await _register([MOYAI_CALLBACK, LOOPBACK_REDIRECT_URI]))["client_id"]
    cached, moyai = _ConsentTeams(()), {"lookup_hosted_redirect_origin": _connected("https://moyai.example")}
    joined_first_team = await _native_authorize(
        client_id,
        redirect_uri=MOYAI_CALLBACK,
        lookup_consent_teams=cached,
        lookup_teams_from_database=_ConsentTeams((ConsentTeam(team_id="team-b"),)),
        **moyai,
    )
    minter = _Minter()
    await _redeem(
        _code_from(joined_first_team),
        client_id,
        request=_token_request(),
        redirect_uri=MOYAI_CALLBACK,
        resource=PROXY_API_RESOURCE,
        mint_proxy_credential=minter,
        **moyai,
    )
    assert minter.calls == [("u1", "team-b")]
    joined_second_team = await _native_authorize(
        client_id,
        redirect_uri=MOYAI_CALLBACK,
        lookup_consent_teams=cached,
        lookup_teams_from_database=_ConsentTeams(),
        **moyai,
    )
    assert (
        '<option value="team-a">Team A</option><option value="team-b">team-b</option>'
        in joined_second_team.body.decode()
    )
    assert cached.calls == []
    database = _ConsentTeams()
    await _native_authorize(client_id, lookup_consent_teams=cached, lookup_teams_from_database=database, **moyai)
    assert (cached.calls, database.calls) == (["u1"], [])


@pytest.mark.asyncio
async def test_a_client_on_the_users_own_machine_is_still_asked_to_approve_while_moyai_is_connected():
    """The admin approved one callback, the connected deployment's. A loopback client still needs the
    user's own Approve before a code is sent there."""
    client_id = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    consent = await _native_authorize(
        client_id,
        lookup=_ConsentTeams((ConsentTeam(team_id="team-b"),)),
        lookup_hosted_redirect_origin=_connected("https://moyai.example"),
    )
    assert consent.status_code == 200
    assert '<button type="submit" name="decision" value="approve"' in consent.body.decode()
    assert '<button type="submit" name="decision" value="deny"' in consent.body.decode()


@pytest.mark.asyncio
@pytest.mark.parametrize("grant_type", ["authorization_code", "refresh_token"])
async def test_a_token_request_without_its_dpop_proof_never_looks_up_the_moyai_connection(grant_type):
    """Holding a code or a refresh token is not enough to make the gateway read the connection: the
    request must first prove the key, on redemption as on renewal."""
    cache, minter, looked_up = DualCache(), _Minter(), []

    async def lookup():
        looked_up.append(1)
        return "https://moyai.example"

    client_id, code, grant = await _moyai_code(cache)
    grant = {**grant, "cache": cache, "mint_proxy_credential": minter}
    if grant_type == "refresh_token":
        payload = json.loads((await _redeem(code, client_id, request=_token_request(), **grant)).body)
        grant = {**grant, "grant_type": "refresh_token", "refresh_token": payload["refresh_token"]}
        code = None
    unproven = await _redeem(
        code, client_id, request=_token_request(key=None), **{**grant, "lookup_hosted_redirect_origin": lookup}
    )
    assert (unproven.status_code, json.loads(unproven.body)["error"]) == (400, "invalid_dpop_proof")
    assert looked_up == []


@pytest.mark.asyncio
@pytest.mark.parametrize("connected_now", [None, "https://another-moyai.example", "https://moyai.example/next"])
async def test_a_code_issued_before_moyai_was_disconnected_is_not_redeemed(connected_now):
    """A code an admin's disconnect overtakes buys no credential, and neither does one overtaken by
    a different deployment being connected, on another host or on the same one. The refusal spends
    nothing, so the same code is redeemed once the deployment is connected again."""
    cache, minter = DualCache(), _Minter()
    client_id, code, grant = await _moyai_code(cache)
    grant = {**grant, "cache": cache, "mint_proxy_credential": minter}

    disconnected = {**grant, "lookup_hosted_redirect_origin": _connected(connected_now)}
    refused = await _redeem(code, client_id, request=_token_request(), **disconnected)
    assert json.loads(refused.body) == {
        "error": "invalid_grant",
        "error_description": "the Moyai deployment this sign-in was issued to is not connected",
    }
    assert refused.status_code == 400
    assert minter.calls == []

    reconnected = await _redeem(code, client_id, request=_token_request(), **grant)
    assert reconnected.status_code == 200
    assert minter.calls == [("u1", "team-b")]


@pytest.mark.asyncio
@pytest.mark.parametrize("connected_now", [None, "https://another-moyai.example", "https://moyai.example/next"])
async def test_disconnecting_moyai_ends_its_sign_ins_at_their_next_renewal(connected_now):
    """Once an admin disconnects Moyai, or connects a different deployment on another host or on the
    same one, the sign-ins the old one holds stop renewing, so its access ends when the ten-minute
    credential runs out. A refused renewal spends nothing: reconnecting the same deployment lets the
    same sign-in continue."""
    cache, minter = DualCache(), _Minter()
    client_id, code, grant = await _moyai_code(cache)
    grant = {**grant, "cache": cache, "mint_proxy_credential": minter}
    payload = json.loads((await _redeem(code, client_id, request=_token_request(), **grant)).body)
    renewal = {**grant, "grant_type": "refresh_token", "refresh_token": payload["refresh_token"]}

    disconnected = {**renewal, "lookup_hosted_redirect_origin": _connected(connected_now)}
    refused = await _redeem(None, client_id, request=_token_request(), **disconnected)
    assert json.loads(refused.body) == {
        "error": "invalid_grant",
        "error_description": "the Moyai deployment this sign-in was issued to is not connected",
    }
    assert refused.status_code == 400
    assert minter.calls == [("u1", "team-b")]

    reconnected = await _redeem(None, client_id, request=_token_request(), **renewal)
    assert reconnected.status_code == 200
    assert minter.calls == [("u1", "team-b"), ("u1", "team-b")]


@pytest.mark.asyncio
@pytest.mark.parametrize("connected_now", ["https://moyai.example", "https://next-moyai.example"])
async def test_a_sign_in_whose_client_lists_another_deployment_is_never_renewed(connected_now):
    """A sign-in does not record which callback it used. A client that registers the next deployment's
    address next to the current one must not carry its sign-in across the switch, so it is not renewed
    under either."""
    cache, minter = DualCache(), _Minter()
    client_id, code, grant = await _moyai_code(cache, ["https://next-moyai.example/auth/litellm/callback"])
    grant = {**grant, "cache": cache, "mint_proxy_credential": minter}
    payload = json.loads((await _redeem(code, client_id, request=_token_request(), **grant)).body)
    renewal = {
        **grant,
        "grant_type": "refresh_token",
        "refresh_token": payload["refresh_token"],
        "lookup_hosted_redirect_origin": _connected(connected_now),
    }
    refused = await _redeem(None, client_id, request=_token_request(), **renewal)
    assert (refused.status_code, json.loads(refused.body)["error"]) == (400, "invalid_grant")
    assert minter.calls == [("u1", "team-b")]


@pytest.mark.asyncio
async def test_loopback_login_still_mints_the_unrestricted_credential():
    client_id = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    cache, minter = DualCache(), _Minter()
    redeemed = await _redeem_native(await _native_code(client_id, cache=cache), client_id, minter, cache=cache)
    refreshed = await _refresh_native(json.loads(redeemed.body)["refresh_token"], client_id, minter, cache)
    assert (redeemed.status_code, refreshed.status_code) == (200, 200)
    assert json.loads(redeemed.body)["token_type"] == "Bearer"
    assert minter.allowed_routes == [None, None]
    assert minter.server_held == [(None, None), (None, None)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure, status, error",
    [
        ("unavailable", 503, "temporarily_unavailable"),
        ("faulted", 503, "temporarily_unavailable"),
        ("unresolvable", 500, "server_error"),
        ("no_active_key", 403, "access_denied"),
    ],
)
async def test_native_authorize_consent_lookup_failures_are_oauth_errors_without_a_flow(failure, status, error):
    client_id = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    response = await _native_authorize(client_id, lookup=_ConsentTeams(failure))
    assert response.status_code == status
    assert json.loads(response.body)["error"] == error
    assert "set-cookie" not in response.headers


@pytest.mark.asyncio
async def test_native_consent_escapes_untrusted_identifiers():
    client_id = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    hostile = (ConsentTeam(team_id='t"><script>', team_alias="<b>Team</b>"), ConsentTeam(team_id="team-b"))
    response = await _native_authorize(
        client_id, session_user_id='<img src=x onerror="x">', lookup=_ConsentTeams(hostile)
    )
    body = response.body.decode()
    assert "<script>" not in body
    assert "<b>Team</b>" not in body
    assert "<img" not in body
    assert "&lt;b&gt;Team&lt;/b&gt;" in body
    assert "&lt;img src=x onerror=&quot;x&quot;&gt;" in body


@pytest.mark.asyncio
async def test_native_deny_redirects_with_access_denied_and_burns_the_flow():
    client_id = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    cache = DualCache()
    consent = await _native_authorize(client_id)
    denied = await _complete_consent(consent, cache=cache, decision="deny", team_id="team-a")
    assert denied.status_code == 303
    location = urlparse(denied.headers["location"])
    assert f"{location.scheme}://{location.netloc}{location.path}" == LOOPBACK_REDIRECT_URI
    assert parse_qs(location.query) == {"error": ["access_denied"], "state": ["client-state-123"]}
    assert "max-age=0" in denied.headers["set-cookie"].lower()
    retried = await _complete_consent(consent, cache=cache, decision="approve", team_id="team-a")
    assert retried.status_code == 400


@pytest.mark.asyncio
async def test_native_invalid_decision_is_rejected_before_the_flow_is_consumed():
    client_id = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    cache = DualCache()
    consent = await _native_authorize(client_id)
    bad = await _complete_consent(consent, cache=cache, decision="maybe", team_id="team-a")
    assert bad.status_code == 400
    assert json.loads(bad.body)["error"] == "invalid_request"
    assert "set-cookie" not in bad.headers
    approved = await _complete_consent(consent, cache=cache, decision="approve", team_id="team-a")
    assert approved.status_code == 303
    assert "code" in parse_qs(urlparse(approved.headers["location"]).query)


@pytest.mark.asyncio
async def test_native_complete_by_another_session_user_is_refused():
    client_id = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    consent = await _native_authorize(client_id)
    hijacked = await _complete_consent(consent, session_user_id="attacker", decision="approve", team_id="team-a")
    assert hijacked.status_code == 403


@pytest.mark.asyncio
async def test_native_approve_seals_audience_and_chosen_team_into_the_code():
    client_id = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    approved = await _complete_consent(await _native_authorize(client_id), decision="approve", team_id="team-b")
    assert approved.status_code == 303
    assert "max-age=0" in approved.headers["set-cookie"].lower()
    location = urlparse(approved.headers["location"])
    assert location.netloc == "127.0.0.1:51234"
    assert location.path == "/callback"
    query = parse_qs(location.query)
    assert query["state"] == ["client-state-123"]
    wire = _sealed_wire_json(query["code"][0], GATEWAY_AUTH_CODE_PREFIX, _AUTH_CODE_DEBUG_KEY)
    assert wire["audience"] == "proxy_api"
    assert wire["team_id"] == "team-b"
    assert wire["user_id"] == "u1"


@pytest.mark.asyncio
@pytest.mark.parametrize("team_id", [None, ""])
async def test_native_approve_without_a_team_mints_an_unscoped_credential(team_id):
    client_id = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    consent = await _native_authorize(client_id, lookup=_ConsentTeams(()))
    assert 'name="team_id"' not in consent.body.decode()
    approved = await _complete_consent(consent, decision="approve", team_id=team_id)
    minter = _Minter()
    response = await _redeem_native(_code_from(approved), client_id, minter)
    assert response.status_code == 200
    assert minter.calls == [("u1", None)]
    payload = json.loads(response.body)
    assert payload["team_id"] is None
    assert _opened_refresh(payload["refresh_token"], client_id).team_id is None


@pytest.mark.asyncio
async def test_native_code_redeems_for_the_proxy_credential_and_a_rotating_refresh_token():
    """The whole native walk on one set of artifacts: code -> CLI credential + refresh, code
    replay refused, refresh rotates and keeps the team, the old refresh is dead."""
    client_id = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    cache = DualCache()
    minter = _Minter()
    code = await _native_code(client_id, team_id="team-b", cache=cache)
    response = await _redeem_native(code, client_id, minter, cache=cache)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    payload = json.loads(response.body)
    assert minter.calls == [("u1", "team-b")]
    assert payload["access_token"] == "sk-cli-u1"
    assert payload["token_type"] == "Bearer"
    assert payload["expires_in"] == 3600
    assert payload["user_id"] == "u1"
    assert payload["team_id"] == "team-b"
    assert payload["refresh_token"].startswith(SESSION_REFRESH_PREFIX)
    principal = _opened_refresh(payload["refresh_token"], client_id)
    assert principal.audience == "proxy_api"
    assert principal.team_id == "team-b"
    assert principal.user_id == "u1"
    assert principal.client_id == client_id

    replayed = await _redeem_native(code, client_id, minter, cache=cache)
    assert replayed.status_code == 400
    assert json.loads(replayed.body)["error"] == "invalid_grant"
    assert "already used" in json.loads(replayed.body)["error_description"]

    refreshed = await _refresh_native(payload["refresh_token"], client_id, minter, cache)
    assert refreshed.status_code == 200
    rotated = json.loads(refreshed.body)
    assert minter.calls[-1] == ("u1", "team-b")
    assert rotated["access_token"] == "sk-cli-u1"
    assert (rotated["team_id"], rotated["user_role"]) == ("team-b", "proxy_admin")
    assert rotated["refresh_token"] != payload["refresh_token"]
    assert _opened_refresh(rotated["refresh_token"], client_id).team_id == "team-b"

    stale = await _refresh_native(payload["refresh_token"], client_id, minter, cache)
    assert stale.status_code == 400
    assert "already used" in json.loads(stale.body)["error_description"]
    assert "access_token" not in json.loads(stale.body)


@pytest.mark.asyncio
async def test_native_refresh_is_bound_to_the_issuing_client():
    client_id = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    other = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    cache = DualCache()
    payload = json.loads(
        (await _redeem_native(await _native_code(client_id, cache=cache), client_id, _Minter(), cache=cache)).body
    )
    minter = _Minter()
    stolen = await _refresh_native(payload["refresh_token"], other, minter, cache)
    assert stolen.status_code == 400
    assert json.loads(stolen.body)["error"] == "invalid_grant"
    assert minter.calls == []


@pytest.mark.asyncio
async def test_native_code_without_a_minter_is_refused_server_side():
    client_id = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    code = await _native_code(client_id)
    response = await _redeem(code, client_id, redirect_uri=LOOPBACK_REDIRECT_URI, resource=PROXY_API_RESOURCE)
    assert response.status_code == 500
    assert json.loads(response.body)["error"] == "server_error"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure, status, error",
    [
        ("not_a_member", 400, "invalid_grant"),
        ("team_required", 400, "invalid_grant"),
        ("no_active_key", 400, "invalid_grant"),
        ("unavailable", 503, "temporarily_unavailable"),
        ("faulted", 503, "temporarily_unavailable"),
        ("unresolvable", 500, "server_error"),
    ],
)
async def test_native_mint_failure_maps_to_an_oauth_error_and_keeps_the_code_usable(failure, status, error):
    client_id = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    cache = DualCache()
    code = await _native_code(client_id, cache=cache)
    failed = await _redeem_native(code, client_id, _Minter(failure), cache=cache)
    assert failed.status_code == status
    assert json.loads(failed.body)["error"] == error
    assert "refresh_token" not in json.loads(failed.body)
    retried = await _redeem_native(code, client_id, _Minter(), cache=cache)
    assert retried.status_code == 200


@pytest.mark.asyncio
async def test_native_refresh_mint_failure_does_not_burn_the_refresh_token():
    client_id = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    cache = DualCache()
    payload = json.loads(
        (await _redeem_native(await _native_code(client_id, cache=cache), client_id, _Minter(), cache=cache)).body
    )
    failed = await _refresh_native(payload["refresh_token"], client_id, _Minter("unavailable"), cache)
    assert failed.status_code == 503
    retried = await _refresh_native(payload["refresh_token"], client_id, _Minter(), cache)
    assert retried.status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "resource", [PROXY_API_RESOURCE, "https://llm.example.com/", "HTTPS://LLM.EXAMPLE.COM:443", None]
)
async def test_native_code_accepts_the_proxy_resource_in_any_equivalent_spelling(resource):
    client_id = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    response = await _redeem_native(await _native_code(client_id), client_id, _Minter(), resource=resource)
    assert response.status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "resource", ["https://llm.example.com/mcp", "https://other.example.com", "http://llm.example.com", "not a url"]
)
async def test_native_code_refuses_a_foreign_resource_without_burning_it(resource):
    client_id = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    cache = DualCache()
    code = await _native_code(client_id, cache=cache)
    minter = _Minter()
    refused = await _redeem_native(code, client_id, minter, cache=cache, resource=resource)
    assert refused.status_code == 400
    assert json.loads(refused.body)["error"] == "invalid_target"
    assert minter.calls == []
    retried = await _redeem_native(code, client_id, minter, cache=cache)
    assert retried.status_code == 200


@pytest.mark.asyncio
async def test_mcp_code_ignores_the_minter_and_still_yields_a_session_pair():
    client_id = (await _register([REDIRECT_URI]))["client_id"]
    code = await _finish_connect_page(_authorize(client_id, session_user_id="u1"))
    minter = _Minter()
    response = await _redeem(code, client_id, mint_proxy_credential=minter, resource=PROXY_API_RESOURCE)
    assert response.status_code == 200
    payload = json.loads(response.body)
    assert minter.calls == []
    principal = _opened_principal(payload)
    assert principal.audience is None
    assert principal.team_id is None
    assert "user_id" not in payload


@pytest.mark.asyncio
async def test_mcp_wire_formats_carry_no_native_client_fields():
    client_id = (await _register([REDIRECT_URI]))["client_id"]
    handle, cookies = _flow_cookie_from(_authorize(client_id, session_user_id="u1"))
    flow_wire = _sealed_wire_json(next(iter(cookies.values())), "", "gateway_connect_flow")
    assert "audience" not in flow_wire
    assert "team_id" not in flow_wire
    completed = await complete_connect_flow(
        request=_request("/authorize/complete", cookies=cookies, method="POST"),
        flow_handle=handle,
        session_user_id="u1",
        cache=DualCache(),
        team_id="team-a",
        decision="approve",
    )
    code_wire = _sealed_wire_json(_code_from(completed), GATEWAY_AUTH_CODE_PREFIX, _AUTH_CODE_DEBUG_KEY)
    assert "audience" not in code_wire
    assert "team_id" not in code_wire


@pytest.mark.asyncio
async def test_revoke_burns_the_refresh_token_and_answers_200_for_dead_or_unknown_tokens():
    client_id = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    cache = DualCache()
    payload = json.loads(
        (await _redeem_native(await _native_code(client_id, cache=cache), client_id, _Minter(), cache=cache)).body
    )
    revoked = await revoke_refresh_token(
        token=payload["refresh_token"], client_id=client_id, master_key=MASTER_KEY, cache=cache
    )
    assert revoked.status_code == 200
    assert json.loads(revoked.body) == {}
    assert revoked.headers["cache-control"] == "no-store"
    refreshed = await _refresh_native(payload["refresh_token"], client_id, _Minter(), cache)
    assert refreshed.status_code == 400
    assert json.loads(refreshed.body)["error"] == "invalid_grant"
    again = await revoke_refresh_token(
        token=payload["refresh_token"], client_id=client_id, master_key=MASTER_KEY, cache=cache
    )
    assert again.status_code == 200
    garbage = await revoke_refresh_token(token="nonsense", client_id=client_id, master_key=MASTER_KEY, cache=cache)
    assert garbage.status_code == 200


def _redis_that(async_increment, get=None):
    from unittest.mock import AsyncMock, MagicMock

    cache = DualCache()
    cache.redis_cache = MagicMock()
    cache.redis_cache.async_increment = async_increment
    cache.redis_cache.check_and_fix_namespace = MagicMock(side_effect=lambda key: key)
    cache.redis_cache.init_async_client.return_value.get = get or AsyncMock(return_value=None)
    cache.redis_cache.async_get_cache = AsyncMock(
        side_effect=AssertionError("peek must read the client, not the wrapper")
    )
    cache.async_increment_cache = AsyncMock(side_effect=AssertionError("must not fall back to in-memory"))
    return cache


@pytest.mark.asyncio
async def test_revoke_answers_503_while_the_shared_record_cannot_be_written_then_burns_the_token():
    """A revocation whose single-use marker never reached Redis must not report success: the token is
    still redeemable on every worker, so the client has to hear 503 (RFC 7009 2.2.1) and retry."""
    from unittest.mock import AsyncMock

    client_id = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    issued = DualCache()
    payload = json.loads(
        (await _redeem_native(await _native_code(client_id, cache=issued), client_id, _Minter(), cache=issued)).body
    )

    redis_down = await revoke_refresh_token(
        token=payload["refresh_token"],
        client_id=client_id,
        master_key=MASTER_KEY,
        cache=_redis_that(AsyncMock(side_effect=ConnectionError("redis down"))),
    )
    assert redis_down.status_code == 503
    assert json.loads(redis_down.body) == {
        "error": "temporarily_unavailable",
        "error_description": "the single-use record is unavailable right now; try again shortly",
    }
    assert redis_down.headers["cache-control"] == "no-store"

    redis_back = await revoke_refresh_token(
        token=payload["refresh_token"],
        client_id=client_id,
        master_key=MASTER_KEY,
        cache=_redis_that(AsyncMock(return_value=1)),
    )
    assert redis_back.status_code == 200
    assert json.loads(redis_back.body) == {}

    already_burned = await revoke_refresh_token(
        token=payload["refresh_token"],
        client_id=client_id,
        master_key=MASTER_KEY,
        cache=_redis_that(AsyncMock(return_value=2)),
    )
    assert already_burned.status_code == 200


class _RedisThatFaultsOnTheSecondWrite:
    """A shared Redis double whose first increment lands and whose second raises, the fault between
    revoke's two writes; its raw client reads back exactly the keys that landed, and later writes land."""

    def __init__(self) -> None:
        self.landed: tuple[str, ...] = ()
        self.writes = 0

    def check_and_fix_namespace(self, key: str) -> str:
        return key

    def init_async_client(self) -> "_RedisThatFaultsOnTheSecondWrite":
        return self

    async def async_increment(self, key: str, value: int, **kwargs: object) -> int:
        self.writes += 1
        if self.writes == 2:
            raise ConnectionError("redis down")
        self.landed = (*self.landed, key)
        return self.landed.count(key)

    async def get(self, key: str) -> int | None:
        return self.landed.count(key) or None


@pytest.mark.asyncio
async def test_revoke_ends_the_chain_first_so_a_fault_before_the_jti_burn_leaves_no_descendant_renewable():
    """A revocation whose chain marker landed but whose ``jti`` burn faulted answers 503, and the
    descendant a copy already rotated must be refused from that moment, not renewable until the
    client retries; the retry then lands with only the ``jti`` left to burn."""
    client_id = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    issued = DualCache()
    payload = json.loads(
        (await _redeem_native(await _native_code(client_id, cache=issued), client_id, _Minter(), cache=issued)).body
    )
    copied_and_rotated = json.loads(
        (await _refresh_native(payload["refresh_token"], client_id, _Minter(), issued)).body
    )
    redis: Final = _RedisThatFaultsOnTheSecondWrite()
    shared: Final = DualCache(redis_cache=redis)  # pyright: ignore[reportArgumentType]  # duck-typed Redis double

    half_written = await revoke_refresh_token(
        token=payload["refresh_token"], client_id=client_id, master_key=MASTER_KEY, cache=shared
    )
    assert half_written.status_code == 503

    refused = await _refresh_native(copied_and_rotated["refresh_token"], client_id, _Minter(), shared)
    assert refused.status_code == 400
    assert json.loads(refused.body)["error"] == "invalid_grant"
    assert "revoked" in json.loads(refused.body)["error_description"]

    retried = await revoke_refresh_token(
        token=payload["refresh_token"], client_id=client_id, master_key=MASTER_KEY, cache=shared
    )
    assert retried.status_code == 200
    assert json.loads(retried.body) == {}


@pytest.mark.asyncio
async def test_refresh_answers_503_without_burning_the_token_while_redis_is_down():
    """Fail closed, but say why: a refresh the shared backend could not record is refused with 503
    rather than ``invalid_grant``, so the CLI keeps the key it has and retries instead of telling the
    user the token was already used and sending them back through the browser."""
    from unittest.mock import AsyncMock

    client_id = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    issued = DualCache()
    payload = json.loads(
        (await _redeem_native(await _native_code(client_id, cache=issued), client_id, _Minter(), cache=issued)).body
    )

    redis_down = await _refresh_native(
        payload["refresh_token"],
        client_id,
        _Minter(),
        _redis_that(AsyncMock(side_effect=ConnectionError("redis down"))),
    )
    assert redis_down.status_code == 503
    assert json.loads(redis_down.body)["error"] == "temporarily_unavailable"
    assert "refresh_token" not in json.loads(redis_down.body)

    redis_back = await _refresh_native(
        payload["refresh_token"], client_id, _Minter(), _redis_that(AsyncMock(return_value=1))
    )
    assert redis_back.status_code == 200
    assert json.loads(redis_back.body)["refresh_token"] != payload["refresh_token"]

    replayed = await _refresh_native(
        payload["refresh_token"], client_id, _Minter(), _redis_that(AsyncMock(return_value=2))
    )
    assert replayed.status_code == 400
    assert json.loads(replayed.body)["error"] == "invalid_grant"


@pytest.mark.asyncio
async def test_refresh_of_a_rotated_token_answers_503_before_minting_while_redis_cannot_be_read():
    """A rotated token's chain marker is read before anything is minted or claimed; a Redis read fault
    is a 503, never a pass: the token stays unburned and unminted until Redis answers."""
    from unittest.mock import AsyncMock

    client_id = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    issued = DualCache()
    payload = json.loads(
        (await _redeem_native(await _native_code(client_id, cache=issued), client_id, _Minter(), cache=issued)).body
    )
    rotated = json.loads(
        (
            await _refresh_native(
                payload["refresh_token"], client_id, _Minter(), _redis_that(AsyncMock(return_value=1))
            )
        ).body
    )["refresh_token"]

    minter = _Minter()
    claim = AsyncMock(return_value=1)
    unreadable = await _refresh_native(
        rotated, client_id, minter, _redis_that(claim, get=AsyncMock(side_effect=ConnectionError("redis down")))
    )
    assert unreadable.status_code == 503
    assert json.loads(unreadable.body)["error"] == "temporarily_unavailable"
    assert minter.calls == []
    assert claim.await_count == 0

    readable = await _refresh_native(rotated, client_id, _Minter(), _redis_that(AsyncMock(return_value=1)))
    assert readable.status_code == 200
    assert json.loads(readable.body)["refresh_token"] != rotated


@pytest.mark.asyncio
async def test_revoke_from_another_client_leaves_the_token_usable():
    client_id = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    other = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    cache = DualCache()
    payload = json.loads(
        (await _redeem_native(await _native_code(client_id, cache=cache), client_id, _Minter(), cache=cache)).body
    )
    revoked = await revoke_refresh_token(
        token=payload["refresh_token"], client_id=other, master_key=MASTER_KEY, cache=cache
    )
    assert revoked.status_code == 200
    refreshed = await _refresh_native(payload["refresh_token"], client_id, _Minter(), cache)
    assert refreshed.status_code == 200


@pytest.mark.asyncio
async def test_revoke_of_an_already_rotated_token_ends_its_chain():
    client_id = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    cache = DualCache()
    payload = json.loads(
        (await _redeem_native(await _native_code(client_id, cache=cache), client_id, _Minter(), cache=cache)).body
    )
    rotated = json.loads((await _refresh_native(payload["refresh_token"], client_id, _Minter(), cache)).body)
    revoked = await revoke_refresh_token(
        token=payload["refresh_token"], client_id=client_id, master_key=MASTER_KEY, cache=cache
    )
    assert revoked.status_code == 200
    refused = await _refresh_native(rotated["refresh_token"], client_id, _Minter(), cache)
    assert refused.status_code == 400
    assert json.loads(refused.body)["error"] == "invalid_grant"
    assert "revoked" in json.loads(refused.body)["error_description"]


@pytest.mark.asyncio
async def test_revoke_refuses_unknown_clients_and_a_missing_master_key():
    client_id = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    for bogus in ("llm_dcrc_bogus", "anything"):
        response = await revoke_refresh_token(token="x", client_id=bogus, master_key=MASTER_KEY, cache=DualCache())
        assert response.status_code == 401
        assert json.loads(response.body)["error"] == "invalid_client"
    no_key = await revoke_refresh_token(token="x", client_id=client_id, master_key=None, cache=DualCache())
    assert no_key.status_code == 500
    assert json.loads(no_key.body)["error"] == "server_error"


def test_native_client_auth_contract_points_every_endpoint_at_this_proxy():
    assert json.loads(json.dumps(native_client_auth_contract(_request("/.well-known/litellm-cli-auth"), True))) == {
        "contract_version": 1,
        "issuer": "https://llm.example.com",
        "authorization_endpoint": "https://llm.example.com/authorize",
        "token_endpoint": "https://llm.example.com/token",
        "registration_endpoint": "https://llm.example.com/register",
        "revocation_endpoint": "https://llm.example.com/revoke",
        "resource": "https://llm.example.com",
        "response_types_supported": ["code"],
        "grant_types_supported": [
            "authorization_code",
            "refresh_token",
            "urn:ietf:params:oauth:grant-type:token-exchange",
        ],
        "code_challenge_methods_supported": ["S256"],
        "token_endpoint_auth_methods_supported": ["none"],
        "revocation_endpoint_auth_methods_supported": ["none"],
        "dpop_signing_alg_values_supported": ["ES256"],
    }


def test_native_client_auth_contract_omits_the_exchange_grant_where_the_gateway_cannot_serve_it():
    contract = native_client_auth_contract(_request("/.well-known/litellm-cli-auth"), False)
    assert list(contract["grant_types_supported"]) == ["authorization_code", "refresh_token"]


@pytest.mark.parametrize(
    "resource, expected",
    [
        ("https://llm.example.com", True),
        ("https://llm.example.com/", True),
        ("HTTPS://LLM.EXAMPLE.COM:443", True),
        ("https://llm.example.com/mcp", False),
        ("http://llm.example.com", False),
        ("https://other.example.com", False),
        ("llm.example.com", False),
        ("", False),
        (None, False),
    ],
)
def test_is_proxy_api_resource_matches_only_this_proxy(resource, expected):
    assert is_proxy_api_resource(_request(), resource) is expected


def _introspection_fixtures():
    keys = session_keys_from_master_key(MASTER_KEY)
    now = datetime.now(timezone.utc)
    principal = SessionPrincipal(user_id="u1", client_id="llm_dcrc_client", team_id="t1")
    return keys, now, principal


async def _introspect(token, cache=None, reload_user=_reload_user_active, master_key=MASTER_KEY):
    response = await introspect_gateway_token(
        token=token, master_key=master_key, reload_user=reload_user, cache=cache or DualCache()
    )
    return response.status_code, json.loads(response.body)


@pytest.mark.asyncio
async def test_introspect_active_access_token_reports_rfc7662_claims():
    keys, now, principal = _introspection_fixtures()
    minted = mint_session_token(principal, keys, now)
    status, body = await _introspect(minted.token.get_secret_value())
    assert status == 200
    assert body["active"] is True
    assert body["token_type"] == "Bearer"
    assert body["iss"] == SESSION_ISSUER
    assert body["sub"] == "u1"
    assert body["client_id"] == "llm_dcrc_client"
    assert body["kind"] == "session"
    assert body["team_id"] == "t1"
    assert body["exp"] - body["iat"] == 3600
    assert body["jti"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("resource_server_ids", "claim", "expected", "other_claim"),
    [
        (("alpha-id",), "resource_server_id", "alpha-id", "resource_server_ids"),
        (("alpha-id", "beta-id"), "resource_server_ids", ["alpha-id", "beta-id"], "resource_server_id"),
    ],
)
async def test_introspect_reports_server_scope_as_scalar_or_list(
    resource_server_ids: tuple[str, ...],
    claim: str,
    expected: str | list[str],
    other_claim: str,
):
    keys, now, _ = _introspection_fixtures()
    principal = SessionPrincipal(
        user_id="u1",
        client_id="llm_dcrc_client",
        resource_server_ids=resource_server_ids,
    )
    minted = mint_session_token(principal, keys, now)
    status, body = await _introspect(minted.token.get_secret_value())

    assert status == 200
    assert body[claim] == expected
    assert other_claim not in body


@pytest.mark.asyncio
async def test_introspect_invalid_tokens_answer_active_false():
    keys, now, principal = _introspection_fixtures()
    wrong_key = mint_session_token(principal, session_keys_from_master_key("sk-a-rotated-master-key"), now)
    expired = mint_session_token(principal, keys, now - timedelta(seconds=7200))
    for candidate in (
        "sk-not-a-session-token",
        "llm_session_malformed",
        wrong_key.token.get_secret_value(),
        expired.token.get_secret_value(),
    ):
        status, body = await _introspect(candidate)
        assert (status, body) == (200, {"active": False})


@pytest.mark.asyncio
async def test_introspect_refresh_token_goes_inactive_once_rotated():
    keys, now, _ = _introspection_fixtures()
    client_id = (await _register([REDIRECT_URI]))["client_id"]
    minted = mint_session_refresh_token(SessionPrincipal(user_id="u1", client_id=client_id), keys, now)
    cache = DualCache()
    status, body = await _introspect(minted.token.get_secret_value(), cache=cache)
    assert (status, body["active"], body["kind"]) == (200, True, "session_refresh")
    assert "token_type" not in body

    revoked = await revoke_refresh_token(
        token=minted.token.get_secret_value(), client_id=client_id, master_key=MASTER_KEY, cache=cache
    )
    assert revoked.status_code == 200
    status, body = await _introspect(minted.token.get_secret_value(), cache=cache)
    assert (status, body) == (200, {"active": False})


@pytest.mark.asyncio
async def test_refresh_replay_refuses_only_itself_and_leaves_the_session_pair_chain_renewing():
    """A second terminal of the same sign-in presents the refresh token the first one already
    rotated (Claude Code renews from its in-memory copy, then recovers from the shared credential
    file), so a replay refuses only itself: the live descendant keeps renewing, introspection keeps
    reporting it active, and a token the gateway minted before chains were stamped (no ``family``
    claim) roots its own chain and rotates too."""
    keys, now, principal = _introspection_fixtures()
    client_id = (await _register([REDIRECT_URI]))["client_id"]
    cache = DualCache()
    root = mint_session_refresh_token(SessionPrincipal(user_id="u1", client_id=client_id), keys, now)

    async def _refresh(token):
        return await aggregate_token(
            request=_request("/token", method="POST"),
            grant_type="refresh_token",
            code=None,
            redirect_uri=None,
            client_id=client_id,
            code_verifier=None,
            refresh_token=token,
            master_key=MASTER_KEY,
            reload_user=_reload_user_active,
            cache=cache,
        )

    root_token = root.token.get_secret_value()
    rotated = json.loads((await _refresh(root_token)).body)["refresh_token"]
    twice_rotated = json.loads((await _refresh(rotated)).body)["refresh_token"]
    replayed = await _refresh(root_token)
    assert replayed.status_code == 400
    assert json.loads(replayed.body)["error"] == "invalid_grant"
    assert "already used" in json.loads(replayed.body)["error_description"]

    renewed = await _refresh(twice_rotated)
    assert renewed.status_code == 200
    thrice_rotated = json.loads(renewed.body)["refresh_token"]
    status, body = await _introspect(thrice_rotated, cache=cache)
    assert (status, body["active"]) == (200, True)

    unrelated = mint_session_refresh_token(principal.model_copy(update={"client_id": client_id}), keys, now)
    assert (await _refresh(unrelated.token.get_secret_value())).status_code == 200


@pytest.mark.asyncio
async def test_introspect_accepts_rs256_signed_tokens_under_configured_signing(monkeypatch):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from pydantic import SecretStr

    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server.outbound_credentials.session_token import AsymmetricSessionKeys

    private_pem = (
        rsa.generate_private_key(public_exponent=65537, key_size=2048)
        .private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
        .decode()
    )
    monkeypatch.setitem(
        proxy_server.general_settings,
        "mcp_session_token_signing",
        {"algorithm": "RS256", "kid": "k1", "private_key": private_pem},
    )
    _, now, principal = _introspection_fixtures()
    rs_keys = AsymmetricSessionKeys(private_key_pem=SecretStr(private_pem), kid="k1")
    minted = mint_session_token(principal, rs_keys, now)
    status, body = await _introspect(minted.token.get_secret_value())
    assert (status, body["active"], body["kind"]) == (200, True, "session")

    hs_signed = mint_session_token(principal, session_keys_from_master_key(MASTER_KEY), now)
    status, body = await _introspect(hs_signed.token.get_secret_value())
    assert (status, body) == (200, {"active": False})


@pytest.mark.asyncio
async def test_introspect_fails_closed_on_dead_user_and_503s_on_outage():
    keys, now, principal = _introspection_fixtures()
    minted = mint_session_token(principal, keys, now)

    async def _reload_user_gone(user_id: str):
        return "unresolvable"

    status, body = await _introspect(minted.token.get_secret_value(), reload_user=_reload_user_gone)
    assert (status, body) == (200, {"active": False})

    async def _reload_user_outage(user_id: str):
        return "unavailable"

    status, body = await _introspect(minted.token.get_secret_value(), reload_user=_reload_user_outage)
    assert (status, body["error"]) == (503, "temporarily_unavailable")

    async def _reload_user_faulted(user_id: str):
        return "faulted"

    status, body = await _introspect(minted.token.get_secret_value(), reload_user=_reload_user_faulted)
    assert (status, body["error"]) == (503, "temporarily_unavailable")
    assert "not a transient outage" in body["error_description"]

    status, body = await _introspect(minted.token.get_secret_value(), master_key=None)
    assert (status, body["error"]) == (500, "server_error")


@pytest.mark.asyncio
async def test_introspect_503s_while_the_single_use_record_cannot_be_read():
    """A token whose chain may have been revoked is never reported active on a Redis read fault."""
    from unittest.mock import AsyncMock

    keys, now, principal = _introspection_fixtures()
    minted = mint_session_refresh_token(principal, keys, now)
    unreadable = _redis_that(AsyncMock(return_value=1), get=AsyncMock(side_effect=ConnectionError("redis down")))
    status, body = await _introspect(minted.token.get_secret_value(), cache=unreadable)
    assert (status, body["error"]) == (503, "temporarily_unavailable")

    status, body = await _introspect(minted.token.get_secret_value(), cache=_redis_that(AsyncMock(return_value=1)))
    assert (status, body["active"]) == (200, True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "auth_type", [None, "none", "api_key", "bearer_token", "basic", "authorization", "token", "aws_sigv4"]
)
@pytest.mark.parametrize("resource", ["https://llm.example.com/mcp/github", "https://llm.example.com/github/mcp"])
async def test_gateway_owned_resource_stays_scoped_through_consent_and_refresh(auth_type, resource):
    from unittest.mock import patch

    client_id = (await _register([REDIRECT_URI]))["client_id"]
    server = _scoped_mcp_server(auth_type=auth_type)
    vendor = _VendorCredential("absent")
    with patch(_MANAGER_PATCH) as manager:
        manager.get_mcp_server_by_identifier.return_value = server
        response = _scoped_authorize(client_id, resource)
    described = await _describe_page(response, scoped_server=server, vendor=vendor)
    assert json.loads(described.body) == {
        "state": "m2m",
        "client_origin": "https://claude.ai",
        "server_id": "github-id",
        "server_name": "github",
        "connected": True,
        "servers": None,
    }
    unreachable = await _complete_page(response, scoped_server=server, reachable=_ServerReachability(False))
    assert unreachable.status_code == 400
    cache = DualCache()
    completed = await _complete_page(response, scoped_server=server, vendor=vendor, cache=cache)
    assert completed.status_code == 303
    assert vendor.calls == []
    code = parse_qs(urlparse(completed.headers["location"]).query)["code"][0]
    with patch(_MANAGER_PATCH) as manager:
        manager.get_mcp_server_by_identifier.return_value = server
        redeemed = await _redeem(code, client_id, cache=cache, resource=resource)
    assert redeemed.status_code == 200
    payload = json.loads(redeemed.body)
    assert _opened_principal(payload).resource_server_ids == ("github-id",)
    renewed = await _redeem(
        None, client_id, cache=cache, grant_type="refresh_token", refresh_token=payload["refresh_token"]
    )
    assert renewed.status_code == 200
    assert _opened_principal(json.loads(renewed.body)).resource_server_ids == ("github-id",)


JWT_SUBJECT_TOKEN_TYPE = "urn:ietf:params:oauth:token-type:jwt"
IDP_TOKEN = "eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJ1MSJ9.idp-signature"


class _Exchanger:
    def __init__(self, result=None):
        self.calls = []
        self.result = result

    async def __call__(self, subject_token, request):
        self.calls.append((subject_token, request.url.path))
        if self.result is not None:
            return self.result
        return SubjectIdentity(user_id="u1", team_id="team-b")


async def _exchange_native(client_id, minter, exchanger, cache=None, **overrides):
    arguments = {
        "grant_type": TOKEN_EXCHANGE_GRANT_TYPE,
        "subject_token": IDP_TOKEN,
        "subject_token_type": JWT_SUBJECT_TOKEN_TYPE,
        "exchange_subject_token": exchanger,
    }
    return await _redeem_native(None, client_id, minter, cache=cache, **{**arguments, **overrides})


@pytest.mark.asyncio
async def test_token_exchange_mints_the_proxy_credential_for_the_idp_subject():
    """RFC 8693: a registered native client trades the IdP token it already holds for the
    same credential the consent flow mints, attributed to the user and team the gateway's
    JWT auth resolved, with a rotating refresh token bound to that team and the client.
    The exchange can be repeated while the IdP token lives; nothing is burned."""
    client_id = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    minter, exchanger, cache = _Minter(), _Exchanger(), DualCache()
    response = await _exchange_native(client_id, minter, exchanger, cache=cache)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    body = json.loads(response.body)
    assert exchanger.calls == [(IDP_TOKEN, "/token")]
    assert minter.calls == [("u1", "team-b")]
    assert body["issued_token_type"] == ACCESS_TOKEN_TOKEN_TYPE
    assert body["access_token"] == "sk-cli-u1"
    assert body["token_type"] == "Bearer"
    assert body["expires_in"] == 3600
    assert (body["user_id"], body["team_id"]) == ("u1", "team-b")
    principal = _opened_refresh(body["refresh_token"], client_id)
    assert (principal.user_id, principal.client_id, principal.audience, principal.team_id) == (
        "u1",
        client_id,
        "proxy_api",
        "team-b",
    )
    again = await _exchange_native(client_id, minter, exchanger, cache=cache)
    assert again.status_code == 200
    assert json.loads(again.body)["refresh_token"] != body["refresh_token"]
    assert minter.calls == [("u1", "team-b"), ("u1", "team-b")]


@pytest.mark.asyncio
async def test_exchanged_credential_refreshes_and_rotates_like_a_consented_one():
    client_id = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    minter, cache = _Minter(), DualCache()
    exchanged = json.loads((await _exchange_native(client_id, minter, _Exchanger(), cache=cache)).body)
    refreshed = await _refresh_native(exchanged["refresh_token"], client_id, minter, cache)
    assert refreshed.status_code == 200
    body = json.loads(refreshed.body)
    assert "issued_token_type" not in body
    assert (body["access_token"], body["user_id"], body["team_id"]) == ("sk-cli-u1", "u1", "team-b")
    assert body["refresh_token"] != exchanged["refresh_token"]
    assert minter.calls == [("u1", "team-b"), ("u1", "team-b")]
    replay = await _refresh_native(exchanged["refresh_token"], client_id, minter, cache)
    assert replay.status_code == 400
    assert json.loads(replay.body)["error"] == "invalid_grant"


@pytest.mark.asyncio
async def test_token_exchange_for_a_teamless_subject_mints_a_teamless_credential():
    client_id = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    minter = _Minter()
    response = await _exchange_native(client_id, minter, _Exchanger(SubjectIdentity(user_id="u2")))
    assert response.status_code == 200
    body = json.loads(response.body)
    assert minter.calls == [("u2", None)]
    assert (body["user_id"], body["team_id"]) == ("u2", None)
    assert _opened_refresh(body["refresh_token"], client_id).team_id is None


@pytest.mark.asyncio
@pytest.mark.parametrize("subject_token_type", sorted(SUBJECT_TOKEN_TYPES))
async def test_token_exchange_accepts_every_advertised_subject_token_type(subject_token_type):
    client_id = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    response = await _exchange_native(client_id, _Minter(), _Exchanger(), subject_token_type=subject_token_type)
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_token_exchange_without_an_idp_exchanger_is_unsupported():
    """A gateway that wires no IdP verifier into the endpoint answers the way it always
    answered an unknown grant, and never reaches the minter."""
    client_id = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    minter = _Minter()
    response = await _redeem_native(
        None,
        client_id,
        minter,
        grant_type=TOKEN_EXCHANGE_GRANT_TYPE,
        subject_token=IDP_TOKEN,
        subject_token_type=JWT_SUBJECT_TOKEN_TYPE,
    )
    assert response.status_code == 400
    assert json.loads(response.body)["error"] == "unsupported_grant_type"
    assert minter.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides, status, error",
    [
        ({"subject_token": None}, 400, "invalid_request"),
        ({"subject_token": ""}, 400, "invalid_request"),
        ({"subject_token_type": None}, 400, "invalid_request"),
        ({"subject_token_type": "urn:ietf:params:oauth:token-type:saml2"}, 400, "invalid_request"),
        ({"requested_token_type": "urn:ietf:params:oauth:token-type:refresh_token"}, 400, "invalid_request"),
        ({"resource": "https://other.example.com"}, 400, "invalid_target"),
        ({"resource": "https://llm.example.com/mcp"}, 400, "invalid_target"),
        ({"client_id": "llm_dcrc_forged"}, 401, "invalid_client"),
        ({"client_id": "not-a-gateway-client"}, 401, "invalid_client"),
    ],
)
async def test_token_exchange_refuses_a_malformed_request_before_touching_the_idp_token(overrides, status, error):
    registered = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    minter, exchanger = _Minter(), _Exchanger()
    response = await _exchange_native(
        overrides.get("client_id", registered),
        minter,
        exchanger,
        **{name: value for name, value in overrides.items() if name != "client_id"},
    )
    assert response.status_code == status
    assert json.loads(response.body)["error"] == error
    assert exchanger.calls == []
    assert minter.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error, status",
    [("unsupported_grant_type", 400), ("invalid_request", 400), ("temporarily_unavailable", 503)],
)
async def test_token_exchange_relays_the_idp_refusal_and_never_mints(error, status):
    client_id = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    minter = _Minter()
    exchanger = _Exchanger(SubjectTokenRefusal(error=error, description="subject_token was rejected: bad signature"))
    response = await _exchange_native(client_id, minter, exchanger)
    assert response.status_code == status
    body = json.loads(response.body)
    assert (body["error"], body["error_description"]) == (error, "subject_token was rejected: bad signature")
    assert minter.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure, status, error",
    [
        ("not_a_member", 400, "invalid_grant"),
        ("team_required", 400, "invalid_grant"),
        ("no_active_key", 400, "invalid_grant"),
        ("unavailable", 503, "temporarily_unavailable"),
    ],
)
async def test_token_exchange_relays_a_mint_refusal(failure, status, error):
    client_id = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    response = await _exchange_native(client_id, _Minter(failure), _Exchanger())
    assert response.status_code == status
    assert json.loads(response.body)["error"] == error


@pytest.mark.asyncio
async def test_connect_flow_retains_step_up_scope_until_the_vendor_grants_it():
    from unittest.mock import AsyncMock, patch

    client_id = (await _register([REDIRECT_URI]))["client_id"]
    server = _scoped_mcp_server()
    with patch(_MANAGER_PATCH) as manager:
        manager.get_mcp_server_by_identifier.return_value = server
        response = _scoped_authorize(client_id, SCOPED_RESOURCE, scope="tools.write")
    vendor = AsyncMock(return_value="absent")
    described = await _describe_page(response, scoped_server=server, vendor=vendor)
    assert json.loads(described.body)["requested_scopes"] == ["tools.write"]
    assert json.loads(described.body)["connected"] is False
    vendor.assert_awaited_once_with("u1", server)
    premature = await _complete_page(response, scoped_server=server, vendor=vendor)
    assert premature.status_code == 400
    vendor.return_value = "present"
    complete = await _complete_page(response, scoped_server=server, vendor=vendor)
    assert complete.status_code == 303
    assert parse_qs(urlparse(complete.headers["location"]).query)["code"][0].startswith(GATEWAY_AUTH_CODE_PREFIX)


@pytest.mark.asyncio
async def test_aggregate_step_up_requires_the_upstream_grant_without_narrowing_gateway_access():
    from unittest.mock import AsyncMock

    client_id = (await _register([REDIRECT_URI]))["client_id"]
    server = _scoped_mcp_server()
    encoded = f"litellm:mcp_scope:{server.server_id.encode().hex()}:{b'tools.write'.hex()}"
    response = _scoped_authorize(client_id, "https://llm.example.com/mcp", scope=encoded)
    vendor = AsyncMock(return_value="absent")
    described = await _describe_page(response, scoped_server=server, vendor=vendor)
    assert json.loads(described.body)["connected"] is False
    assert json.loads(described.body)["requested_scopes"] == ["tools.write"]
    premature = await _complete_page(response, scoped_server=server, vendor=vendor)
    assert premature.status_code == 400
    vendor.return_value = "present"
    ready = await _describe_page(response, scoped_server=server, vendor=vendor)
    assert json.loads(ready.body)["state"] == "unscoped"
    assert json.loads(ready.body)["server_id"] is None
    completed = await _complete_page(response, scoped_server=server, vendor=vendor)
    code = parse_qs(urlparse(completed.headers["location"]).query)["code"][0]
    tokens = await _redeem(code, client_id)
    assert tokens.status_code == 200
    assert _opened_principal(json.loads(tokens.body)).resource_server_ids is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scope",
    [
        "litellm:mcp_scope:",
        "litellm:mcp_scope:aa:bb",
        "litellm:mcp_scope:6769746875622d6964:20",
        "litellm:mcp_scope:6964:5A",
    ],
)
async def test_aggregate_step_up_rejects_malformed_permissions(scope):
    client_id = (await _register([REDIRECT_URI]))["client_id"]
    response = _scoped_authorize(client_id, "https://llm.example.com/mcp", scope=scope)
    assert response.status_code == 400
    assert json.loads(response.body)["error"] == "invalid_scope"


@pytest.mark.asyncio
async def test_step_up_validates_every_target_before_credential_reads_and_preserves_each_grant():
    from unittest.mock import AsyncMock, patch

    from litellm.proxy.mcp_server.oauth_utils import encode_upstream_scope

    client_id = (await _register([REDIRECT_URI]))["client_id"]
    first, second = _scoped_mcp_server("first"), _scoped_mcp_server("second")
    scopes = " ".join(
        [encode_upstream_scope(first.server_id, "first.write"), encode_upstream_scope(second.server_id, "second.write")]
    )
    response = _scoped_authorize(client_id, "https://llm.example.com", scope=scopes)
    handle, cookies = _flow_cookie_from(response)
    vendor = AsyncMock(return_value="absent")
    reachable = AsyncMock(side_effect=[True, False])
    with patch(_MANAGER_PATCH) as manager:
        manager.get_mcp_server_by_id.side_effect = lambda identity: {
            first.server_id: first,
            second.server_id: second,
        }.get(identity)
        refused = await describe_connect_flow(_request(cookies=cookies), handle, "u1", vendor, reachable)
        assert refused.status_code == 400
        vendor.assert_not_awaited()
        reachable.side_effect = None
        reachable.return_value = True
        vendor.side_effect = ["present", "absent"]
        pending = await describe_connect_flow(_request(cookies=cookies), handle, "u1", vendor, reachable)
        assert json.loads(pending.body)["server_id"] == second.server_id
        assert json.loads(pending.body)["requested_scopes"] == ["second.write"]
        assert [(user, target.server_id) for user, target in (call.args for call in vendor.await_args_list)] == [
            ("u1", first.server_id),
            ("u1", second.server_id),
        ]
        vendor.reset_mock()
        wrong_user = await describe_connect_flow(_request(cookies=cookies), handle, "u2", vendor, reachable)
        assert wrong_user.status_code == 403
        vendor.assert_not_awaited()
        vendor.side_effect = None
        vendor.return_value = "present"
        complete = await complete_connect_flow(
            _request(cookies=cookies, method="POST"),
            handle,
            "u1",
            DualCache(),
            lookup_vendor_credential=vendor,
            lookup_server_reachability=reachable,
        )
        assert complete.status_code == 303
        assert vendor.await_count == 2


@pytest.mark.asyncio
async def test_named_resource_rejects_another_upstreams_permission_before_consent():
    from unittest.mock import patch

    from litellm.proxy.mcp_server.oauth_utils import encode_upstream_scope

    client_id = (await _register([REDIRECT_URI]))["client_id"]
    with patch(_MANAGER_PATCH) as manager:
        manager.get_mcp_server_by_identifier.return_value = _scoped_mcp_server()
        response = _scoped_authorize(client_id, SCOPED_RESOURCE, scope=encode_upstream_scope("other-id", "write"))
    assert response.status_code == 400
    assert json.loads(response.body)["error"] == "invalid_scope"


@pytest.mark.parametrize(
    "identity, permission",
    [
        ("server:id/one", "tools.write"),
        ("snowman-☃", "https://permissions.example/read"),
        ("id", "!#$%&'()*+,-./:;<=>?@[]^_`{|}~"),
    ],
)
def test_upstream_permission_scope_round_trip_preserves_identity_and_permission(identity, permission):
    from litellm.proxy.mcp_server.oauth_utils import decode_upstream_scope, encode_upstream_scope

    encoded = encode_upstream_scope(identity, permission)
    decoded = decode_upstream_scope(encoded)
    assert decoded is not None
    assert (decoded.server_id, decoded.permission) == (identity, permission)
    assert " " not in encoded


@pytest.mark.asyncio
@pytest.mark.parametrize("state, expected", [("absent", 400), ("unavailable", 503)])
async def test_upstream_step_up_cannot_finish_with_an_unproven_grant(state, expected):
    from unittest.mock import AsyncMock

    from litellm.proxy.mcp_server.oauth_utils import encode_upstream_scope

    client_id = (await _register([REDIRECT_URI]))["client_id"]
    server = _scoped_mcp_server()
    response = _scoped_authorize(
        client_id, "https://llm.example.com/mcp", scope=encode_upstream_scope(server.server_id, "tools.write")
    )
    vendor = AsyncMock(return_value=state)
    completed = await _complete_page(response, scoped_server=server, vendor=vendor)
    assert completed.status_code == expected
    assert "location" not in completed.headers
    vendor.return_value = "present"
    retried = await _complete_page(response, scoped_server=server, vendor=vendor)
    assert retried.status_code == 303


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["/mcp", "/toolset/analysis/mcp"])
async def test_sdk_completes_aggregate_step_up_discovery_consent_and_pkce(route):
    from unittest.mock import AsyncMock

    import httpx2
    from mcp.client.auth import OAuthClientProvider
    from mcp.shared.auth import AuthorizationCodeResult, OAuthClientMetadata

    from litellm.proxy.mcp_server.discoverable_endpoints import (
        _build_aggregate_authorization_server_response,
        oauth_protected_resource_root,
    )
    from litellm.proxy.mcp_server.exceptions import MCPUpstreamAuthError

    server = _scoped_mcp_server()
    storage = AsyncMock()
    storage.get_tokens.return_value = None
    storage.get_client_info.return_value = None
    callback = AsyncMock()
    vendor = AsyncMock(return_value="absent")
    cache = DualCache()

    async def consent(url):
        params = {key: values[0] for key, values in parse_qs(urlparse(url).query).items()}
        response = aggregate_authorize(request=_request(), session_user_id="u1", **params)
        described = await _describe_page(response, scoped_server=server, vendor=vendor)
        assert json.loads(described.body)["requested_scopes"] == ["tools.write"]
        assert json.loads(described.body)["connected"] is False
        premature = await _complete_page(response, scoped_server=server, vendor=vendor, cache=cache)
        assert premature.status_code == 400
        vendor.return_value = "present"
        completed = await _complete_page(response, scoped_server=server, vendor=vendor, cache=cache)
        assert completed.status_code == 303
        returned = parse_qs(urlparse(completed.headers["location"]).query)
        callback.return_value = AuthorizationCodeResult(code=returned["code"][0], state=returned["state"][0])

    provider = OAuthClientProvider(
        server_url=f"https://llm.example.com{route}",
        client_metadata=OAuthClientMetadata(redirect_uris=[REDIRECT_URI], token_endpoint_auth_method="none"),
        storage=storage,
        redirect_handler=consent,
        callback_handler=callback,
    )
    flow = provider.async_auth_flow(httpx2.Request("POST", f"https://llm.example.com{route}"))
    initial = await anext(flow)
    challenge = MCPUpstreamAuthError(
        status_code=403,
        www_authenticate=None,
        server_name=server.server_name,
        server_id=server.server_id,
        required_scope="tools.write",
    ).to_http_exception(base_url="https://llm.example.com", request_path=route)
    request = await flow.asend(httpx2.Response(challenge.status_code, headers=challenge.headers, request=initial))
    assert request.url.path == "/.well-known/oauth-protected-resource"
    request = await flow.asend(httpx2.Response(200, json=oauth_protected_resource_root(_request()), request=request))
    assert request.url.path == "/.well-known/oauth-authorization-server/mcp"
    request = await flow.asend(
        httpx2.Response(200, json=_build_aggregate_authorization_server_response(_request(), False), request=request)
    )
    assert request.url.path == "/register"
    registered = await register_aggregate_client(
        _request("/register", method="POST"), json.loads(request.content), token_exchange_available=False
    )
    request = await flow.asend(httpx2.Response(registered.status_code, content=registered.body, request=request))
    assert request.url.path == "/token"
    params = {key: values[0] for key, values in parse_qs(request.content.decode()).items()}
    tokens = await _redeem(cache=cache, **params)
    assert tokens.status_code == 200
    payload = json.loads(tokens.body)
    assert _opened_principal(payload).resource_server_ids is None
    retry = await flow.asend(httpx2.Response(200, json=payload, request=request))
    assert retry.url == initial.url
    assert retry.headers["authorization"] == f"Bearer {payload['access_token']}"
    with pytest.raises(StopAsyncIteration):
        await flow.asend(httpx2.Response(200, json={"result": "write completed"}, request=retry))
    callback.assert_awaited_once()
    storage.set_tokens.assert_awaited_once()


@pytest.mark.parametrize(
    "scope",
    ["tools.write", "litellm:mcp_scope::7772697465", "litellm:mcp_scope:6964:5A", "litellm:mcp_scope:6964:7772 697465"],
)
def test_upstream_permission_rejects_noncanonical_tokens(scope):
    from litellm.proxy.mcp_server.oauth_utils import decode_upstream_scope

    assert decode_upstream_scope(scope) is None


@pytest.mark.asyncio
async def test_named_step_up_finish_describes_and_retains_its_single_server_ceiling():
    from unittest.mock import AsyncMock, patch

    from litellm.proxy.mcp_server.oauth_utils import encode_upstream_scope

    client_id = (await _register([REDIRECT_URI]))["client_id"]
    server = _scoped_mcp_server()
    with patch(_MANAGER_PATCH) as manager:
        manager.get_mcp_server_by_identifier.return_value = server
        response = _scoped_authorize(
            client_id, SCOPED_RESOURCE, scope=encode_upstream_scope(server.server_id, "tools.write")
        )
    vendor = AsyncMock(return_value="present")
    ready = await _describe_page(response, scoped_server=server, vendor=vendor)
    payload = json.loads(ready.body)
    assert payload["state"] == "interactive"
    assert payload["server_id"] == server.server_id
    assert payload["connected"] is True
    completed = await _complete_page(response, scoped_server=server, vendor=vendor)
    code = parse_qs(urlparse(completed.headers["location"]).query)["code"][0]
    tokens = await _redeem(code, client_id)
    assert tokens.status_code == 200
    assert _opened_principal(json.loads(tokens.body)).resource_server_ids == (server.server_id,)


@pytest.mark.asyncio
async def test_upstream_step_up_inside_multi_server_scope_describes_every_sealed_server() -> None:
    from unittest.mock import AsyncMock, patch

    from litellm.proxy.mcp_server.oauth_utils import encode_upstream_scope

    client_id: Final = (await _register([REDIRECT_URI]))["client_id"]
    alpha: Final = _scoped_mcp_server(name="alpha")
    beta: Final = _scoped_mcp_server(name="beta")
    with patch(_MANAGER_PATCH) as manager:
        manager.get_mcp_server_by_identifier.side_effect = {"alpha": alpha, "beta": beta}.get
        response: Final = _scoped_authorize(
            client_id,
            "https://llm.example.com/mcp",
            scope=" ".join(
                ["litellm:mcp_server:alpha", "litellm:mcp_server:beta", encode_upstream_scope(alpha.server_id, "w")]
            ),
        )
    assert response.status_code == 303
    handle, cookies = _flow_cookie_from(response)
    with patch(_MANAGER_PATCH) as manager:
        manager.get_mcp_server_by_id.side_effect = {alpha.server_id: alpha, beta.server_id: beta}.get
        described: Final = await describe_connect_flow(
            request=_request("/authorize/flow", cookies=cookies),
            flow_handle=handle,
            session_user_id="u1",
            lookup_vendor_credential=AsyncMock(return_value="present"),
            lookup_server_reachability=_ServerReachability(),
        )
    body: Final = json.loads(described.body)
    assert body["state"] == "multi"
    assert [item["server_id"] for item in body["servers"]] == ["alpha-id", "beta-id"]


@pytest.mark.asyncio
async def test_unscoped_flow_cookie_keeps_the_legacy_wire_shape() -> None:
    client_id: Final = (await _register([REDIRECT_URI]))["client_id"]
    response: Final = _scoped_authorize(client_id, "https://llm.example.com/mcp")
    assert response.status_code == 303
    _, cookies = _flow_cookie_from(response)
    sealed_flow: Final = _sealed_wire_json(next(iter(cookies.values())), "", "gateway_connect_flow")
    assert "resource_server_ids" not in sealed_flow
    assert "resource_server_id" not in sealed_flow


@pytest.mark.asyncio
async def test_gateway_scope_still_narrows_when_the_resource_does_not_resolve() -> None:
    from unittest.mock import patch

    client_id: Final = (await _register([REDIRECT_URI]))["client_id"]
    alpha: Final = _scoped_mcp_server(name="alpha")
    with patch(_MANAGER_PATCH) as manager:
        manager.get_mcp_server_by_identifier.side_effect = {"alpha": alpha}.get
        manager.get_mcp_server_by_name.return_value = None
        response: Final = _scoped_authorize(
            client_id, "https://llm.example.com/mcp/deleted-server", scope="litellm:mcp_server:alpha"
        )
    assert response.status_code == 303
    _, cookies = _flow_cookie_from(response)
    sealed_flow: Final = _sealed_wire_json(next(iter(cookies.values())), "", "gateway_connect_flow")
    assert sealed_flow["resource_server_id"] == "alpha-id"


ID_JAG: Final = "fake-jwt"
REQUESTING_APP = "0oa-requesting-app"
ASSERTED = AssertionIdentity(
    user_id="u1",
    team_id="team-b",
    replay_key="mcp_gateway_dcr:id_jag:jti-1",
    replay_ttl_seconds=300,
    scope="litellm:mcp",
    allowed_routes=("mcp_inference_routes",),
)


class _Redeemer:
    def __init__(self, result=None):
        self.calls = []
        self.result = result

    async def __call__(self, assertion, client_id, client_secret, request):
        self.calls.append((assertion, client_id, client_secret, request.url.path))
        return self.result if self.result is not None else ASSERTED


async def _redeem_assertion_native(minter, redeemer, cache=None, client_id=REQUESTING_APP, **overrides):
    arguments = {
        "grant_type": JWT_BEARER_GRANT_TYPE,
        "assertion": ID_JAG,
        "client_secret": "app-secret",
        "redeem_assertion": redeemer,
    }
    return await _redeem_native(None, client_id, minter, cache=cache, **{**arguments, **overrides})


@pytest.mark.asyncio
async def test_jwt_bearer_grant_mints_the_proxy_credential_for_the_asserted_user_once_per_assertion():
    """RFC 7523: an allowlisted requesting app redeems the ID-JAG its identity provider minted for
    the same credential the consent flow mints, attributed to the user the assertion names and
    the team asked for, with the assertion's scope stated and no refresh token (RFC 7521 section
    4.1, the app renews with a fresh assertion). The assertion's jti is single-use: presenting it again is a replay and mints
    nothing, while a fresh assertion for the same user is served."""
    minter, redeemer, cache = _Minter(), _Redeemer(), DualCache()
    response = await _redeem_assertion_native(minter, redeemer, cache=cache)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    body = json.loads(response.body)
    assert redeemer.calls == [(ID_JAG, REQUESTING_APP, "app-secret", "/token")]
    assert minter.calls == [("u1", "team-b")]
    assert body["access_token"] == "sk-cli-u1"
    assert body["token_type"] == "Bearer"
    assert body["scope"] == "litellm:mcp"
    assert "issued_token_type" not in body
    assert (body["user_id"], body["team_id"]) == ("u1", "team-b")
    assert "refresh_token" not in body
    replayed = await _redeem_assertion_native(minter, redeemer, cache=cache)
    assert replayed.status_code == 400
    assert json.loads(replayed.body)["error"] == "invalid_grant"
    assert minter.calls == [("u1", "team-b")]
    fresh = _Redeemer(ASSERTED.model_copy(update={"replay_key": "mcp_gateway_dcr:id_jag:jti-2", "scope": None}))
    again = await _redeem_assertion_native(minter, fresh, cache=cache)
    assert again.status_code == 200
    assert "scope" not in json.loads(again.body)
    assert minter.calls == [("u1", "team-b"), ("u1", "team-b")]


@pytest.mark.asyncio
async def test_jwt_bearer_grant_claims_the_jti_before_it_mints():
    """A mint the gateway could not complete still consumed the assertion: the client gets the
    503 and comes back with a fresh assertion, never with the same one."""
    minter, cache = _Minter(result="unavailable"), DualCache()
    first = await _redeem_assertion_native(minter, _Redeemer(), cache=cache)
    assert first.status_code == 503
    retried = await _redeem_assertion_native(_Minter(), _Redeemer(), cache=cache)
    assert retried.status_code == 400
    assert json.loads(retried.body)["error"] == "invalid_grant"


@pytest.mark.parametrize(
    "error, status",
    [
        ("invalid_client", 401),
        ("invalid_grant", 400),
        ("invalid_request", 400),
        ("invalid_target", 400),
        ("unsupported_grant_type", 400),
        ("temporarily_unavailable", 503),
    ],
)
@pytest.mark.asyncio
async def test_jwt_bearer_grant_refusals_keep_their_oauth_error_and_status(error, status):
    minter, cache = _Minter(), DualCache()
    refusal = SubjectTokenRefusal(error=error, description="why")
    response = await _redeem_assertion_native(minter, _Redeemer(refusal), cache=cache)
    assert response.status_code == status
    assert json.loads(response.body) == {"error": error, "error_description": "why"}
    assert minter.calls == []
    served = await _redeem_assertion_native(minter, _Redeemer(), cache=cache)
    assert served.status_code == 200


@pytest.mark.asyncio
async def test_jwt_bearer_grant_requires_an_assertion_and_the_proxy_api_target():
    minter, redeemer = _Minter(), _Redeemer()
    missing = await _redeem_assertion_native(minter, redeemer, assertion=None)
    assert missing.status_code == 400
    assert json.loads(missing.body)["error"] == "invalid_request"
    foreign = await _redeem_assertion_native(minter, redeemer, resource="https://elsewhere.example/api")
    assert foreign.status_code == 400
    assert json.loads(foreign.body)["error"] == "invalid_target"
    assert redeemer.calls == []
    assert minter.calls == []


@pytest.mark.asyncio
async def test_jwt_bearer_grant_is_refused_where_no_redeemer_is_wired():
    minter = _Minter()
    response = await _redeem_native(
        None, REQUESTING_APP, minter, grant_type=JWT_BEARER_GRANT_TYPE, assertion=ID_JAG, client_secret=None
    )
    assert response.status_code == 400
    assert json.loads(response.body)["error"] == "unsupported_grant_type"
    assert minter.calls == []


@pytest.mark.asyncio
async def test_an_unknown_grant_type_names_the_jwt_bearer_grant_among_the_served_ones():
    response = await _redeem_native(None, REQUESTING_APP, _Minter(), grant_type="urn:example:nope")
    assert response.status_code == 400
    assert JWT_BEARER_GRANT_TYPE in json.loads(response.body)["error_description"]


@pytest.mark.parametrize(
    "token_exchange, jwt_bearer, expected",
    [
        (False, False, ("authorization_code", "refresh_token")),
        (True, False, ("authorization_code", "refresh_token", TOKEN_EXCHANGE_GRANT_TYPE)),
        (False, True, ("authorization_code", "refresh_token", JWT_BEARER_GRANT_TYPE)),
        (True, True, ("authorization_code", "refresh_token", TOKEN_EXCHANGE_GRANT_TYPE, JWT_BEARER_GRANT_TYPE)),
    ],
)
def test_the_jwt_bearer_grant_is_advertised_exactly_when_it_is_served(token_exchange, jwt_bearer, expected):
    assert supported_grant_types(token_exchange, jwt_bearer) == expected
    contract = native_client_auth_contract(_request("/.well-known/litellm-cli-auth"), token_exchange, jwt_bearer)
    assert contract["grant_types_supported"] == expected


@pytest.mark.asyncio
async def test_jwt_bearer_grant_narrows_the_credential_to_the_routes_the_scope_bought():
    """The route groups the assertion's scope resolved to reach the minter, so the credential is
    enforced on every proxy route the way a virtual key's allowed_routes is, and the response states
    exactly the scope that was enforced. No scope on the assertion mints the full credential."""
    minter = _Minter()
    both = ASSERTED.model_copy(
        update={"scope": "litellm:mcp litellm:llm", "allowed_routes": ("mcp_inference_routes", "openai_routes")}
    )
    scoped = await _redeem_assertion_native(minter, _Redeemer(both), cache=DualCache())
    assert scoped.status_code == 200
    assert json.loads(scoped.body)["scope"] == "litellm:mcp litellm:llm"
    full = await _redeem_assertion_native(
        minter, _Redeemer(ASSERTED.model_copy(update={"scope": None, "allowed_routes": None})), cache=DualCache()
    )
    assert full.status_code == 200
    assert "scope" not in json.loads(full.body)
    assert minter.allowed_routes == [("mcp_inference_routes", "openai_routes"), None]


@pytest.mark.asyncio
async def test_jwt_bearer_grant_accepts_the_mcp_resource_indicator_as_its_target():
    """RFC 8707 clients send the ID-JAG's audience as ``resource``, and that audience may be the MCP
    resource ``{base}/mcp``, so it is a valid target next to the proxy origin. Anything else stays
    ``invalid_target``."""
    minter = _Minter()
    served = await _redeem_assertion_native(
        minter, _Redeemer(), cache=DualCache(), resource=PROXY_API_RESOURCE.rstrip("/") + "/mcp"
    )
    assert served.status_code == 200
    foreign = await _redeem_assertion_native(
        minter, _Redeemer(), cache=DualCache(), resource=PROXY_API_RESOURCE.rstrip("/") + "/other/mcp"
    )
    assert json.loads(foreign.body)["error"] == "invalid_target"
    assert minter.calls == [("u1", "team-b")]


@pytest.mark.parametrize("jwt_bearer_available", [True, False])
def test_aggregate_metadata_advertises_basic_client_auth_only_with_the_grant_that_reads_it(jwt_bearer_available):
    """Only the jwt-bearer redemption reads an HTTP Basic client secret, the other grants take
    ``client_secret`` from the form, so ``client_secret_basic`` is advertised only when that grant
    is on. A client following the document otherwise sends Basic alone and authenticates with no
    secret."""
    from litellm.proxy.mcp_server.discoverable_endpoints import (
        _build_aggregate_authorization_server_response,
    )

    document = _build_aggregate_authorization_server_response(_request(), True, jwt_bearer_available)
    methods = document["token_endpoint_auth_methods_supported"]
    assert isinstance(methods, list)
    assert ("client_secret_basic" in methods) is jwt_bearer_available
    assert "none" in methods and "client_secret_post" in methods


async def _authorized_flow(servers: Sequence[MCPServer], scope: str | None = None) -> tuple[str, Response]:
    from unittest.mock import patch

    client_id: Final = (await _register([REDIRECT_URI]))["client_id"]
    with patch(_MANAGER_PATCH) as manager:
        manager.get_mcp_server_by_identifier.side_effect = {server.name: server for server in servers}.get
        return client_id, _scoped_authorize(client_id, "https://llm.example.com/mcp", scope=scope)


async def _finish(
    authorized: Response,
    selected: Sequence[str],
    servers: Sequence[MCPServer],
    cache: DualCache,
    decision: str | None = None,
    reachable: LookupServerReachability | None = None,
) -> Response:
    from unittest.mock import patch

    handle, cookies = _flow_cookie_from(authorized)

    async def vendor_credential(user_id: str, server: MCPServer, requested_scopes: tuple[str, ...] = ()) -> str:
        return "present"

    with patch(_MANAGER_PATCH) as manager:
        manager.get_mcp_server_by_identifier.side_effect = {server.name: server for server in servers}.get
        manager.get_mcp_server_by_id.side_effect = {server.server_id: server for server in servers}.get
        manager.get_registry.return_value = {server.server_id: server for server in servers}
        return await complete_connect_flow(
            request=_request("/authorize/complete", cookies=cookies, method="POST"),
            flow_handle=handle,
            session_user_id="u1",
            cache=cache,
            decision=decision,
            lookup_vendor_credential=vendor_credential,
            lookup_server_reachability=reachable or _ServerReachability(),
            selected_server_ids=selected,
            master_key=MASTER_KEY,
        )


async def _complete_with_selection(
    selected: Sequence[str],
    servers: Sequence[MCPServer],
    decision: str | None = None,
    scope: str | None = None,
    reachable: LookupServerReachability | None = None,
) -> tuple[str, Response]:
    client_id, authorized = await _authorized_flow(servers, scope)
    return client_id, await _finish(authorized, selected, servers, DualCache(), decision, reachable)


def _sealed_code_from(completed: Response) -> tuple[str, Mapping[str, object]]:
    code: Final = parse_qs(urlparse(completed.headers["location"]).query)["code"][0]
    return code, _sealed_wire_json(code, GATEWAY_AUTH_CODE_PREFIX, "gateway_authorization_code")


async def _session_servers(code: str, client_id: str) -> tuple[str, ...] | None:
    token_response: Final = await _redeem(code, client_id, resource="https://llm.example.com/mcp")
    assert token_response.status_code == 200
    return _opened_principal(json.loads(token_response.body)).resource_server_ids


CATALOG: Final = _scoped_mcp_server(name="catalog", auth_type="api_key")
WAREHOUSE: Final = _scoped_mcp_server(name="warehouse", oauth2_flow="client_credentials")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "picked",
    [
        _scoped_mcp_server(name="tracker"),
        _scoped_mcp_server(name="delegated", delegate_auth_to_upstream=True),
        _scoped_mcp_server(name="relayed", per_server_oauth_discovery=True),
        _scoped_mcp_server(name="headers", auth_type="api_key", extra_headers=["Authorization"]),
        WAREHOUSE,
    ],
)
async def test_picked_servers_scope_the_session_token(picked: MCPServer) -> None:
    inventory: Final = _scoped_mcp_server(name="inventory", auth_type="api_key")
    client_id, completed = await _complete_with_selection(
        ("catalog-id", picked.server_id, "catalog-id"), (CATALOG, picked, inventory)
    )
    assert completed.status_code == 303
    code, sealed = _sealed_code_from(completed)
    assert sealed["resource_server_ids"] == ["catalog-id", picked.server_id]
    assert await _session_servers(code, client_id) == ("catalog-id", picked.server_id)


@pytest.mark.asyncio
async def test_servers_that_were_not_picked_stay_out() -> None:
    unpicked: Final = _scoped_mcp_server(name="tracker")
    client_id, completed = await _complete_with_selection(("catalog-id",), (CATALOG, WAREHOUSE, unpicked))
    assert completed.status_code == 303
    code, _ = _sealed_code_from(completed)
    assert await _session_servers(code, client_id) == ("catalog-id",)


@pytest.mark.asyncio
@pytest.mark.parametrize("selected", [(), ("",), (" ", "\t")])
async def test_without_a_pick_the_unscoped_flow_mints_an_unscoped_code(selected: tuple[str, ...]) -> None:
    _, completed = await _complete_with_selection(selected, (CATALOG, WAREHOUSE))
    assert completed.status_code == 303
    _, sealed = _sealed_code_from(completed)
    assert "resource_server_ids" not in sealed
    assert "resource_server_id" not in sealed


@pytest.mark.asyncio
async def test_picks_of_deleted_servers_are_dropped() -> None:
    client_id, completed = await _complete_with_selection(("deleted-id", "catalog-id"), (CATALOG,))
    assert completed.status_code == 303
    code, _ = _sealed_code_from(completed)
    assert await _session_servers(code, client_id) == ("catalog-id",)


@pytest.mark.asyncio
async def test_finish_refuses_when_every_pick_is_gone() -> None:
    _, completed = await _complete_with_selection(("deleted-id",), (CATALOG, WAREHOUSE))
    assert completed.status_code == 400
    assert json.loads(completed.body) == {
        "error": "invalid_request",
        "error_description": "the requested MCP server is no longer available",
    }


@pytest.mark.asyncio
async def test_a_refused_finish_can_be_retried_with_picks_that_can_be_granted() -> None:
    client_id, authorized = await _authorized_flow((CATALOG,))
    cache: Final = DualCache()
    refused: Final = await _finish(authorized, ("deleted-id",), (CATALOG,), cache)
    assert refused.status_code == 400

    retried: Final = await _finish(authorized, ("catalog-id",), (CATALOG,), cache)

    assert retried.status_code == 303
    code, _ = _sealed_code_from(retried)
    assert await _session_servers(code, client_id) == ("catalog-id",)


@pytest.mark.asyncio
@pytest.mark.parametrize("selected", [("catalog-id",), ("deleted-id", "catalog-id")])
async def test_finish_refuses_when_every_known_pick_is_inaccessible(selected: tuple[str, ...]) -> None:
    _, completed = await _complete_with_selection(selected, (CATALOG, WAREHOUSE), reachable=_ServerReachability(False))
    assert completed.status_code == 400
    assert json.loads(completed.body) == {
        "error": "invalid_request",
        "error_description": "you do not have access to the requested MCP server",
    }


@pytest.mark.asyncio
async def test_inaccessible_picks_are_dropped() -> None:
    orders: Final = _scoped_mcp_server(name="orders", auth_type="api_key")

    async def reachable(user_id: str, server_id: str) -> bool:
        return user_id == "u1" and server_id == CATALOG.server_id

    client_id, completed = await _complete_with_selection(
        ("catalog-id", "orders-id", "deleted-id"), (CATALOG, orders, WAREHOUSE), reachable=reachable
    )
    assert completed.status_code == 303
    code, _ = _sealed_code_from(completed)
    assert await _session_servers(code, client_id) == (CATALOG.server_id,)


@pytest.mark.asyncio
async def test_a_server_picked_twice_is_checked_once() -> None:
    reachable: Final = _ServerReachability()
    client_id, completed = await _complete_with_selection(
        ("catalog-id", "catalog-id"), (CATALOG, WAREHOUSE), reachable=reachable
    )
    assert completed.status_code == 303
    assert reachable.calls == [("u1", "catalog-id")]
    code, _ = _sealed_code_from(completed)
    assert await _session_servers(code, client_id) == ("catalog-id",)


@pytest.mark.asyncio
async def test_a_pick_grants_only_that_server_when_another_shares_its_name() -> None:
    twin: Final = CATALOG.model_copy(update={"server_id": "catalog-db-id"})
    client_id, completed = await _complete_with_selection((twin.server_id,), (CATALOG, twin))
    assert completed.status_code == 303
    code, _ = _sealed_code_from(completed)
    assert await _session_servers(code, client_id) == (twin.server_id,)


@pytest.mark.asyncio
async def test_a_server_name_is_not_taken_as_a_pick() -> None:
    _, completed = await _complete_with_selection((CATALOG.name,), (CATALOG,))
    assert completed.status_code == 400
    assert json.loads(completed.body)["error_description"] == "the requested MCP server is no longer available"


def _fleet_server(index: int) -> MCPServer:
    return _scoped_mcp_server(name=f"tool{index}", auth_type="api_key").model_copy(
        update={"server_id": f"00000000-0000-4000-8000-{index:012d}"}
    )


@pytest.mark.asyncio
async def test_picks_too_many_for_a_session_token_are_refused() -> None:
    picked: Final = tuple(_fleet_server(index) for index in range(80))
    _, completed = await _complete_with_selection(tuple(server.server_id for server in picked), picked)
    assert completed.status_code == 400
    assert json.loads(completed.body)["error_description"] == (
        "too many MCP servers are turned on for one connection, turn some off and try again"
    )


@pytest.mark.asyncio
async def test_a_grant_is_refused_exactly_when_its_refresh_tokens_would_not_fit() -> None:
    fleet: Final = tuple(_fleet_server(index) for index in range(69))
    finishes: Final = tuple(
        [
            await _complete_with_selection(tuple(server.server_id for server in fleet[:count]), fleet[:count])
            for count in (66, 67, 68, 69)
        ]
    )
    assert [completed.status_code for _, completed in finishes] == [303, 303, 400, 400]
    client_id, largest_fit = finishes[1]
    code, _ = _sealed_code_from(largest_fit)
    cache: Final = DualCache()
    redeemed: Final = await _redeem(code, client_id, cache=cache, resource="https://llm.example.com/mcp")
    assert redeemed.status_code == 200
    rotated: Final = await _redeem(
        None,
        client_id,
        cache=cache,
        grant_type="refresh_token",
        refresh_token=json.loads(redeemed.body)["refresh_token"],
        resource="https://llm.example.com/mcp",
    )
    assert rotated.status_code == 200


@pytest.mark.asyncio
async def test_an_already_scoped_flow_ignores_picks() -> None:
    alpha: Final = _scoped_mcp_server(name="alpha", auth_type="api_key")
    client_id, completed = await _complete_with_selection(
        ("catalog-id",), (alpha, CATALOG), scope="litellm:mcp_server:alpha"
    )
    assert completed.status_code == 303
    code, sealed = _sealed_code_from(completed)
    assert sealed["resource_server_id"] == "alpha-id"
    assert await _session_servers(code, client_id) == ("alpha-id",)


@pytest.mark.asyncio
async def test_the_native_client_consent_flow_ignores_picks() -> None:
    client_id: Final = (await _register([LOOPBACK_REDIRECT_URI]))["client_id"]
    consent: Final = await _native_authorize(client_id)
    completed: Final = await _complete_consent(consent, team_id="team-b", selected_server_ids=("catalog-id",))
    assert completed.status_code == 303
    sealed: Final = _sealed_wire_json(_code_from(completed), GATEWAY_AUTH_CODE_PREFIX, "gateway_authorization_code")
    assert "resource_server_ids" not in sealed
    assert "resource_server_id" not in sealed


@pytest.mark.asyncio
async def test_selection_on_an_upstream_step_up_keeps_the_step_up_server() -> None:
    from litellm.proxy.mcp_server.oauth_utils import encode_upstream_scope

    tracker: Final = _scoped_mcp_server(name="tracker")
    client_id, completed = await _complete_with_selection(
        ("catalog-id",), (tracker, CATALOG), scope=encode_upstream_scope(tracker.server_id, "write")
    )
    assert completed.status_code == 303
    code, sealed = _sealed_code_from(completed)
    assert sealed["resource_server_ids"] == ["tracker-id", "catalog-id"]
    assert await _session_servers(code, client_id) == ("tracker-id", "catalog-id")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("resource", "step_up", "selectable", "required"),
    [
        ("https://llm.example.com/mcp/alpha,beta", False, False, "absent"),
        ("https://llm.example.com/mcp/alpha,beta", True, False, "absent"),
        ("https://llm.example.com/mcp", True, "absent", ["tracker-id"]),
        ("https://llm.example.com/mcp", False, "absent", "absent"),
    ],
)
async def test_the_page_is_told_which_switches_it_cannot_change(
    resource: str, step_up: bool, selectable: bool | str, required: list[str] | str
) -> None:
    from unittest.mock import patch

    from litellm.proxy.mcp_server.oauth_utils import encode_upstream_scope

    tracker: Final = _scoped_mcp_server(name="tracker")
    client_id: Final = (await _register([REDIRECT_URI]))["client_id"]
    with patch(_MANAGER_PATCH) as manager:
        manager.get_mcp_server_by_identifier.return_value = None
        manager.get_mcp_server_by_id.return_value = tracker
        authorized: Final = _scoped_authorize(
            client_id, resource, scope=encode_upstream_scope(tracker.server_id, "write") if step_up else None
        )

    async def vendor_credential(user_id: str, server: MCPServer, requested_scopes: tuple[str, ...] = ()) -> str:
        return "present"

    described: Final = await _describe_page(authorized, scoped_server=tracker, vendor=vendor_credential)

    body: Final = json.loads(described.body)
    assert (body["state"], body.get("selectable", "absent")) == ("unscoped", selectable)
    assert body.get("required_server_ids", "absent") == required


@pytest.mark.asyncio
async def test_deny_ignores_the_selection() -> None:
    _, completed = await _complete_with_selection(("deleted-id",), (), decision="deny")
    assert completed.status_code == 303
    assert parse_qs(urlparse(completed.headers["location"]).query)["error"] == ["access_denied"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("resource", "error"),
    [("https://llm.example.com/mcp", None), (None, None), ("https://other.example.com/x", "invalid_target")],
)
async def test_a_picked_code_redeems_only_for_the_resource_it_was_authorized_for(
    resource: str | None, error: str | None
) -> None:
    client_id, completed = await _complete_with_selection(("catalog-id",), (CATALOG,))
    assert completed.status_code == 303
    code, _ = _sealed_code_from(completed)
    redeemed: Final = await _redeem(code, client_id, resource=resource)
    assert (redeemed.status_code, json.loads(redeemed.body).get("error")) == (
        (200, None) if error is None else (400, error)
    )


def test_an_oauth_error_response_is_logged_with_its_code_and_description(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger="LiteLLM")
    response: Final = _oauth_error(400, "invalid_grant", "the refresh token was already used")
    assert response.status_code == 400
    assert json.loads(response.body) == {
        "error": "invalid_grant",
        "error_description": "the refresh token was already used",
    }
    assert "400 invalid_grant: the refresh token was already used" in caplog.text


@pytest.mark.parametrize("outcome", ["first", "unavailable"])
def test_a_replay_error_is_not_built_when_no_replay_happened(
    caplog: pytest.LogCaptureFixture, outcome: ClaimOutcome
) -> None:
    def replayed() -> Response:
        raise AssertionError("the replay body must not be built")

    caplog.set_level(logging.WARNING, logger="LiteLLM")
    refusal: Final = _claim_refusal(outcome, replayed)
    assert (refusal.status_code if refusal is not None else None) == (None if outcome == "first" else 503)
    assert "invalid_grant" not in caplog.text


def _oauth_error_log_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records if "MCP OAuth error response" in record.getMessage()]


@pytest.mark.asyncio
async def test_the_token_endpoint_logs_only_refused_requests(caplog: pytest.LogCaptureFixture) -> None:
    client_id: Final = (await _register([REDIRECT_URI]))["client_id"]
    handle, cookies = _flow_cookie_from(_authorize(client_id, session_user_id="u1"))
    completed: Final = await complete_connect_flow(
        request=_request("/authorize/complete", cookies=cookies, method="POST"),
        flow_handle=handle,
        session_user_id="u1",
        cache=DualCache(),
    )
    code: Final = parse_qs(urlparse(completed.headers["location"]).query)["code"][0]
    cache: Final = DualCache()

    async def token(**overrides: object) -> Response:
        arguments: dict[str, object] = {
            "request": _request("/token", method="POST"),
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": REDIRECT_URI,
            "client_id": client_id,
            "code_verifier": CODE_VERIFIER,
            "refresh_token": None,
            "master_key": MASTER_KEY,
            "reload_user": _reload_user_active,
            "cache": cache,
        }
        return await aggregate_token(**{**arguments, **overrides})

    caplog.set_level(logging.WARNING, logger="LiteLLM")
    issued: Final = await token()
    refresh_token: Final = json.loads(issued.body)["refresh_token"]
    refreshed: Final = await token(grant_type="refresh_token", code=None, refresh_token=refresh_token)
    assert (issued.status_code, refreshed.status_code, _oauth_error_log_lines(caplog)) == (200, 200, [])

    replayed: Final = await token(grant_type="refresh_token", code=None, refresh_token=refresh_token)
    assert replayed.status_code == 400
    assert _oauth_error_log_lines(caplog) == [
        f"MCP OAuth error response: 400 invalid_grant: {json.loads(replayed.body)['error_description']}"
    ]


@pytest.mark.asyncio
async def test_the_register_endpoint_logs_a_rejected_registration(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger="LiteLLM")
    rejected: Final = await _register([])
    assert rejected["error"] == "invalid_redirect_uri"
    assert _oauth_error_log_lines(caplog) == [
        f"MCP OAuth error response: 400 invalid_redirect_uri: {rejected['error_description']}"
    ]


@pytest.mark.asyncio
async def test_a_stamped_assertion_mints_for_its_agent_and_names_it_in_the_response() -> None:
    stamp: Final = AgentStamp(agent_id="invoice-bot", binding_revision="r1")
    minter: Final = _Minter()
    response: Final = await _redeem_assertion_native(
        minter, _Redeemer(ASSERTED.model_copy(update={"agent": stamp})), cache=DualCache()
    )

    assert response.status_code == 200
    assert json.loads(response.body)["agent_id"] == "invoice-bot"
    assert minter.agents == [stamp]


@pytest.mark.asyncio
async def test_an_unstamped_assertion_response_is_unchanged() -> None:
    minter: Final = _Minter()
    response: Final = await _redeem_assertion_native(minter, _Redeemer(), cache=DualCache())

    assert set(json.loads(response.body)) == {
        "access_token",
        "token_type",
        "expires_in",
        "user_id",
        "team_id",
        "user_role",
        "scope",
    }
    assert minter.agents == [None]


@pytest.mark.asyncio
async def test_an_agent_refusal_at_redemption_leaves_the_assertion_unused() -> None:
    cache: Final = DualCache()
    refused: Final = await _redeem_assertion_native(
        _Minter(),
        _Redeemer(SubjectTokenRefusal(error="invalid_grant", description="the assertion could not be redeemed")),
        cache=cache,
    )
    served: Final = await _redeem_assertion_native(_Minter(), _Redeemer(), cache=cache)

    assert (refused.status_code, served.status_code) == (400, 200)


@pytest.mark.asyncio
async def test_gateway_auth_code_rejects_generic_and_reprefixed_ciphertexts() -> None:
    now: Final = int(datetime.now(timezone.utc).timestamp())
    payload: Final = json.dumps(
        {
            "user_id": "u1",
            "client_id": "llm_dcrc_x",
            "redirect_uri": REDIRECT_URI,
            "code_challenge": CODE_CHALLENGE,
            "jti": "forged-jti",
            "iat": now,
            "exp": now + GATEWAY_AUTH_CODE_TTL_SECONDS,
        }
    )
    generic_ciphertext: Final = encrypt_value_helper(payload)
    assert isinstance(generic_ciphertext, str)
    forged_from_generic: Final = f"{GATEWAY_AUTH_CODE_PREFIX}{generic_ciphertext}"
    other_purpose_ciphertext: Final = encrypt_bearer_token(payload, prefix="llm_other_")
    reprefixed: Final = f"{GATEWAY_AUTH_CODE_PREFIX}{other_purpose_ciphertext.removeprefix('llm_other_')}"

    assert _open_sealed(forged_from_generic, GATEWAY_AUTH_CODE_PREFIX, _GatewayAuthCode, _AUTH_CODE_DEBUG_KEY) is None
    assert _open_sealed(reprefixed, GATEWAY_AUTH_CODE_PREFIX, _GatewayAuthCode, _AUTH_CODE_DEBUG_KEY) is None

    for bad_code in (forged_from_generic, reprefixed):
        response: Final = await aggregate_token(
            request=_request("/token", method="POST"),
            grant_type="authorization_code",
            code=bad_code,
            redirect_uri=REDIRECT_URI,
            client_id="llm_dcrc_x",
            code_verifier=CODE_VERIFIER,
            refresh_token=None,
            master_key=MASTER_KEY,
            reload_user=_reload_user_active,
            cache=DualCache(),
        )
        assert response.status_code == 400
        assert json.loads(response.body)["error"] == "invalid_grant"


@pytest.mark.asyncio
@pytest.mark.parametrize("resource", [None, "https://llm.example.com/analytics/mcp", "https://llm.example.com/mcp"])
async def test_scoped_refresh_rejects_missing_vendor_credential_without_burning_the_refresh_token(
    resource: str | None,
) -> None:
    keys, now, _ = _introspection_fixtures()
    client_id: Final = (await _register([REDIRECT_URI]))["client_id"]
    analytics: Final = _scoped_mcp_server(name="analytics")
    servers_by_id: Final = {analytics.server_id: analytics}
    servers_by_name: Final = {analytics.name: analytics}
    minted: Final = mint_session_refresh_token(
        SessionPrincipal(user_id="u1", client_id=client_id, resource_server_ids=(analytics.server_id,)),
        keys,
        now,
    )
    refresh_token: Final = minted.token.get_secret_value()
    cache: Final = DualCache()

    async def refresh(state: str) -> tuple[Response, _VendorCredential]:
        vendor: Final = _VendorCredential(state)
        result: Final = await aggregate_token(
            request=_request("/token", method="POST"),
            grant_type="refresh_token",
            code=None,
            redirect_uri=None,
            client_id=client_id,
            code_verifier=None,
            refresh_token=refresh_token,
            master_key=MASTER_KEY,
            reload_user=_reload_user_active,
            cache=cache,
            resource=resource,
            lookup_vendor_credential=vendor,
            lookup_server_by_id=servers_by_id.get,
            lookup_server_by_identifier=servers_by_name.get,
        )
        return result, vendor

    absent_response, absent_vendor = await refresh("absent")
    assert (absent_response.status_code, json.loads(absent_response.body)) == (
        400,
        {
            "error": "invalid_grant",
            "error_description": "the upstream OAuth credential for this MCP server is missing or expired",
        },
    )
    assert absent_vendor.calls == [("u1", analytics.server_id)]

    unavailable_response, _ = await refresh("unavailable")
    assert (unavailable_response.status_code, json.loads(unavailable_response.body)) == (
        503,
        {
            "error": "temporarily_unavailable",
            "error_description": "the gateway database is unavailable; retry",
        },
    )

    reconnected_response, reconnected_vendor = await refresh("present")
    assert reconnected_response.status_code == 200
    rotated: Final = json.loads(reconnected_response.body)
    assert rotated["refresh_token"] != refresh_token
    assert _opened_principal(rotated).resource_server_ids == (analytics.server_id,)
    assert reconnected_vendor.calls == [("u1", analytics.server_id)]


@pytest.mark.asyncio
async def test_unscoped_refresh_checks_vendor_credential_only_when_resource_targets_a_server() -> None:
    keys, now, _ = _introspection_fixtures()
    client_id: Final = (await _register([REDIRECT_URI]))["client_id"]
    analytics: Final = _scoped_mcp_server(name="analytics")
    servers_by_id: Final = {analytics.server_id: analytics}
    servers_by_name: Final = {analytics.name: analytics}
    minted: Final = mint_session_refresh_token(SessionPrincipal(user_id="u1", client_id=client_id), keys, now)
    refresh_token: Final = minted.token.get_secret_value()
    cache: Final = DualCache()

    targeted_vendor: Final = _VendorCredential("absent")
    targeted: Final = await aggregate_token(
        request=_request("/token", method="POST"),
        grant_type="refresh_token",
        code=None,
        redirect_uri=None,
        client_id=client_id,
        code_verifier=None,
        refresh_token=refresh_token,
        master_key=MASTER_KEY,
        reload_user=_reload_user_active,
        cache=cache,
        resource="https://llm.example.com/analytics/mcp",
        lookup_vendor_credential=targeted_vendor,
        lookup_server_by_id=servers_by_id.get,
        lookup_server_by_identifier=servers_by_name.get,
    )
    assert (targeted.status_code, json.loads(targeted.body)) == (
        400,
        {
            "error": "invalid_grant",
            "error_description": "the upstream OAuth credential for this MCP server is missing or expired",
        },
    )
    assert targeted_vendor.calls == [("u1", analytics.server_id)]

    for unscoped_resource in (None, "https://llm.example.com/mcp"):
        current_minted: Final = mint_session_refresh_token(
            SessionPrincipal(user_id="u1", client_id=client_id), keys, now
        )
        unscoped_vendor: Final = _VendorCredential("absent")
        unscoped: Final = await aggregate_token(
            request=_request("/token", method="POST"),
            grant_type="refresh_token",
            code=None,
            redirect_uri=None,
            client_id=client_id,
            code_verifier=None,
            refresh_token=current_minted.token.get_secret_value(),
            master_key=MASTER_KEY,
            reload_user=_reload_user_active,
            cache=DualCache(),
            resource=unscoped_resource,
            lookup_vendor_credential=unscoped_vendor,
            lookup_server_by_id=servers_by_id.get,
            lookup_server_by_identifier=servers_by_name.get,
        )
        assert unscoped.status_code == 200
        assert unscoped_vendor.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("server", "extra_server_ids"),
    [
        (_scoped_mcp_server(name="open", auth_type="none"), ()),
        (_scoped_mcp_server(name="keyed", auth_type="api_key"), ()),
        (_scoped_mcp_server(name="static", auth_type="bearer_token"), ()),
        (_scoped_mcp_server(name="basic", auth_type="basic"), ()),
        (_scoped_mcp_server(name="m2m", auth_type="oauth2", oauth2_flow="client_credentials"), ()),
        (
            _scoped_mcp_server(
                name="legacy-m2m",
                auth_type="oauth2",
                token_url="https://idp.example.com/token",
                client_id="client-1",
                client_secret="<CLIENT_SECRET>",
            ),
            (),
        ),
        (_scoped_mcp_server(name="delegated", auth_type="oauth2", delegate_auth_to_upstream=True), ()),
        (_scoped_mcp_server(name="oauth-delegate", auth_type="oauth_delegate"), ()),
        (_scoped_mcp_server(name="passthrough", auth_type="true_passthrough"), ()),
        (_scoped_mcp_server(name="byok", auth_type="oauth2", is_byok=True), ()),
        (_scoped_mcp_server(name="analytics", auth_type="oauth2"), ("catalog-id",)),
    ],
    ids=[
        "none",
        "api_key",
        "bearer_token",
        "basic",
        "client_credentials",
        "legacy_m2m_shape",
        "delegate_auth_to_upstream",
        "oauth_delegate",
        "true_passthrough",
        "byok",
        "multi_server_scope",
    ],
)
async def test_refresh_skips_vendor_credential_check_for_non_per_user_oauth_modes(
    server: MCPServer,
    extra_server_ids: tuple[str, ...],
) -> None:
    keys, now, _ = _introspection_fixtures()
    client_id: Final = (await _register([REDIRECT_URI]))["client_id"]
    catalog: Final = _scoped_mcp_server(name="catalog", auth_type="api_key")
    servers_by_id: Final = {server.server_id: server, catalog.server_id: catalog}
    servers_by_name: Final = {server.name: server, catalog.name: catalog}
    minted: Final = mint_session_refresh_token(
        SessionPrincipal(
            user_id="u1",
            client_id=client_id,
            resource_server_ids=(server.server_id, *extra_server_ids),
        ),
        keys,
        now,
    )
    vendor: Final = _VendorCredential("absent")
    response: Final = await aggregate_token(
        request=_request("/token", method="POST"),
        grant_type="refresh_token",
        code=None,
        redirect_uri=None,
        client_id=client_id,
        code_verifier=None,
        refresh_token=minted.token.get_secret_value(),
        master_key=MASTER_KEY,
        reload_user=_reload_user_active,
        cache=DualCache(),
        lookup_vendor_credential=vendor,
        lookup_server_by_id=servers_by_id.get,
        lookup_server_by_identifier=servers_by_name.get,
    )
    assert response.status_code == 200
    assert vendor.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("vendor_state", ["absent", "unavailable"])
async def test_scoped_refresh_rejects_revoked_family_without_reading_vendor_credential(
    vendor_state: VendorCredentialState,
) -> None:
    keys, now, _ = _introspection_fixtures()
    client_id: Final = (await _register([REDIRECT_URI]))["client_id"]
    analytics: Final = _scoped_mcp_server(name="analytics")
    servers_by_id: Final = {analytics.server_id: analytics}
    servers_by_name: Final = {analytics.name: analytics}
    minted: Final = mint_session_refresh_token(
        SessionPrincipal(user_id="u1", client_id=client_id, resource_server_ids=(analytics.server_id,)),
        keys,
        now,
    )
    refresh_token: Final = minted.token.get_secret_value()
    cache: Final = DualCache()

    revoked: Final = await revoke_refresh_token(
        token=refresh_token,
        client_id=client_id,
        master_key=MASTER_KEY,
        cache=cache,
    )
    assert revoked.status_code == 200

    vendor: Final = _VendorCredential(vendor_state)
    response: Final = await aggregate_token(
        request=_request("/token", method="POST"),
        grant_type="refresh_token",
        code=None,
        redirect_uri=None,
        client_id=client_id,
        code_verifier=None,
        refresh_token=refresh_token,
        master_key=MASTER_KEY,
        reload_user=_reload_user_active,
        cache=cache,
        lookup_vendor_credential=vendor,
        lookup_server_by_id=servers_by_id.get,
        lookup_server_by_identifier=servers_by_name.get,
    )
    assert (response.status_code, json.loads(response.body)) == (
        400,
        {
            "error": "invalid_grant",
            "error_description": "the refresh token was revoked",
        },
    )
    assert vendor.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reload_failure", "vendor_state", "expected_status", "expected_error", "expected_description"),
    [
        ("no_active_key", "absent", 400, "invalid_grant", "the user for this grant is no longer active"),
        ("no_active_key", "present", 400, "invalid_grant", "the user for this grant is no longer active"),
        ("no_active_key", "unavailable", 400, "invalid_grant", "the user for this grant is no longer active"),
        (
            "faulted",
            "absent",
            503,
            "temporarily_unavailable",
            "the gateway database reported a fault that is not a transient outage; "
            "retrying will not help until the gateway deployment is repaired",
        ),
        ("unresolvable", "absent", 500, "server_error", "the gateway is not configured to resolve users"),
    ],
)
async def test_scoped_refresh_rejects_inactive_or_unresolvable_user_without_reading_vendor_credential(
    reload_failure: ReloadUserFailure,
    vendor_state: VendorCredentialState,
    expected_status: int,
    expected_error: str,
    expected_description: str,
) -> None:
    keys, now, _ = _introspection_fixtures()
    client_id: Final = (await _register([REDIRECT_URI]))["client_id"]
    analytics: Final = _scoped_mcp_server(name="analytics")
    servers_by_id: Final = {analytics.server_id: analytics}
    servers_by_name: Final = {analytics.name: analytics}
    minted: Final = mint_session_refresh_token(
        SessionPrincipal(user_id="u1", client_id=client_id, resource_server_ids=(analytics.server_id,)),
        keys,
        now,
    )

    async def reload_failing(_user_id: str) -> ReloadUserFailure:
        return reload_failure

    vendor: Final = _VendorCredential(vendor_state)
    response: Final = await aggregate_token(
        request=_request("/token", method="POST"),
        grant_type="refresh_token",
        code=None,
        redirect_uri=None,
        client_id=client_id,
        code_verifier=None,
        refresh_token=minted.token.get_secret_value(),
        master_key=MASTER_KEY,
        reload_user=reload_failing,
        cache=DualCache(),
        lookup_vendor_credential=vendor,
        lookup_server_by_id=servers_by_id.get,
        lookup_server_by_identifier=servers_by_name.get,
    )
    assert (response.status_code, json.loads(response.body)) == (
        expected_status,
        {
            "error": expected_error,
            "error_description": expected_description,
        },
    )
    assert vendor.calls == []
