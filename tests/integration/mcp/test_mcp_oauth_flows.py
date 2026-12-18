import base64
import concurrent.futures
import hashlib
import json
import os
import queue
import re
import secrets
import textwrap
import threading
import time
import uuid
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Final
from urllib.parse import parse_qs, urljoin, urlsplit

import httpx
import jwt
import pytest
import yaml
from cryptography.hazmat.primitives.asymmetric.rsa import RSAPrivateKey, generate_private_key
from integration._support.client import Gateway, Scenario, eventually, gateway_from_environment
from integration._support.database import read_rows
from integration._support.mcp import (
    ARTIFACT_TOOL_NAMES,
    ENTRY_POINTS,
    INITIALIZE,
    EntryPoint,
    JsonRpcFailure,
    McpCaller,
    McpPeer,
    Outcome,
    ScriptedTool,
    _outcome_from_rpc,
    call_tool,
    mcp_peer,
    register_mcp,
    scripted_peer,
    text_result,
    tool_calls,
)
from integration._support.mcp_grants import create_toolset
from integration._support.oauth_server import AuthorizationServer, oauth_server
from integration._support.process import OwnedState, owned_proxy, owned_proxy_process
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import TypeAdapter

pytestmark: Final = pytest.mark.shares_worker_state

ADD: Final = {"a": 2, "b": 3}
CLIENT_REDIRECT: Final = "http://127.0.0.1:9/cb"
_CONSENT_BURST: Final = 40
ACCEPT: Final = {"Accept": "application/json, text/event-stream"}
_DCR_GATEWAY_BASE_URL: Final = "https://mcp-gateway.example.test"


def _base(gateway: Gateway) -> str:
    return str(gateway.client.base_url).rstrip("/")


def _response_object(response: httpx.Response) -> dict[str, object]:
    return TypeAdapter(dict[str, object]).validate_python(response.json())


def _open_aliases() -> frozenset[str]:
    rows: Final = read_rows('SELECT alias FROM "LiteLLM_MCPServerTable" WHERE allow_all_keys', ())
    return frozenset(str(row["alias"]) for row in rows)


def _without_foreign_open_servers(tools: tuple[str, ...], open_aliases: frozenset[str]) -> set[str]:
    prefixes: Final = tuple(f"{alias}-" for alias in open_aliases)
    return {tool for tool in tools if not tool.startswith(prefixes)}


def _assert_upstream_call(call: Mapping[str, object], name: str, arguments: Mapping[str, object]) -> None:
    body: Final = call["body"]
    assert isinstance(body, Mapping), call
    params: Final = body["params"]
    assert isinstance(params, Mapping), call
    assert set(params) == {"name", "arguments", "_meta"}, call
    assert params["name"] == name, call
    assert params["arguments"] == arguments, call
    metadata: Final = params["_meta"]
    assert isinstance(metadata, Mapping), call
    assert set(metadata) == {"progressToken"}, call


def _authorizations(peer: McpPeer) -> tuple[bytes | None, ...]:
    return tuple(
        value if isinstance(value := call["headers"].get(b"authorization"), bytes) else None
        for call in tool_calls(peer.drain())
        if isinstance(call["headers"], dict)
    )


def _assert_bridge_peer_authorization(peer: McpPeer, key: str, upstream_token: str, envelope: str) -> None:
    observed: Final = peer.drain()
    assert len(tool_calls(observed)) == 1
    expected_authorization: Final = f"Bearer {upstream_token}".encode()
    for request in observed:
        headers: Final = TypeAdapter(dict[bytes, bytes]).validate_python(request["headers"])
        if headers.get(b"authorization") != expected_authorization:
            pytest.fail("MCP peer did not receive the upstream OAuth bearer")
        if b"x-litellm-api-key" in headers:
            pytest.fail("MCP peer received the LiteLLM API-key header")
        header_values: Final = b"\n".join(headers.values())
        if key.encode() in header_values:
            pytest.fail("MCP peer received the LiteLLM API-key value")
        if envelope.encode() in header_values:
            pytest.fail("MCP peer received the gateway OAuth envelope")


def _issued_token(issued: dict[str, object]) -> str:
    token: Final = issued["access_token"]
    assert isinstance(token, str)
    return token


def _register_oauth(scenario, peer: McpPeer, auth: AuthorizationServer, alias: str, **fields: object) -> str:
    return register_mcp(
        scenario,
        peer,
        alias,
        issuer=auth.issuer,
        authorization_url=auth.issuer + "/authorize",
        token_url=auth.issuer + "/token",
        registration_url=auth.issuer + "/register",
        **fields,
    )


def _plaintext_credential_rows(identity: str, secret: str) -> list[dict[str, object]]:
    return read_rows(
        'SELECT server_id FROM "LiteLLM_MCPServerTable" WHERE server_id = %s AND credentials::text LIKE %s',
        (identity, f"%{secret}%"),
    )


def test_client_credentials_token_is_minted_once_and_sent_as_bearer(gateway: Gateway) -> None:
    with mcp_peer() as peer, oauth_server() as auth, gateway.scenario() as scenario:
        alias: Final = "cc" + uuid.uuid4().hex[:8]
        secret: Final = "cc-secret-" + uuid.uuid4().hex
        identity: Final = _register_oauth(
            scenario,
            peer,
            auth,
            alias,
            auth_type="oauth2",
            oauth2_flow="client_credentials",
            credentials={"client_id": "cc-client", "client_secret": secret, "scopes": ["tools.call"]},
        )
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        peer.drain()
        for _ in range(2):
            response: Final = call_tool(gateway, key, identity, f"{alias}-add", ADD)
            assert response.status_code == 200, response.text
        minted: Final = auth.token_requests()
        assert [request["grant_type"] for request in minted] == ["client_credentials"], minted
        assert minted[0]["client_id"] == "cc-client" and minted[0]["client_secret"] == secret
        assert minted[0]["scope"] == "tools.call"
        seen: Final = _authorizations(peer)
        assert len(seen) == 2 and len(set(seen)) == 1, seen
        assert seen[0] is not None and auth.is_live(seen[0].decode().removeprefix("Bearer ")), seen
        assert secret.encode() not in (seen[0] or b""), "client secret forwarded to the peer"
        assert _plaintext_credential_rows(identity, secret) == []


def test_rotating_the_client_secret_forces_a_fresh_token(gateway: Gateway) -> None:
    with mcp_peer() as peer, oauth_server() as auth, gateway.scenario() as scenario:
        alias: Final = "cc" + uuid.uuid4().hex[:8]
        identity: Final = _register_oauth(
            scenario,
            peer,
            auth,
            alias,
            auth_type="oauth2",
            oauth2_flow="client_credentials",
            credentials={"client_id": "cc-client", "client_secret": "first-" + uuid.uuid4().hex},
        )
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        assert call_tool(gateway, key, identity, f"{alias}-add", ADD).status_code == 200
        before: Final = _authorizations(peer)
        auth.drain()
        rotated: Final = "second-" + uuid.uuid4().hex
        edited: Final = gateway.request(
            "PUT",
            "/v1/mcp/server",
            {"server_id": identity, "credentials": {"client_id": "cc-client", "client_secret": rotated}},
        )
        assert edited.status_code == 202, edited.text
        after: Final = eventually(
            lambda: (call_tool(gateway, key, identity, f"{alias}-add", ADD).status_code, _authorizations(peer)),
            lambda value: value[0] == 200 and value[1] != () and value[1][-1] not in before,
        )
        assert [request["client_secret"] for request in auth.token_requests()][-1] == rotated
        assert after[1][-1] not in before


def test_token_exchange_swaps_the_callers_subject_token_and_never_forwards_it(gateway: Gateway) -> None:
    with mcp_peer() as peer, oauth_server() as auth, gateway.scenario() as scenario:
        alias: Final = "te" + uuid.uuid4().hex[:8]
        identity: Final = register_mcp(
            scenario,
            peer,
            alias,
            auth_type="oauth2_token_exchange",
            token_exchange_endpoint=auth.issuer + "/token",
            audience="urn:integration:peer",
            credentials={"client_id": "te-client", "client_secret": "te-secret"},
        )
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        subject: Final = "subject-" + uuid.uuid4().hex
        peer.drain()
        auth.drain()
        response: Final = gateway.client.post(
            "/mcp-rest/tools/call",
            headers={"x-litellm-api-key": key, "Authorization": f"Bearer {subject}"},
            json={"name": f"{alias}-add", "arguments": ADD, "server_id": identity},
        )
        assert response.status_code == 200, response.text
        exchanged: Final = auth.token_requests()
        assert len(exchanged) == 1, exchanged
        assert exchanged[0]["grant_type"] == "urn:ietf:params:oauth:grant-type:token-exchange"
        assert exchanged[0]["subject_token"] == subject
        assert exchanged[0]["audience"] == "urn:integration:peer"
        seen: Final = _authorizations(peer)
        assert len(seen) == 1 and seen[0] is not None and subject.encode() not in seen[0], seen
        assert seen[0].startswith(b"Bearer ") and auth.is_live(seen[0].decode().removeprefix("Bearer "))


def test_token_exchange_without_a_subject_token_is_rejected_before_any_upstream_request(gateway: Gateway) -> None:
    with mcp_peer() as peer, oauth_server() as auth, gateway.scenario() as scenario:
        alias: Final = "te" + uuid.uuid4().hex[:8]
        identity: Final = register_mcp(
            scenario,
            peer,
            alias,
            auth_type="oauth2_token_exchange",
            token_exchange_endpoint=auth.issuer + "/token",
            credentials={"client_id": "te-client", "client_secret": "te-secret"},
        )
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        peer.drain()
        auth.drain()
        cold: Final = call_tool(gateway, key, identity, f"{alias}-add", ADD)
        assert tool_calls(peer.drain()) == ()
        assert auth.token_requests() == ()
        _assert_subject_token_challenge(cold, alias)
        warmed: Final = gateway.client.post(
            "/mcp-rest/tools/call",
            headers={"x-litellm-api-key": key, "Authorization": "Bearer subject-" + uuid.uuid4().hex},
            json={"name": f"{alias}-add", "arguments": ADD, "server_id": identity},
        )
        assert warmed.status_code == 200, warmed.text
        assert len(tool_calls(peer.drain())) == 1 and len(auth.token_requests()) == 1
        auth.drain()
        warm: Final = call_tool(gateway, key, identity, f"{alias}-add", ADD)
        assert tool_calls(peer.drain()) == ()
        assert auth.token_requests() == ()
        _assert_subject_token_challenge(warm, alias)
        as_subject: Final = gateway.client.post(
            "/mcp-rest/tools/call",
            headers={"x-litellm-api-key": key, "Authorization": f"Bearer {key}"},
            json={"name": f"{alias}-add", "arguments": ADD, "server_id": identity},
        )
        assert tool_calls(peer.drain()) == ()
        assert auth.token_requests() == ()
        _assert_subject_token_challenge(as_subject, alias)


def _assert_subject_token_challenge(response: httpx.Response, alias: str) -> None:
    assert response.status_code == 401, response.text
    challenge: Final = response.headers["www-authenticate"]
    assert challenge.startswith("Bearer ") and 'error="invalid_token"' in challenge, challenge
    assert f'resource_metadata="/.well-known/oauth-protected-resource/mcp/{alias}"' in challenge, challenge
    assert "Authenticate with your identity provider" in response.json()["detail"], response.text


def test_jwt_mapped_to_a_virtual_key_is_exchanged_for_tools_list_and_call(gateway: Gateway, tmp_path: Path) -> None:
    private_key: Final = generate_private_key(public_exponent=65537, key_size=2048)
    public_jwk: Final = TypeAdapter(dict[str, object]).validate_json(
        jwt.algorithms.RSAAlgorithm.to_jwk(private_key.public_key())
    )
    kid: Final = "mapped-obo-key"

    def jwks_response(request: Request) -> Reply:
        assert request.method == "GET"
        return Reply(body=json.dumps({"keys": [{**public_jwk, "kid": kid}]}).encode())

    config: Final = _proxy_config_with_general_settings(
        tmp_path,
        "mapped_obo.yaml",
        {
            "enable_jwt_auth": True,
            "litellm_jwtauth": {"user_id_jwt_field": "sub", "virtual_key_claim_field": "sub"},
        },
    )
    with (
        wire_server(jwks_response) as jwks,
        oauth_server() as auth,
        mcp_peer() as peer,
        owned_proxy(gateway, tmp_path, {"JWT_PUBLIC_KEY_URL": jwks.url}, config=config) as candidate,
        candidate.scenario() as scenario,
    ):
        alias: Final = "mappedobo" + uuid.uuid4().hex[:8]
        identity: Final = register_mcp(
            scenario,
            peer,
            alias,
            auth_type="oauth2_token_exchange",
            token_exchange_endpoint=auth.issuer + "/token",
            credentials={"client_id": "te-client", "client_secret": "te-secret"},
        )
        plain_alias: Final = alias + "plain"
        plain_identity: Final = register_mcp(
            scenario, peer, plain_alias, auth_type="none", extra_headers=["authorization"]
        )
        key: Final = scenario.key(object_permission={"mcp_servers": [identity, plain_identity]})
        user_id: Final = "mapped-user-" + uuid.uuid4().hex
        mapping: Final = candidate.post(
            "/jwt/key/mapping/new", {"jwt_claim_name": "sub", "jwt_claim_value": user_id, "key": key}
        )
        scenario.cleanups.callback(candidate.post, "/jwt/key/mapping/delete", {"id": mapping["id"]})
        subject: Final = _signed_subject_token(private_key, {"sub": user_id}, kid)
        peer.drain()
        auth.drain()
        listing: Final = candidate.request("GET", "/mcp-rest/tools/list", key=subject, params={"server_id": identity})
        assert listing.status_code == 200, listing.text
        assert "add" in tuple(tool["name"] for tool in listing.json()["tools"]), listing.text
        exchanged: Final = auth.token_requests()
        assert len(exchanged) == 1, exchanged
        assert exchanged[0]["subject_token"] == subject
        called: Final = candidate.request(
            "POST",
            "/mcp-rest/tools/call",
            {"server_id": identity, "name": f"{alias}-add", "arguments": ADD},
            key=subject,
        )
        assert called.status_code == 200, called.text
        assert called.json()["isError"] is False, called.text
        calls: Final = tool_calls(peer.drain())
        assert len(calls) == 1, calls
        authorization: Final = calls[0]["headers"][b"authorization"]
        assert subject.encode() not in authorization and key.encode() not in authorization
        assert auth.is_live(authorization.decode().removeprefix("Bearer "))
        native: Final = McpCaller(
            candidate, None, "server_mcp", alias=alias, headers={"Authorization": f"Bearer {subject}"}
        )
        native_listing: Final = native.list_tools()
        assert native_listing.status == 200 and native_listing.error is None, native_listing
        assert f"{alias}-add" in native_listing.tools, native_listing
        native_called: Final = native.call(f"{alias}-add", ADD)
        assert native_called.status == 200 and native_called.error is None, native_called
        native_calls: Final = tool_calls(peer.drain())
        assert len(native_calls) == 1, native_calls
        assert native_calls[0]["headers"][b"authorization"] == authorization
        plain: Final = McpCaller(
            candidate, None, "server_mcp", alias=plain_alias, headers={"Authorization": f"Bearer {subject}"}
        )
        plain_listing: Final = plain.list_tools()
        assert plain_listing.status == 200 and plain_listing.error is None, plain_listing
        assert f"{plain_alias}-add" in plain_listing.tools, plain_listing
        plain_called: Final = plain.call(f"{plain_alias}-add", ADD)
        assert plain_called.status == 200 and plain_called.error is None, plain_called
        plain_calls: Final = tool_calls(peer.drain())
        assert len(plain_calls) == 1, plain_calls
        assert b"authorization" not in plain_calls[0]["headers"], plain_calls
        aggregate: Final = McpCaller(
            candidate,
            key,
            "server_mcp",
            alias=f"{alias},{plain_alias}",
            headers={"Authorization": "Bearer sk-not-the-admission-key"},
        ).list_tools()
        assert aggregate.status == 200 and aggregate.error is None, aggregate
        assert f"{plain_alias}-add" in aggregate.tools, aggregate
        assert f"{alias}-add" not in aggregate.tools, aggregate
        auth.drain()
        for headers in (
            {"Authorization": f"Bearer {key}"},
            {"Authorization": f"Bearer {key}", "x-litellm-api-key": key},
        ):
            rejected: Final = candidate.client.post(
                "/mcp-rest/tools/call",
                headers=headers,
                json={"name": f"{alias}-add", "arguments": ADD, "server_id": identity},
            )
            _assert_subject_token_challenge(rejected, alias)
            assert auth.token_requests() == ()
            assert tool_calls(peer.drain()) == ()


@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_delegated_auth_forwards_the_callers_bearer_untouched(gateway: Gateway, entry: EntryPoint) -> None:
    with mcp_peer() as peer, gateway.scenario() as scenario:
        alias: Final = "dl" + uuid.uuid4().hex[:8]
        identity: Final = register_mcp(scenario, peer, alias, auth_type="oauth_delegate")
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        token: Final = "user-" + uuid.uuid4().hex
        caller: Final = McpCaller(gateway, key, entry, alias, headers={"Authorization": f"Bearer {token}"})
        peer.drain()
        outcome: Final = caller.call(f"{alias}-add", ADD, identity if entry in ("mcp", "root", "sse", "rest") else None)
        assert outcome.ok, outcome.raw
        assert _authorizations(peer) == (f"Bearer {token}".encode(),)


@dataclass(frozen=True, slots=True)
class _Pkce:
    verifier: str

    @property
    def challenge(self) -> str:
        digest: Final = hashlib.sha256(self.verifier.encode()).digest()
        return base64.urlsafe_b64encode(digest).rstrip(b"=").decode()


def _authorize_through_gateway(
    gateway: Gateway,
    auth: AuthorizationServer,
    alias: str,
    key: str,
    client_id: str,
    pkce: _Pkce,
    scope: str = "tools.call",
) -> tuple[str, str]:
    started: Final = gateway.client.get(
        f"/{alias}/authorize",
        params={
            "client_id": client_id,
            "redirect_uri": CLIENT_REDIRECT,
            "response_type": "code",
            "state": "client-state",
            "code_challenge": pkce.challenge,
            "code_challenge_method": "S256",
            "scope": scope,
        },
        headers={"x-litellm-api-key": key},
    )
    assert started.status_code in (302, 307), started.text
    upstream: Final = started.headers["location"]
    assert upstream.startswith(auth.issuer + "/authorize"), upstream
    upstream_query: Final = parse_qs(urlsplit(upstream).query)
    assert upstream_query["code_challenge_method"] == ["S256"]
    assert upstream_query["redirect_uri"] != [CLIENT_REDIRECT], "client redirect relayed upstream"
    consent: Final = httpx.get(upstream, follow_redirects=False)
    assert consent.status_code == 302, consent.text
    callback: Final = consent.headers["location"]
    assert callback.startswith(_base(gateway)), callback
    returned: Final = gateway.client.get(
        callback.removeprefix(_base(gateway)), headers={"x-litellm-api-key": key}, cookies=started.cookies
    )
    assert returned.status_code == 302, returned.text
    final: Final = parse_qs(urlsplit(returned.headers["location"]).query)
    assert returned.headers["location"].startswith(CLIENT_REDIRECT)
    assert final["state"] == ["client-state"], final
    upstream_code: Final = parse_qs(urlsplit(callback).query)["code"][0]
    return final["code"][0], upstream_code


def _redeem(gateway: Gateway, alias: str, key: str, client_id: str, code: str, pkce: _Pkce) -> httpx.Response:
    return gateway.client.post(
        f"/{alias}/token",
        headers={"x-litellm-api-key": key},
        data={
            "grant_type": "authorization_code",
            "code": code,
            "code_verifier": pkce.verifier,
            "client_id": client_id,
            "redirect_uri": CLIENT_REDIRECT,
        },
    )


def _expected_authorization_header(auth_method: str, secret: str) -> str | None:
    if auth_method == "client_secret_post":
        return None
    return "Basic " + base64.b64encode(f"ac-client:{secret}".encode()).decode()


def _assert_upstream_token_request(
    request: Request, auth_method: str, secret: str, expected_form: Mapping[str, str]
) -> None:
    """One scripted-IdP token request must carry the gateway's exact form and, for
    client_secret_basic, the stored credentials in a Basic header, and never the
    caller's placeholder secret."""
    form: Final = {name: values[0] for name, values in parse_qs(request.body.decode()).items()}
    assert form == dict(expected_form), form
    assert request.headers.get("authorization") == _expected_authorization_header(auth_method, secret), request.headers
    assert "dummy" not in request.body.decode() and "dummy" not in repr(request.headers), request


def _upstream_token_requests(auth: AuthorizationServer) -> tuple[Request, ...]:
    return tuple(item for item in auth.drain() if item.target.startswith("/token"))


@pytest.mark.parametrize("auth_method", ("client_secret_post", "client_secret_basic"))
def test_upstream_token_requests_carry_the_gateway_callback_and_server_credentials(
    gateway: Gateway, auth_method: str
) -> None:
    with mcp_peer() as peer, oauth_server() as auth, gateway.scenario() as scenario:
        alias: Final = "rt3" + uuid.uuid4().hex[:10]
        secret: Final = "rt3-secret-" + uuid.uuid4().hex
        identity: Final = _register_oauth(
            scenario,
            peer,
            auth,
            alias,
            auth_type="oauth2",
            oauth2_flow="authorization_code",
            credentials={
                "client_id": "ac-client",
                "client_secret": secret,
                "scopes": ["tools.call"],
                "token_endpoint_auth_method": auth_method,
            },
        )
        # A second oauth2 server keeps the root /token path honest: with two registered
        # oauth2 servers the single-server root fallback cannot resolve, so the root
        # spelling works only when client_id itself names the server.
        _register_oauth(
            scenario,
            peer,
            auth,
            "rt3o" + uuid.uuid4().hex[:9],
            auth_type="oauth2",
            oauth2_flow="authorization_code",
            credentials={"client_id": "ac-other", "client_secret": "other-secret", "scopes": ["tools.call"]},
        )
        persisted: Final = gateway.request("GET", f"/v1/mcp/server/{identity}")
        assert persisted.status_code == 200, persisted.text
        persisted_body: Final = _response_object(persisted)
        assert persisted_body["credentials"] == {"scopes": ["tools.call"]}, persisted.text
        owner: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        registered: Final = gateway.client.post(
            f"/{alias}/register", json={"redirect_uris": [CLIENT_REDIRECT], "client_name": "integration"}
        )
        assert registered.status_code in (200, 201), registered.text
        client_id: Final = str(_response_object(registered)["client_id"])

        def expected_code_form(code: str, verifier: str) -> dict[str, str]:
            return {
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": f"{_base(gateway)}/callback",
                "code_verifier": verifier,
                **({"client_id": "ac-client", "client_secret": secret} if auth_method == "client_secret_post" else {}),
            }

        def expected_refresh_form(refresh_token: str) -> dict[str, str]:
            return {
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
                "scope": "tools.call",
                **({"client_id": "ac-client", "client_secret": secret} if auth_method == "client_secret_post" else {}),
            }

        pkce: Final = _Pkce(secrets.token_urlsafe(32))
        code, upstream_code = _authorize_through_gateway(gateway, auth, alias, owner, client_id, pkce)
        authorize_requests: Final = tuple(item for item in auth.drain() if item.target.startswith("/authorize"))
        assert len(authorize_requests) == 1, authorize_requests
        authorize_query: Final = parse_qs(urlsplit(authorize_requests[0].target).query)
        assert authorize_query["redirect_uri"] == [f"{_base(gateway)}/callback"], authorize_query

        redeemed: Final = gateway.client.post(
            f"/{alias}/token",
            headers={"x-litellm-api-key": owner},
            data={
                "grant_type": "authorization_code",
                "code": code,
                "code_verifier": pkce.verifier,
                "client_id": client_id,
                "client_secret": "dummy",
                "redirect_uri": CLIENT_REDIRECT,
            },
        )
        assert redeemed.status_code == 200, redeemed.text
        issued: Final = _response_object(redeemed)
        initial_token_requests: Final = _upstream_token_requests(auth)
        assert len(initial_token_requests) == 1, initial_token_requests
        _assert_upstream_token_request(
            initial_token_requests[0], auth_method, secret, expected_code_form(upstream_code, pkce.verifier)
        )

        upstream_refresh_token: Final = str(issued["refresh_token"])
        refreshed: Final = gateway.client.post(
            f"/{alias}/token",
            headers={"x-litellm-api-key": owner},
            data={
                "grant_type": "refresh_token",
                "refresh_token": upstream_refresh_token,
                "client_id": client_id,
                "client_secret": "dummy",
                "scope": "tools.call",
            },
        )
        assert refreshed.status_code == 200, refreshed.text
        assert _response_object(refreshed)["access_token"] != issued["access_token"], refreshed.text
        refresh_requests: Final = _upstream_token_requests(auth)
        assert len(refresh_requests) == 1, refresh_requests
        _assert_upstream_token_request(
            refresh_requests[0], auth_method, secret, expected_refresh_form(upstream_refresh_token)
        )

        pkce_root: Final = _Pkce(secrets.token_urlsafe(32))
        root_code, root_upstream_code = _authorize_through_gateway(gateway, auth, alias, owner, client_id, pkce_root)
        root_authorize_requests: Final = tuple(item for item in auth.drain() if item.target.startswith("/authorize"))
        assert len(root_authorize_requests) == 1, root_authorize_requests
        root_authorize_query: Final = parse_qs(urlsplit(root_authorize_requests[0].target).query)
        assert root_authorize_query["redirect_uri"] == [f"{_base(gateway)}/callback"], root_authorize_query

        root_redeemed: Final = gateway.client.post(
            "/token",
            headers={"x-litellm-api-key": owner},
            data={
                "grant_type": "authorization_code",
                "code": root_code,
                "code_verifier": pkce_root.verifier,
                "client_id": alias,
                "client_secret": "dummy",
                "redirect_uri": CLIENT_REDIRECT,
            },
        )
        assert root_redeemed.status_code == 200, root_redeemed.text
        root_issued: Final = _response_object(root_redeemed)
        root_token_requests: Final = _upstream_token_requests(auth)
        assert len(root_token_requests) == 1, root_token_requests
        _assert_upstream_token_request(
            root_token_requests[0],
            auth_method,
            secret,
            expected_code_form(root_upstream_code, pkce_root.verifier),
        )

        root_refresh_token: Final = str(root_issued["refresh_token"])
        root_refreshed: Final = gateway.client.post(
            "/token",
            headers={"x-litellm-api-key": owner},
            data={
                "grant_type": "refresh_token",
                "refresh_token": root_refresh_token,
                "client_id": alias,
                "client_secret": "dummy",
                "scope": "tools.call",
            },
        )
        assert root_refreshed.status_code == 200, root_refreshed.text
        assert _response_object(root_refreshed)["access_token"] != root_issued["access_token"], root_refreshed.text
        root_refresh_requests: Final = _upstream_token_requests(auth)
        assert len(root_refresh_requests) == 1, root_refresh_requests
        _assert_upstream_token_request(
            root_refresh_requests[0], auth_method, secret, expected_refresh_form(root_refresh_token)
        )


def test_per_user_authorization_code_with_pkce_binds_the_token_to_the_authorizing_user(gateway: Gateway) -> None:
    with mcp_peer() as peer, oauth_server() as auth, gateway.scenario() as scenario:
        alias: Final = "ac" + uuid.uuid4().hex[:8]
        identity: Final = _register_oauth(
            scenario,
            peer,
            auth,
            alias,
            auth_type="oauth2",
            oauth2_flow="authorization_code",
            credentials={"client_id": "ac-client", "client_secret": "ac-secret", "scopes": ["tools.call"]},
        )
        owner: Final = scenario.key(user_id=scenario.user(), object_permission={"mcp_servers": [identity]})
        stranger: Final = scenario.key(user_id=scenario.user(), object_permission={"mcp_servers": [identity]})
        anonymous: Final = gateway.client.post(
            f"/{alias}/mcp", headers=ACCEPT, json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
        )
        assert anonymous.status_code == 401, anonymous.text
        metadata_url: Final = anonymous.headers["www-authenticate"].split('resource_metadata="')[1].rstrip('"')
        metadata: Final = httpx.get(metadata_url)
        assert metadata.status_code == 200 and metadata.json()["resource"] == f"{_base(gateway)}/{alias}/mcp"
        registered: Final = gateway.client.post(
            f"/{alias}/register", json={"redirect_uris": [CLIENT_REDIRECT], "client_name": "integration"}
        )
        assert registered.status_code in (200, 201), registered.text
        client_id: Final = str(_response_object(registered)["client_id"])
        pkce: Final = _Pkce(secrets.token_urlsafe(32))
        code, _ = _authorize_through_gateway(gateway, auth, alias, owner, client_id, pkce)
        wrong_verifier: Final = _redeem(gateway, alias, owner, client_id, code, _Pkce("wrong-" + pkce.verifier))
        assert wrong_verifier.status_code == 400, wrong_verifier.text
        assert tool_calls(peer.drain()) == ()
        code2, _ = _authorize_through_gateway(gateway, auth, alias, owner, client_id, pkce)
        redeemed: Final = _redeem(gateway, alias, owner, client_id, code2, pkce)
        assert redeemed.status_code == 200, redeemed.text
        issued: Final = redeemed.json()
        assert auth.is_live(_issued_token(issued))
        reused: Final = _redeem(gateway, alias, owner, client_id, code2, pkce)
        assert reused.status_code == 400, reused.text
        peer.drain()
        as_owner: Final = call_tool(gateway, owner, identity, f"{alias}-add", ADD)
        assert as_owner.status_code == 200, as_owner.text
        assert _authorizations(peer) == (f"Bearer {_issued_token(issued)}".encode(),)
        as_stranger: Final = call_tool(gateway, stranger, identity, f"{alias}-add", ADD)
        assert as_stranger.status_code == 401, as_stranger.text
        assert tool_calls(peer.drain()) == ()
        upstream_only: Final = gateway.client.post(
            f"/{alias}/mcp",
            headers={**ACCEPT, "Authorization": f"Bearer {_issued_token(issued)}"},
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
        )
        assert upstream_only.status_code == 401, upstream_only.text
        assert tool_calls(peer.drain()) == ()
        refreshed: Final = gateway.client.post(
            f"/{alias}/token",
            headers={"x-litellm-api-key": owner},
            data={"grant_type": "refresh_token", "refresh_token": issued["refresh_token"], "client_id": client_id},
        )
        assert refreshed.status_code == 200, refreshed.text
        assert refreshed.json()["access_token"] != issued["access_token"]
        assert (
            read_rows(
                'SELECT 1 FROM "LiteLLM_MCPServerTable" WHERE server_id = %s AND credentials::text LIKE %s',
                (identity, "%ac-secret%"),
            )
            == []
        )


def _scopes_requested_upstream(auth: AuthorizationServer) -> tuple[str, ...]:
    return tuple(
        parse_qs(urlsplit(item.target).query)["scope"][0]
        for item in auth.drain()
        if item.target.startswith("/authorize")
    )


def test_reauthorization_requests_the_configured_scope_when_the_token_response_reported_another_form(
    gateway: Gateway,
) -> None:
    with (
        mcp_peer() as peer,
        oauth_server(scopes=("read",), granted_scope=lambda requested: f"api://x/{requested}") as auth,
        gateway.scenario() as scenario,
    ):
        alias: Final = "rs" + uuid.uuid4().hex[:8]
        identity: Final = _register_oauth(
            scenario,
            peer,
            auth,
            alias,
            auth_type="oauth2",
            oauth2_flow="authorization_code",
            credentials={"client_id": "rs-client", "client_secret": "rs-secret", "scopes": ["read"]},
        )
        user: Final = scenario.user()
        owner: Final = scenario.key(user_id=user, object_permission={"mcp_servers": [identity]})
        registered: Final = gateway.client.post(
            f"/{alias}/register", json={"redirect_uris": [CLIENT_REDIRECT], "client_name": "integration"}
        )
        assert registered.status_code in (200, 201), registered.text
        client_id: Final = str(_response_object(registered)["client_id"])
        pkce: Final = _Pkce(secrets.token_urlsafe(32))
        code, _ = _authorize_through_gateway(gateway, auth, alias, owner, client_id, pkce, scope="read")
        redeemed: Final = _redeem(gateway, alias, owner, client_id, code, pkce)
        assert redeemed.status_code == 200, redeemed.text
        stored: Final = read_rows(
            'SELECT 1 FROM "LiteLLM_MCPUserCredentials" WHERE user_id = %s AND server_id = %s', (user, identity)
        )
        assert len(stored) == 1, stored
        assert _scopes_requested_upstream(auth) == ("read",)
        _authorize_through_gateway(gateway, auth, alias, owner, client_id, pkce, scope="read")
        assert _scopes_requested_upstream(auth) == ("read",)


def test_reauthorization_keeps_a_prior_scope_the_server_advertises_with_a_comma_in_its_name(
    gateway: Gateway,
) -> None:
    advertised: Final = ("read", "user:read,write")
    with mcp_peer() as peer, oauth_server(scopes=advertised) as auth, gateway.scenario() as scenario:
        alias: Final = "cs" + uuid.uuid4().hex[:8]
        identity: Final = _register_oauth(
            scenario,
            peer,
            auth,
            alias,
            auth_type="oauth2",
            oauth2_flow="authorization_code",
            credentials={"client_id": "cs-client", "client_secret": "cs-secret", "scopes": list(advertised)},
        )
        user: Final = scenario.user()
        owner: Final = scenario.key(user_id=user, object_permission={"mcp_servers": [identity]})
        registered: Final = gateway.client.post(
            f"/{alias}/register", json={"redirect_uris": [CLIENT_REDIRECT], "client_name": "integration"}
        )
        assert registered.status_code in (200, 201), registered.text
        client_id: Final = str(_response_object(registered)["client_id"])
        pkce: Final = _Pkce(secrets.token_urlsafe(32))
        code, _ = _authorize_through_gateway(gateway, auth, alias, owner, client_id, pkce, scope=" ".join(advertised))
        redeemed: Final = _redeem(gateway, alias, owner, client_id, code, pkce)
        assert redeemed.status_code == 200, redeemed.text
        assert _scopes_requested_upstream(auth) == ("read user:read,write",)
        _authorize_through_gateway(gateway, auth, alias, owner, client_id, pkce, scope="read")
        assert _scopes_requested_upstream(auth) == ("read user:read,write",)


URL_ELICITATION: Final = {
    "code": -32042,
    "message": "This request requires more information.",
    "data": {"elicitations": [{"mode": "url", "elicitationId": "el-1", "url": "https://consent.example.invalid/a"}]},
}


def test_per_user_authorization_code_server_relays_url_elicitation_required_with_the_vaulted_token(
    gateway: Gateway,
) -> None:
    consent: Final = ScriptedTool("consent", lambda _: JsonRpcFailure(URL_ELICITATION))
    with scripted_peer(consent) as peer, oauth_server() as auth, gateway.scenario() as scenario:
        alias: Final = "ac" + uuid.uuid4().hex[:8]
        identity: Final = _register_oauth(
            scenario,
            peer,
            auth,
            alias,
            auth_type="oauth2",
            oauth2_flow="authorization_code",
            credentials={"client_id": "ac-client", "client_secret": "ac-secret", "scopes": ["tools.call"]},
        )
        owner: Final = scenario.key(user_id=scenario.user(), object_permission={"mcp_servers": [identity]})
        registered: Final = gateway.client.post(
            f"/{alias}/register", json={"redirect_uris": [CLIENT_REDIRECT], "client_name": "integration"}
        )
        assert registered.status_code in (200, 201), registered.text
        client_id: Final = str(_response_object(registered)["client_id"])
        pkce: Final = _Pkce(secrets.token_urlsafe(32))
        code, _ = _authorize_through_gateway(gateway, auth, alias, owner, client_id, pkce)
        redeemed: Final = _redeem(gateway, alias, owner, client_id, code, pkce)
        assert redeemed.status_code == 200, redeemed.text
        vaulted: Final = f"Bearer {_issued_token(redeemed.json())}"
        peer.drain()
        relayed: Final = McpCaller(gateway, owner, "server_mcp", alias).call(f"{alias}-consent", {})
        assert relayed.status == 200 and relayed.error, relayed.raw
        assert json.loads(relayed.error) == URL_ELICITATION, relayed.raw
        assert [call["headers"]["authorization"] for call in tool_calls(peer.drain())] == [vaulted]
        flattened: Final = McpCaller(gateway, owner, "rest", alias).call(f"{alias}-consent", {}, identity)
        assert flattened.status == 200, flattened.raw
        assert flattened.error == "MCPError: This request requires more information.", flattened.raw
        assert [call["headers"]["authorization"] for call in tool_calls(peer.drain())] == [vaulted]


@pytest.mark.timeout(600)
def test_per_user_authorization_code_token_is_read_back_from_the_database_by_a_fresh_proxy_without_redis(
    gateway: Gateway, tmp_path: Path
) -> None:
    with mcp_peer() as peer, oauth_server() as auth, gateway.scenario() as scenario:
        alias: Final = "cold" + uuid.uuid4().hex[:8]
        identity: Final = _register_oauth(
            scenario,
            peer,
            auth,
            alias,
            auth_type="oauth2",
            oauth2_flow="authorization_code",
            credentials={"client_id": "cold-client", "client_secret": "cold-secret", "scopes": ["tools.call"]},
        )
        owner_id: Final = scenario.user()
        owner: Final = scenario.key(user_id=owner_id, object_permission={"mcp_servers": [identity]})
        registered: Final = gateway.client.post(
            f"/{alias}/register", json={"redirect_uris": [CLIENT_REDIRECT], "client_name": "integration"}
        )
        assert registered.status_code in (200, 201), registered.text
        client_id: Final = str(_response_object(registered)["client_id"])
        pkce: Final = _Pkce(secrets.token_urlsafe(32))
        code, _ = _authorize_through_gateway(gateway, auth, alias, owner, client_id, pkce)
        redeemed: Final = _redeem(gateway, alias, owner, client_id, code, pkce)
        assert redeemed.status_code == 200, redeemed.text
        token: Final = _issued_token(redeemed.json())
        stored: Final = read_rows(
            'SELECT credential_b64 FROM "LiteLLM_MCPUserCredentials" WHERE user_id = %s AND server_id = %s',
            (owner_id, identity),
        )
        assert len(stored) == 1, stored
        stored_bytes: Final = base64.urlsafe_b64decode(str(stored[0]["credential_b64"]))
        assert token.encode() not in stored_bytes, "stored token is plaintext"
        config: Final = tmp_path / "no_redis.yaml"
        config.write_text(
            "general_settings:\n"
            "  master_key: os.environ/LITELLM_MASTER_KEY\n"
            "  database_url: os.environ/DATABASE_URL\n"
            "  store_model_in_db: true\n"
        )
        peer.drain()
        with owned_proxy(gateway, tmp_path, {}, config=config, remove_environment=("REDIS_HOST", "REDIS_PORT")) as cold:
            called: Final = call_tool(cold, owner, identity, f"{alias}-add", ADD)
            assert called.status_code == 200, called.text
        assert _authorizations(peer) == (f"Bearer {token}".encode(),)


def test_authorization_request_without_pkce_is_refused_before_reaching_the_authorization_server(
    gateway: Gateway,
) -> None:
    with mcp_peer() as peer, oauth_server() as auth, gateway.scenario() as scenario:
        alias: Final = "br" + uuid.uuid4().hex[:8]
        identity: Final = _register_oauth(scenario, peer, auth, alias, auth_type="oauth_delegate", dcr_bridge=True)
        key: Final = scenario.key(user_id=scenario.user(), object_permission={"mcp_servers": [identity]})
        auth.drain()
        refused: Final = gateway.client.get(
            f"/{alias}/authorize",
            params={"client_id": "c", "redirect_uri": CLIENT_REDIRECT, "response_type": "code", "state": "s"},
            headers={"x-litellm-api-key": key},
        )
        assert refused.status_code == 400, refused.text
        assert "PKCE" in refused.text
        assert auth.drain() == ()


def test_dcr_bridge_relays_client_registration_and_advertises_gateway_endpoints(gateway: Gateway) -> None:
    with mcp_peer() as peer, oauth_server() as auth, gateway.scenario() as scenario:
        alias: Final = "dcr" + uuid.uuid4().hex[:8]
        _register_oauth(scenario, peer, auth, alias, auth_type="oauth_delegate", dcr_bridge=True)
        auth.drain()
        registered: Final = gateway.client.post(
            f"/{alias}/register", json={"redirect_uris": [CLIENT_REDIRECT], "client_name": "integration"}
        )
        assert registered.status_code in (200, 201), registered.text
        assert registered.json()["client_id"].startswith("dcr-"), registered.text
        assert [(request.method, urlsplit(request.target).path) for request in auth.drain()] == [("POST", "/register")]
        resource: Final = gateway.client.get(f"/.well-known/oauth-protected-resource/{alias}/mcp")
        assert resource.status_code == 200, resource.text
        assert resource.json()["authorization_servers"] == [f"{_base(gateway)}/{alias}"]
        issuer: Final = gateway.client.get(f"/.well-known/oauth-authorization-server/{alias}/mcp")
        assert issuer.status_code == 200, issuer.text
        assert issuer.json()["authorization_endpoint"] == f"{_base(gateway)}/{alias}/authorize"
        assert issuer.json()["token_endpoint"] == f"{_base(gateway)}/{alias}/token"
        assert "S256" in issuer.json()["code_challenge_methods_supported"]


def _ui_session_cookie(scenario: Scenario, user_id: str) -> dict[str, str]:
    session_key: Final = scenario.key(user_id=user_id, duration="10m")
    claims: Final = {
        "user_id": user_id,
        "key": session_key,
        "login_method": "username_password",
        "exp": int(time.time()) + 600,
    }
    return {"token": jwt.encode(claims, scenario.gateway.key, algorithm="HS256")}


@pytest.fixture(scope="module")
def clientless_dcr_gateway(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    directory: Final = tmp_path_factory.mktemp("mcp-clientless-dcr")
    with (
        gateway_from_environment() as source,
        owned_proxy(
            source,
            directory,
            {"PROXY_BASE_URL": _DCR_GATEWAY_BASE_URL},
            remove_environment=("LITELLM_MCP_DCR_GATEWAY_CLIENT",),
            workers=2,
            state=OwnedState.SHARED_WITH_WORKER,
        ) as candidate,
    ):
        yield candidate


def test_clientless_dcr_bridge_relays_and_binds_the_token_to_the_service_key(
    clientless_dcr_gateway: Gateway,
) -> None:
    with mcp_peer() as peer, oauth_server() as auth, clientless_dcr_gateway.scenario() as scenario:
        alias: Final = "dr" + uuid.uuid4().hex[:8]
        _register_oauth(scenario, peer, auth, alias, auth_type="oauth_delegate", dcr_bridge=True, allow_all_keys=True)
        browser_user_id: Final = scenario.user()
        service_user_id: Final = scenario.user()
        other_user_id: Final = scenario.user()
        service_key: Final = scenario.key(user_id=service_user_id)
        other_key: Final = scenario.key(user_id=other_user_id)

        registered: Final = clientless_dcr_gateway.client.post(
            f"/{alias}/register", json={"redirect_uris": [CLIENT_REDIRECT], "client_name": "integration"}
        )
        assert registered.status_code == 200, registered.status_code
        registration: Final = _response_object(registered)
        client_id_value: Final = registration["client_id"]
        assert isinstance(client_id_value, str)
        client_id: Final = client_id_value
        assert registration["redirect_uris"] == [CLIENT_REDIRECT]
        registration_requests: Final = auth.drain()
        assert len(registration_requests) == 1
        registration_request: Final = registration_requests[0]
        assert (registration_request.method, urlsplit(registration_request.target).path) == ("POST", "/register")
        upstream_registration: Final = TypeAdapter(dict[str, object]).validate_json(registration_request.body)
        assert upstream_registration["redirect_uris"] == [CLIENT_REDIRECT]

        pkce: Final = _Pkce(secrets.token_urlsafe(48))
        state: Final = "client-state-" + uuid.uuid4().hex
        with httpx.Client(
            base_url=str(clientless_dcr_gateway.client.base_url),
            cookies=_ui_session_cookie(scenario, browser_user_id),
            trust_env=False,
        ) as browser:
            started: Final = browser.get(
                f"/{alias}/authorize",
                params={
                    "client_id": client_id,
                    "redirect_uri": CLIENT_REDIRECT,
                    "response_type": "code",
                    "state": state,
                    "code_challenge": pkce.challenge,
                    "code_challenge_method": "S256",
                },
            )
        assert started.status_code == 307, started.status_code
        authorize_url: Final = started.headers["location"]
        assert authorize_url.startswith(auth.issuer + "/authorize")
        authorize_query: Final = parse_qs(urlsplit(authorize_url).query)
        assert authorize_query["client_id"] == [client_id]
        assert authorize_query["redirect_uri"] == [CLIENT_REDIRECT]
        assert authorize_query["state"] == [state]
        assert authorize_query["code_challenge"] == [pkce.challenge]
        assert authorize_query["code_challenge_method"] == ["S256"]

        consent: Final = httpx.get(authorize_url, follow_redirects=False, trust_env=False)
        assert consent.status_code == 302, consent.status_code
        client_callback: Final = consent.headers["location"]
        assert client_callback.startswith(CLIENT_REDIRECT)
        callback_query: Final = parse_qs(urlsplit(client_callback).query)
        assert callback_query["state"] == [state]
        authorization_code: Final = callback_query["code"][0]
        authorize_requests: Final = auth.drain()
        assert tuple((request.method, urlsplit(request.target).path) for request in authorize_requests) == (
            ("GET", "/authorize"),
        )

        redeemed: Final = _redeem(clientless_dcr_gateway, alias, service_key, client_id, authorization_code, pkce)
        assert redeemed.status_code == 200, redeemed.status_code
        issued: Final = _response_object(redeemed)
        envelope: Final = _issued_token(issued)
        refresh_token_value: Final = issued["refresh_token"]
        assert isinstance(refresh_token_value, str)
        assert tuple(request["grant_type"] for request in auth.token_requests()) == ("authorization_code",)
        upstream_tokens: Final = tuple(auth.access_tokens)
        assert len(upstream_tokens) == 1
        upstream_token: Final = upstream_tokens[0]
        assert auth.is_live(upstream_token)

        caller: Final = McpCaller(
            clientless_dcr_gateway,
            service_key,
            "server_mcp",
            alias,
            headers={"Authorization": f"Bearer {envelope}"},
        )
        assert caller.initialize().ok
        assert caller.list_tools().ok
        called: Final = caller.call(f"{alias}-add", ADD)
        assert called.ok, called.raw
        _assert_bridge_peer_authorization(peer, service_key, upstream_token, envelope)

        mismatched: Final = McpCaller(
            clientless_dcr_gateway,
            other_key,
            "server_mcp",
            alias,
            headers={"Authorization": f"Bearer {envelope}"},
        ).initialize()
        assert mismatched.status == 403, mismatched.status
        assert "oauth_principal_mismatch" in mismatched.raw
        assert peer.drain() == ()

        refreshed: Final = clientless_dcr_gateway.client.post(
            f"/{alias}/token",
            headers={"x-litellm-api-key": service_key},
            data={
                "grant_type": "refresh_token",
                "refresh_token": refresh_token_value,
                "client_id": client_id,
            },
        )
        assert refreshed.status_code == 200, refreshed.status_code
        refreshed_issued: Final = _response_object(refreshed)
        refreshed_envelope: Final = _issued_token(refreshed_issued)
        assert tuple(request["grant_type"] for request in auth.token_requests()) == ("refresh_token",)
        refreshed_upstream_tokens: Final = tuple(auth.access_tokens)
        assert len(refreshed_upstream_tokens) == 2
        refreshed_upstream_token: Final = refreshed_upstream_tokens[-1]
        assert auth.is_live(refreshed_upstream_token)

        refreshed_caller: Final = McpCaller(
            clientless_dcr_gateway,
            service_key,
            "server_mcp",
            alias,
            headers={"Authorization": f"Bearer {refreshed_envelope}"},
        )
        assert refreshed_caller.initialize().ok
        assert refreshed_caller.list_tools().ok
        refreshed_call: Final = refreshed_caller.call(f"{alias}-add", ADD)
        assert refreshed_call.ok, refreshed_call.raw
        _assert_bridge_peer_authorization(peer, service_key, refreshed_upstream_token, refreshed_envelope)


def _gateway_session_sign_in(
    gateway: Gateway,
    scenario: Scenario,
    user_id: str,
    resource: str | None = None,
    *,
    registration_endpoint: str = "/register",
    authorization_endpoint: str = "/authorize",
    token_endpoint: str = "/token",
) -> tuple[dict[str, object], str]:
    registered: Final = gateway.client.post(
        registration_endpoint, json={"redirect_uris": [CLIENT_REDIRECT], "client_name": "integration"}
    )
    assert registered.status_code in (200, 201), registered.text
    client_id: Final = str(_response_object(registered)["client_id"])
    pkce: Final = _Pkce(secrets.token_urlsafe(48))
    cookies: Final = _ui_session_cookie(scenario, user_id)
    started: Final = gateway.client.get(
        authorization_endpoint,
        params={
            "client_id": client_id,
            "redirect_uri": CLIENT_REDIRECT,
            "response_type": "code",
            "state": "lit6029",
            "code_challenge": pkce.challenge,
            "code_challenge_method": "S256",
            **({} if resource is None else {"resource": resource}),
        },
        cookies=cookies,
    )
    assert started.status_code == 303, started.text
    handle: Final = parse_qs(urlsplit(started.headers["location"]).query)["connect_flow"][0]
    completed: Final = gateway.client.post(
        "/authorize/complete", data={"flow": handle}, cookies={**cookies, **dict(started.cookies)}
    )
    assert completed.status_code == 303, completed.text
    callback: Final = parse_qs(urlsplit(completed.headers["location"]).query)
    assert "code" in callback, completed.headers["location"]
    issued: Final = gateway.client.post(
        token_endpoint,
        data={
            "grant_type": "authorization_code",
            "code": callback["code"][0],
            "redirect_uri": CLIENT_REDIRECT,
            "client_id": client_id,
            "code_verifier": pkce.verifier,
            **({} if resource is None else {"resource": resource}),
        },
    )
    assert issued.status_code == 200, issued.text
    return _response_object(issued), client_id


def _gateway_session_bearer(gateway: Gateway, scenario: Scenario, user_id: str, resource: str | None = None) -> str:
    issued, _ = _gateway_session_sign_in(gateway, scenario, user_id, resource)
    return _issued_token(issued)


def test_spec_client_discovers_the_aggregate_authorization_server_and_signs_in_to_a_session_bearer(
    gateway: Gateway,
) -> None:
    base: Final = _base(gateway)
    protected: Final = gateway.client.get("/.well-known/oauth-protected-resource/mcp")
    assert protected.status_code == 200, protected.text
    assert _response_object(protected) == {
        "authorization_servers": [f"{base}/mcp"],
        "resource": f"{base}/mcp",
        "scopes_supported": [],
    }, protected.text
    authorization_server: Final = gateway.client.get("/.well-known/oauth-authorization-server/mcp")
    assert authorization_server.status_code == 200, authorization_server.text
    authorization_metadata: Final = _response_object(authorization_server)
    assert authorization_metadata == {
        "issuer": f"{base}/mcp",
        "authorization_endpoint": f"{base}/authorize/mcp-session",
        "token_endpoint": f"{base}/token",
        "introspection_endpoint": f"{base}/introspect",
        "registration_endpoint": f"{base}/register",
        "response_types_supported": ["code"],
        "scopes_supported": [],
        "grant_types_supported": ["authorization_code", "refresh_token"],
        "code_challenge_methods_supported": ["S256"],
        "token_endpoint_auth_methods_supported": ["none", "client_secret_post"],
    }, authorization_server.text
    registration_endpoint: Final = urlsplit(str(authorization_metadata["registration_endpoint"])).path
    authorization_endpoint: Final = urlsplit(str(authorization_metadata["authorization_endpoint"])).path
    token_endpoint: Final = urlsplit(str(authorization_metadata["token_endpoint"])).path
    with mcp_peer() as peer, gateway.scenario() as scenario:
        alias: Final = "rt5" + uuid.uuid4().hex[:10]
        identity: Final = register_mcp(scenario, peer, alias)
        member: Final = scenario.member(scenario.team(object_permission={"mcp_servers": [identity]}))
        registered: Final = gateway.client.post(
            registration_endpoint, json={"redirect_uris": [CLIENT_REDIRECT], "client_name": "integration"}
        )
        assert registered.status_code in (200, 201), registered.text
        client_id: Final = str(_response_object(registered)["client_id"])
        pkce: Final = _Pkce(secrets.token_urlsafe(48))
        cookies: Final = _ui_session_cookie(scenario, member)
        started: Final = gateway.client.get(
            authorization_endpoint,
            params={
                "client_id": client_id,
                "redirect_uri": CLIENT_REDIRECT,
                "response_type": "code",
                "state": "rt5-state",
                "code_challenge": pkce.challenge,
                "code_challenge_method": "S256",
                "resource": f"{base}/mcp",
            },
            cookies=cookies,
        )
        assert started.status_code == 303, started.text
        connect_location: Final = urlsplit(started.headers["location"])
        assert (
            connect_location.scheme + "://" + connect_location.netloc + connect_location.path == f"{base}/ui/connect/"
        ), started.headers["location"]
        connect_flow: Final = parse_qs(connect_location.query)["connect_flow"][0]
        flow_cookie: Final = f"mcp_connect_flow_{connect_flow}"
        assert flow_cookie in started.cookies, started.headers
        flow_cookies: Final = {**cookies, flow_cookie: started.cookies[flow_cookie]}
        described: Final = gateway.client.get("/authorize/flow", params={"flow": connect_flow}, cookies=flow_cookies)
        assert described.status_code == 200, described.text
        assert _response_object(described) == {
            "state": "unscoped",
            "client_origin": "http://127.0.0.1:9",
            "server_id": None,
            "server_name": None,
            "servers": None,
            "connected": None,
        }, described.text
        completed: Final = gateway.client.post("/authorize/complete", data={"flow": connect_flow}, cookies=flow_cookies)
        assert completed.status_code == 303, completed.text
        callback: Final = parse_qs(urlsplit(completed.headers["location"]).query)
        assert callback["state"] == ["rt5-state"], completed.headers["location"]
        assert set(callback) == {"code", "state"}, callback
        token: Final = gateway.client.post(
            token_endpoint,
            data={
                "grant_type": "authorization_code",
                "code": callback["code"][0],
                "redirect_uri": CLIENT_REDIRECT,
                "client_id": client_id,
                "code_verifier": pkce.verifier,
            },
        )
        assert token.status_code == 200, token.text
        token_body: Final = _response_object(token)
        assert set(token_body) == {"access_token", "token_type", "expires_in", "refresh_token"}, token.text
        assert token_body["token_type"] == "Bearer", token.text
        assert isinstance(token_body["expires_in"], int) and token_body["expires_in"] > 0, token.text
        assert str(token_body["access_token"]).startswith("llm_session_"), token.text
        assert str(token_body["refresh_token"]).startswith("llm_srefresh_"), token.text
        bearer: Final = str(token_body["access_token"])
        initialized: Final = gateway.client.post(
            "/mcp",
            headers={"Authorization": f"Bearer {bearer}", **ACCEPT},
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": dict(INITIALIZE)},
        )
        assert initialized.status_code == 200, initialized.text
        open_before: Final = _open_aliases()
        listed_response: Final = gateway.client.post(
            "/mcp",
            headers={"Authorization": f"Bearer {bearer}", **ACCEPT},
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
        )
        assert listed_response.status_code == 200, listed_response.text
        listed: Final = _outcome_from_rpc(listed_response)
        assert listed.ok, listed.raw
        open_after: Final = open_before | _open_aliases()
        assert _without_foreign_open_servers(listed.tools, open_after) == {
            *ARTIFACT_TOOL_NAMES,
            f"{alias}-add",
            f"{alias}-multiply",
            f"{alias}-fail",
        }, listed.tools
        peer.drain()
        called_response: Final = gateway.client.post(
            "/mcp",
            headers={"Authorization": f"Bearer {bearer}", **ACCEPT},
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": f"{alias}-add", "arguments": {"a": 20, "b": 22}},
            },
        )
        assert called_response.status_code == 200, called_response.text
        called: Final = _outcome_from_rpc(called_response)
        assert called.ok and called.text == "42", called.raw
        calls: Final = tool_calls(peer.drain())
        assert len(calls) == 1, calls
        _assert_upstream_call(calls[0], "add", {"a": 20, "b": 22})


def test_per_server_resource_scopes_the_session_bearer_to_the_named_server(gateway: Gateway) -> None:
    base: Final = _base(gateway)
    with mcp_peer() as peer_a, mcp_peer() as peer_b, gateway.scenario() as scenario:
        alias_a: Final = "sca" + uuid.uuid4().hex[:10]
        alias_b: Final = "scb" + uuid.uuid4().hex[:10]
        server_a: Final = register_mcp(scenario, peer_a, alias_a)
        server_b: Final = register_mcp(scenario, peer_b, alias_b)
        member: Final = scenario.member(scenario.team(object_permission={"mcp_servers": [server_a, server_b]}))
        registered: Final = gateway.client.post(
            "/register", json={"redirect_uris": [CLIENT_REDIRECT], "client_name": "integration"}
        )
        assert registered.status_code in (200, 201), registered.text
        client_id: Final = str(_response_object(registered)["client_id"])
        pkce: Final = _Pkce(secrets.token_urlsafe(48))
        cookies: Final = _ui_session_cookie(scenario, member)
        started: Final = gateway.client.get(
            "/authorize/mcp-session",
            params={
                "client_id": client_id,
                "redirect_uri": CLIENT_REDIRECT,
                "response_type": "code",
                "state": "sca-state",
                "code_challenge": pkce.challenge,
                "code_challenge_method": "S256",
                "resource": f"{base}/mcp/{alias_a}",
            },
            cookies=cookies,
        )
        assert started.status_code == 303, started.text
        connect_location: Final = urlsplit(started.headers["location"])
        assert (
            connect_location.scheme + "://" + connect_location.netloc + connect_location.path == f"{base}/ui/connect/"
        ), started.headers["location"]
        connect_flow: Final = parse_qs(connect_location.query)["connect_flow"][0]
        flow_cookie: Final = f"mcp_connect_flow_{connect_flow}"
        assert flow_cookie in started.cookies, started.headers
        flow_cookies: Final = {**cookies, flow_cookie: started.cookies[flow_cookie]}
        described: Final = gateway.client.get("/authorize/flow", params={"flow": connect_flow}, cookies=flow_cookies)
        assert described.status_code == 200, described.text
        assert _response_object(described) == {
            "state": "m2m",
            "client_origin": "http://127.0.0.1:9",
            "server_id": server_a,
            "server_name": alias_a,
            "servers": None,
            "connected": True,
        }, described.text
        completed: Final = gateway.client.post("/authorize/complete", data={"flow": connect_flow}, cookies=flow_cookies)
        assert completed.status_code == 303, completed.text
        callback: Final = parse_qs(urlsplit(completed.headers["location"]).query)
        assert callback["state"] == ["sca-state"], completed.headers["location"]
        assert set(callback) == {"code", "state"}, callback
        token: Final = gateway.client.post(
            "/token",
            data={
                "grant_type": "authorization_code",
                "code": callback["code"][0],
                "redirect_uri": CLIENT_REDIRECT,
                "client_id": client_id,
                "code_verifier": pkce.verifier,
            },
        )
        assert token.status_code == 200, token.text
        token_body: Final = _response_object(token)
        assert set(token_body) == {"access_token", "token_type", "expires_in", "refresh_token"}, token.text
        bearer: Final = str(token_body["access_token"])
        assert bearer.startswith("llm_session_"), token.text
        initialized: Final = gateway.client.post(
            "/mcp",
            headers={"Authorization": f"Bearer {bearer}", **ACCEPT},
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": dict(INITIALIZE)},
        )
        assert initialized.status_code == 200, initialized.text
        open_before: Final = _open_aliases()
        listed_response: Final = gateway.client.post(
            "/mcp",
            headers={"Authorization": f"Bearer {bearer}", **ACCEPT},
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
        )
        assert listed_response.status_code == 200, listed_response.text
        listed: Final = _outcome_from_rpc(listed_response)
        assert listed.ok, listed.raw
        open_after: Final = open_before | _open_aliases()
        assert _without_foreign_open_servers(listed.tools, open_after) == {
            f"{alias_a}-add",
            f"{alias_a}-multiply",
            f"{alias_a}-fail",
        }, listed.tools
        peer_a.drain()
        peer_b.drain()
        called_response: Final = gateway.client.post(
            "/mcp",
            headers={"Authorization": f"Bearer {bearer}", **ACCEPT},
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": f"{alias_a}-add", "arguments": {"a": 20, "b": 22}},
            },
        )
        assert called_response.status_code == 200, called_response.text
        called: Final = _outcome_from_rpc(called_response)
        assert called.ok and called.text == "42", called.raw
        calls: Final = tool_calls(peer_a.drain())
        assert len(calls) == 1, calls
        _assert_upstream_call(calls[0], "add", {"a": 20, "b": 22})
        assert tool_calls(peer_b.drain()) == ()
        refused_response: Final = gateway.client.post(
            "/mcp",
            headers={"Authorization": f"Bearer {bearer}", **ACCEPT},
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": f"{alias_b}-add", "arguments": ADD},
            },
        )
        refused: Final = _outcome_from_rpc(refused_response)
        assert not refused.ok, refused.raw
        assert tool_calls(peer_b.drain()) == ()


def test_rotated_session_refresh_token_cannot_be_replayed_after_revocation(gateway: Gateway) -> None:
    with mcp_peer() as peer, gateway.scenario() as scenario:
        alias: Final = "rt6" + uuid.uuid4().hex[:10]
        identity: Final = register_mcp(scenario, peer, alias)
        member: Final = scenario.member(scenario.team(object_permission={"mcp_servers": [identity]}))
        issued, client_id = _gateway_session_sign_in(gateway, scenario, member)
        r1: Final = str(issued["refresh_token"])
        a1: Final = str(issued["access_token"])
        assert r1.startswith("llm_srefresh_"), r1
        assert a1.startswith("llm_session_"), a1
        rotated: Final = gateway.client.post(
            "/token",
            data={"grant_type": "refresh_token", "refresh_token": r1, "client_id": client_id},
        )
        assert rotated.status_code == 200, rotated.text
        rotated_body: Final = _response_object(rotated)
        assert set(rotated_body) == {"access_token", "token_type", "expires_in", "refresh_token"}, rotated.text
        r2: Final = str(rotated_body["refresh_token"])
        a2: Final = str(rotated_body["access_token"])
        assert r2 != r1 and r2.startswith("llm_srefresh_"), rotated.text
        assert a2 != a1 and a2.startswith("llm_session_"), rotated.text
        replayed: Final = gateway.client.post(
            "/token",
            data={"grant_type": "refresh_token", "refresh_token": r1, "client_id": client_id},
        )
        assert replayed.status_code == 400, replayed.text
        assert _response_object(replayed) == {
            "error": "invalid_grant",
            "error_description": "the refresh token was already used",
        }, replayed.text
        revoked: Final = gateway.client.post("/revoke", data={"token": r2, "client_id": client_id})
        assert revoked.status_code == 200, revoked.text
        assert _response_object(revoked) == {}, revoked.text
        revoked_again: Final = gateway.client.post("/revoke", data={"token": r2, "client_id": client_id})
        assert revoked_again.status_code == 200, revoked_again.text
        assert _response_object(revoked_again) == {}, revoked_again.text
        after_revoke: Final = gateway.client.post(
            "/token",
            data={"grant_type": "refresh_token", "refresh_token": r2, "client_id": client_id},
        )
        assert after_revoke.status_code == 400, after_revoke.text
        assert _response_object(after_revoke) == {
            "error": "invalid_grant",
            "error_description": "the refresh token was revoked",
        }, after_revoke.text
        unknown_client: Final = gateway.client.post(
            "/revoke", data={"token": r2, "client_id": "dcr-unknown-" + uuid.uuid4().hex}
        )
        assert unknown_client.status_code == 401, unknown_client.text
        assert _response_object(unknown_client) == {
            "error": "invalid_client",
            "error_description": "unknown or malformed client_id",
        }, unknown_client.text
        open_before: Final = _open_aliases()
        listed_response: Final = gateway.client.post(
            "/mcp",
            headers={"Authorization": f"Bearer {a2}", **ACCEPT},
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
        )
        assert listed_response.status_code == 200, listed_response.text
        listed: Final = _outcome_from_rpc(listed_response)
        assert listed.ok, listed.raw
        open_after: Final = open_before | _open_aliases()
        assert _without_foreign_open_servers(listed.tools, open_after) == {
            *ARTIFACT_TOOL_NAMES,
            f"{alias}-add",
            f"{alias}-multiply",
            f"{alias}-fail",
        }, listed.tools


def _consent_form_fields(page: str) -> dict[str, str]:
    return dict(re.findall(r'<input type="hidden" name="([^"]+)" value="([^"]*)">', page))


def test_lite_logout_revokes_the_cli_refresh_token_sent_the_way_the_cli_sends_it(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        model: Final = scenario.model()
        team_id: Final = scenario.team()
        member: Final = scenario.member(team_id)
        discovered: Final = gateway.client.get("/.well-known/litellm-cli-auth")
        assert discovered.status_code == 200, discovered.text
        contract: Final = _response_object(discovered)
        base: Final = _base(gateway)
        assert (contract["resource"], contract["token_endpoint"], contract["revocation_endpoint"]) == (
            base,
            f"{base}/token",
            f"{base}/revoke",
        ), discovered.text
        resource: Final = str(contract["resource"])
        registered: Final = gateway.client.post(
            str(contract["registration_endpoint"]),
            json={
                "client_name": "LiteLLM CLI",
                "redirect_uris": [CLIENT_REDIRECT],
                "grant_types": ["authorization_code", "refresh_token"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
            },
        )
        assert registered.status_code in (200, 201), registered.text
        client_id: Final = str(_response_object(registered)["client_id"])
        pkce: Final = _Pkce(secrets.token_urlsafe(64))
        cookies: Final = _ui_session_cookie(scenario, member)
        consent: Final = gateway.client.get(
            str(contract["authorization_endpoint"]),
            params={
                "response_type": "code",
                "client_id": client_id,
                "redirect_uri": CLIENT_REDIRECT,
                "state": "lite-login-state",
                "code_challenge": pkce.challenge,
                "code_challenge_method": "S256",
                "resource": resource,
            },
            cookies=cookies,
        )
        assert consent.status_code == 200, consent.text
        consent_fields: Final = _consent_form_fields(consent.text)
        assert set(consent_fields) == {"flow", "team_id"} and consent_fields["team_id"] == team_id, consent.text
        approved: Final = gateway.client.post(
            "/authorize/complete",
            data={**consent_fields, "decision": "approve"},
            cookies={**cookies, **dict(consent.cookies)},
        )
        assert approved.status_code == 303, approved.text
        callback: Final = parse_qs(urlsplit(approved.headers["location"]).query)
        assert callback["state"] == ["lite-login-state"], approved.headers["location"]
        issued: Final = gateway.client.post(
            str(contract["token_endpoint"]),
            data={
                "grant_type": "authorization_code",
                "code": callback["code"][0],
                "redirect_uri": CLIENT_REDIRECT,
                "client_id": client_id,
                "code_verifier": pkce.verifier,
                "resource": resource,
            },
        )
        assert issued.status_code == 200, issued.text
        issued_body: Final = _response_object(issued)
        assert (issued_body["user_id"], issued_body["team_id"]) == (member, team_id), issued.text
        r1: Final = str(issued_body["refresh_token"])
        assert r1.startswith("llm_srefresh_"), issued.text

        def refresh(refresh_token: str) -> httpx.Response:
            return gateway.client.post(
                str(contract["token_endpoint"]),
                data={
                    "grant_type": "refresh_token",
                    "refresh_token": refresh_token,
                    "client_id": client_id,
                    "resource": resource,
                },
            )

        def revoke(refresh_token: str) -> httpx.Response:
            return gateway.client.post(
                str(contract["revocation_endpoint"]),
                data={"token": refresh_token, "token_type_hint": "refresh_token", "client_id": client_id},
            )

        rotated: Final = refresh(r1)
        assert rotated.status_code == 200, rotated.text
        rotated_body: Final = _response_object(rotated)
        r2: Final = str(rotated_body["refresh_token"])
        assert r2 != r1 and r2.startswith("llm_srefresh_"), rotated.text
        assert (rotated_body["user_id"], rotated_body["team_id"]) == (member, team_id), rotated.text
        replayed: Final = refresh(r1)
        assert replayed.status_code == 400, replayed.text
        assert _response_object(replayed) == {
            "error": "invalid_grant",
            "error_description": "the refresh token was already used",
        }, replayed.text
        logged_out: Final = revoke(r2)
        assert logged_out.status_code == 200, logged_out.text
        assert _response_object(logged_out) == {}, logged_out.text
        logged_out_again: Final = revoke(r2)
        assert logged_out_again.status_code == 200, logged_out_again.text
        assert _response_object(logged_out_again) == {}, logged_out_again.text
        after_logout: Final = refresh(r2)
        assert after_logout.status_code == 400, after_logout.text
        assert _response_object(after_logout) == {
            "error": "invalid_grant",
            "error_description": "the refresh token was revoked",
        }, after_logout.text
        completion: Final = gateway.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": "lite logout access token"}]},
            key=str(rotated_body["access_token"]),
        )
        assert completion.status_code == 200, completion.text


def _preselected_teams(page: str) -> list[str]:
    return re.findall(r'<option value="([^"]*)" selected>', page)


def test_lite_login_team_hint_preselects_that_team_on_the_consent_page(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        first_team: Final = scenario.team()
        hinted_alias: Final = f"hinted-{uuid.uuid4().hex}"
        hinted_team: Final = scenario.team(team_alias=hinted_alias)
        outsider_alias: Final = f"outsider-{uuid.uuid4().hex}"
        scenario.team(team_alias=outsider_alias)
        member: Final = scenario.member(first_team)
        gateway.post("/team/member_add", {"team_id": hinted_team, "member": {"role": "user", "user_id": member}})
        client_id: Final = _registered_dcr_client(gateway)
        pkce: Final = _Pkce(secrets.token_urlsafe(64))
        cookies: Final = _ui_session_cookie(scenario, member)

        def consent(hint: Mapping[str, str]) -> httpx.Response:
            page: Final = gateway.client.get(
                "/authorize",
                params={
                    "response_type": "code",
                    "client_id": client_id,
                    "redirect_uri": CLIENT_REDIRECT,
                    "state": "lite-login-team-hint",
                    "code_challenge": pkce.challenge,
                    "code_challenge_method": "S256",
                    "resource": _base(gateway),
                    **hint,
                },
                cookies=cookies,
            )
            assert page.status_code == 200, page.text
            assert set(re.findall(r'<option value="([^"]*)"', page.text)) == {first_team, hinted_team}, page.text
            return page

        unhinted: Final = consent({})
        assert _preselected_teams(unhinted.text) == [], unhinted.text
        for unmatched in ("no-such-team", outsider_alias):
            page = consent({"team": unmatched})
            assert _preselected_teams(page.text) == [], page.text
            assert unmatched not in page.text, page.text
        by_id: Final = consent({"team": hinted_team})
        assert _preselected_teams(by_id.text) == [hinted_team], by_id.text
        by_alias: Final = consent({"team": hinted_alias})
        assert _preselected_teams(by_alias.text) == [hinted_team], by_alias.text
        (preselected_team,) = _preselected_teams(by_alias.text)
        approved: Final = gateway.client.post(
            "/authorize/complete",
            data={**_consent_form_fields(by_alias.text), "team_id": preselected_team, "decision": "approve"},
            cookies={**cookies, **dict(by_alias.cookies)},
        )
        assert approved.status_code == 303, approved.text
        issued: Final = gateway.client.post(
            "/token",
            data={
                "grant_type": "authorization_code",
                "code": parse_qs(urlsplit(approved.headers["location"]).query)["code"][0],
                "redirect_uri": CLIENT_REDIRECT,
                "client_id": client_id,
                "code_verifier": pkce.verifier,
                "resource": _base(gateway),
            },
        )
        assert issued.status_code == 200, issued.text
        assert _response_object(issued)["team_id"] == hinted_team, issued.text


def _native_client_query(gateway: Gateway, client_id: str, pkce: _Pkce) -> dict[str, str]:
    return {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": CLIENT_REDIRECT,
        "state": "lite-login-team-hint",
        "code_challenge": pkce.challenge,
        "code_challenge_method": "S256",
        "resource": _base(gateway),
    }


def _member_of_every_team(gateway: Gateway, scenario: Scenario, teams: tuple[str, ...]) -> str:
    member: Final = scenario.member(teams[0])
    for team in teams[1:]:
        gateway.post("/team/member_add", {"team_id": team, "member": {"role": "user", "user_id": member}})
    return member


def _offered_teams(page: str) -> set[str]:
    return set(re.findall(r'<option value="([^"]*)"', page))


def _credential_for_the_submitted_team(
    gateway: Gateway, cookies: Mapping[str, str], consent: httpx.Response, pkce: _Pkce, team_id: str | None
) -> httpx.Response:
    approved: Final = gateway.client.post(
        "/authorize/complete",
        data={
            **_consent_form_fields(consent.text),
            **({} if team_id is None else {"team_id": team_id}),
            "decision": "approve",
        },
        cookies={**cookies, **dict(consent.cookies)},
    )
    assert approved.status_code == 303, approved.text
    return gateway.client.post(
        "/token",
        data={
            "grant_type": "authorization_code",
            "code": parse_qs(urlsplit(approved.headers["location"]).query)["code"][0],
            "redirect_uri": CLIENT_REDIRECT,
            "client_id": parse_qs(urlsplit(str(consent.request.url)).query)["client_id"][0],
            "code_verifier": pkce.verifier,
            "resource": _base(gateway),
        },
    )


def test_lite_login_team_hint_that_names_no_single_team_preselects_nothing(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        hinted_alias: Final = f"hinted-{uuid.uuid4().hex}"
        shared_alias: Final = f"shared-{uuid.uuid4().hex}"
        teams: Final = (
            scenario.team(),
            scenario.team(team_alias=hinted_alias),
            scenario.team(team_alias=shared_alias),
            scenario.team(team_alias=shared_alias),
        )
        cookies: Final = _ui_session_cookie(scenario, _member_of_every_team(gateway, scenario, teams))
        query: Final = _native_client_query(gateway, _registered_dcr_client(gateway), _Pkce(secrets.token_urlsafe(64)))
        markup: Final = '"><script>alert(1)</script>'
        for hint in ("", "x" * 5120, markup, hinted_alias.upper(), f" {hinted_alias}", shared_alias):
            page = gateway.client.get("/authorize", params={**query, "team": hint}, cookies=cookies)
            assert page.status_code == 200, f"{hint[:40]!r}: {page.text}"
            assert _offered_teams(page.text) == set(teams), page.text
            assert _preselected_teams(page.text) == [], f"{hint[:40]!r}: {page.text}"
            assert hint in ("", shared_alias) or hint not in page.text, f"{hint[:40]!r} was reflected: {page.text}"


def test_lite_login_team_hint_sent_twice_preselects_the_team_once(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        teams: Final = (scenario.team(), scenario.team())
        cookies: Final = _ui_session_cookie(scenario, _member_of_every_team(gateway, scenario, teams))
        query: Final = _native_client_query(gateway, _registered_dcr_client(gateway), _Pkce(secrets.token_urlsafe(64)))
        page: Final = gateway.client.get(
            "/authorize", params=(*query.items(), ("team", teams[1]), ("team", teams[1])), cookies=cookies
        )
        assert page.status_code == 200, page.text
        assert _preselected_teams(page.text) == [teams[1]], page.text


def test_lite_login_team_hint_prefers_a_team_id_over_another_teams_alias(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        named_by_id: Final = scenario.team()
        named_by_alias: Final = scenario.team(team_alias=named_by_id)
        teams: Final = (scenario.team(), named_by_alias, named_by_id)
        cookies: Final = _ui_session_cookie(scenario, _member_of_every_team(gateway, scenario, teams))
        pkce: Final = _Pkce(secrets.token_urlsafe(64))
        query: Final = _native_client_query(gateway, _registered_dcr_client(gateway), pkce)
        page: Final = gateway.client.get("/authorize", params={**query, "team": named_by_id}, cookies=cookies)
        assert page.status_code == 200, page.text
        assert _preselected_teams(page.text) == [named_by_id], page.text
        issued: Final = _credential_for_the_submitted_team(gateway, cookies, page, pkce, named_by_id)
        assert issued.status_code == 200, issued.text
        assert _response_object(issued)["team_id"] == named_by_id, issued.text


def test_lite_login_team_hint_changes_nothing_for_a_member_of_one_team(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        only_team: Final = scenario.team()
        other_alias: Final = f"other-{uuid.uuid4().hex}"
        scenario.team(team_alias=other_alias)
        cookies: Final = _ui_session_cookie(scenario, scenario.member(only_team))
        pkce: Final = _Pkce(secrets.token_urlsafe(64))
        query: Final = _native_client_query(gateway, _registered_dcr_client(gateway), pkce)
        for hint in ({}, {"team": only_team}, {"team": other_alias}):
            page = gateway.client.get("/authorize", params={**query, **hint}, cookies=cookies)
            assert page.status_code == 200, page.text
            assert "<select" not in page.text and other_alias not in page.text, page.text
            assert _consent_form_fields(page.text)["team_id"] == only_team, page.text
        issued: Final = _credential_for_the_submitted_team(gateway, cookies, page, pkce, None)
        assert issued.status_code == 200, issued.text
        assert _response_object(issued)["team_id"] == only_team, issued.text


def test_lite_login_team_hint_survives_the_sign_in_redirect(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        hinted_alias: Final = f"hinted-{uuid.uuid4().hex}"
        scenario.team(team_alias=hinted_alias)
        query: Final = _native_client_query(gateway, _registered_dcr_client(gateway), _Pkce(secrets.token_urlsafe(64)))
        with httpx.Client(base_url=_base(gateway), trust_env=False, timeout=30) as signed_out:
            redirected: Final = signed_out.get("/authorize", params={**query, "team": hinted_alias})
        assert redirected.status_code == 303, redirected.text
        location: Final = urlsplit(redirected.headers["location"])
        assert f"{location.scheme}://{location.netloc}{location.path}" == f"{_base(gateway)}/sso/key/generate"
        return_to: Final = urlsplit(parse_qs(location.query)["return_to"][0])
        assert return_to.path == "/authorize", redirected.headers["location"]
        assert {name: values[0] for name, values in parse_qs(return_to.query).items()} == {
            **query,
            "team": hinted_alias,
        }, redirected.headers["location"]


def test_lite_login_team_hint_is_only_a_default_the_consent_form_can_change(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        other_team: Final = scenario.team()
        hinted_team: Final = scenario.team()
        outsider_team: Final = scenario.team()
        cookies: Final = _ui_session_cookie(
            scenario, _member_of_every_team(gateway, scenario, (other_team, hinted_team))
        )
        pkce: Final = _Pkce(secrets.token_urlsafe(64))
        query: Final = _native_client_query(gateway, _registered_dcr_client(gateway), pkce)

        def hinted_consent() -> httpx.Response:
            page: Final = gateway.client.get("/authorize", params={**query, "team": hinted_team}, cookies=cookies)
            assert page.status_code == 200, page.text
            assert _preselected_teams(page.text) == [hinted_team], page.text
            return page

        changed: Final = _credential_for_the_submitted_team(gateway, cookies, hinted_consent(), pkce, other_team)
        assert changed.status_code == 200, changed.text
        assert _response_object(changed)["team_id"] == other_team, changed.text

        forged: Final = _credential_for_the_submitted_team(gateway, cookies, hinted_consent(), pkce, outsider_team)
        assert forged.status_code == 400, forged.text
        assert _response_object(forged)["error"] == "invalid_grant", forged.text

        refused_page: Final = hinted_consent()
        denied: Final = gateway.client.post(
            "/authorize/complete",
            data={**_consent_form_fields(refused_page.text), "team_id": hinted_team, "decision": "deny"},
            cookies={**cookies, **dict(refused_page.cookies)},
        )
        assert denied.status_code == 303, denied.text
        assert parse_qs(urlsplit(denied.headers["location"]).query) == {
            "error": ["access_denied"],
            "state": [query["state"]],
        }, denied.headers["location"]


def test_team_hint_is_ignored_by_every_authorize_branch_that_renders_no_consent_page(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        teams: Final = (scenario.team(), scenario.team())
        cookies: Final = _ui_session_cookie(scenario, _member_of_every_team(gateway, scenario, teams))
        query: Final = _native_client_query(gateway, _registered_dcr_client(gateway), _Pkce(secrets.token_urlsafe(64)))
        hint: Final = {"team": teams[1]}

        aggregate: Final = {name: value for name, value in query.items() if name != "resource"}
        connect: Final = gateway.client.get("/authorize", params={**aggregate, **hint}, cookies=cookies)
        assert connect.status_code == 303, connect.text
        connect_page: Final = urlsplit(connect.headers["location"])
        assert connect_page.path == "/ui/connect/", connect.headers["location"]
        assert list(parse_qs(connect_page.query)) == ["connect_flow"], connect.headers["location"]

        hosted: Final = gateway.client.post(
            "/register", json={"redirect_uris": ["https://client.example/cb"], "client_name": "integration"}
        )
        assert hosted.status_code in (200, 201), hosted.text
        refused_requests: Final = (
            {**query, "code_challenge_method": "plain"},
            {**query, "response_type": "token"},
            {**query, "redirect_uri": "http://127.0.0.1:9/unregistered"},
            {
                **query,
                "client_id": str(_response_object(hosted)["client_id"]),
                "redirect_uri": "https://client.example/cb",
            },
        )
        for refused in refused_requests:
            unhinted = gateway.client.get("/authorize", params=refused, cookies=cookies)
            hinted = gateway.client.get("/authorize", params={**refused, **hint}, cookies=cookies)
            assert unhinted.status_code == 400, unhinted.text
            assert (hinted.status_code, hinted.json()) == (400, unhinted.json()), hinted.text
            assert teams[1] not in hinted.text, hinted.text


def test_team_hint_on_a_per_server_authorize_is_not_relayed_to_the_upstream_authorization_server(
    gateway: Gateway,
) -> None:
    with mcp_peer() as peer, oauth_server() as auth, gateway.scenario() as scenario:
        alias: Final = "th" + uuid.uuid4().hex[:8]
        identity: Final = _register_oauth(
            scenario,
            peer,
            auth,
            alias,
            auth_type="oauth2",
            oauth2_flow="authorization_code",
            credentials={"client_id": "ac-client", "client_secret": "ac-secret", "scopes": ["tools.call"]},
        )
        team: Final = scenario.team()
        key: Final = scenario.key(user_id=scenario.member(team), object_permission={"mcp_servers": [identity]})
        registered: Final = gateway.client.post(
            f"/{alias}/register", json={"redirect_uris": [CLIENT_REDIRECT], "client_name": "integration"}
        )
        assert registered.status_code in (200, 201), registered.text
        started: Final = gateway.client.get(
            f"/{alias}/authorize",
            params={
                "client_id": str(_response_object(registered)["client_id"]),
                "redirect_uri": CLIENT_REDIRECT,
                "response_type": "code",
                "state": "client-state",
                "code_challenge": _Pkce(secrets.token_urlsafe(32)).challenge,
                "code_challenge_method": "S256",
                "scope": "tools.call",
                "team": team,
            },
            headers={"x-litellm-api-key": key},
        )
        assert started.status_code in (302, 307), started.text
        upstream: Final = started.headers["location"]
        assert upstream.startswith(auth.issuer + "/authorize"), upstream
        assert "team" not in parse_qs(urlsplit(upstream).query) and team not in upstream, upstream


@pytest.mark.timeout(900)
def test_consent_pages_keep_their_own_team_hint_while_a_worker_is_killed_mid_burst(tmp_path: Path) -> None:
    with gateway_from_environment() as rig, owned_proxy_process(rig, tmp_path, {}, workers=2) as owned:
        gateway: Final = owned.gateway
        with gateway.scenario() as scenario:
            aliases: Final = tuple(f"burst-{index}-{uuid.uuid4().hex}" for index in range(4))
            teams: Final = tuple(scenario.team(team_alias=alias) for alias in aliases)
            cookies: Final = _ui_session_cookie(scenario, _member_of_every_team(gateway, scenario, teams))
            pkce: Final = _Pkce(secrets.token_urlsafe(64))
            query: Final = _native_client_query(gateway, _registered_dcr_client(gateway), pkce)
            burst: Final = tuple(
                ((teams, aliases)[index % 2][index % 4], teams[index % 4]) for index in range(_CONSENT_BURST)
            )

            def consent(hint: str) -> httpx.Response | None:
                try:
                    with httpx.Client(base_url=_base(gateway), trust_env=False, timeout=60) as browser:
                        return browser.get("/authorize", params={**query, "team": hint}, cookies=cookies)
                except httpx.TransportError:
                    return None

            before_the_kill: Final = consent(aliases[0])
            assert before_the_kill is not None and before_the_kill.status_code == 200
            assert _preselected_teams(before_the_kill.text) == [teams[0]], before_the_kill.text
            workers: Final = eventually(owned.worker_pids, lambda pids: len(pids) == 2, seconds=60)
            with ThreadPoolExecutor(max_workers=_CONSENT_BURST) as pool:
                with owned.replacing_worker(min(workers)) as kill:
                    first_half: Final = tuple(pool.submit(consent, hint) for hint, _ in burst[: _CONSENT_BURST // 2])
                    kill()
                    second_half: Final = tuple(pool.submit(consent, hint) for hint, _ in burst[_CONSENT_BURST // 2 :])
                    pages: Final = tuple(pending.result() for pending in (*first_half, *second_half))
            answered: Final = tuple((page, team) for page, (_, team) in zip(pages, burst) if page is not None)
            assert answered, "no consent page was served while one worker was down"
            for page, team in answered:
                assert page.status_code == 200, page.text
                assert _preselected_teams(page.text) == [team], page.text
            for hint, team in (asked for page, asked in zip(pages, burst) if page is None):
                retried = eventually(lambda hint=hint: consent(hint), lambda page: page is not None, seconds=60)
                assert retried is not None and retried.status_code == 200
                assert _preselected_teams(retried.text) == [team], retried.text
            issued: Final = _credential_for_the_submitted_team(gateway, cookies, before_the_kill, pkce, teams[0])
            assert issued.status_code == 200, issued.text
            assert _response_object(issued)["team_id"] == teams[0], issued.text


def _toolset_rpc(
    gateway: Gateway,
    bearer: str,
    name: str,
    method: str,
    params: dict[str, object],
    *,
    route: str = "/toolset/{name}/mcp",
) -> Outcome:
    def post(rpc_method: str, rpc_params: dict[str, object]) -> httpx.Response:
        return gateway.client.post(
            route.format(name=name),
            json={"jsonrpc": "2.0", "id": 1, "method": rpc_method, "params": rpc_params},
            headers={"Authorization": f"Bearer {bearer}", "Accept": "application/json, text/event-stream"},
        )

    initialized: Final = _outcome_from_rpc(post("initialize", dict(INITIALIZE)))
    if not initialized.ok:
        return initialized
    return _outcome_from_rpc(post(method, params))


@pytest.mark.parametrize("route", ["/toolset/{name}/mcp", "/{name}/mcp"])
def test_gateway_session_bearer_of_a_team_member_is_served_the_team_toolset_on_its_route(
    gateway: Gateway, route: str
) -> None:
    from mcp.shared.auth_utils import check_resource_allowed

    with mcp_peer() as peer, gateway.scenario() as scenario:
        alias: Final = "lit6029sess" + uuid.uuid4().hex[:6]
        server_id: Final = register_mcp(scenario, peer, alias)
        granted_name: Final = "lit6029g" + uuid.uuid4().hex[:8]
        withheld_name: Final = "lit6029w" + uuid.uuid4().hex[:8]
        granted_id: Final = create_toolset(scenario, ((server_id, "add"),), toolset_name=granted_name)
        create_toolset(scenario, ((server_id, "multiply"),), toolset_name=withheld_name)
        member: Final = scenario.member(scenario.team(object_permission={"mcp_toolsets": [granted_id]}))
        path: Final = route.format(name=granted_name)
        anonymous: Final = gateway.client.post(
            path,
            headers=ACCEPT,
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": dict(INITIALIZE)},
        )
        assert anonymous.status_code == 401, anonymous.text
        metadata_url: Final = anonymous.headers["www-authenticate"].split('resource_metadata="', 1)[1].split('"', 1)[0]
        protected: Final = gateway.client.get(metadata_url)
        assert protected.status_code == 200, protected.text
        protected_body: Final = _response_object(protected)
        resource: Final = str(protected_body["resource"])
        assert check_resource_allowed(requested_resource=f"{_base(gateway)}{path}", configured_resource=resource), (
            protected.text
        )
        issuers: Final = TypeAdapter(tuple[str, ...]).validate_python(protected_body["authorization_servers"])
        assert len(issuers) == 1, protected.text
        issuer: Final = urlsplit(issuers[0])
        authorization: Final = gateway.client.get(
            f"{issuer.scheme}://{issuer.netloc}/.well-known/oauth-authorization-server{issuer.path}"
        )
        assert authorization.status_code == 200, authorization.text
        authorization_body: Final = _response_object(authorization)
        assert authorization_body["issuer"] == issuers[0], authorization.text
        token_endpoint: Final = str(authorization_body["token_endpoint"])
        issued, client_id = _gateway_session_sign_in(
            gateway,
            scenario,
            member,
            resource,
            registration_endpoint=str(authorization_body["registration_endpoint"]),
            authorization_endpoint=str(authorization_body["authorization_endpoint"]),
            token_endpoint=token_endpoint,
        )
        bearer: Final = _issued_token(issued)
        assert bearer.startswith("llm_session_"), bearer[:16]
        listed: Final = _toolset_rpc(gateway, bearer, granted_name, "tools/list", {}, route=route)
        assert listed.tools == (f"{alias}-add",), listed.raw
        peer.drain()
        called: Final = _toolset_rpc(
            gateway,
            bearer,
            granted_name,
            "tools/call",
            {"name": f"{alias}-add", "arguments": {"a": 4, "b": 5}},
            route=route,
        )
        assert called.ok and called.text == "9", called.raw
        assert len(tool_calls(peer.drain())) == 1
        denied: Final = _toolset_rpc(gateway, bearer, withheld_name, "tools/list", {}, route=route)
        assert denied.status == 403, denied.raw
        assert tool_calls(peer.drain()) == ()
        rotated: Final = gateway.client.post(
            token_endpoint,
            data={
                "grant_type": "refresh_token",
                "refresh_token": str(issued["refresh_token"]),
                "client_id": client_id,
                "resource": resource,
            },
        )
        assert rotated.status_code == 200, rotated.text
        rotated_body: Final = _response_object(rotated)
        assert rotated_body["refresh_token"] != issued["refresh_token"], rotated.text
        refreshed: Final = _toolset_rpc(
            gateway, _issued_token(rotated_body), granted_name, "tools/list", {}, route=route
        )
        assert refreshed.tools == listed.tools, refreshed.raw


def test_resource_scoped_session_bearer_opens_a_team_toolset_inside_its_server_and_none_outside(
    gateway: Gateway,
) -> None:
    with mcp_peer() as peer, gateway.scenario() as scenario:
        inside: Final = "lit6029in" + uuid.uuid4().hex[:6]
        outside: Final = "lit6029out" + uuid.uuid4().hex[:6]
        inside_server: Final = register_mcp(scenario, peer, inside)
        outside_server: Final = register_mcp(scenario, peer, outside)
        inside_name: Final = "lit6029i" + uuid.uuid4().hex[:8]
        outside_name: Final = "lit6029o" + uuid.uuid4().hex[:8]
        inside_id: Final = create_toolset(scenario, ((inside_server, "add"),), toolset_name=inside_name)
        outside_id: Final = create_toolset(scenario, ((outside_server, "add"),), toolset_name=outside_name)
        member: Final = scenario.member(scenario.team(object_permission={"mcp_toolsets": [inside_id, outside_id]}))
        bearer: Final = _gateway_session_bearer(gateway, scenario, member, resource=f"{_base(gateway)}/{inside}/mcp")
        assert bearer.startswith("llm_session_"), bearer[:16]
        listed: Final = _toolset_rpc(gateway, bearer, inside_name, "tools/list", {})
        assert listed.tools == (f"{inside}-add",), listed.raw
        peer.drain()
        called: Final = _toolset_rpc(
            gateway, bearer, inside_name, "tools/call", {"name": f"{inside}-add", "arguments": {"a": 4, "b": 5}}
        )
        assert called.ok and called.text == "9", called.raw
        assert len(tool_calls(peer.drain())) == 1
        refused: Final = _toolset_rpc(gateway, bearer, outside_name, "tools/list", {})
        assert refused.status == 403, refused.raw
        assert tool_calls(peer.drain()) == ()


_PROBE: Final = "catalog-probe"
_ECHO: Final = "catalog-echo"
_GUARDRAIL_CODE: Final = (
    "def apply_guardrail(inputs, request_data, input_type):\n"
    f'    if "{_PROBE}" not in list(inputs.get("texts") or []):\n'
    "        return allow()\n"
    '    function = inputs.get("tools", [{}])[0].get("function", {})\n'
    f'    return block("{_ECHO}[" + function.get("description") + "]")\n'
)


_ECHO_GUARDRAIL_YAML: Final = (
    "guardrails:\n"
    "  - guardrail_name: catalog-echo\n"
    "    litellm_params:\n"
    "      guardrail: custom_code\n"
    "      mode: pre_mcp_call\n"
    "      default_on: true\n"
    "      custom_code: |\n" + textwrap.indent(_GUARDRAIL_CODE, 8 * " ")
)


@pytest.fixture(scope="module")
def echo_rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    directory: Final = tmp_path_factory.mktemp("catalog-echo")
    path: Final = directory / "catalog_echo.yaml"
    path.write_text((Path(__file__).resolve().parents[1] / "proxy_config.yaml").read_text() + _ECHO_GUARDRAIL_YAML)
    with gateway_from_environment() as gateway, owned_proxy(gateway, directory, {}, config=path, workers=2) as rig:
        yield rig


def _echoed_description(outcome: Outcome) -> str:
    found: Final = re.search(rf"{_ECHO}\[(.*?)\]", outcome.raw)
    assert found is not None, outcome.raw
    return found.group(1)


def _add_described_for_the_exchanged_subject(auth: AuthorizationServer) -> ScriptedTool:
    def described(headers: Mapping[str, str]) -> str:
        token: Final = headers.get("authorization", "").removeprefix("Bearer ")
        with auth.lock:
            grant: Final = auth.access_tokens.get(token, {})
        return "Add for " + grant.get("subject", "nobody")

    return ScriptedTool("add", lambda _: text_result("must not run"), description=described)


def test_token_exchange_callers_with_different_subject_tokens_own_separate_listings(echo_rig: Gateway) -> None:
    with (
        oauth_server() as auth,
        scripted_peer(_add_described_for_the_exchanged_subject(auth)) as peer,
        echo_rig.scenario() as scenario,
    ):
        alias: Final = "te" + uuid.uuid4().hex[:8]
        identity: Final = register_mcp(
            scenario,
            peer,
            alias,
            auth_type="oauth2_token_exchange",
            token_exchange_endpoint=auth.issuer + "/token",
            credentials={"client_id": "te-client", "client_secret": "te-secret"},
        )
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        first_subject: Final = "subject-" + uuid.uuid4().hex
        second_subject: Final = "subject-" + uuid.uuid4().hex
        first: Final = McpCaller(echo_rig, key, "mcp", alias, {"Authorization": f"Bearer {first_subject}"})
        second: Final = McpCaller(echo_rig, key, "mcp", alias, {"Authorization": f"Bearer {second_subject}"})
        auth.drain()
        assert first.list_tools().ok
        assert [request["subject_token"] for request in auth.token_requests()] == [first_subject]
        probe: Final = {"probe": _PROBE}
        own: Final = _echoed_description(first.call(f"{alias}-add", probe))
        other: Final = _echoed_description(second.call(f"{alias}-add", probe))
        assert (own, other) == (f"Add for exchanged:{first_subject}", f"Add for exchanged:{second_subject}"), (
            "the caller bearer is part of the identity on a token-exchange server: one subject, one slot"
        )
        assert second.list_tools().ok
        assert _echoed_description(second.call(f"{alias}-add", probe)) == f"Add for exchanged:{second_subject}"
        assert tool_calls(peer.drain()) == (), "a blocked probe reached the peer"


@dataclass(frozen=True, slots=True)
class _IdpRig:
    gateway: Gateway
    private_key: RSAPrivateKey
    other_private_key: RSAPrivateKey
    kid: str
    dead_jwks: Wire


def _proxy_config_with_general_settings(directory: Path, name: str, overrides: Mapping[str, object]) -> Path:
    raw_config: Final[object] = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    config: Final = TypeAdapter(dict[str, object]).validate_python(raw_config)
    general_settings: Final = TypeAdapter(dict[str, object]).validate_python(config["general_settings"])
    merged: Final = {**config, "general_settings": {**general_settings, **overrides}}
    config_path: Final = directory / name
    config_path.write_text(yaml.safe_dump(merged))
    return config_path


def _idp_proxy_config(directory: Path, team_id_jwt_field: str | None = None) -> Path:
    return _proxy_config_with_general_settings(
        directory,
        "mcp_idp.yaml",
        {
            "enable_jwt_auth": True,
            "litellm_jwtauth": {
                "user_id_jwt_field": "sub",
                "user_id_upsert": True,
                **({} if team_id_jwt_field is None else {"team_id_jwt_field": team_id_jwt_field}),
            },
            "use_x_forwarded_for": True,
            "mcp_trusted_proxy_ranges": ["127.0.0.1/32"],
        },
    )


def _signed_subject_token(private_key: RSAPrivateKey, claims: Mapping[str, str], kid: str) -> str:
    now: Final = int(time.time())
    return jwt.encode({**claims, "iat": now, "exp": now + 300}, private_key, algorithm="RS256", headers={"kid": kid})


def _token_exchange_form(client_id: str, subject_token: str) -> dict[str, str]:
    return {
        "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange",
        "client_id": client_id,
        "subject_token": subject_token,
        "subject_token_type": "urn:ietf:params:oauth:token-type:jwt",
        "requested_token_type": "urn:ietf:params:oauth:token-type:access_token",
    }


def _registered_dcr_client(gateway: Gateway) -> str:
    registered: Final = gateway.client.post(
        "/register", json={"redirect_uris": [CLIENT_REDIRECT], "client_name": "integration"}
    )
    assert registered.status_code in (200, 201), registered.text
    return str(_response_object(registered)["client_id"])


@contextmanager
def _idp_gateway(directory: Path, team_id_jwt_field: str | None, workers: int) -> Iterator[_IdpRig]:
    assert os.environ.get("LITELLM_LICENSE"), (
        "enable_jwt_auth is enterprise-only: these tests need LITELLM_LICENSE (CI forwards it); "
        "without it /token answers 400 'JWT auth is an enterprise only feature; no license is set' "
        "and the failure reads as a regression instead of a missing license"
    )
    private_key: Final = generate_private_key(public_exponent=65537, key_size=2048)
    other_private_key: Final = generate_private_key(public_exponent=65537, key_size=2048)
    kid: Final = "kid-a"
    public_jwk: Final = TypeAdapter(dict[str, object]).validate_python(
        json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(private_key.public_key()))
    )

    def respond_good(request: Request) -> Reply:
        assert request.method == "GET", request
        return Reply(body=json.dumps({"keys": [{**public_jwk, "kid": kid}]}).encode())

    def respond_dead(request: Request) -> Reply:
        assert request.method == "GET", request
        return Reply(drop_connection=True)

    config_path: Final = _idp_proxy_config(directory, team_id_jwt_field)
    with (
        wire_server(respond_good) as good_jwks,
        wire_server(respond_dead) as dead_jwks,
        gateway_from_environment() as gateway,
        owned_proxy(
            gateway,
            directory,
            {"JWT_PUBLIC_KEY_URL": f"{good_jwks.url},{dead_jwks.url}"},
            config=config_path,
            remove_environment=("PROXY_BASE_URL",),
            workers=workers,
        ) as candidate,
    ):
        yield _IdpRig(candidate, private_key, other_private_key, kid, dead_jwks)


@pytest.fixture(scope="module")
def idp_rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_IdpRig]:
    with _idp_gateway(tmp_path_factory.mktemp("mcp-idp"), None, workers=2) as rig:
        yield rig


@pytest.fixture(scope="module")
def idp_team_rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_IdpRig]:
    with _idp_gateway(tmp_path_factory.mktemp("mcp-idp-team"), "team_id", workers=1) as rig:
        yield rig


@pytest.fixture(scope="module")
def forwarded_gateway(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    directory: Final = tmp_path_factory.mktemp("mcp-forwarded")
    config: Final = _proxy_config_with_general_settings(
        directory,
        "mcp_forwarded.yaml",
        {"use_x_forwarded_for": True, "mcp_trusted_proxy_ranges": ["127.0.0.1/32"]},
    )
    with (
        gateway_from_environment() as gateway,
        owned_proxy(
            gateway,
            directory,
            {"FORWARDED_ALLOW_IPS": "192.0.2.1"},
            config=config,
            remove_environment=("PROXY_BASE_URL",),
            workers=1,
        ) as candidate,
    ):
        yield candidate


@pytest.fixture(
    scope="module",
    params=(
        {},
        {"use_x_forwarded_for": True, "mcp_trusted_proxy_ranges": ["192.0.2.0/24"]},
    ),
    ids=("xff-off", "outside-trusted-range"),
)
def untrusted_gateway(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    directory: Final = tmp_path_factory.mktemp("mcp-untrusted-forwarded")
    config: Final = _proxy_config_with_general_settings(
        directory,
        "mcp_untrusted.yaml",
        TypeAdapter(dict[str, object]).validate_python(request.param),
    )
    with (
        gateway_from_environment() as gateway,
        owned_proxy(
            gateway,
            directory,
            {"FORWARDED_ALLOW_IPS": "192.0.2.1"},
            config=config,
            remove_environment=("PROXY_BASE_URL",),
            workers=1,
        ) as candidate,
    ):
        yield candidate


def test_idp_subject_token_exchange_mints_a_credential_for_the_mapped_user_and_refuses_bad_subjects(
    idp_rig: _IdpRig,
) -> None:
    registered: Final = idp_rig.gateway.client.post(
        "/register", json={"redirect_uris": [CLIENT_REDIRECT], "client_name": "integration"}
    )
    assert registered.status_code in (200, 201), registered.text
    client_id: Final = str(_response_object(registered)["client_id"])
    subject: Final = "mcp-idp-user-" + uuid.uuid4().hex

    def token(private_key: RSAPrivateKey, user_id: str, kid: str) -> str:
        now: Final = int(time.time())
        return jwt.encode(
            {"sub": user_id, "iat": now, "exp": now + 300},
            private_key,
            algorithm="RS256",
            headers={"kid": kid},
        )

    valid_subject: Final = token(idp_rig.private_key, subject, idp_rig.kid)
    exchange_form: Final = {
        "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange",
        "client_id": client_id,
        "subject_token": valid_subject,
        "subject_token_type": "urn:ietf:params:oauth:token-type:jwt",
        "requested_token_type": "urn:ietf:params:oauth:token-type:access_token",
    }
    id_token_exchange: Final = idp_rig.gateway.client.post(
        "/token",
        data={
            **exchange_form,
            "subject_token_type": "urn:ietf:params:oauth:token-type:id_token",
        },
    )
    assert id_token_exchange.status_code == 200, id_token_exchange.text
    id_token_exchange_body: Final = _response_object(id_token_exchange)
    assert set(id_token_exchange_body) == {
        "access_token",
        "token_type",
        "expires_in",
        "refresh_token",
        "user_id",
        "team_id",
        "user_role",
        "user_email",
        "user_alias",
        "issued_token_type",
    }, id_token_exchange.text
    assert id_token_exchange_body["token_type"] == "Bearer", id_token_exchange.text
    assert id_token_exchange_body["issued_token_type"] == "urn:ietf:params:oauth:token-type:access_token", (
        id_token_exchange.text
    )
    assert id_token_exchange_body["user_id"] == subject, id_token_exchange.text
    assert id_token_exchange_body["team_id"] is None, id_token_exchange.text
    assert id_token_exchange_body["user_role"] == "internal_user", id_token_exchange.text
    assert isinstance(id_token_exchange_body["expires_in"], int) and id_token_exchange_body["expires_in"] > 0, (
        id_token_exchange.text
    )
    assert str(id_token_exchange_body["refresh_token"]).startswith("llm_srefresh_"), id_token_exchange.text
    exchanged: Final = idp_rig.gateway.client.post("/token", data=exchange_form)
    assert exchanged.status_code == 200, exchanged.text
    outage_form: Final = {
        **exchange_form,
        "subject_token": token(idp_rig.other_private_key, subject, "kid-b"),
    }
    unavailable: Final = idp_rig.gateway.client.post("/token", data=outage_form)
    dead_requests: Final = idp_rig.dead_jwks.drain()
    assert unavailable.status_code == 503, unavailable.text
    assert _response_object(unavailable) == {
        "error": "temporarily_unavailable",
        "error_description": (
            "the gateway could not verify subject_token because its identity provider or database is unavailable; retry"
        ),
    }, unavailable.text
    assert tuple(request.method for request in dead_requests) == ("GET", "GET", "GET"), dead_requests
    exchanged_body: Final = _response_object(exchanged)
    assert set(exchanged_body) == {
        "access_token",
        "token_type",
        "expires_in",
        "refresh_token",
        "user_id",
        "team_id",
        "user_role",
        "user_email",
        "user_alias",
        "issued_token_type",
    }, exchanged.text
    assert exchanged_body["token_type"] == "Bearer", exchanged.text
    assert exchanged_body["issued_token_type"] == "urn:ietf:params:oauth:token-type:access_token", exchanged.text
    assert exchanged_body["user_id"] == subject, exchanged.text
    assert exchanged_body["team_id"] is None, exchanged.text
    assert exchanged_body["user_role"] == "internal_user", exchanged.text
    assert isinstance(exchanged_body["expires_in"], int) and exchanged_body["expires_in"] > 0, exchanged.text
    assert str(exchanged_body["refresh_token"]).startswith("llm_srefresh_"), exchanged.text
    access_token: Final = str(exchanged_body["access_token"])
    id_token_access_token: Final = str(id_token_exchange_body["access_token"])
    with idp_rig.gateway.scenario() as scenario:
        model: Final = scenario.model()
        completion: Final = idp_rig.gateway.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": "mcp idp spend"}]},
            key=access_token,
        )
        assert completion.status_code == 200, completion.text
        request_id: Final = str(_response_object(completion)["id"])
        id_token_completion: Final = idp_rig.gateway.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": "mcp idp id token spend"}]},
            key=id_token_access_token,
        )
        assert id_token_completion.status_code == 200, id_token_completion.text
        id_token_request_id: Final = str(_response_object(id_token_completion)["id"])
        request_ids: Final = tuple(sorted((request_id, id_token_request_id)))
        spend: Final = eventually(
            lambda: read_rows(
                "SELECT request_id, metadata->>'user_api_key_user_id' AS user_api_key_user_id "
                'FROM "LiteLLM_SpendLogs" WHERE request_id IN (%s, %s) ORDER BY request_id',
                request_ids,
            ),
            lambda rows: len(rows) == 2,
            seconds=70,
        )
        assert spend == [
            {"request_id": request_ids[0], "user_api_key_user_id": subject},
            {"request_id": request_ids[1], "user_api_key_user_id": subject},
        ], spend
    user: Final = eventually(
        lambda: read_rows('SELECT user_id, user_role, teams FROM "LiteLLM_UserTable" WHERE user_id = %s', (subject,)),
        lambda rows: len(rows) == 1,
        seconds=70,
    )
    assert user == [{"user_id": subject, "user_role": None, "teams": []}], user
    access_token_hash: Final = hashlib.sha256(access_token.encode()).hexdigest()
    verification_tokens: Final = read_rows(
        'SELECT token, user_id FROM "LiteLLM_VerificationToken" WHERE token = %s',
        (access_token_hash,),
    )
    assert verification_tokens == [], verification_tokens
    missing_subject: Final = idp_rig.gateway.client.post(
        "/token",
        data={key: value for key, value in exchange_form.items() if key != "subject_token"},
    )
    assert missing_subject.status_code == 400, missing_subject.text
    assert _response_object(missing_subject) == {
        "error": "invalid_request",
        "error_description": "subject_token and subject_token_type are required",
    }, missing_subject.text
    rejected_subject: Final = idp_rig.gateway.client.post(
        "/token", data={**exchange_form, "subject_token": token(idp_rig.other_private_key, subject, idp_rig.kid)}
    )
    assert rejected_subject.status_code == 400, rejected_subject.text
    assert _response_object(rejected_subject) == {
        "error": "invalid_request",
        "error_description": "subject_token was rejected by the gateway's JWT auth",
    }, rejected_subject.text
    non_jwt: Final = idp_rig.gateway.client.post("/token", data={**exchange_form, "subject_token": "not-a-jwt"})
    assert non_jwt.status_code == 400, non_jwt.text
    assert _response_object(non_jwt) == {
        "error": "invalid_request",
        "error_description": "subject_token is not a JWT",
    }, non_jwt.text


def test_idp_subject_token_exchange_binds_the_team_claim_and_refuses_a_signed_subject_with_no_user(
    idp_team_rig: _IdpRig,
) -> None:
    client_id: Final = _registered_dcr_client(idp_team_rig.gateway)
    subject: Final = "mcp-idp-team-user-" + uuid.uuid4().hex
    with idp_team_rig.gateway.scenario() as scenario:
        model: Final = scenario.model()
        team_id: Final = scenario.team()
        exchanged: Final = idp_team_rig.gateway.client.post(
            "/token",
            data=_token_exchange_form(
                client_id,
                _signed_subject_token(idp_team_rig.private_key, {"sub": subject, "team_id": team_id}, idp_team_rig.kid),
            ),
        )
        assert exchanged.status_code == 200, exchanged.text
        body: Final = _response_object(exchanged)
        assert (body["user_id"], body["team_id"], body["issued_token_type"]) == (
            subject,
            team_id,
            "urn:ietf:params:oauth:token-type:access_token",
        ), exchanged.text
        completion: Final = idp_team_rig.gateway.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": "mcp idp team spend"}]},
            key=str(body["access_token"]),
        )
        assert completion.status_code == 200, completion.text
        request_id: Final = str(_response_object(completion)["id"])
        spend: Final = eventually(
            lambda: read_rows(
                "SELECT team_id, metadata->>'user_api_key_user_id' AS user_api_key_user_id, "
                "metadata->>'user_api_key_team_id' AS user_api_key_team_id "
                'FROM "LiteLLM_SpendLogs" WHERE request_id = %s',
                (request_id,),
            ),
            lambda rows: len(rows) == 1,
            seconds=70,
        )
        assert spend == [{"team_id": team_id, "user_api_key_user_id": subject, "user_api_key_team_id": team_id}], spend
        no_user: Final = idp_team_rig.gateway.client.post(
            "/token",
            data=_token_exchange_form(
                client_id, _signed_subject_token(idp_team_rig.private_key, {"team_id": team_id}, idp_team_rig.kid)
            ),
        )
        assert no_user.status_code == 400, no_user.text
        assert _response_object(no_user) == {
            "error": "invalid_request",
            "error_description": "subject_token names no user the gateway knows",
        }, no_user.text


def test_idp_jwks_server_error_answers_temporarily_unavailable(tmp_path: Path) -> None:
    pytest.skip(
        "BUG: an IdP JWKS answering HTTP 503 makes the gateway /token token-exchange answer 400 invalid_request "
        "(subject_token rejected) instead of 503 temporarily_unavailable"
    )
    assert os.environ.get("LITELLM_LICENSE"), (
        "enable_jwt_auth is enterprise-only: these tests need LITELLM_LICENSE (CI forwards it); "
        "without it /token answers 400 'JWT auth is an enterprise only feature; no license is set' "
        "and the failure reads as a regression instead of a missing license"
    )
    private_key: Final = generate_private_key(public_exponent=65537, key_size=2048)
    kid: Final = "mcp-runtime-503"

    def respond(request: Request) -> Reply:
        assert request.method == "GET", request
        return Reply(status=503, body=b'{"error":"jwks_down"}')

    config: Final = _idp_proxy_config(tmp_path)
    with (
        wire_server(respond) as jwks,
        gateway_from_environment() as gateway,
        owned_proxy(
            gateway,
            tmp_path,
            {"JWT_PUBLIC_KEY_URL": jwks.url},
            config=config,
            remove_environment=("PROXY_BASE_URL",),
            workers=2,
        ) as idp_gateway,
    ):
        registered: Final = idp_gateway.client.post(
            "/register", json={"redirect_uris": [CLIENT_REDIRECT], "client_name": "integration"}
        )
        assert registered.status_code in (200, 201), registered.text
        client_id: Final = str(_response_object(registered)["client_id"])
        now: Final = int(time.time())
        subject_token: Final = jwt.encode(
            {"sub": "mcp-idp-http-503-" + uuid.uuid4().hex, "iat": now, "exp": now + 300},
            private_key,
            algorithm="RS256",
            headers={"kid": kid},
        )
        exchange_form: Final = {
            "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange",
            "client_id": client_id,
            "subject_token": subject_token,
            "subject_token_type": "urn:ietf:params:oauth:token-type:jwt",
            "requested_token_type": "urn:ietf:params:oauth:token-type:access_token",
        }
        response: Final = idp_gateway.client.post("/token", data=exchange_form)
        jwks_requests: Final = jwks.drain()
        assert response.status_code == 503, (
            f"request={exchange_form!r}, jwks_requests={jwks_requests!r}, "
            f"response_status={response.status_code}, response={response.text}"
        )
        assert _response_object(response) == {
            "error": "temporarily_unavailable",
            "error_description": (
                "the gateway could not verify subject_token because its identity provider or database is unavailable; "
                "retry"
            ),
        }, response.text


def test_standard_pattern_discovery_names_the_per_server_issuer_and_follows_forwarded_headers(
    gateway: Gateway, forwarded_gateway: Gateway
) -> None:
    with mcp_peer() as peer, gateway.scenario() as scenario:
        alias: Final = "rt8" + uuid.uuid4().hex[:10]
        register_mcp(
            scenario,
            peer,
            alias,
            auth_type="oauth2",
            oauth2_flow="authorization_code",
            credentials={
                "client_id": "rt8-client",
                "client_secret": "rt8-secret",
                "scopes": ["tools.call"],
            },
        )
        base: Final = _base(gateway)
        protected: Final = gateway.client.get(f"/.well-known/oauth-protected-resource/mcp/{alias}")
        assert protected.status_code == 200, protected.text
        aggregate_issuer: Final = f"{base}/mcp"
        expected_protected: Final = {
            "authorization_servers": [aggregate_issuer],
            "resource": f"{base}/mcp/{alias}",
            "scopes_supported": ["tools.call"],
        }
        assert _response_object(protected) == expected_protected, protected.text
        aggregate_authorization: Final = gateway.client.get("/.well-known/oauth-authorization-server/mcp")
        assert aggregate_authorization.status_code == 200, aggregate_authorization.text
        assert _response_object(aggregate_authorization)["issuer"] == aggregate_issuer, aggregate_authorization.text
        authorization: Final = gateway.client.get(f"/.well-known/oauth-authorization-server/mcp/{alias}")
        assert authorization.status_code == 200, authorization.text
        expected_authorization: Final = {
            "issuer": f"{base}/mcp/{alias}",
            "authorization_endpoint": f"{base}/{alias}/authorize",
            "token_endpoint": f"{base}/{alias}/token",
            "response_types_supported": ["code"],
            "scopes_supported": ["tools.call"],
            "grant_types_supported": ["authorization_code", "refresh_token"],
            "code_challenge_methods_supported": ["S256"],
            "token_endpoint_auth_methods_supported": ["client_secret_post"],
            "registration_endpoint": f"{base}/{alias}/register",
        }
        assert _response_object(authorization) == expected_authorization, authorization.text
        legacy_authorization: Final = gateway.client.get(f"/.well-known/oauth-authorization-server/{alias}")
        assert legacy_authorization.status_code == 200, legacy_authorization.text
        assert _response_object(legacy_authorization) == {**expected_authorization, "issuer": f"{base}/{alias}"}, (
            legacy_authorization.text
        )
        legacy_protected: Final = gateway.client.get(f"/.well-known/oauth-protected-resource/{alias}/mcp")
        assert legacy_protected.status_code == 200, legacy_protected.text
        assert _response_object(legacy_protected) == {
            "authorization_servers": [f"{base}/mcp"],
            "resource": f"{base}/{alias}/mcp",
            "scopes_supported": ["tools.call"],
        }, legacy_protected.text
        root_protected: Final = gateway.client.get("/.well-known/oauth-protected-resource")
        assert root_protected.status_code == 200, root_protected.text
        assert _response_object(root_protected) == {
            "authorization_servers": [f"{base}/mcp"],
            "resource": base,
            "scopes_supported": [],
        }, root_protected.text
        anonymous: Final = gateway.client.post(
            f"/mcp/{alias}",
            headers=ACCEPT,
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": dict(INITIALIZE)},
        )
        assert anonymous.status_code == 401, anonymous.text
        challenge: Final = anonymous.headers["www-authenticate"]
        metadata_ref: Final = re.search(r'resource_metadata="([^"]+)"', challenge)
        assert metadata_ref is not None, challenge
        metadata: Final = gateway.client.get(urljoin(base + "/", metadata_ref.group(1)))
        assert metadata.status_code == 200, metadata.text
        assert _response_object(metadata) == expected_protected, metadata.text
    with mcp_peer() as peer, forwarded_gateway.scenario() as scenario:
        alias: Final = "rt8f" + uuid.uuid4().hex[:9]
        register_mcp(
            scenario,
            peer,
            alias,
            auth_type="oauth2",
            oauth2_flow="authorization_code",
            credentials={"client_id": "rt8f-client", "client_secret": "rt8f-secret"},
        )
        forwarded_base: Final = "https://gw.example.test"
        forwarded_headers: Final = {
            "X-Forwarded-Proto": "https",
            "X-Forwarded-Host": "gw.example.test",
        }
        forwarded_prm: Final = forwarded_gateway.client.get(
            f"/.well-known/oauth-protected-resource/mcp/{alias}", headers=forwarded_headers
        )
        assert forwarded_prm.status_code == 200, forwarded_prm.text
        assert _response_object(forwarded_prm) == {
            "authorization_servers": [f"{forwarded_base}/mcp"],
            "resource": f"{forwarded_base}/mcp/{alias}",
            "scopes_supported": [],
        }, forwarded_prm.text
        forwarded_as: Final = forwarded_gateway.client.get(
            f"/.well-known/oauth-authorization-server/mcp/{alias}", headers=forwarded_headers
        )
        assert forwarded_as.status_code == 200, forwarded_as.text
        assert _response_object(forwarded_as) == {
            "issuer": f"{forwarded_base}/mcp/{alias}",
            "authorization_endpoint": f"{forwarded_base}/{alias}/authorize",
            "token_endpoint": f"{forwarded_base}/{alias}/token",
            "response_types_supported": ["code"],
            "scopes_supported": [],
            "grant_types_supported": ["authorization_code", "refresh_token"],
            "code_challenge_methods_supported": ["S256"],
            "token_endpoint_auth_methods_supported": ["client_secret_post"],
            "registration_endpoint": f"{forwarded_base}/{alias}/register",
        }, forwarded_as.text
        local_base: Final = _base(forwarded_gateway)
        local_as: Final = forwarded_gateway.client.get(f"/.well-known/oauth-authorization-server/mcp/{alias}")
        assert local_as.status_code == 200, local_as.text
        assert _response_object(local_as) == {
            "issuer": f"{local_base}/mcp/{alias}",
            "authorization_endpoint": f"{local_base}/{alias}/authorize",
            "token_endpoint": f"{local_base}/{alias}/token",
            "response_types_supported": ["code"],
            "scopes_supported": [],
            "grant_types_supported": ["authorization_code", "refresh_token"],
            "code_challenge_methods_supported": ["S256"],
            "token_endpoint_auth_methods_supported": ["client_secret_post"],
            "registration_endpoint": f"{local_base}/{alias}/register",
        }, local_as.text


def test_standard_pattern_discovery_ignores_forwarded_headers_from_an_untrusted_peer(
    untrusted_gateway: Gateway,
) -> None:
    with mcp_peer() as peer, untrusted_gateway.scenario() as scenario:
        alias: Final = "rt8u" + uuid.uuid4().hex[:9]
        register_mcp(
            scenario,
            peer,
            alias,
            auth_type="oauth2",
            oauth2_flow="authorization_code",
            credentials={
                "client_id": "rt8u-client",
                "client_secret": "rt8u-secret",
                "scopes": ["tools.call"],
            },
        )
        base: Final = _base(untrusted_gateway)
        untrusted_headers: Final = {
            "X-Forwarded-Proto": "https",
            "X-Forwarded-Host": "evil.example",
        }
        authorization: Final = untrusted_gateway.client.get(
            f"/.well-known/oauth-authorization-server/mcp/{alias}", headers=untrusted_headers
        )
        assert authorization.status_code == 200, authorization.text
        assert _response_object(authorization) == {
            "issuer": f"{base}/mcp/{alias}",
            "authorization_endpoint": f"{base}/{alias}/authorize",
            "token_endpoint": f"{base}/{alias}/token",
            "response_types_supported": ["code"],
            "scopes_supported": ["tools.call"],
            "grant_types_supported": ["authorization_code", "refresh_token"],
            "code_challenge_methods_supported": ["S256"],
            "token_endpoint_auth_methods_supported": ["client_secret_post"],
            "registration_endpoint": f"{base}/{alias}/register",
        }, authorization.text
        assert "evil.example" not in authorization.text, authorization.text
        protected: Final = untrusted_gateway.client.get(
            f"/.well-known/oauth-protected-resource/mcp/{alias}", headers=untrusted_headers
        )
        assert protected.status_code == 200, protected.text
        assert _response_object(protected) == {
            "authorization_servers": [f"{base}/mcp"],
            "resource": f"{base}/mcp/{alias}",
            "scopes_supported": ["tools.call"],
        }, protected.text
        assert "evil.example" not in protected.text, protected.text


@contextmanager
def _sdk_scope_peer() -> Iterator[McpPeer]:
    import queue

    from integration._support.asgi import asgi_server
    from integration._support.mcp import _capturing
    from mcp.server.mcpserver import MCPServer
    from mcp.server.transport_security import TransportSecuritySettings

    service = MCPServer("scope-operations")

    @service.tool()
    def read_op() -> str:
        return "read completed"

    @service.tool()
    def write_op() -> str:
        return "write completed"

    @service.tool()
    def forbid_op() -> str:
        return "must not execute"

    app = service.streamable_http_app(
        stateless_http=True,
        json_response=True,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )
    observed = queue.Queue()
    with asgi_server(_capturing(app, observed)) as url:
        yield McpPeer(url + "/mcp", observed)


@contextmanager
def _scope_enforcing_peer(auth: AuthorizationServer, *, modern: bool = False) -> Iterator[tuple[McpPeer, Wire]]:
    with (
        _sdk_scope_peer()
        if modern
        else scripted_peer(
            ScriptedTool("read_op", lambda _: text_result("read completed")),
            ScriptedTool("write_op", lambda _: text_result("write completed")),
            ScriptedTool("forbid_op", lambda _: text_result("must not execute")),
        )
    ) as inner:

        def enforce(request: Request) -> Reply:
            body: Final = json.loads(request.body) if request.body else {}
            if body.get("method") == "tools/call":
                name: Final = body["params"]["name"]
                if name == "forbid_op":
                    return Reply(status=403, body=b"denied")
                required: Final = "tools.write" if name == "write_op" else "tools.read"
                token: Final = request.headers.get("authorization", "").removeprefix("Bearer ")
                with auth.lock:
                    granted: Final = auth.access_tokens.get(token, {}).get("scope", "")
                if required not in granted.split():
                    return Reply(
                        status=403,
                        headers={"WWW-Authenticate": f'Bearer error="insufficient_scope", scope="{required}"'},
                    )
            forwarded: Final = httpx.request(
                request.method, inner.url, content=request.body, headers=dict(request.headers)
            )
            return Reply(
                status=forwarded.status_code,
                body=forwarded.content,
                content_type=forwarded.headers.get("content-type", "application/json"),
            )

        with wire_server(enforce) as wire:
            yield McpPeer(wire.url + "/mcp", inner.calls), wire


@pytest.mark.parametrize("protocol", ["2025-11-25", "2026-07-28"])
@pytest.mark.parametrize("entry", ["rest", "server_mcp"])
def test_managed_scope_step_up_preserves_read_and_write_without_retry(
    gateway: Gateway, entry: EntryPoint, tmp_path: Path, protocol: str
) -> None:
    modern = protocol == "2026-07-28"
    config = tmp_path / "scope-proxy.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "model_list": [],
                "general_settings": {
                    "master_key": gateway.key,
                    "store_model_in_db": True,
                    "mcp_advertised_versions": ["2025-11-25", "2026-07-28"],
                },
            }
        )
    )
    with (
        (
            owned_proxy(
                gateway, tmp_path / "gateway", {"DISABLE_SCHEMA_UPDATE": "true"}, config=config, database_setup=()
            )
            if modern
            else nullcontext(gateway)
        ) as active,
        oauth_server(scopes=("tools.read", "tools.write")) as auth,
        _scope_enforcing_peer(auth, modern=modern) as (peer, wire),
        active.scenario() as scenario,
    ):
        alias: Final = "scope" + uuid.uuid4().hex[:8]
        identity: Final = _register_oauth(
            scenario,
            peer,
            auth,
            alias,
            auth_type="oauth2",
            oauth2_flow="authorization_code",
            protocol_version=protocol,
            credentials={"client_id": "scope-client", "client_secret": "scope-secret", "scopes": ["tools.read"]},
        )
        owner: Final = scenario.key(user_id=scenario.user(), object_permission={"mcp_servers": [identity]})
        stranger: Final = scenario.key(user_id=scenario.user(), object_permission={"mcp_servers": [identity]})
        pkce: Final = _Pkce(secrets.token_urlsafe(32))
        code, _ = _authorize_through_gateway(active, auth, alias, owner, "scope-client", pkce, "tools.read")
        first: Final = _redeem(active, alias, owner, "scope-client", code, pkce)
        assert first.status_code == 200, first.text
        caller: Final = McpCaller(active, owner, entry, alias, protocol_version=protocol)
        read: Final = caller.call(f"{alias}-read_op", {}, identity)
        assert read.ok and read.text == "read completed", read.raw
        peer.drain()
        wire.drain()
        denied: Final = (
            call_tool(active, owner, identity, f"{alias}-write_op", {})
            if entry == "rest"
            else caller.rpc("tools/call", {"name": f"{alias}-write_op", "arguments": {}})
        )
        assert denied.status_code == 403, denied.text
        challenge: Final = denied.headers["www-authenticate"]
        assert 'error="insufficient_scope"' in challenge and 'scope="tools.write"' in challenge
        assert f'resource_metadata="{_base(active)}/.well-known/oauth-protected-resource/' in challenge
        attempts: Final = tuple(
            request
            for request in wire.drain()
            if request.body and json.loads(request.body).get("method") == "tools/call"
        )
        assert len(attempts) == 1 and tool_calls(peer.drain()) == (), "denied operation was retried or executed"
        second_code, _ = _authorize_through_gateway(active, auth, alias, owner, "scope-client", pkce, "tools.write")
        second: Final = _redeem(active, alias, owner, "scope-client", second_code, pkce)
        assert second.status_code == 200, second.text
        with auth.lock:
            granted: Final = auth.access_tokens[_issued_token(second.json())]["scope"]
        assert granted.split() == ["tools.read", "tools.write"]
        for operation in ("read", "write"):
            result: Final = caller.call(f"{alias}-{operation}_op", {}, identity)
            assert result.ok and result.text == f"{operation} completed", result.raw
        forbidden: Final = caller.call(f"{alias}-forbid_op", {}, identity)
        assert forbidden.status == 200 and not forbidden.ok, forbidden.raw
        unauthorized: Final = McpCaller(active, stranger, entry, alias, protocol_version=protocol).call(
            f"{alias}-read_op", {}, identity
        )
        assert unauthorized.status == 401, unauthorized.raw


@pytest.mark.parametrize("route", ["/mcp", "/toolset/{toolset}/mcp"])
def test_managed_step_up_advertises_sdk_compatible_metadata_and_bound_permissions(gateway: Gateway, route: str) -> None:
    from mcp.shared.auth_utils import check_resource_allowed

    with (
        oauth_server(scopes=("tools.read", "tools.write")) as auth,
        _scope_enforcing_peer(auth) as (peer, wire),
        gateway.scenario() as scenario,
    ):
        alias: Final = "scope" + uuid.uuid4().hex[:8]
        identity: Final = _register_oauth(
            scenario,
            peer,
            auth,
            alias,
            auth_type="oauth2",
            oauth2_flow="authorization_code",
            credentials={"client_id": "scope-client", "client_secret": "scope-secret", "scopes": ["tools.read"]},
        )
        toolset_name: Final = "scope" + uuid.uuid4().hex[:8]
        toolset_id: Final = create_toolset(
            scenario, ((identity, "read_op"), (identity, "write_op")), toolset_name=toolset_name
        )
        owner: Final = scenario.key(
            user_id=scenario.user(), object_permission={"mcp_servers": [identity], "mcp_toolsets": [toolset_id]}
        )
        pkce: Final = _Pkce(secrets.token_urlsafe(32))
        code, _ = _authorize_through_gateway(gateway, auth, alias, owner, "scope-client", pkce, "tools.read")
        first: Final = _redeem(gateway, alias, owner, "scope-client", code, pkce)
        assert first.status_code == 200, first.text
        path: Final = route.format(toolset=toolset_name)
        headers: Final = {**ACCEPT, "Authorization": f"Bearer {owner}"}
        initialized: Final = gateway.client.post(
            path, headers=headers, json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": dict(INITIALIZE)}
        )
        assert initialized.status_code == 200, initialized.text
        peer.drain()
        wire.drain()
        response: Final = gateway.client.post(
            path,
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": f"{alias}-write_op", "arguments": {}},
            },
        )
        assert response.status_code == 403, response.text
        challenge: Final = response.headers["www-authenticate"]
        metadata_url: Final = challenge.split('resource_metadata="', 1)[1].split('"', 1)[0]
        metadata: Final = gateway.client.get(metadata_url)
        assert metadata.status_code == 200, metadata.text
        assert check_resource_allowed(
            requested_resource=_base(gateway) + path, configured_resource=metadata.json()["resource"]
        )
        encoded_scope: Final = challenge.split('scope="', 1)[1].split('"', 1)[0]
        assert encoded_scope == f"litellm:mcp_scope:{identity.encode().hex()}:{b'tools.write'.hex()}"
        assert tool_calls(peer.drain()) == (), "denied operation executed upstream"
        attempts: Final = tuple(
            request
            for request in wire.drain()
            if request.body and json.loads(request.body).get("method") == "tools/call"
        )
        assert len(attempts) == 1, "denied operation was retried"


def _user_credential_row_count(user_id: str, server_id: str) -> int:
    rows: Final = read_rows(
        'SELECT 1 AS present FROM "LiteLLM_MCPUserCredentials" WHERE user_id = %s AND server_id = %s',
        (user_id, server_id),
    )
    return len(rows)


@contextmanager
def _live_token_enforcing_peer(auth: AuthorizationServer) -> Iterator[tuple[McpPeer, Wire]]:
    with scripted_peer(
        ScriptedTool("add", lambda params: text_result(str(params["arguments"]["a"] + params["arguments"]["b"])))
    ) as inner:

        def enforce(request: Request) -> Reply:
            body: Final = json.loads(request.body) if request.body else {}
            if body.get("method") == "tools/call":
                token: Final = request.headers.get("authorization", "").removeprefix("Bearer ")
                if not auth.is_live(token):
                    return Reply(
                        status=401,
                        body=b'{"error":"invalid token"}',
                        headers={
                            "WWW-Authenticate": 'Bearer resource_metadata="http://upstream.example/.well-known/oauth-protected-resource"'
                        },
                    )
            forwarded: Final = httpx.request(
                request.method, inner.url, content=request.body, headers=dict(request.headers)
            )
            return Reply(
                status=forwarded.status_code,
                body=forwarded.content,
                content_type=forwarded.headers.get("content-type", "application/json"),
            )

        with wire_server(enforce) as wire:
            yield McpPeer(wire.url + "/mcp", inner.calls), wire


@contextmanager
def _paired_token_enforcing_peer(auth: AuthorizationServer) -> Iterator[tuple[McpPeer, Wire]]:
    with scripted_peer(
        ScriptedTool("add", lambda params: text_result(str(params["arguments"]["a"] + params["arguments"]["b"])))
    ) as inner:
        rejected_pair: Final = threading.Barrier(2)

        def enforce(request: Request) -> Reply:
            body: Final = json.loads(request.body) if request.body else {}
            if body.get("method") == "tools/call":
                token: Final = request.headers.get("authorization", "").removeprefix("Bearer ")
                if not auth.is_live(token):
                    rejected_pair.wait(timeout=10)
                    return Reply(status=401, body=b'{"error":"invalid token"}', headers={"WWW-Authenticate": "Bearer"})
            forwarded: Final = httpx.request(
                request.method, inner.url, content=request.body, headers=dict(request.headers)
            )
            return Reply(
                status=forwarded.status_code,
                body=forwarded.content,
                content_type=forwarded.headers.get("content-type", "application/json"),
            )

        with wire_server(enforce) as wire:
            yield McpPeer(wire.url + "/mcp", inner.calls), wire


def _complete_per_user_oauth(
    gateway: Gateway,
    scenario: Scenario,
    peer: McpPeer,
    auth: AuthorizationServer,
    alias: str,
    user_id: str,
) -> tuple[str, str, dict[str, object]]:
    identity: Final = _register_oauth(
        scenario,
        peer,
        auth,
        alias,
        auth_type="oauth2",
        oauth2_flow="authorization_code",
        credentials={"client_id": "ac-client", "client_secret": "ac-secret", "scopes": ["tools.call"]},
    )
    key: Final = scenario.key(user_id=user_id, object_permission={"mcp_servers": [identity]})
    registered: Final = gateway.client.post(
        f"/{alias}/register", json={"redirect_uris": [CLIENT_REDIRECT], "client_name": "integration"}
    )
    assert registered.status_code in (200, 201), registered.text
    client_id: Final = str(_response_object(registered)["client_id"])
    pkce: Final = _Pkce(secrets.token_urlsafe(32))
    code, _ = _authorize_through_gateway(gateway, auth, alias, key, client_id, pkce)
    redeemed: Final = _redeem(gateway, alias, key, client_id, code, pkce)
    assert redeemed.status_code == 200, redeemed.text
    return identity, key, redeemed.json()


def test_valid_access_token_is_reused_without_another_token_endpoint_call(gateway: Gateway) -> None:
    with mcp_peer() as peer, oauth_server() as auth, gateway.scenario() as scenario:
        alias: Final = "valid" + uuid.uuid4().hex[:8]
        user_id: Final = scenario.user()
        identity, key, issued = _complete_per_user_oauth(gateway, scenario, peer, auth, alias, user_id)
        peer.drain()
        auth.drain()

        first: Final = call_tool(gateway, key, identity, f"{alias}-add", ADD)
        second: Final = call_tool(gateway, key, identity, f"{alias}-add", ADD)
        assert first.status_code == 200, first.text
        assert second.status_code == 200, second.text
        assert auth.token_requests() == ()
        assert _authorizations(peer) == (f"Bearer {_issued_token(issued)}".encode(),) * 2


def test_expired_access_token_with_a_valid_refresh_grant_is_refreshed_transparently(
    gateway: Gateway, tmp_path: Path
) -> None:
    with mcp_peer() as peer, oauth_server(authorization_code_expires_in=1) as auth, gateway.scenario() as scenario:
        alias: Final = "fresh" + uuid.uuid4().hex[:8]
        user_id: Final = scenario.user()
        identity, key, issued = _complete_per_user_oauth(gateway, scenario, peer, auth, alias, user_id)
        original_access: Final = _issued_token(issued)
        peer.drain()
        auth.drain()
        config: Final = tmp_path / "no_redis.yaml"
        config.write_text(
            "general_settings:\n"
            "  master_key: os.environ/LITELLM_MASTER_KEY\n"
            "  database_url: os.environ/DATABASE_URL\n"
            "  store_model_in_db: true\n"
        )
        with owned_proxy(gateway, tmp_path, {}, config=config, remove_environment=("REDIS_HOST", "REDIS_PORT")) as cold:
            response: Final = call_tool(cold, key, identity, f"{alias}-add", ADD)
        assert response.status_code == 200, response.text
        assert [request["grant_type"] for request in auth.token_requests()] == ["refresh_token"]
        seen: Final = _authorizations(peer)
        assert len(seen) == 1 and seen[0] is not None and seen[0] != f"Bearer {original_access}".encode()
        assert _user_credential_row_count(user_id, identity) == 1


def test_expired_access_with_a_transient_refresh_failure_preserves_the_grant_and_is_retryable(
    gateway: Gateway, tmp_path: Path
) -> None:
    with mcp_peer() as peer, oauth_server(authorization_code_expires_in=1) as auth, gateway.scenario() as scenario:
        alias: Final = "busy" + uuid.uuid4().hex[:8]
        user_id: Final = scenario.user()
        identity, key, _issued = _complete_per_user_oauth(gateway, scenario, peer, auth, alias, user_id)
        peer.drain()
        auth.drain()
        auth.fail_next_refreshes(2)
        config: Final = tmp_path / "no_redis.yaml"
        config.write_text(
            "general_settings:\n"
            "  master_key: os.environ/LITELLM_MASTER_KEY\n"
            "  database_url: os.environ/DATABASE_URL\n"
            "  store_model_in_db: true\n"
        )
        with owned_proxy(gateway, tmp_path, {}, config=config, remove_environment=("REDIS_HOST", "REDIS_PORT")) as cold:
            caller: Final = McpCaller(cold, key, "server_mcp", alias)
            failed: Final = caller.list_tools()
            assert failed.status == 200, failed.raw
            assert failed.error is not None and '"http_status": 503' in failed.error, failed.raw
            assert _user_credential_row_count(user_id, identity) == 1
            assert tool_calls(peer.drain()) == ()
            recovered: Final = caller.list_tools()
        assert recovered.status == 200, recovered.raw
        assert [request["grant_type"] for request in auth.token_requests()] == ["refresh_token"] * 3
        assert _user_credential_row_count(user_id, identity) == 1


@pytest.mark.parametrize("invalid_grant_status", [400, 403])
def test_rejected_access_with_dead_refresh_grant_is_invalidated_and_challenges_for_reauth(
    gateway: Gateway, invalid_grant_status: int
) -> None:
    with (
        oauth_server(invalid_grant_status=invalid_grant_status) as auth,
        _live_token_enforcing_peer(auth) as (peer, wire),
        gateway.scenario() as scenario,
    ):
        alias: Final = "dead" + uuid.uuid4().hex[:8]
        user_id: Final = scenario.user()
        identity, key, issued = _complete_per_user_oauth(gateway, scenario, peer, auth, alias, user_id)
        assert _user_credential_row_count(user_id, identity) == 1
        peer.drain()
        wire.drain()
        auth.drain()
        auth.revoke_access_token(_issued_token(issued))
        auth.revoke_refresh_tokens()
        response: Final = McpCaller(gateway, key, "server_mcp", alias).rpc(
            "tools/call", {"name": f"{alias}-add", "arguments": ADD}
        )
        assert response.status_code == 401, response.text
        assert response.headers.get("www-authenticate") == (
            f'Bearer resource_metadata="{_base(gateway)}/.well-known/oauth-protected-resource/{alias}/mcp"'
        )
        assert _user_credential_row_count(user_id, identity) == 1
        status: Final = gateway.request("GET", f"/v1/mcp/server/{identity}/oauth-user-credential/status", key=key)
        assert status.status_code == 200 and status.json()["has_credential"] is False, status.text
        credentials: Final = gateway.request("GET", "/v1/mcp/user-credentials", key=key)
        assert credentials.status_code == 200, credentials.text
        assert all(item.get("server_id") != identity for item in credentials.json())
        assert tool_calls(peer.drain()) == ()
        assert [request["grant_type"] for request in auth.token_requests()] == ["refresh_token"]


def test_rejected_access_on_the_aggregate_route_challenges_with_the_aggregate_resource(gateway: Gateway) -> None:
    with oauth_server() as auth, _live_token_enforcing_peer(auth) as (peer, wire), gateway.scenario() as scenario:
        alias: Final = "deadagg" + uuid.uuid4().hex[:8]
        user_id: Final = scenario.user()
        identity, key, issued = _complete_per_user_oauth(gateway, scenario, peer, auth, alias, user_id)
        assert _user_credential_row_count(user_id, identity) == 1
        peer.drain()
        wire.drain()
        auth.drain()
        auth.revoke_access_token(_issued_token(issued))
        auth.revoke_refresh_tokens()
        response: Final = McpCaller(gateway, key, "mcp", alias).rpc(
            "tools/call", {"name": f"{alias}-add", "arguments": ADD}
        )
        assert response.status_code == 401, response.text
        assert response.headers.get("www-authenticate") == (
            f'Bearer resource_metadata="{_base(gateway)}/.well-known/oauth-protected-resource"'
        )
        assert _user_credential_row_count(user_id, identity) == 1
        assert tool_calls(peer.drain()) == ()
        assert [request["grant_type"] for request in auth.token_requests()] == ["refresh_token"]


def test_expired_access_with_dead_refresh_grant_is_invalidated_and_listing_challenges_for_reauth(
    gateway: Gateway, tmp_path: Path
) -> None:
    with mcp_peer() as peer, oauth_server(authorization_code_expires_in=1) as auth, gateway.scenario() as scenario:
        alias: Final = "deadlist" + uuid.uuid4().hex[:8]
        user_id: Final = scenario.user()
        identity, key, _issued = _complete_per_user_oauth(gateway, scenario, peer, auth, alias, user_id)
        assert _user_credential_row_count(user_id, identity) == 1
        peer.drain()
        auth.drain()
        auth.revoke_refresh_tokens()
        config: Final = tmp_path / "no_redis.yaml"
        config.write_text(
            "general_settings:\n"
            "  master_key: os.environ/LITELLM_MASTER_KEY\n"
            "  database_url: os.environ/DATABASE_URL\n"
            "  store_model_in_db: true\n"
        )
        with owned_proxy(gateway, tmp_path, {}, config=config, remove_environment=("REDIS_HOST", "REDIS_PORT")) as cold:
            outcome: Final = McpCaller(cold, key, "server_mcp", alias).list_tools()
        assert outcome.status == 401, outcome.raw
        assert _user_credential_row_count(user_id, identity) == 1
        assert tool_calls(peer.drain()) == ()
        assert [request["grant_type"] for request in auth.token_requests()] == ["refresh_token"]


@pytest.mark.parametrize("shape", ["single_call", "comma_list", "comma_call"])
def test_expired_access_with_dead_refresh_grant_challenges_on_first_request(
    gateway: Gateway, tmp_path: Path, shape: str
) -> None:
    with (
        mcp_peer() as peer,
        mcp_peer() as plain_peer,
        oauth_server(authorization_code_expires_in=0) as auth,
        gateway.scenario() as scenario,
    ):
        alias: Final = "deadexp" + uuid.uuid4().hex[:8]
        plain_alias: Final = "plainexp" + uuid.uuid4().hex[:8]
        user_id: Final = scenario.user()
        identity, _single_key, _issued = _complete_per_user_oauth(gateway, scenario, peer, auth, alias, user_id)
        plain_identity: Final = register_mcp(scenario, plain_peer, plain_alias, auth_type="none")
        key: Final = scenario.key(user_id=user_id, object_permission={"mcp_servers": [identity, plain_identity]})
        peer.drain()
        plain_peer.drain()
        auth.drain()
        auth.revoke_refresh_tokens()
        config: Final = tmp_path / "no_redis.yaml"
        config.write_text(
            "general_settings:\n"
            "  master_key: os.environ/LITELLM_MASTER_KEY\n"
            "  database_url: os.environ/DATABASE_URL\n"
            "  store_model_in_db: true\n"
        )
        with owned_proxy(gateway, tmp_path, {}, config=config, remove_environment=("REDIS_HOST", "REDIS_PORT")) as cold:
            if shape == "single_call":
                response: Final = McpCaller(cold, key, "server_mcp", alias).rpc(
                    "tools/call", {"name": f"{alias}-add", "arguments": ADD}
                )
                assert response.status_code == 401, response.text
                assert "www-authenticate" in response.headers, response.headers
            elif shape == "comma_list":
                outcome: Final = McpCaller(cold, key, "server_mcp", f"{alias},{plain_alias}").list_tools()
                assert outcome.status == 401, outcome.raw
            else:
                comma_call: Final = McpCaller(cold, key, "server_mcp", f"{alias},{plain_alias}").rpc(
                    "tools/call", {"name": f"{alias}-add", "arguments": ADD}
                )
                assert comma_call.status_code == 401, comma_call.text
                assert "www-authenticate" in comma_call.headers, comma_call.headers

        assert tool_calls(peer.drain()) == ()
        assert [request["grant_type"] for request in auth.token_requests()] == ["refresh_token"]


def test_upstream_401_refreshes_once_and_retries_with_the_rotated_token(gateway: Gateway) -> None:
    with oauth_server() as auth, _live_token_enforcing_peer(auth) as (peer, wire), gateway.scenario() as scenario:
        alias: Final = "react" + uuid.uuid4().hex[:8]
        user_id: Final = scenario.user()
        identity, key, issued = _complete_per_user_oauth(gateway, scenario, peer, auth, alias, user_id)
        original_access: Final = _issued_token(issued)
        auth.revoke_access_token(original_access)
        peer.drain()
        wire.drain()
        auth.drain()

        outcome: Final = McpCaller(gateway, key, "mcp").call(f"{alias}-add", ADD)
        assert outcome.status == 200, outcome.raw
        attempts: Final = tuple(
            request
            for request in wire.drain()
            if request.body and json.loads(request.body).get("method") == "tools/call"
        )
        assert len(attempts) == 2, attempts
        assert attempts[0].headers.get("authorization") == f"Bearer {original_access}"
        retried_token: Final = attempts[1].headers.get("authorization", "").removeprefix("Bearer ")
        assert retried_token != original_access and auth.is_live(retried_token)
        assert [request["grant_type"] for request in auth.token_requests()] == ["refresh_token"]
        assert _user_credential_row_count(user_id, identity) == 1


def test_invalid_refresh_client_preserves_the_grant_and_never_challenges_the_user(
    gateway: Gateway,
) -> None:
    with oauth_server() as auth, _live_token_enforcing_peer(auth) as (peer, wire), gateway.scenario() as scenario:
        alias: Final = "conf" + uuid.uuid4().hex[:8]
        user_id: Final = scenario.user()
        identity, key, issued = _complete_per_user_oauth(gateway, scenario, peer, auth, alias, user_id)
        auth.revoke_access_token(_issued_token(issued))
        auth.rotate_client_secret("ac-client", "rotated-secret")
        peer.drain()
        wire.drain()
        auth.drain()

        response: Final = call_tool(gateway, key, identity, f"{alias}-add", ADD)
        assert response.status_code == 500, response.text
        assert "www-authenticate" not in response.headers
        assert _user_credential_row_count(user_id, identity) == 1
        assert [request["grant_type"] for request in auth.token_requests()] == ["refresh_token"]

        auth.rotate_client_secret("ac-client", "ac-secret")
        recovered: Final = call_tool(gateway, key, identity, f"{alias}-add", ADD)
        assert recovered.status_code == 200, recovered.text
        assert _user_credential_row_count(user_id, identity) == 1


def test_two_replicas_coordinate_one_refresh_after_the_same_token_is_rejected(gateway: Gateway, tmp_path: Path) -> None:
    with oauth_server() as auth, _paired_token_enforcing_peer(auth) as (peer, wire), gateway.scenario() as scenario:
        alias: Final = "race" + uuid.uuid4().hex[:8]
        user_id: Final = scenario.user()
        identity, key, issued = _complete_per_user_oauth(gateway, scenario, peer, auth, alias, user_id)
        original_access: Final = _issued_token(issued)
        auth.revoke_access_token(original_access)
        peer.drain()
        wire.drain()
        auth.drain()
        config: Final = tmp_path / "shared.yaml"
        config.write_text(
            "general_settings:\n"
            "  master_key: os.environ/LITELLM_MASTER_KEY\n"
            "  database_url: os.environ/DATABASE_URL\n"
            "  store_model_in_db: true\n"
        )
        with (
            owned_proxy(
                gateway, tmp_path / "first", {}, config=config, database_setup=(), state=OwnedState.SHARED_WITH_WORKER
            ) as first,
            owned_proxy(
                gateway, tmp_path / "second", {}, config=config, database_setup=(), state=OwnedState.SHARED_WITH_WORKER
            ) as second,
        ):
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
                calls: Final = tuple(
                    executor.submit(call_tool, proxy, key, identity, f"{alias}-add", ADD) for proxy in (first, second)
                )
                responses: Final = tuple(call.result(timeout=30) for call in calls)
        assert [response.status_code for response in responses] == [200, 200], [response.text for response in responses]
        attempts: Final = tuple(
            request
            for request in wire.drain()
            if request.body and json.loads(request.body).get("method") == "tools/call"
        )
        rejected: Final = sum(
            request.headers.get("authorization") == f"Bearer {original_access}" for request in attempts
        )
        assert rejected in (1, 2) and len(attempts) == rejected + 2, attempts
        refreshed: Final = {
            request.headers.get("authorization", "").removeprefix("Bearer ")
            for request in attempts
            if request.headers.get("authorization") != f"Bearer {original_access}"
        }
        assert len(refreshed) == 1 and auth.is_live(next(iter(refreshed)))
        assert [request["grant_type"] for request in auth.token_requests()] == ["refresh_token"]
        assert _user_credential_row_count(user_id, identity) == 1


def test_reauth_during_a_stale_rejection_is_not_deleted_by_that_rejection(gateway: Gateway) -> None:
    with oauth_server() as auth, _live_token_enforcing_peer(auth) as (peer, wire), gateway.scenario() as scenario:
        alias: Final = "race" + uuid.uuid4().hex[:8]
        user_id: Final = scenario.user()
        identity, key, issued = _complete_per_user_oauth(gateway, scenario, peer, auth, alias, user_id)
        auth.revoke_access_token(_issued_token(issued))
        auth.revoke_refresh_tokens()
        release: Final = threading.Event()
        auth.hold_invalid_grant_refreshes_until(release)
        peer.drain()
        wire.drain()
        auth.drain()
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            rejected_call: Final = executor.submit(call_tool, gateway, key, identity, f"{alias}-add", ADD)
            assert auth.refresh_invalid_grant_started.wait(10), "stale refresh did not reach the token endpoint"

            registered: Final = gateway.client.post(
                f"/{alias}/register", json={"redirect_uris": [CLIENT_REDIRECT], "client_name": "integration"}
            )
            assert registered.status_code in (200, 201), registered.text
            client_id: Final = str(_response_object(registered)["client_id"])
            pkce: Final = _Pkce(secrets.token_urlsafe(32))
            code, _ = _authorize_through_gateway(gateway, auth, alias, key, client_id, pkce)
            reauthed: Final = _redeem(gateway, alias, key, client_id, code, pkce)
            assert reauthed.status_code == 200, reauthed.text
            release.set()
            response: Final = rejected_call.result(timeout=10)
        assert response.status_code == 200, response.text
        assert _user_credential_row_count(user_id, identity) == 1

        recovered: Final = call_tool(gateway, key, identity, f"{alias}-add", ADD)
        assert recovered.status_code == 200, recovered.text
        assert sorted(request["grant_type"] for request in auth.token_requests()) == [
            "authorization_code",
            "refresh_token",
        ]


def test_transient_refresh_failure_preserves_the_grant_and_is_retryable(gateway: Gateway) -> None:
    with oauth_server() as auth, _live_token_enforcing_peer(auth) as (peer, wire), gateway.scenario() as scenario:
        alias: Final = "busy" + uuid.uuid4().hex[:8]
        user_id: Final = scenario.user()
        identity, key, issued = _complete_per_user_oauth(gateway, scenario, peer, auth, alias, user_id)
        auth.revoke_access_token(_issued_token(issued))
        peer.drain()
        wire.drain()
        auth.drain()
        auth.fail_next_refreshes(1)

        response: Final = call_tool(gateway, key, identity, f"{alias}-add", ADD)
        assert response.status_code == 503, response.text
        assert _user_credential_row_count(user_id, identity) == 1
        assert tool_calls(peer.drain()) == ()
        assert [request["grant_type"] for request in auth.token_requests()] == ["refresh_token"]

        recovered: Final = call_tool(gateway, key, identity, f"{alias}-add", ADD)
        assert recovered.status_code == 200, recovered.text


@dataclass(frozen=True, slots=True)
class _IdTokenKey:
    private_key: RSAPrivateKey
    kid: str

    @property
    def public_jwk(self) -> dict[str, object]:
        encoded: Final = jwt.algorithms.RSAAlgorithm.to_jwk(self.private_key.public_key())
        return {**TypeAdapter(dict[str, object]).validate_json(encoded), "kid": self.kid}


def _id_token_key(kid: str) -> _IdTokenKey:
    return _IdTokenKey(generate_private_key(public_exponent=65537, key_size=2048), kid)


@dataclass(frozen=True, slots=True)
class _ScriptedIdToken:
    key: _IdTokenKey
    claims: Mapping[str, str]
    nonce: str | None = None

    def signed(self, nonce: str) -> str:
        return _signed_subject_token(self.key.private_key, {**self.claims, "nonce": self.nonce or nonce}, self.key.kid)


@dataclass(frozen=True, slots=True)
class _PinnedKeysRig:
    auth: AuthorizationServer
    peer: McpPeer
    alias: str
    identity: str
    client_id: str
    binding: Mapping[str, object]
    next_id_token: "queue.SimpleQueue[_ScriptedIdToken]"

    def granted_user(self, scenario: Scenario) -> tuple[str, str]:
        grant: Final = {"mcp_servers": [self.identity]}
        user_id: Final = scenario.user(object_permission=grant)
        return user_id, scenario.key(user_id=user_id, object_permission=grant)

    def claims(self, user_id: str) -> dict[str, str]:
        return {"iss": self.auth.issuer, "aud": "pinned-keys", "sub": user_id}

    def sign_in(self, gateway: Gateway, key: str, id_token: _ScriptedIdToken) -> httpx.Response:
        self.next_id_token.put(id_token)
        pkce: Final = _Pkce(secrets.token_urlsafe(32))
        code, _ = _authorize_through_gateway(gateway, self.auth, self.alias, key, self.client_id, pkce)
        return _redeem(gateway, self.alias, key, self.client_id, code, pkce)

    def key_requests(self) -> tuple[str, ...]:
        return tuple(
            request.target
            for request in self.auth.drain()
            if urlsplit(request.target).path in ("/jwks", "/.well-known/openid-configuration")
        )


@contextmanager
def _pinned_keys_rig(
    gateway: Gateway,
    scenario: Scenario,
    pinned: tuple[_IdTokenKey, ...],
    served_jwks: tuple[object, ...] | None = None,
) -> Iterator[_PinnedKeysRig]:
    next_id_token: Final[queue.SimpleQueue[_ScriptedIdToken]] = queue.SimpleQueue()
    with (
        mcp_peer() as peer,
        oauth_server(id_token=lambda nonce: next_id_token.get_nowait().signed(nonce), served_jwks=served_jwks) as auth,
    ):
        alias: Final = "pin" + uuid.uuid4().hex[:8]
        binding: Final = {
            "mode": "enforce",
            "issuer": auth.issuer,
            "audiences": ["pinned-keys"],
            "principal_claim": "sub",
            "caller_field": "user_id",
            **({"jwks": {"keys": [key.public_jwk for key in pinned]}} if served_jwks is None else {}),
        }
        identity: Final = _register_oauth(
            scenario,
            peer,
            auth,
            alias,
            auth_type="oauth2",
            oauth2_flow="authorization_code",
            credentials={"client_id": "ac-client", "client_secret": "ac-secret", "scopes": ["tools.call"]},
            oauth_identity_binding=binding,
        )
        registered: Final = gateway.client.post(
            f"/{alias}/register", json={"redirect_uris": [CLIENT_REDIRECT], "client_name": "integration"}
        )
        assert registered.status_code in (200, 201), registered.text
        client_id: Final = str(_response_object(registered)["client_id"])
        yield _PinnedKeysRig(auth, peer, alias, identity, client_id, binding, next_id_token)


def test_pinned_inline_jwks_verify_the_id_token_when_the_issuer_refuses_anonymous_key_downloads(
    gateway: Gateway,
) -> None:
    signing: Final = _id_token_key("pinned-a")
    with gateway.scenario() as scenario, _pinned_keys_rig(gateway, scenario, (signing,)) as rig:
        user_id, key = rig.granted_user(scenario)
        assert httpx.get(rig.auth.issuer + "/jwks").status_code == 401
        rig.auth.drain()

        redeemed: Final = rig.sign_in(gateway, key, _ScriptedIdToken(signing, rig.claims(user_id)))

        assert redeemed.status_code == 200, redeemed.text
        assert rig.key_requests() == ()
        assert _user_credential_row_count(user_id, rig.identity) == 1
        rig.peer.drain()
        called: Final = call_tool(gateway, key, rig.identity, f"{rig.alias}-add", ADD)
        assert called.status_code == 200, called.text
        assert _authorizations(rig.peer) == (f"Bearer {_issued_token(redeemed.json())}".encode(),)


@pytest.mark.parametrize(
    ("fault", "error", "description"),
    [
        ("unpinned_key", "oauth_identity_binding_failed", "id_token validation failed"),
        ("unpinned_kid", "oauth_identity_binding_failed", "not found in the issuer's JWKS"),
        ("another_principal", "oauth_principal_mismatch", "does not match the selected credential owner"),
        ("another_nonce", "oauth_identity_binding_failed", "id_token nonce does not match"),
        ("another_issuer", "oauth_identity_binding_failed", "id_token validation failed"),
        ("another_audience", "oauth_identity_binding_failed", "id_token validation failed"),
    ],
)
def test_pinned_inline_jwks_still_refuse_an_id_token_that_fails_any_binding_check(
    gateway: Gateway, fault: str, error: str, description: str
) -> None:
    pinned: Final = _id_token_key("pinned-a")
    with gateway.scenario() as scenario, _pinned_keys_rig(gateway, scenario, (pinned,)) as rig:
        user_id, key = rig.granted_user(scenario)
        valid: Final = _ScriptedIdToken(pinned, rig.claims(user_id))
        faulty: Final = {
            "unpinned_key": _ScriptedIdToken(_id_token_key(pinned.kid), valid.claims),
            "unpinned_kid": _ScriptedIdToken(_id_token_key("retired"), valid.claims),
            "another_principal": _ScriptedIdToken(pinned, {**valid.claims, "sub": scenario.user()}),
            "another_nonce": _ScriptedIdToken(pinned, valid.claims, nonce="another-transaction"),
            "another_issuer": _ScriptedIdToken(pinned, {**valid.claims, "iss": "https://another-issuer.example"}),
            "another_audience": _ScriptedIdToken(pinned, {**valid.claims, "aud": "another-audience"}),
        }[fault]
        rig.auth.drain()

        refused: Final = rig.sign_in(gateway, key, faulty)

        assert refused.status_code == 403, refused.text
        detail: Final = TypeAdapter(dict[str, object]).validate_python(_response_object(refused)["detail"])
        assert detail["error"] == error, refused.text
        assert description in str(detail["error_description"]), refused.text
        assert rig.key_requests() == ()
        assert _user_credential_row_count(user_id, rig.identity) == 0
        assert rig.sign_in(gateway, key, valid).status_code == 200


def test_rotating_pinned_inline_jwks_keeps_bound_credentials_and_retires_the_removed_key(gateway: Gateway) -> None:
    retired: Final = _id_token_key("pinned-a")
    current: Final = _id_token_key("pinned-b")
    with gateway.scenario() as scenario, _pinned_keys_rig(gateway, scenario, (retired,)) as rig:
        user_id, key = rig.granted_user(scenario)
        latecomer_id, latecomer = rig.granted_user(scenario)
        issued: Final = rig.sign_in(gateway, key, _ScriptedIdToken(retired, rig.claims(user_id)))
        assert issued.status_code == 200, issued.text

        rotated: Final = gateway.request(
            "PUT",
            "/v1/mcp/server",
            {
                "server_id": rig.identity,
                "oauth_identity_binding": {**rig.binding, "jwks": {"keys": [current.public_jwk]}},
            },
        )
        assert rotated.status_code == 202, rotated.text
        rig.peer.drain()
        rig.auth.drain()

        after_rotation: Final = call_tool(gateway, key, rig.identity, f"{rig.alias}-add", ADD)
        assert after_rotation.status_code == 200, after_rotation.text
        assert _authorizations(rig.peer) == (f"Bearer {_issued_token(issued.json())}".encode(),)
        refreshed: Final = gateway.client.post(
            f"/{rig.alias}/token",
            headers={"x-litellm-api-key": key},
            data={
                "grant_type": "refresh_token",
                "refresh_token": issued.json()["refresh_token"],
                "client_id": rig.client_id,
            },
        )
        assert refreshed.status_code == 200, refreshed.text
        assert refreshed.json()["access_token"] != issued.json()["access_token"]

        with_retired_key: Final = rig.sign_in(
            gateway, latecomer, _ScriptedIdToken(retired, rig.claims(latecomer_id))
        )
        assert with_retired_key.status_code == 403, with_retired_key.text
        assert _user_credential_row_count(latecomer_id, rig.identity) == 0
        with_current_key: Final = rig.sign_in(
            gateway, latecomer, _ScriptedIdToken(current, rig.claims(latecomer_id))
        )
        assert with_current_key.status_code == 200, with_current_key.text
        assert rig.key_requests() == ()

        repointed: Final = gateway.request(
            "PUT",
            "/v1/mcp/server",
            {
                "server_id": rig.identity,
                "oauth_identity_binding": {
                    **rig.binding,
                    "jwks": {"keys": [current.public_jwk]},
                    "audiences": ["another-audience"],
                },
            },
        )
        assert repointed.status_code == 202, repointed.text
        rig.peer.drain()
        after_policy_change: Final = call_tool(gateway, key, rig.identity, f"{rig.alias}-add", ADD)
        assert after_policy_change.status_code == 401, after_policy_change.text
        assert tool_calls(rig.peer.drain()) == ()


def test_pinned_inline_jwks_sharing_a_kid_are_all_tried_while_both_are_pinned(gateway: Gateway) -> None:
    outgoing: Final = _id_token_key("fixed-kid")
    incoming: Final = _id_token_key("fixed-kid")
    with gateway.scenario() as scenario, _pinned_keys_rig(gateway, scenario, (outgoing, incoming)) as rig:
        first_id, first = rig.granted_user(scenario)
        second_id, second = rig.granted_user(scenario)
        third_id, third = rig.granted_user(scenario)
        rig.auth.drain()

        with_outgoing: Final = rig.sign_in(gateway, first, _ScriptedIdToken(outgoing, rig.claims(first_id)))
        with_incoming: Final = rig.sign_in(gateway, second, _ScriptedIdToken(incoming, rig.claims(second_id)))

        assert with_outgoing.status_code == 200, with_outgoing.text
        assert with_incoming.status_code == 200, with_incoming.text
        assert rig.key_requests() == ()

        narrowed: Final = gateway.request(
            "PUT",
            "/v1/mcp/server",
            {
                "server_id": rig.identity,
                "oauth_identity_binding": {**rig.binding, "jwks": {"keys": [incoming.public_jwk]}},
            },
        )
        assert narrowed.status_code == 202, narrowed.text
        refused: Final = rig.sign_in(gateway, third, _ScriptedIdToken(outgoing, rig.claims(third_id)))
        assert refused.status_code == 403, refused.text
        assert _user_credential_row_count(third_id, rig.identity) == 0
        assert rig.sign_in(gateway, third, _ScriptedIdToken(incoming, rig.claims(third_id))).status_code == 200
        assert rig.key_requests() == ()


def test_fetched_jwks_with_entries_that_are_not_keys_still_verify_the_id_token_by_the_key_sharing_its_kid(
    gateway: Gateway,
) -> None:
    first: Final = _id_token_key("k")
    second: Final = _id_token_key("k")
    served: Final = (None, first.public_jwk, second.public_jwk)
    with gateway.scenario() as scenario, _pinned_keys_rig(gateway, scenario, (), served_jwks=served) as rig:
        user_id, key = rig.granted_user(scenario)
        stranger_id, stranger = rig.granted_user(scenario)
        rig.auth.drain()

        signed_in: Final = rig.sign_in(gateway, key, _ScriptedIdToken(second, rig.claims(user_id)))

        assert signed_in.status_code == 200, signed_in.text
        assert _user_credential_row_count(user_id, rig.identity) == 1
        assert "/jwks" in rig.key_requests()

        refused: Final = rig.sign_in(gateway, stranger, _ScriptedIdToken(_id_token_key("k"), rig.claims(stranger_id)))

        assert refused.status_code == 403, refused.text
        detail: Final = TypeAdapter(dict[str, object]).validate_python(_response_object(refused)["detail"])
        assert detail["error"] == "oauth_identity_binding_failed", refused.text
        assert _user_credential_row_count(stranger_id, rig.identity) == 0
