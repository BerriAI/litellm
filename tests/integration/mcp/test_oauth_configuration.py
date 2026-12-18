import json
import queue
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Literal
from urllib.parse import parse_qs, urlsplit

import httpx
import jwt
import pytest
import yaml
from cryptography.hazmat.primitives.asymmetric.rsa import generate_private_key
from integration._support.client import Gateway, Scenario, eventually, until_asserted
from integration._support.database import read_rows, write_rows
from integration._support.mcp import McpPeer, call_tool, mcp_peer, register_mcp, tool_names
from integration._support.oauth_server import oauth_server
from integration._support.process import owned_proxy, refused_boot_log
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import TypeAdapter

pytestmark: Final = pytest.mark.shares_worker_state

_Upstream = Callable[[Request], Reply]
CLIENT_REDIRECT: Final = "http://127.0.0.1:9/cb"


def _response_object(response: httpx.Response) -> dict[str, object]:
    return TypeAdapter(dict[str, object]).validate_python(response.json())


def _start_callback_flow(
    gateway: Gateway,
    alias: str,
    key: str,
    client_id: str,
    expected_authorization_url: str | None = None,
) -> tuple[str, str, str]:
    started: Final = gateway.client.get(
        f"/{alias}/authorize",
        params={
            "client_id": client_id,
            "redirect_uri": CLIENT_REDIRECT,
            "response_type": "code",
            "state": "client-state",
            "code_challenge": "A" * 43,
            "code_challenge_method": "S256",
        },
        headers={"x-litellm-api-key": key},
    )
    assert started.status_code in (302, 307), started.text
    location: Final = urlsplit(started.headers["location"])
    if expected_authorization_url is not None:
        assert location.scheme + "://" + location.netloc + location.path == expected_authorization_url, started.text
    relay_state: Final = parse_qs(location.query)["state"][0]
    cookie_name: Final = f"mcp_oauth_state_{relay_state}"
    assert cookie_name in started.cookies, started.headers
    return relay_state, cookie_name, started.cookies[cookie_name]


def _assert_cleared_oauth_state_cookie(response: httpx.Response, cookie_name: str) -> None:
    cleared: Final = response.headers["set-cookie"]
    assert cleared.startswith(f'{cookie_name}="";'), cleared
    assert "Max-Age=0" in cleared, cleared
    assert "Path=/" in cleared, cleared
    assert "HttpOnly" in cleared, cleared
    assert "SameSite=lax" in cleared, cleared


def test_callback_forwards_the_code_only_for_the_sealed_issuer_and_relays_idp_errors(
    gateway: Gateway,
) -> None:
    with mcp_peer() as peer, oauth_server() as auth, gateway.scenario() as scenario:
        alias: Final = "rt4" + uuid.uuid4().hex[:10]
        identity: Final = register_mcp(
            scenario,
            peer,
            alias,
            issuer=auth.issuer,
            authorization_url=auth.issuer + "/authorize",
            token_url=auth.issuer + "/token",
            registration_url=auth.issuer + "/register",
            auth_type="oauth2",
            oauth2_flow="authorization_code",
            credentials={"client_id": "ac-client", "client_secret": "ac-secret", "scopes": ["tools.call"]},
        )
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        registered: Final = gateway.client.post(
            f"/{alias}/register", json={"redirect_uris": [CLIENT_REDIRECT], "client_name": "integration"}
        )
        assert registered.status_code in (200, 201), registered.text
        client_id: Final = str(_response_object(registered)["client_id"])

        wrong_relay, wrong_cookie, wrong_cookie_value = _start_callback_flow(gateway, alias, key, client_id)
        wrong_code: Final = "callback-code-" + uuid.uuid4().hex
        wrong: Final = gateway.client.get(
            "/callback",
            params={"code": wrong_code, "state": wrong_relay, "iss": "http://127.0.0.1:1/other"},
            cookies={wrong_cookie: wrong_cookie_value},
        )
        assert wrong.status_code == 400, wrong.text
        assert wrong.headers["content-type"] == "text/html; charset=utf-8", wrong.headers
        assert wrong.text == (
            "<html><body><h2>Authentication failed</h2><p><strong>Error:</strong> invalid_issuer</p>"
            "<p>This authorization response came from a different identity provider than the one this "
            "MCP server is configured to use.</p>"
            "<p>You can close this window and try again.</p></body></html>"
        ), wrong.text
        assert "location" not in wrong.headers, wrong.headers
        assert wrong_code not in wrong.text, wrong.text
        _assert_cleared_oauth_state_cookie(wrong, wrong_cookie)

        correct_relay, correct_cookie, correct_cookie_value = _start_callback_flow(gateway, alias, key, client_id)
        correct: Final = gateway.client.get(
            "/callback",
            params={"code": "c", "state": correct_relay, "iss": auth.issuer},
            cookies={correct_cookie: correct_cookie_value},
        )
        assert correct.status_code == 302, correct.text
        correct_location: Final = urlsplit(correct.headers["location"])
        assert correct_location.scheme + "://" + correct_location.netloc + correct_location.path == CLIENT_REDIRECT, (
            correct.headers["location"]
        )
        correct_query: Final = parse_qs(correct_location.query)
        assert set(correct_query) == {"code", "state"}, correct.headers["location"]
        assert correct_query["state"] == ["client-state"], correct.headers["location"]
        assert len(correct_query["code"]) == 1 and correct_query["code"][0].startswith("llm_scope_"), correct.headers[
            "location"
        ]
        _assert_cleared_oauth_state_cookie(correct, correct_cookie)

        error_relay, error_cookie, error_cookie_value = _start_callback_flow(gateway, alias, key, client_id)
        error: Final = gateway.client.get(
            "/callback",
            params={"error": "access_denied", "error_description": "x", "state": error_relay},
            cookies={error_cookie: error_cookie_value},
        )
        assert error.status_code == 302, error.text
        error_location: Final = urlsplit(error.headers["location"])
        assert parse_qs(error_location.query) == {
            "error": ["access_denied"],
            "error_description": ["x"],
            "state": ["client-state"],
        }, error.headers["location"]
        _assert_cleared_oauth_state_cookie(error, error_cookie)

        error_issuer_relay, error_issuer_cookie, error_issuer_cookie_value = _start_callback_flow(
            gateway, alias, key, client_id
        )
        error_issuer: Final = gateway.client.get(
            "/callback",
            params={
                "error": "access_denied",
                "error_description": "x",
                "state": error_issuer_relay,
                "iss": "http://127.0.0.1:1/other",
            },
            cookies={error_issuer_cookie: error_issuer_cookie_value},
        )
        assert error_issuer.status_code == 400, error_issuer.text
        assert error_issuer.headers["content-type"] == "text/html; charset=utf-8", error_issuer.headers
        assert error_issuer.text == (
            "<html><body><h2>Authentication failed</h2><p><strong>Error:</strong> invalid_issuer</p>"
            "<p>Unexpected authorization issuer</p>"
            "<p>You can close this window and try again.</p></body></html>"
        ), error_issuer.text
        assert "location" not in error_issuer.headers, error_issuer.headers
        _assert_cleared_oauth_state_cookie(error_issuer, error_issuer_cookie)

        missing: Final = gateway.client.get("/callback")
        assert missing.status_code == 400, missing.text
        assert missing.headers["content-type"] == "text/html; charset=utf-8", missing.headers
        assert missing.text == (
            "<html><body><h2>Authentication failed</h2><p><strong>Error:</strong> invalid_request</p>"
            "<p>Missing authorization &#x27;code&#x27; and &#x27;state&#x27; parameter(s).</p>"
            "<p>You can close this window and try again.</p></body></html>"
        ), missing.text


def test_callback_refuses_a_response_without_iss_when_the_authorization_server_advertises_iss_support(
    gateway: Gateway,
) -> None:
    wire_holder: Final[list[Wire]] = []

    def respond(request: Request) -> Reply:
        path: Final = urlsplit(request.target).path
        if request.method == "GET" and path in (
            "/.well-known/oauth-authorization-server",
            "/.well-known/openid-configuration",
        ):
            issuer: Final = wire_holder[0].url
            return Reply(
                body=json.dumps(
                    {
                        "issuer": issuer,
                        "authorization_endpoint": issuer + "/authorize",
                        "token_endpoint": issuer + "/token",
                        "registration_endpoint": issuer + "/register",
                        "response_types_supported": ["code"],
                        "grant_types_supported": ["authorization_code", "refresh_token"],
                        "code_challenge_methods_supported": ["S256"],
                        "token_endpoint_auth_methods_supported": ["client_secret_post"],
                        "authorization_response_iss_parameter_supported": True,
                    }
                ).encode()
            )
        return Reply(status=404, body=json.dumps({"error": "not_found"}).encode())

    with wire_server(respond) as wire, mcp_peer() as peer, gateway.scenario() as scenario:
        wire_holder.append(wire)
        alias: Final = "rt5" + uuid.uuid4().hex[:10]
        identity: Final = register_mcp(
            scenario,
            peer,
            alias,
            issuer=wire.url,
            auth_type="oauth2",
            oauth2_flow="authorization_code",
            credentials={"client_id": "ac-client", "client_secret": "ac-secret", "scopes": ["tools.call"]},
        )
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})

        relay, cookie, cookie_value = _start_callback_flow(
            gateway, alias, key, "ac-client", expected_authorization_url=wire.url + "/authorize"
        )
        code: Final = "callback-code-" + uuid.uuid4().hex
        missing_issuer: Final = gateway.client.get(
            "/callback",
            params={"code": code, "state": relay},
            cookies={cookie: cookie_value},
        )
        assert missing_issuer.status_code == 400, missing_issuer.text
        assert missing_issuer.headers["content-type"] == "text/html; charset=utf-8", missing_issuer.headers
        assert missing_issuer.text == (
            "<html><body><h2>Authentication failed</h2><p><strong>Error:</strong> invalid_issuer</p>"
            "<p>This authorization response came from a different identity provider than the one this "
            "MCP server is configured to use.</p>"
            "<p>You can close this window and try again.</p></body></html>"
        ), missing_issuer.text
        assert "location" not in missing_issuer.headers, missing_issuer.headers
        assert code not in missing_issuer.text, missing_issuer.text
        _assert_cleared_oauth_state_cookie(missing_issuer, cookie)

        trusted_relay, trusted_cookie, trusted_cookie_value = _start_callback_flow(
            gateway, alias, key, "ac-client", expected_authorization_url=wire.url + "/authorize"
        )
        trusted_code: Final = "callback-code-" + uuid.uuid4().hex
        trusted: Final = gateway.client.get(
            "/callback",
            params={"code": trusted_code, "state": trusted_relay, "iss": wire.url},
            cookies={trusted_cookie: trusted_cookie_value},
        )
        assert trusted.status_code == 302, trusted.text
        trusted_location: Final = urlsplit(trusted.headers["location"])
        assert trusted_location.scheme + "://" + trusted_location.netloc + trusted_location.path == CLIENT_REDIRECT, (
            trusted.headers["location"]
        )
        trusted_query: Final = parse_qs(trusted_location.query)
        assert set(trusted_query) == {"code", "state"}, trusted.headers["location"]
        assert trusted_query["state"] == ["client-state"], trusted.headers["location"]
        assert len(trusted_query["code"]) == 1 and trusted_query["code"][0].startswith("llm_scope_"), trusted.headers[
            "location"
        ]
        assert trusted_query["code"][0] != trusted_code, trusted.headers["location"]
        _assert_cleared_oauth_state_cookie(trusted, trusted_cookie)

        wire_requests: Final = wire.drain()
        wire_method_paths: Final = tuple((request.method, urlsplit(request.target).path) for request in wire_requests)
        assert wire_method_paths == (("GET", "/.well-known/oauth-authorization-server"),), wire_method_paths
        assert not any(method == "POST" and path == "/token" for method, path in wire_method_paths), wire_method_paths


@pytest.mark.covers("other.mcp.oauth.discovery_cannot_erase_configured_authorization_endpoint")
def test_partial_discovery_and_unrelated_edit_keep_actual_authorization_destination(
    gateway: Gateway, tmp_path: Path
) -> None:
    def discovery(request: Request) -> Reply:
        if request.target.startswith("/configured-authorize"):
            return Reply(body=b'{"synthetic_authorization_endpoint":true}')
        if request.target == "/mcp":
            return Reply(body=b'{"synthetic_resource":true}')
        if request.target.startswith("/.well-known/oauth-protected-resource"):
            return Reply(
                body=json.dumps(
                    {
                        "resource": wire.url + "/mcp",
                        "authorization_servers": [wire.url],
                        "scopes_supported": ["tools.read"],
                    }
                ).encode()
            )
        if request.method == "GET":
            return Reply(
                body=json.dumps(
                    {
                        "issuer": wire.url,
                        "token_endpoint": wire.url + "/discovered-token",
                        "scopes_supported": ["tools.read"],
                    }
                ).encode()
            )
        return Reply(status=401, body=b'{"error":"synthetic OAuth requirement"}')

    with (
        wire_server(discovery) as wire,
        owned_proxy(gateway, tmp_path, {"LITELLM_MCP_OAUTH_DISCOVERY_ON_STARTUP": "true"}) as candidate,
        candidate.scenario() as scenario,
    ):
        gateway = candidate
        alias: Final = "integration" + uuid.uuid4().hex
        endpoint: Final = wire.url + "/configured-authorize"
        identity: Final = register_mcp(
            scenario,
            McpPeer(wire.url + "/mcp", queue.Queue()),
            alias,
            auth_type="oauth2",
            authorization_url=endpoint,
            token_url=wire.url + "/configured-token",
            oauth2_flow="authorization_code",
            credentials={"client_id": "synthetic-oauth-client"},
        )
        discovered = []

        def observed() -> tuple[Request, ...]:
            discovered.extend(wire.drain())
            return tuple(item for item in discovered if item.method == "GET" and ".well-known/" in item.target)

        assert eventually(observed, bool, seconds=10)
        for generation in range(2):
            rows: Final = read_rows(
                'SELECT authorization_url FROM "LiteLLM_MCPServerTable" WHERE server_id=%s', (identity,)
            )
            assert rows == [{"authorization_url": endpoint}]
            response: Final = gateway.request(
                "GET",
                f"/v1/mcp/server/oauth/{identity}/authorize",
                params={
                    "redirect_uri": "http://127.0.0.1:8765/callback",
                    "state": "synthetic-state",
                    "code_challenge": "A" * 43,
                    "code_challenge_method": "S256",
                    "response_type": "code",
                },
            )
            assert response.status_code in (302, 307), response.text
            location: Final = urlsplit(response.headers["location"])
            assert location.scheme + "://" + location.netloc + location.path == endpoint
            query: Final = parse_qs(location.query)
            assert query["client_id"] == ["synthetic-oauth-client"]
            assert query["scope"] == ["tools.read"], (
                "Discovery metadata must be applied before checking endpoint preservation"
            )
            assert query["code_challenge"] == ["A" * 43] and query["code_challenge_method"] == ["S256"]
            selected: Final = gateway.client.get(response.headers["location"])
            assert selected.status_code == 200 and selected.json() == {"synthetic_authorization_endpoint": True}
            if generation == 0:
                updated: Final = gateway.request(
                    "PUT", "/v1/mcp/server", {"server_id": identity, "server_name": alias + "renamed"}
                )
                assert updated.status_code == 202, updated.text


@dataclass(frozen=True, slots=True)
class _Hold:
    armed: threading.Event = field(default_factory=threading.Event)
    released: threading.Event = field(default_factory=threading.Event)


def _idp_upstream(origin: Callable[[], str], moved: threading.Event, hold: _Hold | None = None) -> _Upstream:
    def issuer() -> str:
        return origin() + ("/idp-after" if moved.is_set() else "/idp-before")

    def respond(request: Request) -> Reply:
        if "oauth-authorization-server" in request.target or "openid-configuration" in request.target:
            current: Final = issuer()
            return Reply(
                body=json.dumps(
                    {
                        "issuer": current,
                        "authorization_endpoint": current + "/authorize",
                        "token_endpoint": current + "/token",
                    }
                ).encode()
            )
        if request.target.startswith("/.well-known/oauth-protected-resource"):
            body: Final = json.dumps({"resource": origin() + "/mcp", "authorization_servers": [issuer()]}).encode()
            if hold is not None and hold.armed.is_set():
                assert hold.released.wait(timeout=15), "the held upstream metadata reply was never released"
            return Reply(body=body)
        return Reply(status=404, body=b'{"error":"unexpected"}')

    return respond


def _register_pass_through(scenario: Scenario, wire: Wire, alias: str) -> str:
    return register_mcp(scenario, McpPeer(wire.url + "/mcp", queue.Queue()), alias, auth_type="true_passthrough")


def _wire_requests(wire: Wire, seen: list[Request]) -> Callable[[], tuple[Request, ...]]:
    def observed() -> tuple[Request, ...]:
        seen.extend(wire.drain())
        return tuple(seen)

    return observed


def _registration_discovery_settled(requests: tuple[Request, ...]) -> bool:
    return any(
        "oauth-authorization-server" in item.target or "openid-configuration" in item.target for item in requests
    )


def _advertised_authorization_servers(gateway: Gateway, alias: str) -> tuple[str, ...]:
    response: Final = gateway.client.get(f"/.well-known/oauth-protected-resource/{alias}/mcp")
    assert response.status_code == 200, response.text
    return tuple(TypeAdapter(list[str]).validate_python(response.json()["authorization_servers"]))


def _eventually_advertises(gateway: Gateway, alias: str, issuer: str) -> None:
    eventually(
        lambda: gateway.client.get(f"/.well-known/oauth-protected-resource/{alias}/mcp"),
        lambda response: response.status_code == 200 and response.json()["authorization_servers"] == [issuer],
        seconds=40,
    )


def test_saving_a_pass_through_server_refetches_its_upstream_oauth_metadata(gateway: Gateway) -> None:
    moved: Final = threading.Event()
    with wire_server(_idp_upstream(lambda: wire.url, moved)) as wire, gateway.scenario() as scenario:
        alias: Final = "pt" + uuid.uuid4().hex[:8]
        identity: Final = _register_pass_through(scenario, wire, alias)
        assert _advertised_authorization_servers(gateway, alias) == (wire.url + "/idp-before",)
        assert _advertised_authorization_servers(gateway, alias) == (wire.url + "/idp-before",)
        moved.set()
        wire.drain()
        saved: Final = gateway.request("PUT", "/v1/mcp/server", {"server_id": identity, "description": "IdP moved"})
        assert saved.status_code == 202, saved.text
        assert _advertised_authorization_servers(gateway, alias) == (wire.url + "/idp-after",)
        assert any(request.target.startswith("/.well-known/oauth-protected-resource") for request in wire.drain()), (
            "the save must send protected-resource discovery back to the upstream"
        )


def test_peer_worker_stops_advertising_the_old_idp_after_a_save_on_another_worker(
    gateway: Gateway, peer: Gateway
) -> None:
    moved: Final = threading.Event()
    with wire_server(_idp_upstream(lambda: wire.url, moved)) as wire, gateway.scenario() as scenario:
        alias: Final = "pt" + uuid.uuid4().hex[:8]
        identity: Final = _register_pass_through(scenario, wire, alias)
        assert _advertised_authorization_servers(gateway, alias) == (wire.url + "/idp-before",)
        _eventually_advertises(peer, alias, wire.url + "/idp-before")
        moved.set()
        saved: Final = gateway.request("PUT", "/v1/mcp/server", {"server_id": identity, "description": "IdP moved"})
        assert saved.status_code == 202, saved.text
        assert _advertised_authorization_servers(gateway, alias) == (wire.url + "/idp-after",)
        _eventually_advertises(peer, alias, wire.url + "/idp-after")


def test_metadata_fetched_before_a_save_cannot_repopulate_the_cache_after_it(gateway: Gateway) -> None:
    moved: Final = threading.Event()
    hold: Final = _Hold()
    with (
        wire_server(_idp_upstream(lambda: wire.url, moved, hold)) as wire,
        gateway.scenario() as scenario,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        alias: Final = "pt" + uuid.uuid4().hex[:8]
        identity: Final = _register_pass_through(scenario, wire, alias)
        seen: Final[list[Request]] = []
        observed: Final = _wire_requests(wire, seen)
        eventually(observed, _registration_discovery_settled, seconds=10)
        settled: Final = len(seen)
        hold.armed.set()
        stale: Final = pool.submit(_advertised_authorization_servers, gateway, alias)
        eventually(observed, lambda requests: len(requests) > settled, seconds=10)
        assert seen[settled].target.startswith("/.well-known/oauth-protected-resource"), seen[settled:]
        moved.set()
        saved: Final = gateway.request("PUT", "/v1/mcp/server", {"server_id": identity, "description": "IdP moved"})
        assert saved.status_code == 202, saved.text
        hold.released.set()
        assert stale.result(timeout=30) == (wire.url + "/idp-before",)
        assert _advertised_authorization_servers(gateway, alias) == (wire.url + "/idp-after",)


@pytest.mark.covers("other.mcp.oauth.same_url_credentials_are_isolated_by_user_and_server")
@pytest.mark.parametrize("transition", ("revoke", "expire"))
def test_same_url_oauth_credentials_and_revocation_are_isolated_by_user_and_server(
    gateway: Gateway,
    transition: Literal["revoke", "expire"],
) -> None:
    with mcp_peer() as peer, gateway.scenario() as scenario:
        servers: Final = tuple(
            register_mcp(
                scenario,
                peer,
                "oauth" + uuid.uuid4().hex,
                auth_type="oauth2",
                oauth2_flow="authorization_code",
                authorization_url=peer.url + "/authorize",
                token_url=peer.url + "/token",
                credentials={"client_id": "synthetic-oauth-client"},
            )
            for _ in range(2)
        )
        users: Final = tuple(scenario.user(user_role="internal_user") for _ in range(2))
        keys: Final = tuple(
            scenario.key(user_id=user, object_permission={"mcp_servers": list(servers)}) for user in users
        )
        for user_index, key in enumerate(keys):
            for server_index, server_id in enumerate(servers):
                stored: Final = gateway.request(
                    "POST",
                    f"/v1/mcp/server/{server_id}/oauth-user-credential",
                    {"access_token": f"synthetic-user-{user_index}-server-{server_index}", "expires_in": 3600},
                    key=key,
                )
                assert stored.status_code == 200 and stored.json()["has_credential"] is True, stored.text
                scenario.cleanups.callback(
                    gateway.request,
                    "DELETE",
                    f"/v1/mcp/server/{server_id}/oauth-user-credential",
                    key=key,
                )
        names: Final = tuple(tool_names(gateway, keys[0], server) for server in servers)
        for generation in range(2):
            for user_index, key in enumerate(keys):
                for server_index, server_id in enumerate(servers):
                    peer.drain()
                    discovery: Final = gateway.request(
                        "GET",
                        "/mcp-rest/tools/list",
                        key=key,
                        params={"server_id": server_id},
                    )
                    call: Final = call_tool(gateway, key, server_id, names[server_index]["add"], {"a": 3, "b": 5})
                    observed: Final = peer.drain()
                    if generation == 1 and user_index == 0 and server_index == 0:
                        for rejected in (discovery, call):
                            assert rejected.status_code == 401, rejected.text
                            assert rejected.json() == {"detail": "Unauthorized"}, rejected.text
                            assert "resource_metadata=" in rejected.headers["www-authenticate"]
                        assert observed == (), "unusable credentials must not fall back to another user or server"
                    else:
                        assert discovery.status_code == 200, discovery.text
                        assert {tool["name"] for tool in discovery.json()["tools"]} == set(names[server_index].values())
                        assert call.status_code == 200 and call.json()["isError"] is False, call.text
                        assert call.json()["content"][0]["text"] == "8", call.text
                        calls: Final = tuple(item for item in observed if item["body"].get("method") == "tools/call")
                        assert len(calls) == 1
                        expected: Final = f"Bearer synthetic-user-{user_index}-server-{server_index}".encode()
                        assert calls[0]["headers"][b"authorization"] == expected
                        assert all(item["headers"].get(b"authorization") == expected for item in observed)
            if generation == 0:
                changed: Final = gateway.request(
                    "DELETE" if transition == "revoke" else "POST",
                    f"/v1/mcp/server/{servers[0]}/oauth-user-credential",
                    None
                    if transition == "revoke"
                    else {
                        "access_token": "synthetic-expired-user-0-server-0",
                        "expires_in": -60,
                    },
                    key=keys[0],
                )
                assert changed.status_code == 200, changed.text
                assert changed.json()["has_credential"] is (transition == "expire"), changed.text


def test_identity_binding_round_trips_and_validates_partial_updates(gateway: Gateway) -> None:
    with mcp_peer() as peer, oauth_server() as auth, gateway.scenario() as scenario:
        binding: Final = {"mode": "enforce", "issuer": auth.issuer, "audiences": ["integration"]}
        server_id: Final = register_mcp(
            scenario,
            peer,
            "bound" + uuid.uuid4().hex[:10],
            auth_type="oauth2",
            authorization_url=auth.issuer + "/authorize",
            token_url=auth.issuer + "/token",
            oauth_identity_binding=binding,
        )
        path: Final = f"/v1/mcp/server/{server_id}"
        saved: Final = until_asserted(lambda: gateway.get(path))
        configured: Final = saved.get("oauth_identity_binding")
        assert isinstance(configured, dict) and all(configured.get(key) == value for key, value in binding.items())
        listed: Final = gateway.request("GET", "/v1/mcp/server")
        assert listed.status_code == 200, listed.text
        assert (
            next(row for row in listed.json() if row["server_id"] == server_id)["oauth_identity_binding"] == configured
        )
        for routes in ([], ["/v1/mcp/server", path]):
            viewer: Final = scenario.key(object_permission={"mcp_servers": [server_id]}, allowed_routes=routes)
            detail: Final = gateway.request("GET", path, key=viewer)
            assert detail.status_code == 200 and detail.json().get("oauth_identity_binding") is None
            listing: Final = gateway.request("GET", "/v1/mcp/server", key=viewer)
            assert listing.status_code == 200, listing.text
            visible: Final = next(row for row in listing.json() if row["server_id"] == server_id)
            assert visible.get("oauth_identity_binding") is None
        unrelated: Final = gateway.request("PUT", "/v1/mcp/server", {"server_id": server_id, "instructions": "read"})
        assert unrelated.status_code == 202, unrelated.text
        assert _response_object(unrelated)["oauth_identity_binding"] == configured
        invalid: Final = gateway.request(
            "PUT", "/v1/mcp/server", {"server_id": server_id, "oauth2_flow": "client_credentials"}
        )
        assert invalid.status_code == 400, invalid.text
        after_rejection: Final = gateway.get(path)
        assert after_rejection["oauth_identity_binding"] == configured
        assert after_rejection["oauth2_flow"] == saved["oauth2_flow"]
        cleared: Final = gateway.request(
            "PUT", "/v1/mcp/server", {"server_id": server_id, "oauth_identity_binding": None}
        )
        assert cleared.status_code == 202, cleared.text
        after_clear: Final = _response_object(cleared)
        assert after_clear["oauth_identity_binding"] is None
        assert after_clear["updated_by"] == saved["created_by"] and after_clear["updated_by"]
        assert after_clear["updated_at"] != saved["updated_at"]
        eventually(lambda: gateway.get(path), lambda row: row["oauth_identity_binding"] is None)
        with ThreadPoolExecutor(max_workers=2) as editors:
            enable: Final = editors.submit(
                gateway.request, "PUT", "/v1/mcp/server", {"server_id": server_id, "oauth_identity_binding": binding}
            )
            delegate: Final = editors.submit(
                gateway.request, "PUT", "/v1/mcp/server", {"server_id": server_id, "delegate_auth_to_upstream": True}
            )
            assert sorted((enable.result().status_code, delegate.result().status_code)) == [202, 400]
        eventually(
            lambda: gateway.get(path),
            lambda row: (row["oauth_identity_binding"] == configured) != row["delegate_auth_to_upstream"],
        )


def test_incompatible_binding_is_rejected_before_create_commits(gateway: Gateway) -> None:
    with mcp_peer() as peer, oauth_server() as auth:
        server_id: Final = str(uuid.uuid4())
        created: Final = gateway.request(
            "POST",
            "/v1/mcp/server",
            {
                **peer.registration(),
                "server_id": server_id,
                "server_name": "bound" + uuid.uuid4().hex[:10],
                "auth_type": "oauth2",
                "oauth2_flow": "client_credentials",
                "oauth_identity_binding": {"mode": "audit", "issuer": auth.issuer, "audiences": ["integration"]},
            },
        )
        assert created.status_code == 400, created.text
        assert gateway.request("GET", f"/v1/mcp/server/{server_id}").status_code == 404


def test_identity_binding_uses_the_effective_flow_on_an_unstamped_record(gateway: Gateway) -> None:
    with mcp_peer() as peer, oauth_server() as auth, gateway.scenario() as scenario:
        server_id: Final = register_mcp(
            scenario,
            peer,
            "legacy" + uuid.uuid4().hex[:10],
            auth_type="oauth2",
            token_url=auth.issuer + "/token",
            credentials={"client_id": "integration", "client_secret": "test"},
        )
        write_rows('UPDATE "LiteLLM_MCPServerTable" SET oauth2_flow=NULL WHERE server_id=%s', (server_id,))
        binding: Final = {"issuer": auth.issuer, "audiences": ["integration"]}
        for mode, status in (("enforce", 400), ("disabled", 202)):
            changed: Final = gateway.request(
                "PUT", "/v1/mcp/server", {"server_id": server_id, "oauth_identity_binding": {**binding, "mode": mode}}
            )
            assert changed.status_code == status, changed.text


@pytest.mark.parametrize("field", ("credentials", "authorization_url", "token_url"))
def test_enforced_binding_rolls_back_an_edit_that_changes_the_inferred_grant(
    gateway: Gateway, field: Literal["credentials", "authorization_url", "token_url"]
) -> None:
    with mcp_peer() as peer, oauth_server() as auth, gateway.scenario() as scenario:
        client: Final = {"client_id": "integration", "client_secret": "test"}
        token_url: Final = auth.issuer + "/token"
        server_id: Final = register_mcp(
            scenario,
            peer,
            "legacy" + uuid.uuid4().hex[:10],
            auth_type="oauth2",
            oauth2_flow="authorization_code",
            authorization_url=auth.issuer + "/authorize" if field == "authorization_url" else None,
            token_url=None if field == "token_url" else token_url,
            credentials={"client_id": client["client_id"]} if field == "credentials" else client,
            oauth_identity_binding={"mode": "enforce", "issuer": auth.issuer, "audiences": ["integration"]},
        )
        write_rows('UPDATE "LiteLLM_MCPServerTable" SET oauth2_flow=NULL WHERE server_id=%s', (server_id,))
        snapshot: Final = (
            'SELECT md5(to_jsonb(s)::text) AS row_digest FROM "LiteLLM_MCPServerTable" s WHERE server_id=%s'
        )
        before: Final = read_rows(snapshot, (server_id,))
        assert len(before) == 1
        edit: Final = {"credentials": client, "authorization_url": None, "token_url": token_url}
        result: Final = gateway.request("PUT", "/v1/mcp/server", {"server_id": server_id, field: edit[field]})
        assert result.status_code == 400, result.text
        assert "oauth_identity_binding" in result.json()["detail"]
        assert read_rows(snapshot, (server_id,)) == before


def _signing_jwk(kid: str, *, private: bool = False) -> dict[str, object]:
    key: Final = generate_private_key(public_exponent=65537, key_size=2048)
    encoded: Final = jwt.algorithms.RSAAlgorithm.to_jwk(key if private else key.public_key())
    return {**TypeAdapter(dict[str, object]).validate_json(encoded), "kid": kid}


def test_identity_binding_inline_jwks_round_trip_through_create_update_and_read(gateway: Gateway) -> None:
    with mcp_peer() as peer, oauth_server() as auth, gateway.scenario() as scenario:
        first: Final = {"keys": [_signing_jwk("first")]}
        rotated: Final = {"keys": [_signing_jwk("second"), _signing_jwk("third")]}
        binding: Final = {"mode": "enforce", "issuer": auth.issuer, "audiences": ["integration"]}
        server_id: Final = register_mcp(
            scenario,
            peer,
            "pinned" + uuid.uuid4().hex[:10],
            auth_type="oauth2",
            authorization_url=auth.issuer + "/authorize",
            token_url=auth.issuer + "/token",
            oauth_identity_binding={**binding, "jwks": first},
        )
        path: Final = f"/v1/mcp/server/{server_id}"
        saved: Final = until_asserted(lambda: gateway.get(path))
        assert TypeAdapter(dict[str, object]).validate_python(saved["oauth_identity_binding"])["jwks"] == first
        listed: Final = gateway.request("GET", "/v1/mcp/server")
        assert listed.status_code == 200, listed.text
        assert (
            next(row for row in listed.json() if row["server_id"] == server_id)["oauth_identity_binding"]["jwks"]
            == first
        )

        updated: Final = gateway.request(
            "PUT", "/v1/mcp/server", {"server_id": server_id, "oauth_identity_binding": {**binding, "jwks": rotated}}
        )

        assert updated.status_code == 202, updated.text
        assert updated.json()["oauth_identity_binding"]["jwks"] == rotated
        eventually(lambda: gateway.get(path), lambda row: row["oauth_identity_binding"]["jwks"] == rotated)
        stored: Final = read_rows(
            'SELECT oauth_identity_binding FROM "LiteLLM_MCPServerTable" WHERE server_id=%s', (server_id,)
        )
        assert TypeAdapter(dict[str, object]).validate_python(stored[0]["oauth_identity_binding"])["jwks"] == rotated


@pytest.mark.parametrize(
    "unsafe", ("private_key", "symmetric_key", "no_kid", "malformed_key", "alg_none", "no_keys", "jwks_and_jwks_url")
)
def test_identity_binding_refuses_inline_jwks_that_are_not_pinned_public_keys(gateway: Gateway, unsafe: str) -> None:
    with mcp_peer() as peer, oauth_server() as auth, gateway.scenario() as scenario:
        public: Final = _signing_jwk("pinned")
        private: Final = _signing_jwk("leaked", private=True)
        shared_secret: Final = uuid.uuid4().hex + uuid.uuid4().hex
        rejected: Final = {
            "private_key": {"jwks": {"keys": [public, private]}},
            "symmetric_key": {"jwks": {"keys": [{"kty": "oct", "kid": "shared", "k": shared_secret}]}},
            "no_kid": {"jwks": {"keys": [{name: value for name, value in public.items() if name != "kid"}]}},
            "malformed_key": {"jwks": {"keys": [{"kty": "RSA", "kid": "broken", "e": public["e"]}]}},
            "alg_none": {"jwks": {"keys": [{**public, "alg": "none"}]}},
            "no_keys": {"jwks": {"keys": []}},
            "jwks_and_jwks_url": {"jwks": {"keys": [public]}, "jwks_url": auth.issuer + "/jwks"},
        }[unsafe]
        binding: Final = {"mode": "enforce", "issuer": auth.issuer, "audiences": ["integration"]}
        pinned: Final = {**binding, "jwks": {"keys": [public]}}
        oauth: Final = {
            "auth_type": "oauth2",
            "authorization_url": auth.issuer + "/authorize",
            "token_url": auth.issuer + "/token",
        }
        server_id: Final = register_mcp(
            scenario, peer, "pinned" + uuid.uuid4().hex[:10], **oauth, oauth_identity_binding=pinned
        )
        refused_id: Final = str(uuid.uuid4())

        created: Final = gateway.request(
            "POST",
            "/v1/mcp/server",
            {
                **peer.registration(),
                **oauth,
                "server_id": refused_id,
                "server_name": "refused" + uuid.uuid4().hex[:10],
                "oauth_identity_binding": {**binding, **rejected},
            },
        )
        updated: Final = gateway.request(
            "PUT", "/v1/mcp/server", {"server_id": server_id, "oauth_identity_binding": {**binding, **rejected}}
        )

        for response in (created, updated):
            assert response.status_code == 422, response.text
            assert "jwks" in response.text, response.text
            leaked: Final = tuple(
                value for value in (private["d"], private["p"], shared_secret) if str(value) in response.text
            )
            assert leaked == (), "the validation error echoed key material"
        assert gateway.request("GET", f"/v1/mcp/server/{refused_id}").status_code == 404
        assert gateway.get(f"/v1/mcp/server/{server_id}")["oauth_identity_binding"]["jwks"] == pinned["jwks"]


@pytest.mark.parametrize("missing", ("audiences", "issuer"))
def test_identity_binding_missing_a_field_leaves_the_submitted_keys_out_of_the_422(
    gateway: Gateway, missing: str
) -> None:
    private: Final = _signing_jwk("leaked", private=True)
    complete: Final = {"mode": "enforce", "issuer": "https://idp.invalid", "audiences": ["integration"]}
    binding: Final = {
        **{name: value for name, value in complete.items() if name != missing},
        "jwks": {"keys": [private]},
    }

    created: Final = gateway.request(
        "POST",
        "/v1/mcp/server",
        {
            "server_name": "refused" + uuid.uuid4().hex[:10],
            "url": "http://127.0.0.1:9/mcp",
            "transport": "http",
            "auth_type": "oauth2",
            "oauth_identity_binding": binding,
        },
    )
    updated: Final = gateway.request(
        "PUT", "/v1/mcp/server", {"server_id": str(uuid.uuid4()), "oauth_identity_binding": binding}
    )

    for response in (created, updated):
        assert response.status_code == 422, response.text
        details: Final = TypeAdapter(list[dict[str, object]]).validate_python(_response_object(response)["detail"])
        assert ["body", "oauth_identity_binding", missing] in [detail["loc"] for detail in details], response.text
        leaked: Final = tuple(
            member for member in ("d", "p", "q", "dp", "dq", "qi") if str(private[member]) in response.text
        )
        assert leaked == (), "the validation error echoed key material"


def test_config_file_identity_binding_carries_its_inline_jwks(gateway: Gateway, tmp_path: Path) -> None:
    with mcp_peer() as peer, oauth_server() as auth:
        alias: Final = "pinned_config_" + uuid.uuid4().hex[:8]
        server_id: Final = "pinned-" + uuid.uuid4().hex[:12]
        jwks: Final = {"keys": [_signing_jwk("from-config")]}
        config: Final = yaml.safe_load((Path(__file__).resolve().parents[1] / "proxy_config.yaml").read_text())
        config["mcp_servers"] = {
            alias: {
                **peer.registration(),
                "alias": alias,
                "server_id": server_id,
                "auth_type": "oauth2",
                "oauth2_flow": "authorization_code",
                "authorization_url": auth.issuer + "/authorize",
                "token_url": auth.issuer + "/token",
                "oauth_identity_binding": {
                    "mode": "enforce",
                    "issuer": auth.issuer,
                    "audiences": ["integration"],
                    "jwks": jwks,
                },
            }
        }
        config_path: Final = tmp_path / "pinned-jwks.yaml"
        config_path.write_text(yaml.safe_dump(config))

        with owned_proxy(gateway, tmp_path, {}, config=config_path) as candidate:
            loaded: Final = candidate.get(f"/v1/mcp/server/{server_id}")

        assert TypeAdapter(dict[str, object]).validate_python(loaded["oauth_identity_binding"])["jwks"] == jwks


def test_config_file_identity_binding_missing_a_field_keeps_the_pinned_keys_out_of_the_boot_log(
    gateway: Gateway, tmp_path: Path
) -> None:
    private: Final = TypeAdapter(dict[str, object]).validate_json(
        jwt.algorithms.RSAAlgorithm.to_jwk(generate_private_key(public_exponent=65537, key_size=2048))
    )
    binding: Final = {"mode": "enforce", "issuer": "https://idp.invalid", "jwks": {"keys": [private]}}
    server: Final = {
        "url": "http://127.0.0.1:9/mcp",
        "transport": "http",
        "auth_type": "oauth2",
        "oauth2_flow": "authorization_code",
        "authorization_url": "https://idp.invalid/authorize",
        "token_url": "https://idp.invalid/token",
        "oauth_identity_binding": binding,
    }
    base: Final = TypeAdapter(dict[str, object]).validate_python(
        yaml.safe_load((Path(__file__).resolve().parents[1] / "proxy_config.yaml").read_text())
    )
    config_path: Final = tmp_path / "binding-without-audiences.yaml"
    config_path.write_text(yaml.safe_dump({**base, "mcp_servers": {"no_audiences": server}}, sort_keys=False))

    log: Final = refused_boot_log(gateway, tmp_path, {}, config=config_path)

    assert "oauth_identity_binding.audiences" in log, log[-4000:]
    leaked: Final = tuple(member for member in ("d", "p", "q", "dp", "dq", "qi") if str(private[member])[-16:] in log)
    assert leaked == (), "the boot log echoed key material"
