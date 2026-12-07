from __future__ import annotations

import io
import json
import secrets
import ssl
from collections.abc import Iterator
from functools import partial
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from urllib.parse import parse_qs

import httpx
import pytest
import requests as oauth_http
from click.testing import CliRunner
from filelock import FileLock

from litellm.constants import CLI_LOCAL_PROXY_RESOURCE_PATH
from litellm.litellm_core_utils.cli_keyring import SecretErased, SecretFound, SecretMissing, SecretStored
from litellm.proxy.client.cli.commands import local_proxy
from litellm.proxy.client.cli.commands.auth import logout

_NOW = 1_000_000
_BASE = "https://gateway.example"
_OAUTH_BASE = "https://GATEWAY.example:443"


class _MemoryVault:
    def __init__(self, record):
        self.blob = json.dumps(record)

    def read(self):
        return SecretMissing() if self.blob is None else SecretFound(self.blob)

    def write(self, blob):
        self.blob = blob
        return SecretStored()

    def erase(self):
        self.blob = None
        return SecretErased()


class _Connection:
    def __init__(self, request: bytes) -> None:
        self.input = io.BytesIO(request)
        self.output = io.BytesIO()

    def makefile(self, *args):
        return self.input if args[0] == "rb" else self.output

    def sendall(self, data):
        self.output.write(data)


class _Events(httpx.SyncByteStream):
    def __iter__(self) -> Iterator[bytes]:
        yield b"data: first\n\n"
        yield b"data: second\n\n"


@pytest.fixture
def relay(monkeypatch, tmp_path):
    key = secrets.token_urlsafe(32)
    gateway_key = secrets.token_urlsafe(32)
    requests = []
    state = SimpleNamespace(response_status=200, gateway_key=gateway_key, token_status=200, revoke_status=200)
    oauth_requests = []
    record = {
        "base_url": _BASE,
        "key": gateway_key,
        "client_id": "test-client",
        "refresh_token": "initial-refresh",
        "expires_at": _NOW + 600,
        "token_endpoint": f"{_OAUTH_BASE}/token",
        "revocation_endpoint": f"{_OAUTH_BASE}/revoke",
        "resource": f"{_OAUTH_BASE}{CLI_LOCAL_PROXY_RESOURCE_PATH}",
    }
    vault = _MemoryVault(record)
    monkeypatch.setattr(local_proxy, "_GATEWAY_LOGIN", vault)
    monkeypatch.setattr(local_proxy, "get_cli_token_file_path", lambda: str(tmp_path / "token.json"))
    monkeypatch.setattr(local_proxy, "fresh_api_key", partial(local_proxy.fresh_api_key, now=lambda: _NOW))
    marker = tmp_path / "local-proxy-initialized"
    marker.touch()

    def oauth_send(_self, request, **_kwargs):
        assert request.url.startswith(_BASE)
        path = request.path_url
        oauth_requests.append((path, parse_qs(request.body)))
        status = state.token_status if path == "/token" else state.revoke_status
        if isinstance(status, Exception):
            raise status
        response = oauth_http.Response()
        response.status_code = status
        response._content = (
            b'{"access_token":"renewed-access","refresh_token":"renewed-refresh","expires_in":600}'
            if response.status_code == 200
            else b'{"error":"temporarily_unavailable"}'
        )
        return response

    monkeypatch.setattr(oauth_http.Session, "send", oauth_send)

    def upstream(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            state.response_status,
            headers={
                "content-type": "text/event-stream",
                "x-litellm-response-cost": "0.25",
                "set-cookie": "session=example",
                "access-control-allow-origin": "*",
                "location": "https://elsewhere.example/",
            },
            stream=_Events(),
        )

    client = httpx.Client
    monkeypatch.setattr(
        local_proxy.httpx, "Client", lambda **kwargs: client(transport=httpx.MockTransport(upstream), **kwargs)
    )
    monkeypatch.setattr(ThreadingHTTPServer, "__init__", lambda self, address, handler: None)
    server = local_proxy.LocalProxyServer(8766, _BASE, key, record["client_id"], vault, ssl.create_default_context())
    server.server_port = 8766

    def send(method, path, *, host="127.0.0.1:8766", auth="bearer", headers=(), body=b""):
        credential = {
            "bearer": [f"Authorization: Bearer {key}"],
            "anthropic": [f"x-api-key: {key}"],
            "invalid": ["Authorization: Bearer invalid"],
            "missing": [],
            "both": [f"Authorization: Bearer {key}", f"x-api-key: {key}"],
        }[auth]
        request = (
            "\r\n".join(
                (
                    f"{method} {path} HTTP/1.1",
                    f"Host: {host}",
                    f"Content-Length: {len(body)}",
                    *credential,
                    *headers,
                    "",
                    "",
                )
            ).encode()
            + body
        )
        connection = _Connection(request)
        local_proxy._LocalProxyHandler(connection, ("127.0.0.1", 12345), server)
        return connection.output.getvalue()

    state.record = record
    state.vault = vault
    state.marker = marker
    state.oauth_requests = oauth_requests
    yield send, requests, state


@pytest.mark.parametrize(
    ("method", "path", "options", "status"),
    [
        ("GET", "/v1/models", {"host": "example.com:8766"}, 403),
        ("GET", "/v1/models", {"headers": ["Origin: null"]}, 403),
        ("GET", "/v1/models", {"headers": ["Host: localhost:8766"]}, 403),
        ("GET", "/v1/models", {"auth": "missing"}, 401),
        ("GET", "/v1/models", {"auth": "invalid"}, 401),
        ("GET", "/v1/models", {"auth": "both"}, 401),
        ("POST", "/key/generate", {}, 403),
        ("POST", "/v1/models", {}, 403),
        ("GET", "http://127.0.0.1:8766/v1/models", {}, 403),
        ("GET", "/v1/models/../user/info", {}, 403),
        ("GET", "/v1/models?scope=expand", {}, 403),
        ("GET", "/v1/models?team_id=other", {}, 403),
        ("POST", "/v1/messages?team_id=other", {}, 403),
        ("OPTIONS", "/v1/models", {}, 403),
        ("POST", "/v1/embeddings", {"headers": ["Transfer-Encoding: chunked"]}, 400),
    ],
)
def test_local_proxy_rejects_unauthorized_requests_without_contacting_gateway(relay, method, path, options, status):
    send, requests, _ = relay
    assert send(method, path, **options).startswith(f"HTTP/1.1 {status} ".encode())
    assert not requests


def test_local_proxy_forwards_anthropic_json_and_streams_events_with_gateway_auth(relay):
    send, requests, state = relay
    body = b'{"model":"sample","stream":true}'
    response = send(
        "POST",
        "/v1/messages",
        host="localhost:8766",
        auth="anthropic",
        body=body,
        headers=("Content-Type: application/json", "anthropic-version: 2023-06-01", "x-litellm-api-key: ignored"),
    )
    (request,) = requests
    assert request.url == "https://gateway.example/v1/messages"
    assert request.content == body
    assert request.headers["Authorization"] == f"Bearer {state.gateway_key}"
    assert request.headers["anthropic-version"] == "2023-06-01"
    assert request.headers["x-litellm-tags"] == "client=lite-local-proxy"
    assert "x-api-key" not in request.headers
    assert "x-litellm-api-key" not in request.headers
    assert b"Transfer-Encoding: chunked" in response
    assert b"x-litellm-response-cost: 0.25\r\n" in response
    assert response.endswith(b"d\r\ndata: first\n\n\r\ne\r\ndata: second\n\n\r\n0\r\n\r\n")
    assert b"access-control-allow-origin" not in response.lower()
    assert b"set-cookie" not in response.lower()


def test_local_proxy_forwards_model_list_presentation_options(relay):
    send, requests, _ = relay
    path = "/v1/models?include_metadata=true&fallback_type=general"

    assert send("GET", path).startswith(b"HTTP/1.1 200 ")
    assert requests[0].url == f"{_BASE}{path}"


def test_local_proxy_refuses_redirect_and_reports_when_login_is_lost(relay):
    send, requests, state = relay
    state.response_status = 307
    response = send("GET", "/v1/models")
    assert response.startswith(b"HTTP/1.1 502 ")
    assert b"Location" not in response
    assert len(requests) == 1
    state.marker.unlink()
    response = send("GET", "/v1/models")
    assert response.startswith(b"HTTP/1.1 401 ")
    assert b"sign in again" in response
    assert len(requests) == 1


@pytest.mark.parametrize("failure", [503, oauth_http.ConnectionError("gateway down")])
@pytest.mark.parametrize("remaining_seconds", [0, 10])
def test_local_proxy_retries_refresh_and_saves_the_rotated_pair(relay, failure, remaining_seconds):
    send, requests, state = relay
    state.vault.write(json.dumps({**state.record, "expires_at": _NOW + remaining_seconds}))
    state.token_status = failure

    first_response = send("GET", "/v1/models")
    if remaining_seconds:
        assert first_response.startswith(b"HTTP/1.1 200 ")
        assert requests[-1].headers["Authorization"] == f"Bearer {state.gateway_key}"
    else:
        assert first_response.startswith(b"HTTP/1.1 401 ")
        assert not requests

    state.token_status = 200
    assert send("GET", "/v1/models").startswith(b"HTTP/1.1 200 ")
    assert send("GET", "/v1/models").startswith(b"HTTP/1.1 200 ")
    assert requests[-1].headers["Authorization"] == "Bearer renewed-access"
    assert requests[-2].headers["Authorization"] == "Bearer renewed-access"
    payload = {
        "grant_type": ["refresh_token"],
        "refresh_token": ["initial-refresh"],
        "client_id": ["test-client"],
        "resource": [state.record["resource"]],
    }
    assert state.oauth_requests == [("/token", payload), ("/token", payload)]
    stored = json.loads(state.vault.blob)
    assert (stored["key"], stored["refresh_token"], stored["expires_at"]) == (
        "renewed-access",
        "renewed-refresh",
        _NOW + 600,
    )


def test_local_logout_stops_forwarding_and_retries_revocation_with_the_rotated_token(relay, monkeypatch, tmp_path):
    send, requests, state = relay
    monkeypatch.setenv("HOME", str(tmp_path))
    state.vault.write(json.dumps({**state.record, "expires_at": _NOW}))
    assert send("GET", "/v1/models").startswith(b"HTTP/1.1 200 ")
    state.revoke_status = 503

    result = CliRunner().invoke(logout)
    assert result.exit_code == 1
    assert "signed out, but the gateway did not confirm revocation" in result.output
    assert send("GET", "/v1/models").startswith(b"HTTP/1.1 401 ")
    assert json.loads(state.vault.blob)["refresh_token"] == "renewed-refresh"
    assert len(requests) == 1

    state.revoke_status = 200
    result = CliRunner().invoke(logout)
    assert result.exit_code == 0, result.output
    assert not state.marker.exists()
    assert state.vault.read() == SecretMissing()
    assert (
        state.oauth_requests[1:]
        == [
            (
                "/revoke",
                {"token": ["renewed-refresh"], "token_type_hint": ["refresh_token"], "client_id": ["test-client"]},
            )
        ]
        * 2
    )
    assert send("GET", "/v1/models").startswith(b"HTTP/1.1 401 ")
    assert len(requests) == 1


def test_local_logout_reports_failure_when_the_state_lock_is_busy(relay, monkeypatch, tmp_path):
    send, requests, state = relay
    monkeypatch.setattr(local_proxy, "FileLock", lambda path, **options: FileLock(path, **{**options, "timeout": 0}))
    with FileLock(tmp_path / "local-proxy-state.lock"):
        result = CliRunner().invoke(logout)
        assert result.exit_code == 1
        assert "Could not clear the local proxy login. Run lite logout again." in result.output
        assert send("GET", "/v1/models").startswith(b"HTTP/1.1 401 ")
        assert not requests

    assert send("GET", "/v1/models").startswith(b"HTTP/1.1 200 ")
    assert not state.oauth_requests
