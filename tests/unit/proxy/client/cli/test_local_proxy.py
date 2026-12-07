from __future__ import annotations

import io
import secrets
from collections.abc import Iterator
from types import SimpleNamespace

import httpx
import pytest

from litellm.proxy.client.cli.commands import local_proxy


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
def relay(monkeypatch):
    key = secrets.token_urlsafe(32)
    gateway_key = secrets.token_urlsafe(32)
    requests = []
    state = SimpleNamespace(response_status=200, gateway_key=gateway_key)

    def upstream(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            state.response_status,
            headers={
                "content-type": "text/event-stream",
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
    server = object.__new__(local_proxy.LocalProxyServer)
    server.server_port = 8766
    server.base_url = "https://gateway.example"
    server.local_key = key.encode()
    server.gateway_key = lambda: state.gateway_key
    server.tls = True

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
    assert response.endswith(b"d\r\ndata: first\n\n\r\ne\r\ndata: second\n\n\r\n0\r\n\r\n")
    assert b"access-control-allow-origin" not in response.lower()
    assert b"set-cookie" not in response.lower()


def test_local_proxy_refuses_redirect_and_reports_when_login_is_lost(relay):
    send, requests, state = relay
    state.response_status = 307
    response = send("GET", "/v1/models")
    assert response.startswith(b"HTTP/1.1 502 ")
    assert b"Location" not in response
    assert len(requests) == 1
    state.gateway_key = None
    response = send("GET", "/v1/models")
    assert response.startswith(b"HTTP/1.1 401 ")
    assert b"sign in again" in response
    assert len(requests) == 1
