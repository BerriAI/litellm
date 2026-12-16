from __future__ import annotations

import errno
import io
import json
import os
import secrets
import ssl
import sys
import threading
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Final, TypedDict
from urllib.parse import parse_qs

import httpx
import keyring
import pytest
import requests_mock
from click.testing import CliRunner
from filelock import FileLock
from requests import ConnectionError as GatewayConnectionError
from requests import ReadTimeout
from typing_extensions import ReadOnly, override

from litellm.constants import CLI_LOCAL_PROXY_RESOURCE_PATH
from litellm.litellm_core_utils import private_json
from litellm.litellm_core_utils.cli_keyring import (
    KEYRING_PREFLIGHT_ACCOUNT,
    KEYRING_SERVICE,
    KeyringUnreachable,
    KeyringVault,
    SecretErased,
    SecretFound,
    SecretMissing,
    SecretStored,
)
from litellm.proxy.client.cli.commands import local_proxy
from litellm.proxy.client.cli.commands.auth import logout
from litellm.proxy.client.cli.commands.pkce_login import CLI_AUTH_DISCOVERY_PATH
from litellm.proxy.client.cli.main import cli

_NOW: Final = 1_000_000
_BASE: Final = "https://gateway.example"
_OAUTH_BASE: Final = "https://GATEWAY.example:443"
_CLIENT_ID: Final = "test-client"


@pytest.mark.parametrize(
    ("gateway", "opt_in", "allowed"),
    [
        ("https://gateway.example", False, True),
        ("http://127.0.0.1:4000", False, False),
        ("http://127.0.0.1:4000", True, True),
        ("http://localhost:4000", True, True),
        ("http://[::1]:4000", True, True),
        ("http://gateway.example", True, False),
    ],
)
def test_local_relay_gateway_transport_defaults_to_https(
    gateway: str, opt_in: bool, allowed: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_CLI_LOCAL_PROXY_ALLOW_HTTP_GATEWAY", "1" if opt_in else "0")
    assert local_proxy._gateway_url_allowed(gateway) is allowed


def test_local_relay_listener_requires_tls_or_explicit_http() -> None:
    result = CliRunner().invoke(cli, ["local-proxy"])

    assert result.exit_code == 2
    assert "Pass --tls-cert and --tls-key" in result.output
    assert "--disable-tls-required" in result.output


def test_local_relay_refuses_windows_before_signing_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(local_proxy, "sys", SimpleNamespace(platform="win32"))

    result = CliRunner().invoke(cli, ["local-proxy", "--disable-tls-required"])

    assert result.exit_code == 1
    assert "The local proxy requires macOS or Linux with an OS keychain." in result.output


class _MemoryVault:
    def __init__(self, blob: str | None) -> None:
        self.blob: str | None = blob
        self.writable = True

    def read(self) -> SecretMissing | SecretFound:
        return SecretMissing() if self.blob is None else SecretFound(self.blob)

    def write(self, blob: str) -> SecretStored | KeyringUnreachable:
        if not self.writable:
            return KeyringUnreachable()
        self.blob = blob
        return SecretStored()

    def erase(self) -> SecretErased:
        self.blob = None
        return SecretErased()


class _Connection:
    def __init__(self, request: bytes) -> None:
        self.input = io.BytesIO(request)
        self.output = io.BytesIO()

    def makefile(self, mode: str, _buffering: int) -> io.BytesIO:
        return self.input if mode == "rb" else self.output

    def sendall(self, data: bytes) -> None:
        self.output.write(data)


class _Events(httpx.SyncByteStream):
    @override
    def __iter__(self) -> Iterator[bytes]:
        yield b"data: first\n\n"
        yield b"data: second\n\n"


class _SendOptions(TypedDict, total=False):
    host: ReadOnly[str]
    auth: ReadOnly[str]
    headers: ReadOnly[Sequence[str]]
    body: ReadOnly[bytes]


@dataclass(slots=True)
class _RelayState:
    marker: Path
    record: dict[str, str | int]
    vault: _MemoryVault
    local_key_vault: _MemoryVault
    pending: _MemoryVault
    gateway_key: str
    oauth: requests_mock.Mocker
    response_status: int = 200
    requests: list[httpx.Request] = field(default_factory=list)

    @property
    def oauth_requests(self) -> tuple[tuple[str, dict[str, list[str]]], ...]:
        return tuple((request.path, parse_qs(request.text)) for request in self.oauth.request_history)


@dataclass(frozen=True, slots=True)
class _Relay:
    server: local_proxy.LocalProxyServer
    key: str
    state: _RelayState

    def send(
        self,
        method: str,
        path: str,
        *,
        host: str = "127.0.0.1:8766",
        auth: str = "bearer",
        headers: Sequence[str] = (),
        body: bytes = b"",
    ) -> bytes:
        credential: Final = {
            "bearer": [f"Authorization: Bearer {self.key}"],
            "anthropic": [f"x-api-key: {self.key}"],
            "invalid": ["Authorization: Bearer invalid"],
            "missing": [],
            "both": [f"Authorization: Bearer {self.key}", f"x-api-key: {self.key}"],
        }[auth]
        request: Final = (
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
        connection: Final = _Connection(request)
        local_proxy._LocalProxyHandler(connection, ("127.0.0.1", 12345), self.server)
        return connection.output.getvalue()


@pytest.fixture
def relay(monkeypatch: pytest.MonkeyPatch, requests_mock: requests_mock.Mocker) -> Iterator[_Relay]:
    key: Final = secrets.token_urlsafe(32)
    gateway_key: Final = secrets.token_urlsafe(32)
    record: Final[dict[str, str | int]] = {
        "base_url": _BASE,
        "key": gateway_key,
        "client_id": _CLIENT_ID,
        "refresh_token": "initial-refresh",
        "expires_at": _NOW + 600,
        "token_endpoint": f"{_OAUTH_BASE}/token",
        "revocation_endpoint": f"{_OAUTH_BASE}/revoke",
        "resource": f"{_OAUTH_BASE}{CLI_LOCAL_PROXY_RESOURCE_PATH}",
    }
    marker: Final = local_proxy._state_marker()
    marker.parent.mkdir(mode=0o700)
    marker.touch()
    vault: Final = _MemoryVault(json.dumps(record))
    key_vault: Final = _MemoryVault(key)
    pending: Final = _MemoryVault(None)
    state: Final = _RelayState(marker, record, vault, key_vault, pending, gateway_key, requests_mock)
    monkeypatch.setattr(local_proxy, "_GATEWAY_LOGIN", vault)
    monkeypatch.setattr(local_proxy, "_LOCAL_KEY", key_vault)
    monkeypatch.setattr(local_proxy, "_PENDING_REVOCATIONS", pending)
    requests_mock.post(
        f"{_OAUTH_BASE}/token",
        json={"access_token": "renewed-access", "refresh_token": "renewed-refresh", "expires_in": 600},
    )

    def upstream(request: httpx.Request) -> httpx.Response:
        state.requests.append(request)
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

    with local_proxy.LocalProxyServer(
        8766,
        _BASE,
        key,
        _CLIENT_ID,
        vault,
        ssl.create_default_context(),
        now=lambda: _NOW,
        upstream_transport=httpx.MockTransport(upstream),
        bind_and_activate=False,
    ) as server:
        server.server_port = 8766
        yield _Relay(server, key, state)


def test_relay_caps_request_workers_and_reuses_the_slot(relay: _Relay, monkeypatch: pytest.MonkeyPatch) -> None:
    started: Final[list[object]] = []
    closed: Final[list[object]] = []
    monkeypatch.setattr(ThreadingHTTPServer, "process_request", lambda self, request, address: started.append(request))
    monkeypatch.setattr(ThreadingHTTPServer, "process_request_thread", lambda self, request, address: None)
    monkeypatch.setattr(ThreadingHTTPServer, "shutdown_request", lambda self, request: closed.append(request))
    requests: Final = [object() for _ in range(local_proxy._MAX_CONNECTIONS + 1)]
    address: Final = ("127.0.0.1", 12345)

    for request in requests:
        relay.server.process_request(request, address)

    assert started == requests[:-1]
    assert closed == requests[-1:]
    relay.server.process_request_thread(requests[0], address)
    replacement: Final = object()
    relay.server.process_request(replacement, address)
    assert started[-1] is replacement


def test_relay_applies_a_deadline_while_reading_headers(relay: _Relay, monkeypatch: pytest.MonkeyPatch) -> None:
    callbacks: Final[list[Callable[[], None]]] = []
    shutdown_modes: Final[list[int]] = []

    class Timer:
        daemon = False

        def __init__(self, delay: float, callback: Callable[[], None]) -> None:
            assert delay == 15
            callbacks.append(callback)

        def start(self) -> None:
            pass

        def cancel(self) -> None:
            pass

    class Headers(io.BytesIO):
        @override
        def readline(self, size: int | None = -1) -> bytes:
            line: Final = super().readline(size)
            if not line:
                callbacks[0]()
            return line

    class Connection(_Connection):
        def shutdown(self, mode: int) -> None:
            shutdown_modes.append(mode)

    connection: Final = Connection(b"")
    connection.input = Headers(b"GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1:8766\r\n")
    monkeypatch.setattr(threading, "Timer", Timer)

    local_proxy._LocalProxyHandler(connection, ("127.0.0.1", 12345), relay.server)

    assert shutdown_modes == [local_proxy.socket.SHUT_RDWR]
    assert relay.state.requests == []


@pytest.mark.parametrize(
    ("expires", "expected_events", "expected_bodies", "expected_status"),
    [
        (False, ["body timer finished", "gateway contacted"], [b"{}"], b"HTTP/1.1 200 OK"),
        (True, ["connection closed", "body timer finished"], [], b""),
    ],
)
def test_relay_stops_the_body_deadline_before_forwarding(
    relay: _Relay,
    monkeypatch: pytest.MonkeyPatch,
    expires: bool,
    expected_events: list[str],
    expected_bodies: list[bytes],
    expected_status: bytes,
) -> None:
    timers: Final[list[Timer]] = []
    events: Final[list[str]] = []

    class Timer:
        daemon = False

        def __init__(self, delay: float, callback: Callable[[], None]) -> None:
            self.delay = delay
            self.callback = callback
            self.cancelled = False
            timers.append(self)

        def start(self) -> None:
            pass

        def cancel(self) -> None:
            self.cancelled = True

        def join(self) -> None:
            assert self.cancelled
            events.append("body timer finished")

    class Body(io.BytesIO):
        @override
        def read(self, size: int | None = -1) -> bytes:
            header_deadline, body_deadline = timers
            assert header_deadline.cancelled
            assert body_deadline.delay == local_proxy._REQUEST_BODY_TIMEOUT
            assert not body_deadline.cancelled
            if expires:
                body_deadline.callback()
            return super().read(size)

    class Connection(_Connection):
        def shutdown(self, mode: int) -> None:
            assert mode == local_proxy.socket.SHUT_RDWR
            events.append("connection closed")

    transport: Final = relay.server.upstream_transport
    assert isinstance(transport, httpx.MockTransport)
    handle_request: Final = transport.handle_request

    def upstream(request: httpx.Request) -> httpx.Response:
        events.append("gateway contacted")
        return handle_request(request)

    connection: Final = Connection(b"")
    connection.input = Body(
        (
            "POST /v1/messages HTTP/1.1\r\n"
            "Host: 127.0.0.1:8766\r\n"
            f"x-api-key: {relay.key}\r\n"
            "Content-Length: 2\r\n\r\n{}"
        ).encode()
    )
    monkeypatch.setattr(threading, "Timer", Timer)
    monkeypatch.setattr(transport, "handle_request", upstream)

    local_proxy._LocalProxyHandler(connection, ("127.0.0.1", 12345), relay.server)

    assert events == expected_events
    assert [request.content for request in relay.state.requests] == expected_bodies
    assert connection.output.getvalue().split(b"\r\n", 1)[0] == expected_status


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
        ("POST", "/v1/messages?beta=true&team_id=other", {}, 403),
        ("POST", "/v1/messages?beta=true&beta=true", {}, 403),
        ("POST", "/v1/chat/completions?beta=true", {}, 403),
        ("OPTIONS", "/v1/models", {}, 403),
        ("POST", "/v1/embeddings", {"headers": ["Transfer-Encoding: chunked"]}, 400),
    ],
)
def test_local_proxy_rejects_unauthorized_requests_without_contacting_gateway(
    relay: _Relay, method: str, path: str, options: _SendOptions, status: int
) -> None:
    assert relay.send(method, path, **options).startswith(f"HTTP/1.1 {status} ".encode())
    assert not relay.state.requests


@pytest.mark.parametrize("path", ["/v1/messages", "/v1/messages?beta=true"])
def test_local_proxy_forwards_anthropic_json_and_streams_events_with_gateway_auth(relay: _Relay, path: str) -> None:
    state: Final = relay.state
    body: Final = b'{"model":"sample","stream":true}'
    response: Final = relay.send(
        "POST",
        path,
        host="localhost:8766",
        auth="anthropic",
        body=body,
        headers=(
            "Content-Type: application/json",
            "anthropic-version: 2023-06-01",
            "User-Agent: GitHubCopilotChat/1.0",
            "x-litellm-session-id: copilot-session",
            "baggage: tenant=engineering",
            "baggage: region=west",
            "x-litellm-api-key: ignored",
            "x-litellm-tags: team:inference, project:copilot",
            "x-litellm-tags: cost-center:engineering",
        ),
    )
    assert response.startswith(b"HTTP/1.1 200 "), response
    assert len(state.requests) == 1
    request: Final = state.requests[0]
    assert request.url == f"{_BASE}{path}"
    assert request.content == body
    assert request.headers["Authorization"] == f"Bearer {state.gateway_key}"
    assert request.headers["anthropic-version"] == "2023-06-01"
    assert request.headers["user-agent"] == "GitHubCopilotChat/1.0"
    assert request.headers["x-litellm-session-id"] == "copilot-session"
    assert request.headers.get_list("baggage") == ["tenant=engineering", "region=west"]
    assert (
        request.headers["x-litellm-tags"]
        == "team:inference, project:copilot, cost-center:engineering, client=lite-local-proxy"
    )
    assert "x-api-key" not in request.headers
    assert "x-litellm-api-key" not in request.headers
    assert b"Transfer-Encoding: chunked" in response
    assert b"x-litellm-response-cost: 0.25\r\n" in response
    assert response.endswith(b"d\r\ndata: first\n\n\r\ne\r\ndata: second\n\n\r\n0\r\n\r\n")
    assert b"access-control-allow-origin" not in response.lower()
    assert b"set-cookie" not in response.lower()


def test_local_proxy_forwards_model_list_presentation_options(relay: _Relay) -> None:
    path: Final = "/v1/models?include_metadata=true&fallback_type=general"

    response: Final = relay.send("GET", path, auth="anthropic")
    assert response.startswith(b"HTTP/1.1 200 ")
    assert b"Cache-Control: no-store\r\n" in response
    assert relay.state.requests[0].url == f"{_BASE}{path}"
    assert relay.state.requests[0].headers["x-litellm-tags"] == "client=lite-local-proxy"


def test_relay_holds_request_body_budget_until_upstream_stream_closes(
    relay: _Relay, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(local_proxy, "_MAX_BUFFERED_BODY_BYTES", 8, raising=False)
    transport: Final = relay.server.upstream_transport
    assert isinstance(transport, httpx.MockTransport)
    original: Final = transport.handle_request
    overlapping_status: Final[list[bytes]] = []
    path: Final = "/v1/messages"

    class Stream(httpx.SyncByteStream):
        @override
        def __iter__(self) -> Iterator[bytes]:
            for body in (b"abc", b"abcd"):
                response: Final = relay.send("POST", path, body=body)
                overlapping_status.append(response.split(b"\r\n", 1)[0])
            yield b"data: first\n\n"

    def upstream(request: httpx.Request) -> httpx.Response:
        response: Final = original(request)
        if request.content == b"first":
            response.stream = Stream()
        return response

    monkeypatch.setattr(transport, "handle_request", upstream)

    assert relay.send("POST", path, body=b"first").startswith(b"HTTP/1.1 200 ")
    assert overlapping_status == [b"HTTP/1.1 200 OK", b"HTTP/1.1 503 Service Unavailable"]
    assert relay.send("POST", path, body=b"abcd").startswith(b"HTTP/1.1 200 ")
    assert [request.content for request in relay.state.requests] == [b"first", b"abc", b"abcd"]


def test_local_proxy_refuses_redirect_and_reports_when_login_is_lost(relay: _Relay) -> None:
    send: Final = relay.send
    state: Final = relay.state
    requests: Final = state.requests
    state.response_status = 307
    redirect: Final = send("GET", "/v1/models")
    assert redirect.startswith(b"HTTP/1.1 502 ")
    assert b"Cache-Control: no-store\r\n" in redirect
    assert b"Location" not in redirect
    assert len(requests) == 1
    state.marker.unlink()
    response: Final = send("GET", "/v1/models")
    assert response.startswith(b"HTTP/1.1 401 ")
    assert b"sign in again" in response
    assert len(requests) == 1


@pytest.mark.skipif(os.name != "posix", reason="The relay requires POSIX directory ownership")
@pytest.mark.parametrize("unsafe_state", ["group", "other", "wrong owner", "symlink"])
def test_local_proxy_refuses_untrusted_state_directory(
    relay: _Relay, monkeypatch: pytest.MonkeyPatch, unsafe_state: str
) -> None:
    directory: Final = relay.state.marker.parent
    if unsafe_state == "symlink":
        target: Final = directory.rename(directory.with_name("relocated-state"))
        directory.symlink_to(target, target_is_directory=True)
    elif unsafe_state == "wrong owner":
        uid: Final = directory.stat().st_uid
        monkeypatch.setattr(os, "geteuid", lambda: uid + 1)
    else:
        directory.chmod(0o770 if unsafe_state == "group" else 0o707)

    response: Final = relay.send("GET", "/v1/models")
    assert response.startswith(b"HTTP/1.1 503 ")
    assert b"private directory owned by the current user" in response
    assert not relay.state.requests

    runner: Final = CliRunner()
    started: Final = runner.invoke(cli, ["local-proxy", "--disable-tls-required"])
    signed_out: Final = runner.invoke(logout)
    assert started.exit_code == signed_out.exit_code == 1
    assert "private directory owned by the current user" in started.output
    assert "private directory owned by the current user" in signed_out.output
    assert relay.state.marker.read_bytes() == b""
    assert not (directory / "state.lock").exists()
    assert not relay.state.oauth_requests


def test_local_proxy_requires_sign_in_when_a_timed_out_refresh_was_redeemed(relay: _Relay) -> None:
    state: Final = relay.state
    expired: Final = json.dumps({**state.record, "expires_at": _NOW})
    state.vault.write(expired)
    state.oauth.post(f"{_OAUTH_BASE}/token", exc=ReadTimeout("response lost"))
    assert relay.send("GET", "/v1/models").startswith(b"HTTP/1.1 503 ")
    state.oauth.post(
        f"{_OAUTH_BASE}/token",
        status_code=400,
        json={"error": "invalid_grant", "error_description": "the refresh token has already been redeemed"},
    )

    response: Final = relay.send("GET", "/v1/models")

    assert response.startswith(b"HTTP/1.1 401 ")
    assert b"Run lite logout" in response
    assert b"Retry the request" not in response
    assert not state.requests
    assert state.vault.read() == SecretFound(expired)
    revoke: Final = state.oauth.post(f"{_OAUTH_BASE}/revoke", status_code=200)
    result: Final = CliRunner().invoke(logout)
    assert result.exit_code == 0, result.output
    assert revoke.call_count == 1
    assert state.vault.read() == SecretMissing()


@pytest.mark.parametrize("failure", [503, GatewayConnectionError("gateway down")])
@pytest.mark.parametrize("remaining_seconds", [0, 10])
def test_local_proxy_retries_refresh_and_saves_the_rotated_pair(
    relay: _Relay, failure: int | GatewayConnectionError, remaining_seconds: int
) -> None:
    send: Final = relay.send
    state: Final = relay.state
    requests: Final = state.requests
    state.vault.write(json.dumps({**state.record, "expires_at": _NOW + remaining_seconds}))
    if isinstance(failure, GatewayConnectionError):
        state.oauth.post(f"{_OAUTH_BASE}/token", exc=failure)
    else:
        state.oauth.post(f"{_OAUTH_BASE}/token", status_code=failure, json={"error": "temporarily_unavailable"})

    first_response: Final = send("GET", "/v1/models")
    if remaining_seconds:
        assert first_response.startswith(b"HTTP/1.1 200 ")
        assert requests[-1].headers["Authorization"] == f"Bearer {state.gateway_key}"
    else:
        assert first_response.startswith(b"HTTP/1.1 503 ")
        assert b"Retry the request" in first_response
        assert not requests

    state.oauth.post(
        f"{_OAUTH_BASE}/token",
        json={"access_token": "renewed-access", "refresh_token": "renewed-refresh", "expires_in": 600},
    )
    assert send("GET", "/v1/models").startswith(b"HTTP/1.1 200 ")
    assert send("GET", "/v1/models").startswith(b"HTTP/1.1 200 ")
    assert requests[-1].headers["Authorization"] == "Bearer renewed-access"
    assert requests[-2].headers["Authorization"] == "Bearer renewed-access"
    payload: Final = {
        "grant_type": ["refresh_token"],
        "refresh_token": ["initial-refresh"],
        "client_id": ["test-client"],
        "resource": [state.record["resource"]],
    }
    assert state.oauth_requests == (("/token", payload), ("/token", payload))
    assert state.vault.blob is not None
    stored: Final = json.loads(state.vault.blob)
    assert (stored["key"], stored["refresh_token"], stored["expires_at"]) == (
        "renewed-access",
        "renewed-refresh",
        _NOW + 600,
    )


def test_local_proxy_retries_saving_the_rotated_pair_without_refreshing_again(relay: _Relay) -> None:
    state: Final = relay.state
    state.vault.write(json.dumps({**state.record, "expires_at": _NOW}))
    state.vault.writable = False
    assert relay.send("GET", "/v1/models").startswith(b"HTTP/1.1 503 ")
    assert not state.requests

    state.vault.writable = True
    assert relay.send("GET", "/v1/models").startswith(b"HTTP/1.1 200 ")
    assert len(state.oauth_requests) == 1
    assert state.requests[0].headers["Authorization"] == "Bearer renewed-access"
    assert state.vault.blob is not None
    assert json.loads(state.vault.blob)["refresh_token"] == "renewed-refresh"


def test_relay_recovers_after_a_keychain_preflight_timeout(relay: _Relay, monkeypatch: pytest.MonkeyPatch) -> None:
    state: Final = relay.state
    account: Final = "local-proxy-login"
    entries: Final = {account: json.dumps({**state.record, "expires_at": _NOW})}
    resume: Final = threading.Event()
    probes: Final[list[threading.Thread]] = []

    class Keychain:
        def get_password(self, service: str, name: str) -> str | None:
            return entries.get(name)

        def set_password(self, service: str, name: str, password: str) -> None:
            if name == KEYRING_PREFLIGHT_ACCOUNT and not probes:
                probes.append(threading.current_thread())
                resume.wait(5)
            entries[name] = password

        def delete_password(self, service: str, name: str) -> None:
            del entries[name]

    monkeypatch.delenv("LITELLM_CLI_DISABLE_KEYRING", raising=False)
    monkeypatch.setitem(sys.modules, "keyring", Keychain())
    relay.server.vault = KeyringVault(preflight_timeout_seconds=0.25, account=account)
    try:
        assert relay.send("GET", "/v1/models").startswith(b"HTTP/1.1 503 ")
        assert relay.send("GET", "/v1/models").startswith(b"HTTP/1.1 503 ")
        assert json.loads(entries[account])["refresh_token"] == "initial-refresh"
    finally:
        resume.set()
        for probe in probes:
            probe.join(5)

    assert relay.send("GET", "/v1/models").startswith(b"HTTP/1.1 200 ")
    assert len(state.oauth_requests) == 1
    assert json.loads(entries[account])["refresh_token"] == "renewed-refresh"


@pytest.mark.parametrize("state_file_missing", [False, True])
def test_local_logout_stops_forwarding_and_retries_revocation_with_the_rotated_token(
    relay: _Relay, tmp_path: Path, launch_claude: Callable[[bool], Path], state_file_missing: bool
) -> None:
    send: Final = relay.send
    state: Final = relay.state
    requests: Final = state.requests
    token_file: Final = tmp_path / ".litellm" / "token.json"
    token_file.parent.mkdir(exist_ok=True)
    token_file.write_text(json.dumps({"base_url": _BASE, "key": "ordinary-cli-key"}))
    settings: Final = launch_claude(False)
    state.vault.write(json.dumps({**state.record, "expires_at": _NOW}))
    assert send("GET", "/v1/models").startswith(b"HTTP/1.1 200 ")
    if state_file_missing:
        state.marker.unlink()
    state.oauth.post(f"{_OAUTH_BASE}/revoke", status_code=503)

    result: Final = CliRunner().invoke(logout)
    assert result.exit_code == 1
    assert "signed out, but the gateway did not confirm revocation" in result.output
    assert not token_file.exists()
    assert not settings.exists()
    assert send("GET", "/v1/models").startswith(b"HTTP/1.1 401 ")
    restart: Final = CliRunner().invoke(local_proxy.local_proxy, ["--disable-tls-required"])
    assert restart.exit_code == 1
    assert "Run lite logout, then restart lite local-proxy" in restart.output
    assert state.vault.blob is not None
    assert json.loads(state.vault.blob)["refresh_token"] == "renewed-refresh"
    assert len(requests) == 1

    state.oauth.post(f"{_OAUTH_BASE}/revoke", status_code=200)
    retried: Final = CliRunner().invoke(logout)
    assert retried.exit_code == 0, retried.output
    assert not state.marker.exists()
    assert state.vault.read() == SecretMissing()
    assert state.local_key_vault.read() == SecretMissing()
    assert (
        state.oauth_requests[1:]
        == (
            (
                "/revoke",
                {"token": ["renewed-refresh"], "token_type_hint": ["refresh_token"], "client_id": ["test-client"]},
            ),
        )
        * 2
    )
    assert send("GET", "/v1/models").startswith(b"HTTP/1.1 401 ")
    assert len(requests) == 1
    next_key: Final = local_proxy._key(state.local_key_vault, reuse=False)
    assert next_key != relay.key
    assert local_proxy._key(state.local_key_vault, reuse=True) == next_key


@pytest.mark.parametrize(
    ("corrupt", "replacement"),
    [(False, "https://replacement.example"), (True, "https://replacement.example"), (False, _BASE)],
)
def test_local_proxy_recovery_starts_replacement_sign_in_and_keeps_revocation_retryable(
    relay: _Relay, corrupt: bool, replacement: str
) -> None:
    state: Final = relay.state
    if corrupt:
        state.vault.write("{bad-json")
    discovery: Final = state.oauth.get(f"{replacement}{CLI_AUTH_DISCOVERY_PATH}", status_code=404)
    old_revocation: Final = state.oauth.post(f"{_OAUTH_BASE}/revoke", status_code=404)
    args: Final = ["--base-url", replacement, "local-proxy", "--disable-tls-required", "--recover-login"]

    assert CliRunner().invoke(cli, args).exit_code == 1
    assert not discovery.called
    assert CliRunner().invoke(logout).exit_code == 1
    result: Final = CliRunner().invoke(cli, args)
    assert discovery.call_count == 1, result.output
    assert "revocation is unconfirmed" in result.output
    assert state.vault.read() == SecretMissing()
    new_key: Final = state.local_key_vault.read()
    assert isinstance(new_key, SecretFound) and new_key != SecretFound(relay.key)
    assert relay.send("GET", "/v1/models").startswith(b"HTTP/1.1 401 ")
    assert old_revocation.call_count == (0 if corrupt else 1)

    CliRunner().invoke(cli, args)
    assert discovery.call_count == 2
    retry_key: Final = state.local_key_vault.read()
    assert isinstance(retry_key, SecretFound)
    assert retry_key != new_key

    retry: Final = state.oauth.post(f"{_BASE}/revoke", status_code=200)
    assert CliRunner().invoke(logout).exit_code == 0
    assert retry.call_count == (0 if corrupt else 1)
    assert state.pending.read() == SecretMissing()


def test_local_proxy_rotates_a_leftover_editor_key_before_new_sign_in(relay: _Relay) -> None:
    state: Final = relay.state
    state.vault.erase()
    rotated_at_discovery: list[bool] = []

    def missing_discovery(_request: object, _context: object) -> str:
        editor_key: Final = state.local_key_vault.read()
        rotated_at_discovery.append(isinstance(editor_key, SecretFound) and editor_key.blob != relay.key)
        return "not found"

    state.oauth.get(f"{_BASE}{CLI_AUTH_DISCOVERY_PATH}", status_code=404, text=missing_discovery)

    result: Final = CliRunner().invoke(cli, ["--base-url", _BASE, "local-proxy", "--disable-tls-required"])

    assert result.exit_code == 1
    assert "Gateway sign-in failed" in result.output
    assert rotated_at_discovery == [True]


def test_logout_keeps_http_gateway_token_until_transport_is_explicitly_allowed(
    relay: _Relay, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_url = "http://127.0.0.1:4000"
    state = relay.state
    record = {
        **state.record,
        "base_url": base_url,
        "resource": f"{base_url}{CLI_LOCAL_PROXY_RESOURCE_PATH}",
        "token_endpoint": f"{base_url}/token",
        "revocation_endpoint": f"{base_url}/revoke",
    }
    state.vault.write(json.dumps(record))
    revoke = state.oauth.post(f"{base_url}/revoke", status_code=200)
    monkeypatch.delenv("LITELLM_CLI_LOCAL_PROXY_ALLOW_HTTP_GATEWAY", raising=False)

    refused = CliRunner().invoke(logout)

    assert refused.exit_code == 1
    assert "LITELLM_CLI_LOCAL_PROXY_ALLOW_HTTP_GATEWAY=1" in refused.output
    assert state.vault.read() == SecretFound(json.dumps(record))
    assert not revoke.called
    assert state.marker.read_text() == "signed-out"
    monkeypatch.setenv("LITELLM_CLI_LOCAL_PROXY_ALLOW_HTTP_GATEWAY", "1")

    retried = CliRunner().invoke(logout)

    assert retried.exit_code == 0, retried.output
    assert revoke.call_count == 1
    assert state.vault.read() == SecretMissing()


def test_logout_retries_previous_revocation_even_when_current_gateway_fails(relay: _Relay) -> None:
    state: Final = relay.state
    state.oauth.post(f"{_OAUTH_BASE}/revoke", status_code=404)
    assert CliRunner().invoke(logout).exit_code == 1
    replacement: Final = "https://replacement.example"
    state.oauth.get(f"{replacement}{CLI_AUTH_DISCOVERY_PATH}", status_code=404)
    CliRunner().invoke(cli, ["--base-url", replacement, "local-proxy", "--disable-tls-required", "--recover-login"])
    current: Final = {
        **state.record,
        "base_url": replacement,
        "resource": f"{replacement}{CLI_LOCAL_PROXY_RESOURCE_PATH}",
        "token_endpoint": f"{replacement}/token",
        "revocation_endpoint": f"{replacement}/revoke",
        "refresh_token": "replacement-refresh",
    }
    state.vault.write(json.dumps(current))
    previous_revocation: Final = state.oauth.post(f"{_BASE}/revoke", status_code=200)
    current_revocation: Final = state.oauth.post(f"{replacement}/revoke", status_code=503)

    result: Final = CliRunner().invoke(logout)

    assert result.exit_code == 1
    assert "gateway did not confirm revocation" in result.output
    assert current_revocation.call_count == previous_revocation.call_count == 1
    assert state.vault.read() == SecretFound(json.dumps(current))
    assert state.pending.read() == SecretMissing()
    assert state.marker.read_text() == "signed-out"


def test_recovery_keeps_revocation_retryable_without_an_access_expiry(relay: _Relay) -> None:
    state: Final = relay.state
    state.vault.write(json.dumps({**state.record, "expires_at": None}))
    replacement: Final = "https://replacement.example"
    discovery: Final = state.oauth.get(f"{replacement}{CLI_AUTH_DISCOVERY_PATH}", status_code=404)
    revoke: Final = state.oauth.post(f"{_BASE}/revoke", status_code=200)
    assert CliRunner().invoke(logout).exit_code == 1

    result: Final = CliRunner().invoke(
        cli, ["--base-url", replacement, "local-proxy", "--disable-tls-required", "--recover-login"]
    )

    assert discovery.call_count == 1, result.output
    assert state.vault.read() == SecretMissing()
    assert CliRunner().invoke(logout).exit_code == 0
    assert revoke.call_count == 1
    assert state.pending.read() == SecretMissing()


@pytest.mark.parametrize(
    ("field", "value"),
    [("client_id", None), ("revocation_endpoint", "https://wrong-gateway.example/revoke")],
)
def test_recovery_retains_refresh_token_with_unusable_revocation_details(
    relay: _Relay, field: str, value: str | None
) -> None:
    state: Final = relay.state
    state.vault.write(json.dumps({**state.record, field: value}))
    replacement: Final = "https://replacement.example"
    discovery: Final = state.oauth.get(f"{replacement}{CLI_AUTH_DISCOVERY_PATH}", status_code=404)
    revoke: Final = state.oauth.post(f"{_BASE}/revoke", status_code=200)
    wrong_revoke: Final = state.oauth.post("https://wrong-gateway.example/revoke", status_code=200)
    assert CliRunner().invoke(logout).exit_code == 1

    result: Final = CliRunner().invoke(
        cli, ["--base-url", replacement, "local-proxy", "--disable-tls-required", "--recover-login"]
    )

    assert discovery.call_count == 1, result.output
    assert state.vault.read() == SecretMissing()
    assert state.pending.blob is not None
    assert json.loads(state.pending.blob)[0]["refresh_token"] == "initial-refresh"
    retried: Final = CliRunner().invoke(logout)
    assert retried.exit_code == 1
    assert "revocation details are invalid" in retried.output
    assert revoke.call_count == wrong_revoke.call_count == 0
    assert state.pending.blob is not None
    assert json.loads(state.pending.blob)[0]["refresh_token"] == "initial-refresh"


def test_recovery_leaves_saved_login_when_a_pending_revocation_cannot_be_saved(relay: _Relay) -> None:
    state: Final = relay.state
    state.oauth.post(f"{_OAUTH_BASE}/revoke", status_code=404)
    assert CliRunner().invoke(logout).exit_code == 1
    state.pending.writable = False
    args: Final = [
        "--base-url",
        "https://replacement.example",
        "local-proxy",
        "--disable-tls-required",
        "--recover-login",
    ]

    result: Final = CliRunner().invoke(cli, args)

    assert result.exit_code == 1
    assert "Could not update pending local proxy revocations" in result.output
    assert state.vault.read() == SecretFound(json.dumps(state.record))
    assert state.local_key_vault.read() == SecretFound(relay.key)
    assert relay.send("GET", "/v1/models").startswith(b"HTTP/1.1 401 ")


def test_local_logout_reports_unchecked_credentials_when_marker_and_keychain_are_unavailable(
    relay: _Relay, monkeypatch: pytest.MonkeyPatch, secret_vault_factory
) -> None:
    state: Final = relay.state
    state.marker.unlink()
    (state.marker.parent / "relay.lock").touch()
    ordinary_vault: Final = secret_vault_factory(blob=json.dumps({"base_url": _BASE, "key": "ordinary-cli-key"}))
    with monkeypatch.context() as disabled:
        disabled.setenv("LITELLM_CLI_DISABLE_KEYRING", "1")
        disabled.setattr(local_proxy, "_GATEWAY_LOGIN", KeyringVault(account="local-proxy-login"))
        disabled.setattr(local_proxy, "_LOCAL_KEY", KeyringVault(account="local-proxy-key"))
        disabled.setattr(local_proxy, "_PENDING_REVOCATIONS", KeyringVault(account="local-proxy-pending-revocations"))
        result: Final = CliRunner().invoke(logout, obj={"secret_vault": ordinary_vault})

    assert result.exit_code == 0, result.output
    assert "Logged out successfully" not in result.output
    assert "Could not check for local proxy credentials in your OS keychain" in result.output
    assert ordinary_vault.blob is None
    assert state.vault.blob is not None
    assert state.local_key_vault.blob == relay.key
    assert relay.send("GET", "/v1/models").startswith(b"HTTP/1.1 401 ")
    assert not state.oauth_requests

    state.oauth.post(f"{_OAUTH_BASE}/revoke", status_code=200)
    retried: Final = CliRunner().invoke(logout)
    assert retried.exit_code == 0, retried.output
    assert state.oauth_requests == (
        ("/revoke", {"token": ["initial-refresh"], "token_type_hint": ["refresh_token"], "client_id": [_CLIENT_ID]}),
    )
    assert state.vault.read() == state.local_key_vault.read() == SecretMissing()


@pytest.mark.parametrize("legacy_marker", [False, True])
@pytest.mark.parametrize(("same_backend", "pending_only"), [(False, False), (True, False), (True, True)])
def test_local_logout_requires_the_keychain_used_for_sign_in(
    relay: _Relay, monkeypatch: pytest.MonkeyPatch, legacy_marker: bool, same_backend: bool, pending_only: bool
) -> None:
    state: Final = relay.state

    class Backend:
        def __init__(self) -> None:
            self.entries: dict[tuple[str, str], str] = {}

        def get_password(self, service: str, account: str) -> str | None:
            return self.entries.get((service, account))

        def set_password(self, service: str, account: str, value: str) -> None:
            self.entries[service, account] = value

        def delete_password(self, service: str, account: str) -> None:
            del self.entries[service, account]

    secret_service = type("Keyring", (Backend,), {"__module__": "keyring.backends.SecretService"})()
    alternate = (
        type(secret_service)()
        if same_backend
        else type("DBusKeyring", (Backend,), {"__module__": "keyring.backends.kwallet"})()
    )
    monkeypatch.delenv("LITELLM_CLI_DISABLE_KEYRING", raising=False)
    monkeypatch.setattr(keyring, "get_keyring", lambda: secret_service)
    for name, account in (
        ("_GATEWAY_LOGIN", "local-proxy-login"),
        ("_LOCAL_KEY", "local-proxy-key"),
        ("_PENDING_REVOCATIONS", "local-proxy-pending-revocations"),
    ):
        monkeypatch.setattr(local_proxy, name, local_proxy._system_vault(account))
    if pending_only:
        state.marker.unlink()
        # Earlier versions could leave only the retry entry after a failed logout.
        (state.marker.parent / "run.lock").touch()
        assert (
            local_proxy._PENDING_REVOCATIONS.write(
                json.dumps([{"base_url": _BASE, "client_id": _CLIENT_ID, "refresh_token": "initial-refresh"}])
            )
            == SecretStored()
        )
    else:
        assert local_proxy._GATEWAY_LOGIN.write(json.dumps(state.record)) == SecretStored()
        assert local_proxy._LOCAL_KEY.write(relay.key) == SecretStored()
    keychain_id: Final = local_proxy._state_keychain_id()
    assert keychain_id.read_text() == secret_service.entries[KEYRING_SERVICE, "local-proxy-keychain-id"]
    if legacy_marker:
        keychain_id.unlink()
    monkeypatch.setattr(keyring, "get_keyring", lambda: alternate)

    result: Final = CliRunner().invoke(logout)

    assert result.exit_code == 1, result.output
    assert "restore the OS keychain used to sign in" in result.output
    assert state.marker.read_text() == "signed-out"
    assert state.oauth_requests == ()
    account = "local-proxy-pending-revocations" if pending_only else "local-proxy-login"
    assert (KEYRING_SERVICE, account) in secret_service.entries

    revoke_base: Final = _BASE if pending_only else _OAUTH_BASE
    state.oauth.post(f"{revoke_base}/revoke", status_code=200)
    monkeypatch.setattr(keyring, "get_keyring", lambda: secret_service)
    retried: Final = CliRunner().invoke(logout)
    assert retried.exit_code == 0, retried.output
    assert state.oauth_requests == (
        ("/revoke", {"token": ["initial-refresh"], "token_type_hint": ["refresh_token"], "client_id": [_CLIENT_ID]}),
    )
    assert (KEYRING_SERVICE, "local-proxy-login") not in secret_service.entries
    assert (KEYRING_SERVICE, "local-proxy-key") not in secret_service.entries
    assert (KEYRING_SERVICE, "local-proxy-pending-revocations") not in secret_service.entries
    assert alternate.entries == {}
    assert not keychain_id.exists()
    monkeypatch.setenv("LITELLM_CLI_DISABLE_KEYRING", "1")
    repeated: Final = CliRunner().invoke(logout)
    assert repeated.output == "Logged out successfully. Authentication token cleared.\n"


def _refuse_relay_locks(monkeypatch: pytest.MonkeyPatch, directory: Path, error_number: int) -> None:
    acquire: Final = FileLock._acquire

    def acquire_outside_relay_directory(lock: FileLock) -> None:
        if Path(lock.lock_file).parent == directory:
            raise OSError(error_number, os.strerror(error_number))
        acquire(lock)

    monkeypatch.setattr(FileLock, "_acquire", acquire_outside_relay_directory)


@pytest.mark.parametrize(
    ("relay_path", "directory_entry"),
    [
        ("missing", None),
        ("file", None),
        ("directory", None),
        ("read-only directory", None),
        ("read-only directory", "unrelated-file"),
        ("read-only directory", "state.lock"),
    ],
)
def test_file_only_logout_ignores_an_unused_relay_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, relay_path: str, directory_entry: str | None
) -> None:
    monkeypatch.setenv("LITELLM_CLI_DISABLE_KEYRING", "1")
    token_file: Final = tmp_path / ".litellm" / "token.json"
    token_file.parent.mkdir()
    token_file.write_text(json.dumps({"base_url": _BASE, "key": "ordinary-cli-key"}))
    state: Final = local_proxy._state_directory()
    if relay_path == "file":
        state.write_text("unrelated file")
    elif relay_path in ("directory", "read-only directory"):
        state.mkdir(mode=0o700)
    if relay_path == "read-only directory":
        if directory_entry is not None:
            (state / directory_entry).write_text("existing file")
        _refuse_relay_locks(monkeypatch, state, errno.EROFS)

    result: Final = CliRunner().invoke(logout)

    assert result.exit_code == 0, result.output
    assert result.output == (
        "Logged out locally, but your OS keychain could not be checked, so a credential stored there by "
        "an earlier login may still be usable.\n"
        "Unset LITELLM_CLI_DISABLE_KEYRING and run 'lite logout' again to clear it.\n"
    )
    assert not token_file.exists()
    if relay_path == "file":
        assert state.read_text() == "unrelated file"
    elif relay_path in ("directory", "read-only directory"):
        assert not local_proxy._state_marker().exists()
        if directory_entry is not None:
            assert (state / directory_entry).read_text() == "existing file"
    else:
        assert not state.exists()


@pytest.mark.parametrize(
    "entry", ["local-proxy-initialized", "keychain-id", "run.lock", "keychain-backend", "relay.lock"]
)
def test_logout_reports_unchecked_relay_state_when_a_read_only_state_lock_cannot_open(
    monkeypatch: pytest.MonkeyPatch, entry: str
) -> None:
    monkeypatch.setenv("LITELLM_CLI_DISABLE_KEYRING", "1")
    directory: Final = local_proxy._state_directory()
    directory.mkdir(mode=0o700)
    (directory / entry).touch()
    _refuse_relay_locks(monkeypatch, directory, errno.EACCES)

    result: Final = CliRunner().invoke(logout)

    assert result.exit_code == 1
    assert "Could not clear the local proxy login" in result.output
    assert (directory / entry).is_file()


@pytest.mark.parametrize("previous_logout", [False, True])
def test_failed_relay_start_does_not_strand_an_empty_keychain(
    monkeypatch: pytest.MonkeyPatch, requests_mock: requests_mock.Mocker, previous_logout: bool
) -> None:
    path: Final = local_proxy._state_directory()
    if previous_logout:
        path.mkdir(mode=0o700)
        (path / "run.lock").touch()
        local_proxy._logout_complete_marker().touch()
    args: Final = ["--base-url", _BASE, "local-proxy", "--disable-tls-required"]
    runner: Final = CliRunner()
    discovery: Final = requests_mock.get(f"{_BASE}{CLI_AUTH_DISCOVERY_PATH}", status_code=404)
    with monkeypatch.context() as disabled:
        disabled.setenv("LITELLM_CLI_DISABLE_KEYRING", "1")
        failed: Final = runner.invoke(cli, args)
    assert failed.exit_code == 1
    assert "restore the OS keychain" in failed.output
    assert not discovery.called

    monkeypatch.setattr(local_proxy, "_GATEWAY_LOGIN", _MemoryVault(None))
    monkeypatch.setattr(local_proxy, "_LOCAL_KEY", _MemoryVault(None))
    monkeypatch.setattr(local_proxy, "_PENDING_REVOCATIONS", _MemoryVault(None))
    result: Final = runner.invoke(logout)
    assert result.exit_code == 0, result.output
    assert not local_proxy._state_marker().exists()
    restarted: Final = runner.invoke(cli, args)
    assert "Gateway sign-in failed" in restarted.output
    assert discovery.call_count == 1
    assert not local_proxy._logout_complete_marker().exists()


def test_logout_revokes_readable_relay_login_when_the_state_directory_is_missing(relay: _Relay) -> None:
    state: Final = relay.state
    state.marker.unlink()
    state.marker.parent.rmdir()
    revoke: Final = state.oauth.post(f"{_OAUTH_BASE}/revoke", status_code=200)

    result: Final = CliRunner().invoke(logout)

    assert result.exit_code == 0, result.output
    assert revoke.call_count == 1
    assert state.vault.read() == state.local_key_vault.read() == SecretMissing()


@pytest.mark.parametrize("marker_exists", [False, True])
def test_local_logout_refuses_forwarding_when_the_signed_out_marker_cannot_be_written(
    relay: _Relay, monkeypatch: pytest.MonkeyPatch, marker_exists: bool
) -> None:
    state: Final = relay.state
    if not marker_exists:
        state.marker.unlink()

    def refuse_write(_fd: int) -> None:
        raise OSError("disk full")

    with monkeypatch.context() as failed_filesystem:
        failed_filesystem.setattr(private_json.os, "fsync", refuse_write)
        result: Final = CliRunner().invoke(logout)

    assert result.exit_code == 1
    assert "Could not clear the local proxy login" in result.output
    assert not state.marker.exists()
    assert state.vault.blob is not None
    assert not state.oauth_requests
    assert relay.send("GET", "/v1/models").startswith(b"HTTP/1.1 401 ")
    assert not state.requests


def test_logout_stops_forwarding_when_an_existing_marker_cannot_be_replaced_or_removed(
    relay: _Relay, monkeypatch: pytest.MonkeyPatch
) -> None:
    state: Final = relay.state
    replace: Final = os.replace
    unlink: Final = Path.unlink

    def replace_unless_marker(source: str, destination: str) -> None:
        if Path(destination) == state.marker:
            raise PermissionError("Directory is read-only")
        replace(source, destination)

    def unlink_unless_marker(path: Path, missing_ok: bool = False) -> None:
        if path == state.marker:
            raise PermissionError("Directory is read-only")
        unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(os, "replace", replace_unless_marker)
    monkeypatch.setattr(Path, "unlink", unlink_unless_marker)
    state.oauth.post(f"{_OAUTH_BASE}/revoke", status_code=503)

    result: Final = CliRunner().invoke(logout)

    assert result.exit_code == 1
    assert "signed out, but the gateway did not confirm revocation" in result.output
    assert state.marker.read_text() == "signed-out"
    assert relay.send("GET", "/v1/models").startswith(b"HTTP/1.1 401 ")
    assert not state.requests


@pytest.mark.parametrize("saved_login", [False, True])
def test_local_logout_reports_failure_when_the_state_lock_is_busy(
    relay: _Relay, monkeypatch: pytest.MonkeyPatch, saved_login: bool
) -> None:
    send: Final = relay.send
    state: Final = relay.state
    if not saved_login:
        state.marker.unlink()
        state.vault.erase()
        state.local_key_vault.erase()

    def nonblocking_lock(path: Path, *, timeout: float, mode: int) -> FileLock:
        return FileLock(path, timeout=0, mode=mode)

    lock: Final = local_proxy._lock("state", 0)
    monkeypatch.setattr(local_proxy, "FileLock", nonblocking_lock)
    with lock:
        result: Final = CliRunner().invoke(logout)
        assert result.exit_code == 1
        assert "Could not clear the local proxy login. Run lite logout again." in result.output
        response: Final = send("GET", "/v1/models")
        assert response.startswith(b"HTTP/1.1 503 ")
        assert b"Retry the request" in response
        assert not state.requests

    expected_status: Final = b"HTTP/1.1 200 " if saved_login else b"HTTP/1.1 401 "
    assert send("GET", "/v1/models").startswith(expected_status)
    assert not state.oauth_requests
