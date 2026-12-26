import http.client
import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests
from click.testing import CliRunner

from litellm.proxy.client.cli.commands import forward as forward_module
from litellm.proxy.client.cli.commands.forward import (
    ForwardServer,
    RenewingKey,
    forward,
    is_local_caller,
    upstream_request_headers,
)

LOGIN_KEY = "login-key"


class _RecordingProxy(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _RecordingHandler)
        self.seen: list[dict[str, object]] = []
        self.release_second_event = threading.Event()


class _RecordingHandler(BaseHTTPRequestHandler):
    server: _RecordingProxy
    protocol_version = "HTTP/1.1"

    def _answer(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        self.server.seen.append(
            {
                "method": self.command,
                "path": self.path,
                "headers": {name.lower(): value for name, value in self.headers.items()},
                "body": self.rfile.read(length).decode(),
            }
        )
        if self.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self._chunk(b"data: one\n\n")
            self.server.release_second_event.wait(10)
            self._chunk(b"data: two\n\n")
            self.wfile.write(b"0\r\n\r\n")
            return
        status = 429 if self.path == "/limited" else 200
        body = json.dumps({"path": self.path}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("x-litellm-call-id", "call-1")
        self.end_headers()
        self.wfile.write(body)

    do_GET = do_POST = _answer

    def _chunk(self, piece: bytes) -> None:
        self.wfile.write(b"%x\r\n%b\r\n" % (len(piece), piece))
        self.wfile.flush()

    def log_message(self, format: str, *args: object) -> None:
        return


@contextmanager
def _serving(server: ThreadingHTTPServer) -> Iterator[None]:
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


@pytest.fixture
def proxy() -> Iterator[_RecordingProxy]:
    server = _RecordingProxy()
    with _serving(server):
        yield server


@contextmanager
def _forwarding(proxy: _RecordingProxy, api_key=lambda: LOGIN_KEY) -> Iterator[ForwardServer]:
    server = ForwardServer(0, f"http://127.0.0.1:{proxy.server_address[1]}/", api_key, requests.Session())
    with _serving(server):
        yield server


def _request(server: ForwardServer, method: str, path: str, body: str | None = None, headers=None):
    connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
    try:
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        return response.status, dict(response.getheaders()), response.read().decode()
    finally:
        connection.close()


def test_the_caller_key_is_replaced_by_the_login_key_and_the_rest_is_forwarded(proxy):
    with _forwarding(proxy) as server:
        status, headers, body = _request(
            server,
            "POST",
            "/v1/chat/completions?stream=false",
            body='{"model": "m"}',
            headers={
                "Authorization": "Bearer placeholder",
                "x-api-key": "placeholder",
                "x-litellm-api-key": "placeholder",
                "Cookie": "session=1",
                "Content-Type": "application/json",
                "anthropic-version": "2023-06-01",
            },
        )
    assert (status, body, headers["x-litellm-call-id"]) == (200, '{"path": "/v1/chat/completions?stream=false"}', "call-1")
    (seen,) = proxy.seen
    assert (seen["method"], seen["path"], seen["body"]) == ("POST", "/v1/chat/completions?stream=false", '{"model": "m"}')
    sent = seen["headers"]
    assert sent["authorization"] == f"Bearer {LOGIN_KEY}"
    assert sent["anthropic-version"] == "2023-06-01"
    assert sent["content-type"] == "application/json"
    assert not {"x-api-key", "x-litellm-api-key", "cookie"} & sent.keys()
    assert sent["host"] == f"127.0.0.1:{proxy.server_address[1]}"


def test_a_proxy_error_reaches_the_caller_unchanged(proxy):
    with _forwarding(proxy) as server:
        status, _, body = _request(server, "GET", "/limited")
    assert (status, body) == (429, '{"path": "/limited"}')


def test_a_streamed_event_reaches_the_caller_before_the_proxy_sends_the_next(proxy):
    with _forwarding(proxy) as server:
        connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
        try:
            connection.request("GET", "/stream")
            response = connection.getresponse()
            first = response.read1(1024)
            proxy.release_second_event.set()
            rest = response.read()
        finally:
            proxy.release_second_event.set()
            connection.close()
    assert (first, rest) == (b"data: one\n\n", b"data: two\n\n")


@pytest.mark.parametrize(
    "headers",
    [
        {"Origin": "https://evil.example"},
        {"Host": "evil.example"},
        {"Host": "127.0.0.1:1"},
    ],
)
def test_a_browser_page_or_rebound_hostname_is_refused_before_the_proxy_is_called(proxy, headers):
    with _forwarding(proxy) as server:
        status, _, body = _request(server, "GET", "/v1/models", headers=headers)
    assert status == 403
    assert json.loads(body)["error"]["type"] == "lite_forward_error"
    assert proxy.seen == []


def test_an_expired_login_is_a_401_naming_the_login_command_and_never_reaches_the_proxy(proxy):
    with _forwarding(proxy, api_key=lambda: None) as server:
        status, _, body = _request(server, "GET", "/v1/models")
    assert status == 401
    assert "lite login --pkce" in json.loads(body)["error"]["message"]
    assert proxy.seen == []


def test_an_unreachable_proxy_is_a_502(proxy):
    with _forwarding(proxy) as server:
        proxy.shutdown()
        proxy.server_close()
        status, _, body = _request(server, "GET", "/v1/models")
    assert status == 502
    assert "Could not reach the LiteLLM proxy" in json.loads(body)["error"]["message"]


def test_the_listener_is_bound_to_loopback_only(proxy):
    with _forwarding(proxy) as server:
        assert server.server_address[0] == "127.0.0.1"


@pytest.mark.parametrize(
    ("host", "origin", "expected"),
    [
        ("127.0.0.1:5484", None, True),
        ("localhost:5484", None, True),
        ("127.0.0.1:5484", "http://127.0.0.1:5484", False),
        ("127.0.0.1", None, False),
        (None, None, False),
    ],
)
def test_is_local_caller(host, origin, expected):
    assert is_local_caller(host, origin, 5484) is expected


def test_upstream_request_headers_drop_hop_by_hop_and_credentials_whatever_their_case():
    headers = upstream_request_headers(
        [
            ("AUTHORIZATION", "Bearer placeholder"),
            ("Api-Key", "placeholder"),
            ("X-Goog-Api-Key", "placeholder"),
            ("Connection", "keep-alive"),
            ("Host", "127.0.0.1:5484"),
            ("Content-Length", "2"),
            ("User-Agent", "codex"),
        ],
        LOGIN_KEY,
    )
    assert headers == {"User-Agent": "codex", "Authorization": f"Bearer {LOGIN_KEY}"}


def test_the_key_is_reread_only_after_the_recheck_window_so_a_renewed_key_is_picked_up():
    keys = iter(["first", "renewed"])
    clock = iter([0.0, 29.0, 30.0])
    key = RenewingKey(lambda: next(keys), clock=lambda: next(clock), recheck_seconds=30.0)
    assert (key(), key(), key()) == ("first", "first", "renewed")


def test_a_missing_key_is_looked_up_again_on_the_next_request():
    keys = iter([None, "after-login"])
    key = RenewingKey(lambda: next(keys), clock=lambda: 0.0)
    assert (key(), key()) == (None, "after-login")


def test_concurrent_requests_share_one_store_read():
    started = threading.Event()
    release = threading.Event()
    reads: list[int] = []

    def load() -> str:
        reads.append(1)
        started.set()
        release.wait(5)
        return "renewed"

    key = RenewingKey(load, clock=lambda: 0.0)
    results: list[str | None] = []
    threads = [threading.Thread(target=lambda: results.append(key())) for _ in range(5)]
    for thread in threads:
        thread.start()
    started.wait(5)
    release.set()
    for thread in threads:
        thread.join(5)
    assert (len(reads), results) == (1, ["renewed"] * 5)


def test_forward_refuses_to_start_when_the_proxy_rejects_the_key(monkeypatch):
    def rejected(url, headers, timeout):
        response = requests.Response()
        response.status_code = 401
        return response

    monkeypatch.setattr(forward_module, "verify_proxy_key", lambda base_url, key: forward_module_verify(base_url, key, get=rejected))
    result = CliRunner().invoke(
        forward, ["--port", "5484"], obj={"base_url": "http://proxy.invalid", "api_key": "explicit-key"}
    )
    assert result.exit_code == 1
    assert "LiteLLM rejected your key" in result.output


forward_module_verify = forward_module.verify_proxy_key
