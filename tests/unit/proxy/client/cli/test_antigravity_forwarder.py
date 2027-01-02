from io import BytesIO
from os import environ
from socket import SHUT_RD
from ssl import create_default_context
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.parse import urlsplit
from uuid import uuid4

import httpx2 as httpx
import pytest

from litellm.proxy.antigravity import CodeAssistHost
from litellm.proxy.client.cli.commands import antigravity_forwarder as forwarder


def _exchange(raw, client, key, *, key_provider=None, shutdown=None):
    output = BytesIO()
    relay_socket = SimpleNamespace(
        settimeout=Mock(),
        makefile=lambda mode, *args: BytesIO(raw) if mode == "rb" else output,
        sendall=output.write,
        shutdown=shutdown,
    )
    server = SimpleNamespace(
        prefix="/local-route",
        server_port=12345,
        endpoint="https://gateway.example.test/antigravity/code-assist",
        client=client,
        key=key,
        key_provider=key_provider,
        upstream_host=CodeAssistHost.DAILY,
    )
    forwarder._RelayHandler(relay_socket, ("127.0.0.1", 22222), server)
    return output.getvalue()


def test_forwarder_adds_key_only_upstream_and_preserves_google_header_and_sse():
    key = uuid4().hex
    authorization = "Bearer " + uuid4().hex
    requests = []

    def gateway(request):
        requests.append(request)
        return httpx.Response(
            200, headers={"Content-Type": "text/event-stream", "Set-Cookie": "example=1"}, content=b"data: {}\n\n"
        )

    raw = (
        "POST /local-route/v1internal:streamGenerateContent?alt=sse HTTP/1.1\r\n"
        f"Host: 127.0.0.1:12345\r\nAuthorization: {authorization}\r\n"
        "Content-Length: 2\r\nX-Unapproved: example\r\n"
        "X-Litellm-Code-Assist-Upstream: cloudcode-pa.googleapis.com\r\n\r\n{}"
    ).encode()
    with httpx.Client(transport=httpx.MockTransport(gateway)) as client:
        head, body = _exchange(raw, client, key).split(b"\r\n\r\n", 1)

    (request,) = requests
    assert (
        str(request.url)
        == "https://gateway.example.test/antigravity/code-assist/v1internal:streamGenerateContent?alt=sse"
    )
    assert request.headers["x-litellm-api-key"] == key
    assert request.headers["authorization"] == authorization
    assert request.headers["x-litellm-code-assist-upstream"] == "daily-cloudcode-pa.googleapis.com"
    assert "x-unapproved" not in request.headers
    assert request.content == b"{}"
    assert b"Set-Cookie" not in head
    assert key.encode() not in head + body
    assert body == b"a\r\ndata: {}\n\n\r\n0\r\n\r\n"


@pytest.mark.parametrize(
    ("path", "headers", "status"),
    [
        ("/wrong-prefix/v1internal:generateContent", "Content-Length: 0\r\n", 404),
        ("/local-route/v1internal:generateContent", "Origin: https://browser.example.test\r\n", 403),
        ("/local-route/v1internal:generateContent", "Transfer-Encoding: chunked\r\n", 411),
        ("/local-route/v1internal:generateContent", "Content-Length: 16777217\r\n", 413),
    ],
)
def test_forwarder_rejects_disallowed_local_requests(path, headers, status):
    raw = (
        f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1:12345\r\n"
        f"Authorization: Bearer {uuid4().hex}\r\n{headers}\r\n"
    ).encode()
    upstream = Mock(spec=httpx.Client)

    assert _exchange(raw, upstream, uuid4().hex).startswith(f"HTTP/1.1 {status} ".encode())
    upstream.send.assert_not_called()


def test_forwarder_uses_rotated_key_and_stops_when_the_login_expires():
    initial_key = uuid4().hex
    renewed_key = uuid4().hex
    keys = iter((initial_key, renewed_key, None))
    received = []
    raw = (
        "POST /local-route/v1internal:generateContent HTTP/1.1\r\n"
        f"Host: 127.0.0.1:12345\r\nAuthorization: Bearer {uuid4().hex}\r\nContent-Length: 0\r\n\r\n"
    ).encode()

    def gateway(request):
        received.append(request.headers["x-litellm-api-key"])
        return httpx.Response(200, content=b"{}")

    def current_key():
        return next(keys)

    with httpx.Client(transport=httpx.MockTransport(gateway)) as client:
        assert _exchange(raw, client, initial_key, key_provider=current_key).startswith(b"HTTP/1.1 200 ")
        assert _exchange(raw, client, initial_key, key_provider=current_key).startswith(b"HTTP/1.1 200 ")
        assert _exchange(raw, client, initial_key, key_provider=current_key).startswith(b"HTTP/1.1 401 ")
    assert received == [initial_key, renewed_key]


def test_forwarder_header_deadline_stops_reading_the_connection():
    events = []

    class ImmediateTimer:
        def __init__(self, delay, callback):
            self.delay = delay
            self.callback = callback

        def start(self):
            events.append(("deadline", self.delay))
            self.callback()

        def cancel(self):
            events.append(("cancel",))

    def shutdown(direction):
        events.append(("shutdown", direction))

    with patch.object(forwarder, "Timer", ImmediateTimer):
        _exchange(b"", Mock(spec=httpx.Client), uuid4().hex, shutdown=shutdown)

    assert events == [("deadline", 5), ("shutdown", SHUT_RD), ("cancel",)]


def test_forwarder_requests_ephemeral_loopback_and_shuts_down_with_context(monkeypatch, tmp_path):
    monkeypatch.setenv("SSLKEYLOGFILE", str(tmp_path / "tls-keys.log"))
    address = []
    stopped = Event()
    closed = []

    def create_context_without_keylog(*, cafile):
        assert "SSLKEYLOGFILE" not in environ
        return create_default_context(cafile=cafile)

    class FakeServer(forwarder._Forwarder):
        def __init__(self, bind_address, endpoint, key, client, upstream_host, key_provider):
            address.append(bind_address)
            self.server_port = 12345
            self.prefix = "/" + uuid4().hex

        def serve_forever(self, poll_interval=0.5):
            stopped.wait()

        def shutdown(self):
            stopped.set()

        def server_close(self):
            closed.append(self.server_port)

    with (
        patch.object(forwarder.ssl, "create_default_context", create_context_without_keylog),
        patch.object(forwarder.httpx, "Client", wraps=httpx.Client) as client,
        forwarder.subscription_forwarder(
            "https://gateway.example.test",
            uuid4().hex,
            None,
            upstream_host=CodeAssistHost.DAILY,
            server_factory=FakeServer,
        ) as endpoint,
    ):
        parts = urlsplit(endpoint)
        assert client.call_args.kwargs["verify"].keylog_filename is None
        assert address == [("127.0.0.1", 0)]
        assert (parts.hostname, parts.port, len(parts.path)) == ("127.0.0.1", 12345, 33)
        assert not stopped.is_set()
        assert not closed

    assert stopped.is_set()
    assert closed == [12345]
