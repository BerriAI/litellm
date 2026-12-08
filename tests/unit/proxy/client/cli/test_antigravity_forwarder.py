from io import BytesIO
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
import pytest

from litellm.proxy.antigravity import CodeAssistHost
from litellm.proxy.client.cli.commands import antigravity_forwarder as forwarder


def _exchange(raw, client, key):
    output = BytesIO()
    relay_socket = SimpleNamespace(
        settimeout=Mock(),
        makefile=lambda mode, *args: BytesIO(raw) if mode == "rb" else output,
        sendall=output.write,
    )
    server = SimpleNamespace(
        prefix="/local-route",
        server_port=12345,
        endpoint="https://gateway.example.test/antigravity/code-assist",
        client=client,
        key=key,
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


def test_forwarder_requests_ephemeral_loopback_and_shuts_down_with_context():
    address = []
    stopped = Event()
    closed = []

    def bind(server, bind_address, handler):
        address.append(bind_address)
        server.server_port = 12345

    def wait_until_stopped(server):
        stopped.wait()

    def stop(server):
        stopped.set()

    def close_socket(server):
        closed.append(server.server_port)

    with (
        patch.object(forwarder.ThreadingHTTPServer, "__init__", bind),
        patch.object(forwarder.ThreadingHTTPServer, "serve_forever", wait_until_stopped),
        patch.object(forwarder.ThreadingHTTPServer, "shutdown", stop),
        patch.object(forwarder.ThreadingHTTPServer, "server_close", close_socket),
        forwarder.subscription_forwarder(
            "https://gateway.example.test", uuid4().hex, None, upstream_host=CodeAssistHost.DAILY
        ) as endpoint,
    ):
        parts = urlsplit(endpoint)
        assert address == [("127.0.0.1", 0)]
        assert (parts.hostname, parts.port, len(parts.path)) == ("127.0.0.1", 12345, 33)
        assert not stopped.is_set()
        assert not closed

    assert stopped.is_set()
    assert closed == [12345]
