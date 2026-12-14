import secrets
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from urllib.parse import parse_qs, urlsplit

import pytest

from litellm.proxy.agent_discovery.cloud import Retryable, Throttled, _get
from litellm.proxy.agent_discovery.contracts import Source, parse

TOKEN = secrets.token_hex(20)


@pytest.fixture(scope="module")
def endpoint() -> Iterator[str]:
    class Listing(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            route = urlsplit(self.path)
            if self.headers.get("Authorization") != f"Bearer {TOKEN}" or parse_qs(route.query) != {"after": ["+/="]}:
                self.send_error(400)
                return
            status = int(route.path[1:]) if route.path[1:].isdigit() else 200
            self.send_response(status)
            self.send_header("Retry-After", "42")
            self.send_header("Location", "/200?after=%2B%2F%3D")
            self.end_headers()
            body = b'{"data":[]}'
            if route.path == "/oversized":
                body += b" " * (2 * 1024 * 1024)
            if route.path == "/duplicate":
                body = b'{"data":[{"id":"a"}],"data":[]}'
            if route.path == "/malformed":
                body = b"bad JSON"
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), Listing) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/"
        finally:
            server.shutdown()
            thread.join()


def test_bearer_and_opaque_continuation_round_trip(endpoint: str) -> None:
    assert _get(endpoint + "200", {"after": "+/="}, TOKEN) == {"data": []}


@pytest.mark.parametrize(
    "route,error",
    [
        ("401", PermissionError),
        ("403", PermissionError),
        ("302", ValueError),
        ("500", OSError),
        ("503", OSError),
        ("malformed", ValueError),
        ("duplicate", ValueError),
        ("oversized", ValueError),
    ],
)
def test_failed_reads_are_never_empty_inventories(endpoint: str, route: str, error: type[Exception]) -> None:
    with pytest.raises(error):
        _get(endpoint + route, {"after": "+/="}, TOKEN)


def test_throttle_preserves_retry_after(endpoint: str) -> None:
    with pytest.raises(Throttled) as ex:
        _get(endpoint + "429", {"after": "+/="}, TOKEN)
    assert ex.value.retry_after == 42


@pytest.mark.parametrize("cursor", [None, "continue"])
def test_empty_vertex_page_preserves_continuation(cursor: str | None) -> None:
    source = Source(provider="vertex_ai", project="demo-cloud", region="us-central1")
    page = parse(source, None, {"nextPageToken": cursor} if cursor else {})
    assert page.agents == ()
    assert page.cursor == cursor


@pytest.mark.parametrize("body", [{"error": {}}, {"reasoningEngines": None}, {"other": []}])
def test_invalid_vertex_payload_cannot_clear_previous_inventory(body: object) -> None:
    source = Source(provider="vertex_ai", project="demo-cloud", region="us-central1")
    with pytest.raises(ValueError, match=r"invalid listing"):
        parse(source, None, body)


@pytest.mark.parametrize("status", [408, 503])
def test_transient_failure_preserves_retry_after(endpoint: str, status: int) -> None:
    with pytest.raises(Retryable) as caught:
        _get(endpoint + str(status), {"after": "+/="}, TOKEN)
    assert not isinstance(caught.value, Throttled)
    assert caught.value.retry_after == 42
