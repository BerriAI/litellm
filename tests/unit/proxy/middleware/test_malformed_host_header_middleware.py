from typing import Final
from urllib.parse import urlsplit

import pytest
from starlette import status
from starlette.applications import Starlette
from starlette.datastructures import URL
from starlette.routing import WebSocketRoute
from starlette.testclient import TestClient
from starlette.websockets import WebSocket, WebSocketDisconnect

from litellm.proxy.middleware.malformed_host_header_middleware import (
    MalformedHostHeaderMiddleware,
    proxy_invalid_host_response,
)

UNPARSEABLE_HOSTS: Final = ("[1:2]", "[ffff:1]", "[1:2]:4000")
VALID_HOSTS: Final = ("[::1]", "[::1]:4000", "localhost:4000", "litellm.example.com")


def _builds_a_url_for(host: str) -> bool:
    scope: Final = {"type": "http", "scheme": "http", "server": ("127.0.0.1", 4000), "path": "/", "headers": [(b"host", host.encode())]}
    try:
        urlsplit(str(URL(scope=scope)))
    except ValueError:
        return False
    return True


needs_an_unparseable_bracketed_host: Final = pytest.mark.skipif(
    _builds_a_url_for("[1:2]"),
    reason="this Starlette and Python build a URL for a bracketed host that is not an IP literal",
)


async def _echo(websocket: WebSocket) -> None:
    await websocket.accept()
    await websocket.send_text(websocket.url.path)
    await websocket.close()


def _client() -> TestClient:
    app: Final = Starlette(routes=[WebSocketRoute("/ws", _echo)])
    app.add_middleware(MalformedHostHeaderMiddleware, invalid_host_response=proxy_invalid_host_response)
    return TestClient(app, raise_server_exceptions=False)


OPENAI_ERROR: Final = {
    "error": {"message": "Invalid host header", "type": "invalid_request_error", "param": None, "code": "400"}
}
ANTHROPIC_ERROR: Final = {"type": "error", "error": {"type": "invalid_request_error", "message": "Invalid host header"}}


@needs_an_unparseable_bracketed_host
@pytest.mark.parametrize("host", UNPARSEABLE_HOSTS)
@pytest.mark.parametrize(
    ("method", "route", "error"),
    [
        ("POST", "/chat/completions", OPENAI_ERROR),
        ("POST", "/v1/messages", ANTHROPIC_ERROR),
        ("GET", "/key/info", OPENAI_ERROR),
        ("GET", "/health/liveliness", OPENAI_ERROR),
    ],
)
def test_proxy_answers_400_in_the_route_api_error_shape_for_a_host_header_starlette_cannot_parse(
    host: str, method: str, route: str, error: dict[str, object]
) -> None:
    from litellm.proxy.proxy_server import app

    response: Final = TestClient(app, raise_server_exceptions=False).request(method, route, headers={"host": host})

    assert (response.status_code, response.json()) == (400, error)
    assert (response.headers["x-frame-options"], response.headers["x-content-type-options"]) == ("DENY", "nosniff")


@pytest.mark.parametrize("host", VALID_HOSTS)
def test_proxy_serves_a_valid_host_header(host: str) -> None:
    from litellm.proxy.proxy_server import app

    response: Final = TestClient(app, raise_server_exceptions=False).get("/health/liveliness", headers={"host": host})

    assert response.status_code == 200


@needs_an_unparseable_bracketed_host
@pytest.mark.parametrize("host", UNPARSEABLE_HOSTS)
def test_websocket_with_unparseable_host_is_closed_before_accept(host: str) -> None:
    with _client() as client, pytest.raises(WebSocketDisconnect) as closed:
        with client.websocket_connect("/ws", headers={"host": host}):
            pass

    assert closed.value.code == status.WS_1008_POLICY_VIOLATION


def test_websocket_with_valid_host_connects() -> None:
    with _client() as client, client.websocket_connect("/ws", headers={"host": "[::1]:4000"}) as websocket:
        assert websocket.receive_text() == "/ws"
