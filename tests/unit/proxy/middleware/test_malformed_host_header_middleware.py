from typing import Final

import pytest
from starlette import status
from starlette.applications import Starlette
from starlette.routing import WebSocketRoute
from starlette.testclient import TestClient
from starlette.websockets import WebSocket, WebSocketDisconnect

from litellm.proxy.middleware.malformed_host_header_middleware import MalformedHostHeaderMiddleware

UNPARSEABLE_HOSTS: Final = ("[1:2]", "[ffff:1]", "[1:2]:4000")
VALID_HOSTS: Final = ("[::1]", "[::1]:4000", "localhost:4000", "litellm.example.com")


async def _echo(websocket: WebSocket) -> None:
    await websocket.accept()
    await websocket.send_text(websocket.url.path)
    await websocket.close()


def _client() -> TestClient:
    app: Final = Starlette(routes=[WebSocketRoute("/ws", _echo)])
    app.add_middleware(MalformedHostHeaderMiddleware)
    return TestClient(app, raise_server_exceptions=False)


@pytest.mark.parametrize("host", UNPARSEABLE_HOSTS)
@pytest.mark.parametrize(
    ("method", "route"),
    [("POST", "/chat/completions"), ("POST", "/v1/messages"), ("GET", "/key/info"), ("GET", "/health/liveliness")],
)
def test_proxy_answers_400_for_a_host_header_starlette_cannot_parse(host: str, method: str, route: str) -> None:
    from litellm.proxy.proxy_server import app

    response: Final = TestClient(app, raise_server_exceptions=False).request(method, route, headers={"host": host})

    assert (response.status_code, response.text) == (400, "Invalid host header")


@pytest.mark.parametrize("host", VALID_HOSTS)
def test_proxy_serves_a_valid_host_header(host: str) -> None:
    from litellm.proxy.proxy_server import app

    response: Final = TestClient(app, raise_server_exceptions=False).get("/health/liveliness", headers={"host": host})

    assert response.status_code == 200


@pytest.mark.parametrize("host", UNPARSEABLE_HOSTS)
def test_websocket_with_unparseable_host_is_closed_before_accept(host: str) -> None:
    with _client() as client, pytest.raises(WebSocketDisconnect) as closed:
        with client.websocket_connect("/ws", headers={"host": host}):
            pass

    assert closed.value.code == status.WS_1008_POLICY_VIOLATION


def test_websocket_with_valid_host_connects() -> None:
    with _client() as client, client.websocket_connect("/ws", headers={"host": "[::1]:4000"}) as websocket:
        assert websocket.receive_text() == "/ws"
