import logging
from typing import Final
from urllib.parse import urlsplit

import pytest
from starlette import status
from starlette.applications import Starlette
from starlette.datastructures import URL
from starlette.responses import PlainTextResponse
from starlette.routing import WebSocketRoute
from starlette.testclient import TestClient
from starlette.types import ASGIApp, Scope
from starlette.websockets import WebSocket, WebSocketDisconnect

from litellm.proxy.middleware.malformed_host_header_middleware import MalformedHostHeaderMiddleware

UNPARSEABLE_HOSTS: Final = ("[1:2]", "[ffff:1]", "[1:2]:4000")
VALID_HOSTS: Final = ("[::1]", "[::1]:4000", "localhost:4000", "litellm.example.com")


def _builds_a_url_for(host: str) -> bool:
    scope: Final = {
        "type": "http",
        "scheme": "http",
        "server": ("127.0.0.1", 4000),
        "path": "/",
        "headers": [(b"host", host.encode())],
    }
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


def _http_rejection(_scope: Scope) -> ASGIApp:
    return PlainTextResponse("http rejection", status_code=400)


def _client() -> TestClient:
    app: Final = Starlette(routes=[WebSocketRoute("/ws", _echo)])
    app.add_middleware(MalformedHostHeaderMiddleware, invalid_host_response=_http_rejection)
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


@needs_an_unparseable_bracketed_host
@pytest.mark.parametrize("content_type", ("application/x-protobuf", "application/json"))
def test_otlp_upload_with_a_host_header_starlette_cannot_parse_gets_a_400_in_the_exporters_format(
    content_type: str,
) -> None:
    from litellm.proxy.proxy_server import app

    response: Final = TestClient(app, raise_server_exceptions=False).post(
        "/v1/traces", content=b"", headers={"host": "[1:2]", "content-type": content_type}
    )

    assert (response.status_code, response.headers["content-type"].split(";")[0]) == (400, content_type)
    assert "Invalid host header" not in response.text
    assert response.headers["x-content-type-options"] == "nosniff"


@needs_an_unparseable_bracketed_host
def test_a_request_with_a_host_header_starlette_cannot_parse_still_gets_its_access_log_record(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from litellm._logging import verbose_access_logger
    from litellm.proxy.proxy_server import app

    verbose_access_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.INFO, logger=verbose_access_logger.name):
            response: Final = TestClient(app, raise_server_exceptions=False).post(
                "/chat/completions", headers={"host": "[1:2]"}
            )
    finally:
        verbose_access_logger.removeHandler(caplog.handler)

    assert response.status_code == 400
    assert any('"POST /chat/completions" 400 ' in record.getMessage() for record in caplog.records), caplog.text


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
