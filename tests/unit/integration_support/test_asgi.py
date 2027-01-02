from __future__ import annotations

import socket
import time
from typing import Final

import httpx2 as httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import PlainTextResponse
from starlette.routing import Route

from tests.integration._support.asgi import asgi_server
from tests.integration._support.ports import allocate_port


def _ok(_: Request) -> PlainTextResponse:
    return PlainTextResponse("ok")


def _leave_server_side_time_wait(port: int) -> None:
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", port))
        listener.listen()
        with socket.create_connection(("127.0.0.1", port)) as client:
            accepted, _ = listener.accept()
            accepted.close()
            assert client.recv(1) == b""


def _plain_bind_refused(port: int) -> bool:
    with socket.socket() as plain:
        try:
            plain.bind(("127.0.0.1", port))
        except OSError:
            return True
    return False


def test_asgi_server_serves_a_port_an_earlier_server_left_in_time_wait() -> None:
    port: Final = allocate_port()
    _leave_server_side_time_wait(port)
    deadline: Final = time.monotonic() + 5
    while not _plain_bind_refused(port):
        assert time.monotonic() < deadline, f"Port {port} never entered TIME_WAIT"
        time.sleep(0.01)
    with asgi_server(Starlette(routes=[Route("/", _ok)]), port=port) as url:
        assert httpx.get(url).text == "ok"
