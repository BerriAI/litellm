import asyncio
import threading
from typing import Final

import httpx
import pytest
from starlette.applications import Starlette
from starlette.routing import Mount
from starlette.types import Receive, Scope, Send

from litellm.proxy.mcp_server.scope_challenge import OAuthScopeResponse
from litellm.proxy.middleware.gzip_middleware import GZipBufferedResponseMiddleware
from tests.integration._support.asgi import asgi_server


@pytest.mark.parametrize("method", ["GET", "POST"])
@pytest.mark.parametrize("encoding", ["gzip", "identity"])
def test_quiet_mcp_stream_delivers_headers_before_first_event(method: str, encoding: str) -> None:
    release_body: Final = threading.Event()
    event: Final = b": heartbeat\r\n\r\n"

    async def quiet_stream(send: Send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/event-stream")]})
        assert await asyncio.to_thread(release_body.wait, 10), "Client never received SSE headers"
        await send({"type": "http.response.body", "body": event})

    async def endpoint(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["method"] == "POST":
            gate: Final = OAuthScopeResponse(send, "http://localhost", scope["path"])
            asyncio.get_running_loop().call_soon(gate.allow)
            await quiet_stream(gate)
        else:
            await quiet_stream(send)

    app: Final = Starlette(routes=[Mount("/mcp", app=endpoint)])
    body: Final = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "echo"}}
    headers: Final = {"Accept": "application/json, text/event-stream", "Accept-Encoding": encoding}
    with asgi_server(GZipBufferedResponseMiddleware(app), before_stop=release_body.set) as url:
        with httpx.stream(
            method,
            f"{url}/mcp/docs",
            headers=headers,
            json=body if method == "POST" else None,
            timeout=3,
            trust_env=False,
        ) as response:
            assert response.status_code == 200
            assert response.headers["content-type"].split(";")[0] == "text/event-stream"
            release_body.set()
            assert response.read() == event
