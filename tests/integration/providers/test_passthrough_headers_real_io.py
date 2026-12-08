import asyncio
from typing import Final

import aiohttp
import pytest

from litellm.llms.custom_httpx.aiohttp_transport import LiteLLMAiohttpTransport
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.passthrough.main import allm_passthrough_route


@pytest.mark.asyncio
async def test_allm_passthrough_route_sends_non_ascii_x_pass_headers_as_utf8_through_aiohttp() -> None:
    received_head: Final[asyncio.Future[bytes]] = asyncio.get_running_loop().create_future()

    async def upstream(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        received_head.set_result(await reader.readuntil(b"\r\n\r\n"))
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}")
        await writer.drain()
        writer.close()

    server: Final = await asyncio.start_server(upstream, "127.0.0.1", 0)
    port: Final = server.sockets[0].getsockname()[1]
    async with server, aiohttp.ClientSession() as session:
        response: Final = await allm_passthrough_route(
            method="POST",
            endpoint="v1/chat/completions",
            model="hosted_vllm/my-deployment",
            api_base=f"http://127.0.0.1:{port}",
            api_key="sk-upstream",
            json={"model": "anything", "messages": [{"role": "user", "content": "Hello"}]},
            request_headers={"x-pass-X-Label": "café ☕", "x-pass-X-Name": "José"},
            client=AsyncHTTPHandler(transport=LiteLLMAiohttpTransport(client=session, owns_session=False)),
        )
        head: Final = await received_head

    assert response.status_code == 200
    received: Final = {
        (name.lower(), value.strip()) for name, _, value in (line.partition(b":") for line in head.split(b"\r\n"))
    }
    assert {(b"x-label", "café ☕".encode()), (b"x-name", "José".encode())} <= received
