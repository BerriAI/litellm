import asyncio
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from typing import Final, Literal

import httpx2
from fastapi import HTTPException
from mcp import ClientSession
from pydantic import BaseModel, ConfigDict

from litellm.mcp_client.client import MCPClient
from litellm.proxy.common_utils.config_sync_pubsub import coordination_redis_cache
from litellm.proxy.mcp_server.management_egress import ManagementEgressTransport
from litellm.types.mcp import MCPTransportType

_TIMEOUT: Final = 5
_COOLDOWN: Final = 15
_MAX_RESPONSE_BYTES: Final = 256 * 1024
_MAX_TOOLS: Final = 100


class MCPDiagnosticsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    include_catalog_count: bool = False


class MCPDiagnosticsResult(BaseModel):
    model_config = ConfigDict(frozen=True)
    server_id: str
    status: Literal["healthy", "unhealthy"]
    checked_at: datetime
    catalog_count: int | None = None
    catalog_count_truncated: bool = False


class _BoundedStream(httpx2.AsyncByteStream):
    def __init__(self, upstream: httpx2.AsyncByteStream) -> None:
        self._upstream: Final = upstream

    async def __aiter__(self) -> AsyncIterator[bytes]:
        remaining = _MAX_RESPONSE_BYTES  # rebind-ok: track the byte budget while streaming
        async for chunk in self._upstream:
            remaining -= len(chunk)
            if remaining < 0:
                raise httpx2.TransportError("MCP diagnostics response exceeds the size limit")
            yield chunk

    async def aclose(self) -> None:
        await self._upstream.aclose()


class _DiagnosticsTransport(ManagementEgressTransport):
    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        uncompressed: Final = httpx2.Request(
            request.method,
            request.url,
            headers={**request.headers, "accept-encoding": "identity"},
            stream=request.stream,
            extensions=request.extensions,
        )
        response: Final = await super().handle_async_request(uncompressed)
        if response.headers.get("Content-Encoding", "identity").lower() != "identity":
            await response.aclose()
            raise httpx2.TransportError("MCP diagnostics does not accept compressed responses")
        if not isinstance(response.stream, httpx2.AsyncByteStream):
            await response.aclose()
            raise httpx2.TransportError("MCP diagnostics requires an async stream")
        return httpx2.Response(
            response.status_code,
            headers=response.headers,
            stream=_BoundedStream(response.stream),
            extensions=response.extensions,
        )


async def reserve_mcp_diagnostics(caller: str, server_id: str) -> None:
    redis: Final = coordination_redis_cache()
    if redis is None:
        raise HTTPException(status_code=503, detail="MCP diagnostics rate limiter is unavailable")
    try:
        async with asyncio.timeout(1):
            count: Final = await redis.async_increment_with_floor(
                f"mcp-diagnostics:{len(caller)}:{caller}:{server_id}", 1, _COOLDOWN
            )
    except Exception as exc:  # noqa: BLE001  # never probe if coordination is unavailable
        raise HTTPException(status_code=503, detail="MCP diagnostics rate limiter is unavailable") from exc
    if count != 1:
        raise HTTPException(
            status_code=429, detail="MCP diagnostics rate limit exceeded", headers={"Retry-After": str(_COOLDOWN)}
        )


async def run_mcp_diagnostics(
    server_id: str, url: str, transport: MCPTransportType, include_catalog_count: bool
) -> MCPDiagnosticsResult:
    async def inspect(session: ClientSession) -> tuple[int | None, bool]:
        if not include_catalog_count:
            return None, False
        page: Final = await session.list_tools()
        return min(len(page.tools), _MAX_TOOLS), bool(page.next_cursor) or len(page.tools) > _MAX_TOOLS

    client: Final = MCPClient(
        server_url=url,
        transport_type=transport,
        timeout=_TIMEOUT,
        upstream_transport=_DiagnosticsTransport(url),
    )
    try:
        async with asyncio.timeout(_TIMEOUT):
            count, truncated = await client.run_with_session(inspect, quiet_on_error=True)
    except Exception:  # noqa: BLE001  # upstream failures must not expose bodies, URLs or other details
        return MCPDiagnosticsResult(server_id=server_id, status="unhealthy", checked_at=datetime.now(timezone.utc))
    return MCPDiagnosticsResult(
        server_id=server_id,
        status="healthy",
        checked_at=datetime.now(timezone.utc),
        catalog_count=count,
        catalog_count_truncated=truncated,
    )
