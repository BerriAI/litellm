import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Final

import httpx


class InventoryTransport(httpx.AsyncBaseTransport):
    def __init__(self, pool: httpx.AsyncHTTPTransport) -> None:
        self._pool = pool

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        return await self._pool.handle_async_request(request)


@asynccontextmanager
async def inventory_lifespan() -> AsyncGenerator[InventoryTransport | None, None]:
    try:
        context: Final = httpx.create_ssl_context(verify=True, trust_env=True)
        if not os.getenv("SSL_CERT_FILE") and not os.getenv("SSL_CERT_DIR"):
            context.load_default_certs()
    except (OSError, ValueError):
        # Keep inference available without downgrading certificate verification.
        yield None
        return
    async with httpx.AsyncHTTPTransport(
        verify=context, trust_env=False, limits=httpx.Limits(max_connections=8)
    ) as pool:
        # Cached clients may close independently. Only the serving loop owns the pool.
        yield InventoryTransport(pool)
