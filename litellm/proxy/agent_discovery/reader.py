import os
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import asynccontextmanager
from typing import Final

import httpx
from pydantic import BaseModel, ConfigDict, Field

from .contracts import Provider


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


class InventoryItem(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True)
    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    version: str | None


class InventorySnapshot(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True)
    source: str
    provider: Provider
    account: str | None
    project: str | None
    region: str | None
    enabled: bool
    retired: bool
    stale: bool
    published_at: str | None
    active_scan: str | None
    last_error: str | None
    scanning: bool
    failures: int
    total: int = Field(ge=0)
    agents: Sequence[InventoryItem] = Field(max_length=25)


def validate_snapshot(payload: object, source: str) -> Mapping[str, object]:
    snapshot: Final = InventorySnapshot.model_validate(payload)
    if snapshot.source != source or len(snapshot.agents) > snapshot.total:
        raise ValueError("invalid discovery inventory")
    if bool(snapshot.active_scan) != bool(snapshot.published_at) or (not snapshot.active_scan and snapshot.total):
        raise ValueError("unpublished discovery inventory")
    return snapshot.model_dump()
