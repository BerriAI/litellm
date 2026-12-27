import os
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from prisma import Prisma
from prisma.types import DatasourceOverride

from litellm._service_logger import ServiceTypes
from litellm.integrations.otel.model.payloads import ServiceSpanData
from litellm.integrations.otel.model.spans import service_span_name
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.utils import PrismaClient, ProxyLogging
from litellm.repositories import rust_database
from litellm.repositories.database import Database


@asynccontextmanager
async def connected_prisma(database_url: str | None = None) -> AsyncIterator[Prisma]:
    client: Final = Prisma(datasource=DatasourceOverride(url=database_url)) if database_url is not None else Prisma()
    await client.connect()
    try:
        yield client
    finally:
        await client.disconnect()


@asynccontextmanager
async def connected_proxy_prisma(database_url: str | None = None) -> AsyncIterator[PrismaClient]:
    writer: Final = database_url or os.environ["DATABASE_URL"]
    reader: Final = os.getenv("DATABASE_URL_READ_REPLICA") if database_url is None else None
    async with connected_proxy_database(writer, reader, writer_connections=0) as client:
        yield client


@asynccontextmanager
async def connected_proxy_database(
    writer_url: str, reader_url: str | None = None, *, writer_connections: int = 4
) -> AsyncIterator[PrismaClient]:
    with pytest.MonkeyPatch.context() as environment:
        environment.setenv("DATABASE_URL", writer_url)
        if reader_url:
            environment.setenv("DATABASE_URL_READ_REPLICA", reader_url)
        else:
            environment.delenv("DATABASE_URL_READ_REPLICA", raising=False)
        client: Final = PrismaClient(database_url=writer_url, proxy_logging_obj=ProxyLogging(UserApiKeyCache()))
        await client.connect()
        previous: Final = rust_database.current()
        database: Final = await Database.open(
            client,
            writer_url,
            reader_url,
            writer_connections=writer_connections,
            reader_connections=2 if reader_url else 0,
        )
        try:
            yield client
        finally:
            await database.aclose()
            if previous is not None and rust_database.current() is None:
                rust_database.install(previous)


@dataclass(frozen=True, slots=True)
class DatabaseEvents:
    async_service_success_hook: AsyncMock
    async_service_failure_hook: AsyncMock

    def spans(self, operation: str, *, failed: bool = False) -> tuple[str, ...]:
        hook: Final = self.async_service_failure_hook if failed else self.async_service_success_hook
        return tuple(
            service_span_name(
                ServiceSpanData(
                    service_name="postgres", call_type=operation, event_metadata=call.kwargs["event_metadata"]
                )
            )
            for call in hook.call_args_list
            if call.kwargs["call_type"] == operation and call.kwargs["service"] == ServiceTypes.DB
        )


@contextmanager
def recorded_database_events() -> Iterator[DatabaseEvents]:
    events: Final = DatabaseEvents(AsyncMock(), AsyncMock())
    with patch("litellm.proxy.proxy_server.proxy_logging_obj", MagicMock(service_logging_obj=events)):
        yield events
