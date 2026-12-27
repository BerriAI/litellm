import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Final

import pytest
from prisma import Prisma
from prisma.types import DatasourceOverride

from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.utils import PrismaClient, ProxyLogging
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
    client: Final = PrismaClient(
        database_url=database_url or os.environ["DATABASE_URL"],
        proxy_logging_obj=ProxyLogging(UserApiKeyCache()),
    )
    await client.connect()
    try:
        yield client
    finally:
        await client.disconnect()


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
