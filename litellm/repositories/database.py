import asyncio
import urllib.parse
from collections.abc import AsyncGenerator, Callable, Coroutine
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, TypeAlias

from litellm._logging import verbose_proxy_logger
from litellm.proxy.db.db_lookup_gate import DBLookupDeadlineExceeded
from litellm.proxy.db.db_span import proxy_service_logging
from litellm.proxy.db.native_database import (
    ServiceLoggingEvents,
    TokenRotation,
    client_identity,
    keep_token_fresh,
    reader_token_rotation,
    writer_token_rotation,
)
from litellm.repositories import rust_database
from litellm.rust_bridge._rust import DatabaseEndpoint, RustDatabase, RustDatabaseFailure

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

NativePoolFailure: TypeAlias = RustDatabaseFailure | DBLookupDeadlineExceeded
BOOT_PING_DEADLINE_SECONDS: Final = 120.0


def _token_refresh(
    install: Callable[[str], None], rotation: TokenRotation | None, url: str
) -> "tuple[asyncio.Task[None], ...]":
    if rotation is None:
        return ()
    current: Final = urllib.parse.unquote(urllib.parse.urlsplit(url).password or "")
    return (asyncio.create_task(keep_token_fresh(install, rotation, current)),)


@dataclass(frozen=True, slots=True)
class Database:
    prisma: "PrismaClient"
    native: RustDatabase | None
    tasks: "tuple[asyncio.Task[None], ...]" = ()

    @classmethod
    async def open(
        cls,
        prisma: "PrismaClient",
        writer_url: str,
        reader_url: str | None,
        *,
        writer_connections: int,
        reader_connections: int,
    ) -> "Database":
        if writer_connections == 0:
            return cls(prisma=prisma, native=None)
        try:
            writer: Final = await DatabaseEndpoint.resolve(
                writer_url, writer_connections, client_identity=client_identity(writer_url)
            )
            reader: Final = (
                None
                if reader_url is None or reader_connections == 0
                else await DatabaseEndpoint.resolve(
                    reader_url, reader_connections, replica=True, client_identity=client_identity(reader_url)
                )
            )
            native: Final = await RustDatabase.connect(
                ServiceLoggingEvents(loop=asyncio.get_running_loop(), service_logging=proxy_service_logging),
                writer,
                reader,
            )
        except BaseException:
            await prisma.aclose()
            raise
        writer_refresh: Final = _token_refresh(
            native.set_writer_password, writer_token_rotation(writer_url), writer_url
        )
        reader_refresh: Final = (
            ()
            if reader is None or reader_url is None
            else _token_refresh(native.set_reader_password, reader_token_rotation(reader_url), reader_url)
        )
        rust_database.install(native)
        return cls(prisma=prisma, native=native, tasks=(*writer_refresh, *reader_refresh))

    async def aclose(self) -> None:
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        try:
            await self.prisma.aclose()
        finally:
            if self.native is not None:
                rust_database.clear(self.native)
                await self.native.close()


async def _ping_failure(native: RustDatabase | None, deadline_seconds: float) -> NativePoolFailure | None:
    if native is None:
        return None
    try:
        await asyncio.wait_for(native.health_check(), timeout=deadline_seconds)
    except RustDatabaseFailure as failure:
        return failure
    except asyncio.TimeoutError:
        return DBLookupDeadlineExceeded("native pool ping", deadline_seconds)
    return None


async def native_pool_failure(deadline_seconds: float) -> NativePoolFailure | None:
    return await _ping_failure(rust_database.current(), deadline_seconds)


async def refuse_unreachable_native_pool(
    database: Database | None,
    *,
    raise_unless_tolerated: Callable[[NativePoolFailure], None],
    deadline_seconds: float = BOOT_PING_DEADLINE_SECONDS,
) -> None:
    failure: Final = None if database is None else await _ping_failure(database.native, deadline_seconds)
    if failure is None:
        return
    verbose_proxy_logger.error(
        "Native database pool cannot reach the database, so key reads and other operations ported to it would fail"
        " on first use. Cause: %s",
        failure,
    )
    raise_unless_tolerated(failure)


@asynccontextmanager
async def background_task(work: Coroutine[object, object, None]) -> AsyncGenerator[None, None]:
    task: Final = asyncio.create_task(work)
    try:
        yield
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
