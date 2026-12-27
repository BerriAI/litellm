import asyncio
import urllib.parse
from collections.abc import AsyncGenerator, Callable, Coroutine
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal, TypeAlias

from litellm._logging import verbose_proxy_logger
from litellm.proxy.db.db_lookup_gate import DBLookupDeadlineExceeded
from litellm.proxy.db.db_span import proxy_service_logging
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler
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

PoolName: TypeAlias = Literal["Prisma", "Rust"]
BOOT_PING_DEADLINE_SECONDS: Final = 120.0


@dataclass(frozen=True, slots=True)
class UnreachablePool:
    pool: PoolName
    cause: Exception


def _token_refresh(
    install: Callable[[str], None], rotation: TokenRotation | None, url: str
) -> "tuple[asyncio.Task[None], ...]":
    if rotation is None:
        return ()
    current: Final = urllib.parse.unquote(urllib.parse.urlsplit(url).password or "")
    return (asyncio.create_task(keep_token_fresh(install, rotation, current)),)


@asynccontextmanager
async def boot_writer(writer_url: str) -> AsyncGenerator[RustDatabase, None]:
    active: Final = rust_database.current()
    if active is not None:
        yield active
        return
    writer: Final = await DatabaseEndpoint.resolve(writer_url, 1, client_identity=client_identity(writer_url))
    connection: Final = await RustDatabase.connect(
        ServiceLoggingEvents(loop=asyncio.get_running_loop(), service_logging=proxy_service_logging),
        writer,
        None,
    )
    try:
        yield connection
    finally:
        await connection.close()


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

    async def unreachable_pools(self, round_trip_seconds: float) -> tuple[UnreachablePool, ...]:
        checks: Final = (
            _unreachable("Prisma", _ping_prisma(self.prisma, round_trip_seconds), round_trip_seconds),
            *(
                ()
                if self.native is None
                else (_unreachable("Rust", _ping_rust(self.native, round_trip_seconds), round_trip_seconds),)
            ),
        )
        return tuple(failure for failure in await asyncio.gather(*checks) if failure is not None)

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


async def _ping_prisma(prisma: "PrismaClient", round_trip_seconds: float) -> None:
    try:
        await asyncio.wait_for(prisma.health_check(), timeout=round_trip_seconds)
    except Exception as error:
        if not PrismaDBExceptionHandler.is_database_transport_error(error):
            raise
        verbose_proxy_logger.warning("Prisma failed its database health check, attempting reconnect")
        await prisma.attempt_db_reconnect(
            reason="database_health_check",
            timeout_seconds=round_trip_seconds,
            lock_timeout_seconds=round_trip_seconds,
        )
        await asyncio.wait_for(prisma.health_check(), timeout=round_trip_seconds)
        verbose_proxy_logger.info("Prisma reconnected after a failed database health check")


async def _ping_rust(rust_pool: RustDatabase, round_trip_seconds: float) -> None:
    await asyncio.wait_for(rust_pool.health_check(), timeout=round_trip_seconds)


async def _unreachable(
    pool: PoolName, ping: Coroutine[object, object, None], round_trip_seconds: float
) -> UnreachablePool | None:
    try:
        await ping
    except asyncio.TimeoutError:
        return UnreachablePool(pool, DBLookupDeadlineExceeded(f"{pool} pool ping", round_trip_seconds))
    except Exception as cause:
        return UnreachablePool(pool, cause)
    return None


async def refuse_unreachable(
    database: Database | None,
    *,
    raise_unless_tolerated: Callable[[Exception], None],
    round_trip_seconds: float = BOOT_PING_DEADLINE_SECONDS,
) -> None:
    unreachable: Final = () if database is None else await database.unreachable_pools(round_trip_seconds)
    for failure in unreachable:
        verbose_proxy_logger.error(
            "The %s database pool cannot reach the database, so operations on it would fail on first use. Cause: %s",
            failure.pool,
            failure.cause,
        )
    for failure in unreachable:
        if isinstance(failure.cause, RustDatabaseFailure) and failure.cause.tls_rejected:
            verbose_proxy_logger.error(
                "The %s database pool failed its TLS handshake, which does not resolve on its own, "
                "so allow_requests_on_db_unavailable does not keep the proxy booting",
                failure.pool,
            )
            raise failure.cause
        raise_unless_tolerated(failure.cause)


@asynccontextmanager
async def background_task(work: Coroutine[object, object, None]) -> AsyncGenerator[None, None]:
    task: Final = asyncio.create_task(work)
    try:
        yield
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
