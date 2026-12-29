import asyncio
import os
import socket
import sys
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from datetime import datetime
from typing import ClassVar, Final

import psycopg
from psycopg.rows import dict_row
from pydantic import ValidationError

from .credentials import Lookup
from .records import Connection, DiscoverySwitch, Record, Transaction, Unavailable, Unconfigured

if sys.version_info >= (3, 11):
    from asyncio import timeout
else:
    from async_timeout import timeout


def _sever(db: Connection) -> None:
    """Shut the socket down, so that a pending read fails at once. libpq still owns and closes its descriptor."""
    with suppress(OSError, psycopg.Error), socket.socket(fileno=os.dup(db.pgconn.socket)) as duplicate:
        duplicate.shutdown(socket.SHUT_RDWR)


@dataclass(frozen=True, slots=True)
class Store:
    connection: Callable[[], tuple[str, str | None]]
    slots: asyncio.Semaphore
    credential: Lookup

    key: ClassVar[str] = "resource_discovery"

    @asynccontextmanager
    async def transaction(
        self,
        *,
        read: bool = False,
        setup: bool = False,
        limit: float = 15.0,
        prepare: Callable[[Connection], Awaitable[None]] | None = None,
    ) -> AsyncGenerator[Transaction, None]:
        """A transaction that fails with OperationalError once `limit` seconds have passed since it connected.

        `prepare` runs inside it before any lock is taken. Whatever streams to the server belongs there.
        """
        # wait_for can swallow a cancellation on Python 3.10.
        async with timeout(2):
            await self.slots.acquire()
        try:
            dsn, schema = self.connection()
            # Notice a silent network loss in about ten seconds instead of the kernel's default of minutes.
            db: Final = await Connection.connect(
                dsn,
                connect_timeout=2,
                row_factory=dict_row,
                keepalives_idle=5,
                keepalives_interval=2,
                keepalives_count=3,
                tcp_user_timeout=10_000,
            )
            # Cancelling a stalled psycopg call can take ten seconds more, so the socket is what ends it.
            cut: Final = asyncio.get_running_loop().call_later(limit, _sever, db)
            try:
                async with db:
                    result: Final = await self._begin(db, schema, read=read, setup=setup, limit=limit, prepare=prepare)
                    if isinstance(result, Unavailable):
                        raise result
                    yield result
            finally:
                cut.cancel()
                # A COMMIT that failed leaves the connection open.
                await db.close()
        finally:
            self.slots.release()

    async def _begin(
        self,
        db: Connection,
        schema: str | None,
        *,
        read: bool,
        setup: bool,
        limit: float,
        prepare: Callable[[Connection], Awaitable[None]] | None,
    ) -> Transaction | Unavailable:
        # Writers must see the previous lock holder's commit, whatever the database's default.
        await db.execute(
            "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"
            if read
            else "SET TRANSACTION ISOLATION LEVEL READ COMMITTED"
        )
        await db.execute("SET LOCAL lock_timeout='2s'")
        # The server gives up on a statement when we do, so that a cut connection keeps no locks.
        statement: Final = f"{max(1, int(min(10.0, limit) * 1000))}ms"
        await db.execute("SELECT set_config('statement_timeout',%s,true)", (statement,))
        # A lock holder that vanishes must not block Stop on the other replicas.
        await db.execute("SET LOCAL idle_in_transaction_session_timeout='15s'")
        await db.execute("SET LOCAL TIME ZONE 'UTC'")
        if schema:
            await db.execute("SELECT set_config('search_path',quote_ident(%s),true)", (schema,))
        if prepare:
            # Before the locks: the server applies no timeout while it reads a client's stream, as in COPY.
            await prepare(db)
        return await self._load(db, read=read, setup=setup)

    async def _load(self, db: Connection, *, read: bool, setup: bool) -> Transaction | Unavailable:
        # Keep proof of setup even when there are no sources and the switch is lost.
        initialized: Final = self.key + ":initialized"
        if setup:
            await db.execute(
                """WITH first_setup AS (
                  INSERT INTO "LiteLLM_Config"(param_name) VALUES (%s)
                  ON CONFLICT DO NOTHING RETURNING param_name
                )
                INSERT INTO "LiteLLM_Config"(param_name,param_value)
                  SELECT %s,'{"stopped":false}'::jsonb FROM first_setup WHERE NOT EXISTS
                  (SELECT FROM "LiteLLM_ResourceDiscoverySource")
                  ON CONFLICT DO NOTHING""",
                (initialized, self.key),
            )
        setting: Final = await (
            await db.execute(
                'SELECT param_value FROM "LiteLLM_Config" WHERE param_name=%s'
                if read
                else 'SELECT param_value FROM "LiteLLM_Config" WHERE param_name=%s FOR UPDATE',
                (self.key,),
            )
        ).fetchone()
        await db.execute(
            """SELECT source_id,resource_type,external_id,name,version,first_seen,last_seen,missing_since
            FROM "LiteLLM_ResourceDiscoveryInventory" LIMIT 0"""
        )
        sources: Final = await (
            await db.execute(
                """SELECT * FROM "LiteLLM_ResourceDiscoverySource" WHERE resource_type='agent' ORDER BY source_id"""
                if read
                else """SELECT * FROM "LiteLLM_ResourceDiscoverySource" WHERE resource_type='agent'
                   ORDER BY source_id FOR UPDATE"""
            )
        ).fetchall()
        if not setting:
            marker: Final = await db.execute('SELECT 1 FROM "LiteLLM_Config" WHERE param_name=%s', (initialized,))
            if sources or await marker.fetchone():
                return Unavailable()
            if not read:
                return Unconfigured()
        try:
            switch: Final = (
                DiscoverySwitch.model_validate(setting["param_value"]) if setting else DiscoverySwitch(stopped=False)
            )
            records: Final = tuple(Record.from_row(r) for r in sources)
        except (ValidationError, KeyError):
            return Unavailable()
        if any((r.scan_id is None) != (r.expires is None) for r in records):
            return Unavailable()
        if any(r.source.scope != raw["scope"] for r, raw in zip(records, sources)):
            return Unavailable()
        clock: Final = await (await db.execute("SELECT clock_timestamp() AS now")).fetchone()
        if not clock or not isinstance(clock["now"], datetime):
            return Unavailable()
        return Transaction(db, switch, clock["now"], records)
