import asyncio
import os
from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final, Literal
from uuid import UUID, uuid4

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo
from psycopg.rows import dict_row

import litellm
from litellm.proxy.agent_discovery.contracts import Agent, DiscoverySource
from litellm.proxy.agent_discovery.credentials import Lookup
from litellm.proxy.agent_discovery.database import Store
from litellm.proxy.agent_discovery.records import Record
from litellm.proxy.common_utils.credential_hydration import hydrate_named_credential_authoritative
from litellm.types.utils import CredentialItem

AWS: Final = DiscoverySource(
    provider="aws_agentcore", name="prod", credential_name="qa", account="123456789012", region="us-east-1"
)


WEST: Final = AWS.model_copy(update={"name": "west", "region": "us-west-2"})


OTHER: Final = AWS.model_copy(update={"name": "other", "account": "222222222222"})


ROWS: Final = tuple(Agent(external_id=f"{i:03}", name="Billing") for i in range(201))


MIGRATION: Final = (
    Path(__file__).resolve().parents[3]
    / "litellm/proxy-extras/litellm_proxy_extras/migrations/20261222090000_resource_discovery/migration.sql"
)


AWS_KEYS: Final = {"aws_access_key_id": "stub", "aws_secret_access_key": "stub"}


def credential(name: str, values: Mapping[str, object] = AWS_KEYS) -> CredentialItem:
    return CredentialItem(credential_name=name, credential_values=dict(values), credential_info={})


async def in_memory(name: str) -> CredentialItem | None:
    # Without a database client the lookup reads only litellm.credential_list, which config.yaml fills.
    return await hydrate_named_credential_authoritative(name, None)


async def no_credential(name: str) -> CredentialItem | None:
    return None


def isolated_store(lookup: Lookup = in_memory) -> Iterator[Store]:
    url: Final = os.environ["DATABASE_URL"]
    instance: Final = Store(lambda: (url, None), asyncio.Semaphore(2), lookup)
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(litellm, "credential_list", [credential("qa")])
            yield instance
    finally:
        # Each worker has a database of its own and runs one test at a time.
        with psycopg.connect(url) as db:
            db.execute('DELETE FROM "LiteLLM_ResourceDiscoveryInventory"')
            db.execute('DELETE FROM "LiteLLM_ResourceDiscoverySource"')
            db.execute(
                'DELETE FROM "LiteLLM_Config" WHERE param_name IN (%s,%s)',
                (instance.key, instance.key + ":initialized"),
            )


def isolated_schema(store: Store) -> Iterator[tuple[Store, psycopg.Connection]]:
    """A store in a schema of its own, without the discovery tables, where a test may add triggers."""
    schema: Final = "partial_" + uuid4().hex
    url: Final = store.connection()[0]
    with psycopg.connect(url, autocommit=True) as db:
        db.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            db.execute(
                sql.SQL('CREATE TABLE {}."LiteLLM_Config" (LIKE "LiteLLM_Config" INCLUDING ALL)').format(
                    sql.Identifier(schema)
                )
            )
            db.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(schema)))
            yield replace(store, connection=lambda: (url, schema)), db
        finally:
            db.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def migrate(db: psycopg.Connection) -> None:
    with db.transaction():
        db.execute(MIGRATION.read_bytes())


async def saved(store: Store, source_id: UUID) -> Record:
    async with store.transaction(read=True) as tx:
        return tx.get(source_id)


@asynccontextmanager
async def observer(store: Store) -> AsyncIterator[psycopg.AsyncConnection[dict[str, object]]]:
    url, schema = store.connection()
    async with await psycopg.AsyncConnection.connect(url, row_factory=dict_row) as db:
        if schema:
            await db.execute(sql.SQL("SET LOCAL search_path TO {}").format(sql.Identifier(schema)))
        yield db


async def inventory_rows(store: Store, source_id: UUID) -> dict[str, bool]:
    """Each stored agent ID, and whether it is missing."""
    async with observer(store) as db:
        rows: Final = await db.execute(
            """SELECT external_id, missing_since IS NOT NULL AS missing FROM "LiteLLM_ResourceDiscoveryInventory"
            WHERE source_id=%s AND resource_type='agent' ORDER BY external_id""",
            (source_id,),
        )
        return {str(row["external_id"]): bool(row["missing"]) for row in await rows.fetchall()}


def age(store: Store, seconds: int) -> None:
    """Let time pass, by moving every stored time into the past."""
    with psycopg.connect(store.connection()[0]) as db:
        db.execute(
            """UPDATE "LiteLLM_ResourceDiscoverySource" SET
            due=due-make_interval(secs=>%(s)s),
            retry_after=retry_after-make_interval(secs=>%(s)s), expires=expires-make_interval(secs=>%(s)s),
            attempted=attempted-make_interval(secs=>%(s)s)""",
            {"s": seconds},
        )


Point = Literal["login", "first", "later", "commit", "reply", "copy", "publish"]


@dataclass(frozen=True)
class Stall:
    """Which connection stops being answered and where. "reply" forwards the COMMIT and swallows its answer.

    "copy" holds the first row of a COPY back until heal(). "publish" stops at the first inventory update.
    """

    connection: int
    point: Point
    onwards: bool = False


class Pooler:
    """A TCP relay to Postgres. A stalled connection stays open and acknowledged, and is never answered again."""

    def __init__(self, url: str, stall: Stall | None = None, delay: float = 0) -> None:
        self.url = url
        self.stall = stall
        self.delay = delay
        self.connections = 0
        self.stalled = asyncio.Event()
        self.healed = asyncio.Event()
        self.dsn = url
        self._tasks = set[asyncio.Task[None]]()

    def heal(self) -> None:
        self.stall = None
        self.healed.set()

    def connection(self) -> tuple[str, str | None]:
        return self.dsn, None

    async def __aenter__(self) -> "Pooler":
        self._server = await asyncio.start_server(self._accept, "127.0.0.1", 0)
        port: Final[int] = self._server.sockets[0].getsockname()[1]
        self.dsn = make_conninfo(
            self.url.partition("?")[0], host="127.0.0.1", port=port, sslmode="disable", gssencmode="disable"
        )
        return self

    async def __aexit__(self, *error: object) -> None:
        self._server.close()
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    async def _accept(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task: Final = asyncio.current_task()
        assert task
        self._tasks.add(task)
        try:
            await self._relay(reader, writer)
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()

    def _stalls(self) -> Point | None:
        stall: Final = self.stall
        if stall is None:
            return None
        hit: Final = self.connections == stall.connection or (stall.onwards and self.connections >= stall.connection)
        return stall.point if hit else None

    async def _silence(self, reader: asyncio.StreamReader) -> None:
        self.stalled.set()
        while await reader.read(65536):
            pass

    async def _relay(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        head: Final = await reader.readexactly(4)
        startup: Final = head + await reader.readexactly(int.from_bytes(head, "big") - 4)
        cancel: Final = startup[4:8] == (80877102).to_bytes(4, "big")
        if not cancel:
            self.connections += 1
        point: Final = self._stalls()
        if point == "login" or (cancel and self.stalled.is_set() and self.stall):
            return await self._silence(reader)
        address: Final = conninfo_to_dict(self.url.partition("?")[0])
        upstream, server = await asyncio.open_connection(address.get("host"), int(address.get("port") or 5432))
        muted: Final = asyncio.Event()

        async def answers() -> None:
            while data := await upstream.read(65536):
                if not muted.is_set():
                    writer.write(data)

        relaying: Final = asyncio.create_task(answers())
        self._tasks.add(relaying)
        first = True
        loaded = False
        try:
            server.write(startup)
            while True:
                header = await reader.readexactly(5)
                body = await reader.readexactly(int.from_bytes(header[1:], "big") - 4)
                if header[:1] in (b"Q", b"P"):
                    sql = body.split(b"\0")[0 if header[:1] == b"Q" else 1]
                    if (
                        (point == "first" and first)
                        or (point == "later" and loaded)
                        or (point == "commit" and sql == b"COMMIT")
                        or (point == "publish" and sql.startswith(b'UPDATE "LiteLLM_ResourceDiscoveryInventory"'))
                    ):
                        muted.set()
                        return await self._silence(reader)
                    first = False
                    loaded = loaded or sql.startswith(b"SELECT clock_timestamp()")
                    if point == "reply" and sql == b"COMMIT":
                        muted.set()
                        server.write(header + body)
                        return await self._silence(reader)
                if point == "copy" and header[:1] == b"d" and not self.stalled.is_set():
                    self.stalled.set()
                    await self.healed.wait()
                await asyncio.sleep(self.delay)
                server.write(header + body)
        finally:
            relaying.cancel()
            server.close()
