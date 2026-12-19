import asyncio
import os
from collections.abc import Iterator
from dataclasses import replace
from typing import Final
from uuid import uuid4

import psycopg
import pytest

from litellm.proxy.agent_discovery.contracts import DiscoverySource
from litellm.proxy.agent_discovery.database import Conflict, Store, Unavailable
from litellm.proxy.agent_discovery.sources import create

pytestmark: Final = pytest.mark.asyncio
AWS: Final = DiscoverySource(
    provider="aws_agentcore", name="prod", identity_ref="qa", account="123456789012", region="us-east-1"
)


def isolated_store() -> Iterator[Store]:
    url: Final = os.environ["DATABASE_URL"]
    instance: Final = Store(lambda: (url, None), uuid4(), asyncio.Semaphore(2), {"qa": "aws_agentcore"})
    try:
        yield instance
    finally:
        with psycopg.connect(url) as db:
            db.execute(
                """DELETE FROM "LiteLLM_ResourceDiscoveryInventory" AS inventory
                USING "LiteLLM_ResourceDiscoverySource" AS source
                WHERE inventory.source_id=source.source_id AND source.installation_id=%s""",
                (instance.installation,),
            )
            db.execute(
                'DELETE FROM "LiteLLM_ResourceDiscoverySource" WHERE installation_id=%s', (instance.installation,)
            )
            db.execute(
                'DELETE FROM "LiteLLM_Config" WHERE param_name IN (%s,%s)',
                (instance.key, instance.key + ":initialized"),
            )


@pytest.fixture
def store() -> Iterator[Store]:
    yield from isolated_store()


async def test_transaction_uses_utc_for_lease_arithmetic(store: Store):
    from datetime import datetime, timedelta

    from psycopg.conninfo import make_conninfo

    dsn: Final = make_conninfo(store.connection()[0], options="-c timezone=America/New_York")
    eastern: Final = replace(store, connection=lambda: (dsn, None))
    async with eastern.transaction(setup=True) as tx:
        row: Final = await (await tx.db.execute("SELECT '2026-11-01 01:59:50-04'::timestamptz AS start")).fetchone()
        assert row
        start: Final = row["start"]
        assert isinstance(start, datetime)
        assert (start + timedelta(seconds=30)).timestamp() - start.timestamp() == 30


async def test_stalled_first_statement_is_abandoned(store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.agent_discovery import database

    limit: Final = database.timeout
    monkeypatch.setattr(database, "timeout", lambda seconds: limit(seconds / 100))

    async def pooler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        size: Final = int.from_bytes(await reader.readexactly(4), "big")
        startup: Final = await reader.readexactly(size - 4)
        if not startup.startswith((80877102).to_bytes(4, "big")):  # PostgreSQL's cancel request code
            writer.write(b"R\0\0\0\x08\0\0\0\0Z\0\0\0\x05I")  # login accepted, ready for a query
            await reader.read()
        writer.close()

    async def begin(stalled: Store) -> None:
        async with stalled.transaction(read=True):
            pass

    async with await asyncio.start_server(pooler, "127.0.0.1", 0) as server:
        port: Final[int] = server.sockets[0].getsockname()[1]
        dsn: Final = f"postgresql://discovery@127.0.0.1:{port}/discovery?sslmode=disable&gssencmode=disable"
        task: Final = asyncio.create_task(begin(replace(store, connection=lambda: (dsn, None))))
        try:
            await asyncio.wait({task}, timeout=20)
            assert task.done()
            assert isinstance(task.exception(), asyncio.TimeoutError)
        finally:
            task.cancel()


async def test_unknown_identity_cannot_initialize_an_installation(store: Store):
    with pytest.raises(ValueError, match="Unknown identity"):
        await create(replace(store, identities={}), AWS)
    with psycopg.connect(store.connection()[0]) as db:
        assert (
            db.execute(
                'SELECT param_name FROM "LiteLLM_Config" WHERE param_name IN (%s,%s)',
                (store.key, store.key + ":initialized"),
            ).fetchall()
            == []
        )


async def test_one_foundry_project_cannot_have_two_sources_that_differ_in_case(store: Store) -> None:
    azure: Final = replace(store, identities={"qa": "azure_foundry"})
    project: Final = DiscoverySource(
        provider="azure_foundry", account="finance", project="Billing", identity_ref="qa", name="one"
    )
    await create(azure, project)
    with pytest.raises(Conflict, match="Duplicate name or scope"):
        await create(azure, project.model_copy(update={"name": "two", "project": "billing"}))


@pytest.mark.parametrize(
    "stopped,timestamp",
    [
        (True, "not-a-time"),
        (True, "2026-12-01T12:34:56"),
        (True, "2026-12-01T12:34:56+00:99"),
        (True, "2026-02-30T12:34:56Z"),
        (False, "2026-12-01T12:34:56+00:00"),
    ],
)
async def test_invalid_switch_blocks_transactions(store: Store, stopped: bool, timestamp: str):
    from psycopg.types.json import Jsonb

    async with store.transaction(setup=True) as tx:
        await tx.db.execute(
            'UPDATE "LiteLLM_Config" SET param_value=%s WHERE param_name=%s',
            (Jsonb({"stopped": stopped, "stopped_at": timestamp}), store.key),
        )
    with pytest.raises(Unavailable):
        async with store.transaction():
            pytest.fail("invalid switch permitted a write transaction")
