import asyncio
from collections.abc import Iterator
from dataclasses import replace
from datetime import timedelta
from typing import Final

import psycopg
import pytest
from psycopg.conninfo import make_conninfo
from psycopg.types.json import Jsonb

from litellm.proxy.agent_discovery.database import Store
from litellm.proxy.agent_discovery.records import Unavailable
from litellm.proxy.agent_discovery.scans import claim
from litellm.proxy.agent_discovery.sources import create
from tests.integration.management._discovery import (
    AWS,
    Pooler,
    Stall,
    isolated_store,
    observer,
    saved,
)

pytestmark: Final = pytest.mark.asyncio


@pytest.fixture
def store() -> Iterator[Store]:
    yield from isolated_store()


async def test_transaction_uses_utc_for_lease_arithmetic(store: Store) -> None:
    dsn: Final = make_conninfo(store.connection()[0], options="-c timezone=America/New_York")
    eastern: Final = replace(store, connection=lambda: (dsn, None))
    source: Final = await create(eastern, AWS)
    async with observer(eastern) as db:
        await db.execute(
            """UPDATE "LiteLLM_ResourceDiscoverySource" SET due='2026-11-01 01:59:50.1234-04'::timestamptz
            WHERE source_id=%s""",
            (source.source_id,),
        )
    async with eastern.transaction(read=True) as tx:
        start: Final = tx.get(source.source_id).due
        assert (start.utcoffset(), start.hour, start.microsecond) == (timedelta(0), 5, 123400)
        assert (start + timedelta(seconds=30)).timestamp() - start.timestamp() == 30


async def test_reader_keeps_its_snapshot_across_a_concurrent_claim_and_refuses_writes(store: Store) -> None:
    source: Final = await create(store, AWS)
    async with store.transaction(read=True) as snapshot:
        assert await snapshot.db.held() is None
        work: Final = await claim(store)
        assert work is not None
        assert await snapshot.db.held() is None

    async def write_in_snapshot() -> None:
        async with store.transaction(read=True) as reader:
            assert reader.get(source.source_id).scan_id == work.scan_id
            await reader.db.schedule(reader.now, source.source_id)

    with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
        await write_in_snapshot()
    assert await saved(store, source.source_id) == work.record


@pytest.mark.parametrize("delivered", [False, True], ids=["lost_commit", "lost_reply"])
async def test_unacknowledged_commit_is_bounded_and_not_replayed(store: Store, delivered: bool) -> None:
    source: Final = await create(store, AWS)
    before: Final = await saved(store, source.source_id)
    updated: Final = before.due + timedelta(days=1)
    async with Pooler(store.connection()[0], Stall(1, "reply" if delivered else "commit")) as pooler:
        isolated: Final = replace(store, connection=pooler.connection)

        async def save() -> None:
            async with isolated.transaction(limit=2) as tx:
                await tx.db.schedule(updated, source.source_id)

        async with asyncio.timeout(5):
            with pytest.raises(psycopg.OperationalError):
                await save()
        assert pooler.stalled.is_set() and pooler.connections == 1
    assert (await saved(store, source.source_id)).due == (updated if delivered else before.due)


async def test_transaction_limit_abandons_a_silent_pooler(store: Store) -> None:
    async with Pooler(store.connection()[0], Stall(1, "first")) as pooler:
        silent: Final = replace(store, connection=pooler.connection)
        loop: Final = asyncio.get_running_loop()
        began: Final = loop.time()
        with pytest.raises(psycopg.OperationalError):
            async with silent.transaction(read=True, limit=1):
                pytest.fail("a transaction began without an answer")
        assert loop.time() - began < 2.5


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
async def test_invalid_switch_blocks_transactions(store: Store, stopped: bool, timestamp: str) -> None:
    await create(store, AWS)
    async with observer(store) as db:
        await db.execute(
            'UPDATE "LiteLLM_Config" SET param_value=%s WHERE param_name=%s',
            (Jsonb({"stopped": stopped, "stopped_at": timestamp}), store.key),
        )
    with pytest.raises(Unavailable):
        async with store.transaction():
            pytest.fail("invalid switch permitted a write transaction")
