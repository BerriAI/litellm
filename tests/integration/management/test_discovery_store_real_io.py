import asyncio
from collections.abc import Iterator
from dataclasses import replace
from datetime import datetime, timedelta
from typing import Final

import psycopg
import pytest
from psycopg.conninfo import make_conninfo
from psycopg.types.json import Jsonb

from litellm.proxy.agent_discovery.database import Store
from litellm.proxy.agent_discovery.records import Unavailable
from tests.integration.management._discovery import (
    Pooler,
    Stall,
    isolated_store,
)

pytestmark: Final = pytest.mark.asyncio


@pytest.fixture
def store() -> Iterator[Store]:
    yield from isolated_store()


async def test_transaction_uses_utc_for_lease_arithmetic(store: Store) -> None:
    dsn: Final = make_conninfo(store.connection()[0], options="-c timezone=America/New_York")
    eastern: Final = replace(store, connection=lambda: (dsn, None))
    async with eastern.transaction(setup=True) as tx:
        row: Final = await (await tx.db.execute("SELECT '2026-11-01 01:59:50-04'::timestamptz AS start")).fetchone()
        assert row
        start: Final = row["start"]
        assert isinstance(start, datetime)
        assert (start + timedelta(seconds=30)).timestamp() - start.timestamp() == 30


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
    async with store.transaction(setup=True) as tx:
        await tx.db.execute(
            'UPDATE "LiteLLM_Config" SET param_value=%s WHERE param_name=%s',
            (Jsonb({"stopped": stopped, "stopped_at": timestamp}), store.key),
        )
    with pytest.raises(Unavailable):
        async with store.transaction():
            pytest.fail("invalid switch permitted a write transaction")
