import json
import os
import subprocess
import sys
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Final
from unittest.mock import MagicMock

import psycopg
import pytest
import pytest_asyncio
from prisma import Prisma
from redis import Redis

from litellm.caching.redis_cache import RedisCache
from litellm.constants import REDIS_DAILY_TAG_SPEND_UPDATE_BUFFER_KEY
from litellm.proxy.db.db_span import db_span
from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
from litellm.proxy.db.db_transaction_queue.spend_claim import SpendClaim, SpendClaimLostError, take_spend_claim
from tests.integration._support.database import scratch_database

_ROOT: Final = Path(__file__).resolve().parents[3]
_NAMESPACE: Final = "daily-tag-spend-claim"
_QUEUE: Final = f"{_NAMESPACE}:{REDIS_DAILY_TAG_SPEND_UPDATE_BUFFER_KEY}"
_COUNT_REQUESTS: Final = "SELECT coalesce(sum(api_requests), 0)::int FROM \"LiteLLM_DailyTagSpend\" WHERE tag = 'demo'"


@pytest.fixture(scope="module")
def database() -> Iterator[str]:
    schema: Final = subprocess.run(
        [sys.executable, "-I", "-m", "prisma", "migrate", "diff", "--from-empty", "--to-schema-datamodel",
         str(_ROOT / "litellm/schema.prisma"), "--script"],
        check=True, capture_output=True, text=True, cwd=_ROOT,
    ).stdout  # fmt: skip
    with scratch_database("daily_tag_spend_claim") as url:
        with psycopg.connect(url, autocommit=True) as connection:
            connection.execute(schema)
        yield url


@pytest_asyncio.fixture(loop_scope="function")
async def ledger(database: str) -> AsyncIterator[Prisma]:
    with psycopg.connect(database, autocommit=True) as connection:
        connection.execute('TRUNCATE "LiteLLM_DailyTagSpend"')
    client: Final = Prisma(datasource={"url": database})
    await client.connect()
    try:
        yield client
    finally:
        await client.disconnect()


@pytest.fixture
def queue() -> Iterator[Redis]:
    client: Final = Redis(host=os.environ["REDIS_HOST"], port=int(os.environ["REDIS_PORT"]), decode_responses=True)
    client.delete(_QUEUE, f"{_NAMESPACE}:{{{_QUEUE}}}:claim")
    client.rpush(_QUEUE, json.dumps({"demo-row": _ROW}))
    yield client
    client.delete(_QUEUE, f"{_NAMESPACE}:{{{_QUEUE}}}:claim")
    client.close()


_ROW: Final = {
    "tag": "demo",
    "date": "2026-12-01",
    "api_key": "hashed",
    "model": "gpt-4o",
    "custom_llm_provider": "openai",
    "prompt_tokens": 1,
    "completion_tokens": 1,
    "spend": 0.5,
    "api_requests": 1,
    "successful_requests": 1,
    "failed_requests": 0,
}


def _redis_cache() -> RedisCache:
    return RedisCache(host=os.environ["REDIS_HOST"], port=int(os.environ["REDIS_PORT"]), namespace=_NAMESPACE)


async def _tick(ledger: Prisma) -> None:
    writer: Final = DBSpendUpdateWriter()
    writer.pod_lock_manager.redis_cache = _redis_cache()
    await writer._drain_and_commit_daily_tag_spend_from_redis(
        prisma_client=SimpleNamespace(db=ledger), n_retry_times=0, proxy_logging_obj=MagicMock()
    )


async def _claimed_by_a_worker_that_dies() -> SpendClaim:
    claim: Final = await take_spend_claim(_redis_cache(), REDIS_DAILY_TAG_SPEND_UPDATE_BUFFER_KEY, 100)
    assert claim is not None
    return claim


async def _lose_the_connection_before_commit(ledger: Prisma, claim: SpendClaim) -> None:
    async with db_span("upsert_daily_spend", "LiteLLM_DailyTagSpend"), ledger.tx() as transaction:
        await claim.record_transaction(transaction, ["demo-row"])
        raise ConnectionAbortedError


async def _requests(ledger: Prisma) -> object:
    return tuple((await ledger.query_raw(_COUNT_REQUESTS))[0].values())[0]


@pytest.mark.asyncio
async def test_a_batch_whose_transaction_never_committed_is_written_by_the_next_worker(
    ledger: Prisma, queue: Redis
) -> None:
    claim: Final = await _claimed_by_a_worker_that_dies()
    assert queue.llen(_QUEUE) == 0
    with pytest.raises(ConnectionAbortedError):
        await _lose_the_connection_before_commit(ledger, claim)

    await _tick(ledger)
    await _tick(ledger)

    assert await _requests(ledger) == 1


@pytest.mark.asyncio
async def test_a_batch_that_committed_before_its_worker_died_is_not_written_again(ledger: Prisma, queue: Redis) -> None:
    claim: Final = await _claimed_by_a_worker_that_dies()
    async with db_span("upsert_daily_spend", "LiteLLM_DailyTagSpend"), ledger.tx() as transaction:
        await claim.record_transaction(transaction, ["demo-row"])

    await _tick(ledger)

    assert await _requests(ledger) == 0
    queue.rpush(_QUEUE, json.dumps({"demo-row": _ROW}))
    await _tick(ledger)
    assert await _requests(ledger) == 1


@pytest.mark.asyncio
async def test_a_batch_is_left_alone_until_its_open_transaction_ends(
    database: str, ledger: Prisma, queue: Redis
) -> None:
    claim: Final = await _claimed_by_a_worker_that_dies()
    with psycopg.connect(database) as orphaned:
        (transaction_id,) = orphaned.execute("SELECT txid_current()::text").fetchone() or ("",)
        queue.hset(f"{_NAMESPACE}:{claim.key}", 
                   f"transaction:{transaction_id}", json.dumps(["demo-row"]))  # fmt: skip
        await _tick(ledger)
        assert await _requests(ledger) == 0
        orphaned.rollback()

    await _tick(ledger)
    assert await _requests(ledger) == 1


@pytest.mark.asyncio
async def test_a_transaction_lost_in_a_failover_is_written_again(ledger: Prisma, queue: Redis) -> None:
    claim: Final = await _claimed_by_a_worker_that_dies()
    queue.hset(f"{_NAMESPACE}:{claim.key}", f"transaction:{2**40}", json.dumps(["demo-row"]))

    await _tick(ledger)

    assert await _requests(ledger) == 1


@pytest.mark.asyncio
async def test_a_slow_worker_cannot_commit_or_release_a_batch_another_worker_took_over(
    ledger: Prisma, queue: Redis
) -> None:
    slow: Final = await _claimed_by_a_worker_that_dies()
    current: Final = await _claimed_by_a_worker_that_dies()

    with pytest.raises(SpendClaimLostError):
        await _lose_the_connection_before_commit(ledger, slow)
    await slow.release()

    assert current.entries == slow.entries
    await _tick(ledger)
    assert await _requests(ledger) == 1
