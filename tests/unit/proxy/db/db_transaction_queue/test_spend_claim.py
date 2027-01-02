import json
import logging
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Final, Literal
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from redis.cluster import key_slot

from litellm._logging import verbose_proxy_logger
from litellm.constants import REDIS_DAILY_TAG_SPEND_UPDATE_BUFFER_KEY
from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
from litellm.proxy.db.db_transaction_queue.spend_claim import SpendClaimLostError, take_spend_claim
from tests.unit.proxy.db.db_transaction_queue.claim_redis_double import ClaimRedis

_QUEUE: Final = REDIS_DAILY_TAG_SPEND_UPDATE_BUFFER_KEY


class _WorkerKilled(BaseException):
    """Stands in for SIGKILL: nothing in the worker may act on it."""


class _Ledger:
    """A Postgres that keeps what commits, and can have its worker killed on either side of one COMMIT."""

    def __init__(self) -> None:
        self.tags: list[str] = []
        self.outcomes: dict[str, str | None] = {}
        self.kill_at: tuple[int, Literal["before", "after"]] | None = None
        self.refusal: Exception | None = None
        self._pending: tuple[str, ...] = ()

    def tx(self, timeout: object = None):
        return self._tx()

    @asynccontextmanager
    async def _tx(self) -> AsyncIterator["_Ledger"]:
        self._pending = ()
        transaction_id = str(len(self.outcomes) + 1)
        self.outcomes[transaction_id] = "in progress"
        try:
            yield self
            if self.kill_at == (int(transaction_id), "before"):
                raise _WorkerKilled
        except BaseException:
            self.outcomes[transaction_id] = "aborted"
            raise
        self.tags.extend(self._pending)
        self.outcomes[transaction_id] = "committed"
        if self.kill_at == (int(transaction_id), "after"):
            raise _WorkerKilled

    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]:
        return [{"value": self.outcomes.get(str(args[0])) if args else str(len(self.outcomes))}]

    async def execute_raw(self, query: str, *args: object) -> int:
        if "LiteLLM_DailyTagSpend" not in query:
            return 0
        if self.refusal is not None:
            raise self.refusal
        self._pending = tuple(arg for arg in args if isinstance(arg, str) and arg.startswith("tag-"))
        return len(self._pending)


def _tags(count: int) -> list[str]:
    return [f"tag-{i:03d}" for i in range(count)]


def _spend(tags: Sequence[str]) -> str:
    return json.dumps(
        {
            tag: {
                "tag": tag,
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
            for tag in tags
        }
    )


async def _tick(redis: ClaimRedis, ledger: _Ledger) -> None:
    """One scheduled run on a worker that has never run before."""
    writer = DBSpendUpdateWriter()
    writer.pod_lock_manager.redis_cache = redis
    await writer._drain_and_commit_daily_tag_spend_from_redis(
        prisma_client=SimpleNamespace(db=ledger),
        n_retry_times=0,
        proxy_logging_obj=MagicMock(failure_handler=AsyncMock()),
    )


@pytest.fixture
def redis() -> ClaimRedis:
    return ClaimRedis()


@pytest.fixture
def ledger() -> _Ledger:
    return _Ledger()


@pytest.mark.asyncio
@pytest.mark.parametrize("side", ["before", "after"])
@pytest.mark.parametrize("killed_in", [1, 2])
async def test_every_row_lands_once_when_a_worker_is_killed_around_a_commit(
    redis: ClaimRedis, ledger: _Ledger, side: Literal["before", "after"], killed_in: int
) -> None:
    redis.lists[_QUEUE] = [_spend(_tags(150))]
    ledger.kill_at = (killed_in, side)
    with pytest.raises(_WorkerKilled):
        await _tick(redis, ledger)

    await _tick(redis, ledger)

    assert sorted(ledger.tags) == _tags(150)
    assert redis.hashes == {}


@pytest.mark.asyncio
async def test_spend_queued_behind_a_recovered_batch_lands_on_the_next_tick(redis: ClaimRedis, ledger: _Ledger) -> None:
    redis.lists[_QUEUE] = [_spend(["tag-old"])]
    ledger.kill_at = (1, "before")
    with pytest.raises(_WorkerKilled):
        await _tick(redis, ledger)
    redis.lists[_QUEUE].append(_spend(["tag-new"]))

    await _tick(redis, ledger)
    await _tick(redis, ledger)

    assert ledger.tags == ["tag-old", "tag-new"]


@pytest.mark.asyncio
async def test_a_batch_waits_while_a_dead_workers_transaction_is_still_open(redis: ClaimRedis, ledger: _Ledger) -> None:
    redis.lists[_QUEUE] = [_spend(["tag-a"])]
    ledger.kill_at = (1, "before")
    with pytest.raises(_WorkerKilled):
        await _tick(redis, ledger)
    ledger.outcomes["1"] = "in progress"

    await _tick(redis, ledger)
    assert ledger.tags == []

    ledger.outcomes["1"] = "aborted"
    await _tick(redis, ledger)
    assert ledger.tags == ["tag-a"]


@pytest.mark.asyncio
async def test_rows_whose_outcome_postgres_forgot_are_not_written_twice(
    redis: ClaimRedis, ledger: _Ledger, caplog: pytest.LogCaptureFixture
) -> None:
    redis.lists[_QUEUE] = [_spend(["tag-a"])]
    ledger.kill_at = (1, "after")
    with pytest.raises(_WorkerKilled):
        await _tick(redis, ledger)
    ledger.outcomes["1"] = None

    with caplog.at_level(logging.ERROR, logger=verbose_proxy_logger.name):
        await _tick(redis, ledger)

    assert ledger.tags == ["tag-a"]
    assert any("no longer knows" in record.getMessage() for record in caplog.records)
    assert redis.hashes == {}


@pytest.mark.asyncio
async def test_a_failed_batch_stays_in_redis_and_lands_on_the_next_tick(redis: ClaimRedis, ledger: _Ledger) -> None:
    redis.lists[_QUEUE] = [_spend(["tag-a"])]
    ledger.refusal = httpx.ConnectError("refused")
    with pytest.raises(httpx.ConnectError):
        await _tick(redis, ledger)
    ledger.refusal = None

    await _tick(redis, ledger)

    assert ledger.tags == ["tag-a"]


@pytest.mark.asyncio
async def test_rows_that_cannot_be_sent_again_do_not_block_the_rest_of_the_batch(
    redis: ClaimRedis, ledger: _Ledger
) -> None:
    redis.lists[_QUEUE] = [_spend(_tags(150))]
    ledger.refusal = httpx.ReadTimeout("no reply")
    with pytest.raises(httpx.ReadTimeout):
        await _tick(redis, ledger)
    ledger.refusal = None

    await _tick(redis, ledger)

    assert ledger.tags == _tags(150)[100:]
    assert redis.hashes == {}


@pytest.mark.asyncio
async def test_a_slow_worker_cannot_commit_or_release_a_batch_another_took_over(
    redis: ClaimRedis, ledger: _Ledger
) -> None:
    redis.lists[_QUEUE] = [_spend(["tag-a"])]
    slow: Final = await take_spend_claim(redis, _QUEUE, 100)
    current: Final = await take_spend_claim(redis, _QUEUE, 100)
    assert slow is not None and current is not None

    with pytest.raises(SpendClaimLostError):
        await slow.record_transaction(ledger, ["tag-a"])
    await slow.release()

    retaken: Final = await take_spend_claim(redis, _QUEUE, 100)
    assert retaken is not None and retaken.entries == current.entries


@pytest.mark.asyncio
async def test_entries_past_the_limit_stay_queued_in_order(redis: ClaimRedis) -> None:
    redis.lists[_QUEUE] = [str(i) for i in range(12)]

    claim: Final = await take_spend_claim(redis, _QUEUE, 11)

    assert claim is not None and claim.entries == tuple(str(i) for i in range(11))
    assert redis.lists[_QUEUE] == ["11"]


@pytest.mark.asyncio
@pytest.mark.parametrize("namespace", [None, "prod", "{prod}"])
async def test_the_claim_lives_on_the_same_redis_cluster_node_as_its_queue(namespace: str | None) -> None:
    redis: Final = ClaimRedis(namespace=namespace)
    queue: Final = redis.check_and_fix_namespace(key=_QUEUE)
    redis.lists[queue] = ["entry"]

    await take_spend_claim(redis, _QUEUE, 1)

    (claim,) = redis.hashes
    assert key_slot(claim.encode()) == key_slot(queue.encode())
