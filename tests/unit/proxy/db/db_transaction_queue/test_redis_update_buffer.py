import json
import logging
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from functools import reduce
from itertools import chain
from types import ModuleType
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from litellm._logging import verbose_proxy_logger
from litellm.constants import (
    REDIS_DAILY_TAG_SPEND_UPDATE_BUFFER_KEY,
    REDIS_DAILY_TEAM_SPEND_UPDATE_BUFFER_KEY,
    REDIS_SPEND_LOGS_BUFFER_KEY,
    REDIS_UPDATE_BUFFER_KEY,
)
from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.proxy._types import (
    DailyTagSpendTransaction,
    DailyTeamSpendTransaction,
    Litellm_EntityType,
    SpendUpdateQueueItem,
)
from litellm.proxy.db.daily_spend_bulk_upsert import DAILY_SPEND_TABLES, conflict_key, merge_by_conflict_key
from litellm.proxy.db.db_transaction_queue.daily_spend_update_queue import DailySpendUpdateQueue
from litellm.proxy.db.db_transaction_queue.redis_update_buffer import RedisUpdateBuffer
from litellm.proxy.db.db_transaction_queue.spend_update_queue import SpendUpdateQueue
from litellm.proxy.db.db_transaction_queue.tool_discovery_queue import ToolDiscoveryQueue
from litellm.proxy.db.db_transaction_queue.window_spend_update_queue import (
    WindowSpendUpdateQueue,
    build_window_spend_transaction,
)
from litellm.proxy.proxy_server import ProxyStartupEvent
from litellm.redis.stores.transaction_buffer import TransactionBufferStore
from litellm.rust_bridge._rust import RedisStoreError
from litellm.types.services import ServiceTypes
from tests.unit.redis.stores.transaction_buffer_double import MemoryTransactionBuffer


def _daily_tag_spend_update_transactions() -> dict[str, DailyTagSpendTransaction]:
    return {
        "research_2025-01-15_api-key-123_gpt-4o_openai_/chat/completions": DailyTagSpendTransaction(
            tag="research",
            request_id="request-123",
            date="2025-01-15",
            api_key="api-key-123",
            model="gpt-4o",
            model_group=None,
            mcp_namespaced_tool_name=None,
            custom_llm_provider="openai",
            endpoint="/chat/completions",
            prompt_tokens=12,
            completion_tokens=7,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
            compression_saved_tokens=0,
            compression_savings_spend=0.0,
            prompt_caching_savings_spend=0.0,
            gateway_injected_caching_savings_spend=0.0,
            spend=0.0042,
            api_requests=1,
            successful_requests=1,
            failed_requests=0,
        )
    }


@pytest.mark.asyncio
async def test_daily_tag_spend_restored_to_in_memory_queue_on_rpush_failure(
    redis_update_buffer: RedisUpdateBuffer, mock_buffer: AsyncMock
):
    mock_buffer.push_trimmed = AsyncMock(side_effect=RedisStoreError("transport", "redis went away"))
    queue: Final = DailySpendUpdateQueue()
    original_transactions: Final = _daily_tag_spend_update_transactions()
    await queue.add_update(original_transactions)

    await redis_update_buffer.store_in_memory_daily_tag_spend_updates_in_redis(queue)

    assert await queue.flush_and_get_aggregated_daily_spend_update_transactions() == original_transactions


@pytest.mark.asyncio
async def test_daily_tag_spend_restored_after_rpush_failure_is_pushed_once_on_next_tick(
    redis_update_buffer: RedisUpdateBuffer, mock_buffer: AsyncMock
):
    mock_buffer.push_trimmed = AsyncMock(side_effect=RedisStoreError("transport", "redis went away"))
    queue: Final = DailySpendUpdateQueue()
    original_transactions: Final = _daily_tag_spend_update_transactions()
    await queue.add_update(original_transactions)

    await redis_update_buffer.store_in_memory_daily_tag_spend_updates_in_redis(queue)
    mock_buffer.push_trimmed = AsyncMock(return_value=1)

    await redis_update_buffer.store_in_memory_daily_tag_spend_updates_in_redis(queue)

    mock_buffer.push_trimmed.assert_called_once()
    redis_key, values = mock_buffer.push_trimmed.call_args.args
    assert redis_key == REDIS_DAILY_TAG_SPEND_UPDATE_BUFFER_KEY
    assert json.loads(values[0]) == json.loads(safe_dumps(original_transactions))
    assert await queue.flush_and_get_aggregated_daily_spend_update_transactions() == {}


def _one_tagged_request(user_id: str) -> dict[str, DailyTagSpendTransaction]:
    (row,) = _daily_tag_spend_update_transactions().values()
    return {json.dumps(conflict_key(DAILY_SPEND_TABLES["tag"], row)): {**row, "user_id": user_id}}


def _added_up_by_an_older_release(
    batches: list[dict[str, dict[str, object]]],
) -> Mapping[str, Mapping[str, object]]:
    return reduce(
        lambda merged, entry: {
            **merged,
            entry[0]: {**merged[entry[0]], "api_requests": merged[entry[0]]["api_requests"] + entry[1]["api_requests"]}
            if entry[0] in merged
            else entry[1],
        },
        chain.from_iterable(batch.items() for batch in batches),
        {},
    )


async def _stored_tag_rows(buffer: RedisUpdateBuffer) -> list[tuple[object, object]]:
    drained: Final = await buffer.get_all_daily_tag_spend_update_transactions_from_redis_buffer()
    assert drained is not None
    return [
        (row["user_id"], row["api_requests"])
        for _, row in merge_by_conflict_key(DAILY_SPEND_TABLES["tag"], tuple(drained.values()))
    ]


@pytest.mark.parametrize(("users", "stored"), [(("alice", "bob"), ("", 2)), (("alice", "alice"), ("alice", 2))])
@pytest.mark.asyncio
async def test_tag_usage_an_older_release_drained_and_put_back_is_not_moved_to_another_user(
    users: tuple[str, ...], stored: tuple[str, int]
):
    redis: Final = MemoryTransactionBuffer()
    buffer: Final = RedisUpdateBuffer(buffer=TransactionBufferStore(redis))
    for user in users:
        queue = DailySpendUpdateQueue()
        await queue.add_update(_one_tagged_request(user))
        await buffer.store_in_memory_daily_tag_spend_updates_in_redis(queue)

    drained_by_the_older_release: Final = [
        json.loads(batch) for batch in await redis.pop(REDIS_DAILY_TAG_SPEND_UPDATE_BUFFER_KEY, 10)
    ]
    await redis.push(
        REDIS_DAILY_TAG_SPEND_UPDATE_BUFFER_KEY,
        [json.dumps(_added_up_by_an_older_release(drained_by_the_older_release))],
    )

    assert await _stored_tag_rows(buffer) == [stored]


@pytest.mark.asyncio
async def test_tag_usage_put_back_while_redis_was_down_is_added_to_what_came_after():
    redis: Final = MemoryTransactionBuffer()
    buffer: Final = RedisUpdateBuffer(buffer=TransactionBufferStore(redis))
    queue: Final = DailySpendUpdateQueue()
    await queue.add_update(_one_tagged_request("alice"))
    redis.down = True
    await buffer.store_in_memory_daily_tag_spend_updates_in_redis(queue)

    redis.down = False
    await queue.add_update(_one_tagged_request("alice"))
    await buffer.store_in_memory_daily_tag_spend_updates_in_redis(queue)

    assert await _stored_tag_rows(buffer) == [("alice", 2)]


def _one_team_request(user_id: str) -> dict[str, DailyTeamSpendTransaction]:
    (row,) = _daily_tag_spend_update_transactions().values()
    usage: Final = {column: value for column, value in row.items() if column not in ("tag", "request_id")}
    return {"one-team-row": {**usage, "team_id": "team-a", "user_id": user_id}}


async def _store_team_requests(buffer: RedisUpdateBuffer, queue: DailySpendUpdateQueue) -> None:
    await buffer.store_in_memory_spend_updates_in_redis(
        spend_update_queue=SpendUpdateQueue(),
        daily_spend_update_queue=DailySpendUpdateQueue(),
        daily_team_spend_update_queue=queue,
        daily_org_spend_update_queue=DailySpendUpdateQueue(),
        daily_end_user_spend_update_queue=DailySpendUpdateQueue(),
        daily_agent_spend_update_queue=DailySpendUpdateQueue(),
        daily_customer_member_spend_update_queue=DailySpendUpdateQueue(),
    )


async def _stored_team_rows(buffer: RedisUpdateBuffer) -> list[tuple[object, object]]:
    drained: Final = (await buffer.get_all_transactions_from_redis_buffer_pipeline())[2]
    assert drained is not None
    return [
        (row["user_id"], row["api_requests"])
        for _, row in merge_by_conflict_key(DAILY_SPEND_TABLES["team"], tuple(drained.values()))
    ]


@pytest.mark.parametrize(("users", "stored"), [(("alice", "bob"), ("", 2)), (("alice", "alice"), ("alice", 2))])
@pytest.mark.asyncio
async def test_team_usage_an_older_release_drained_and_put_back_is_not_moved_to_another_user(
    users: tuple[str, ...], stored: tuple[str, int]
):
    redis: Final = MemoryTransactionBuffer()
    buffer: Final = RedisUpdateBuffer(buffer=TransactionBufferStore(redis))
    for user in users:
        queue = DailySpendUpdateQueue()
        await queue.add_update(_one_team_request(user))
        await _store_team_requests(buffer, queue)

    drained_by_the_older_release: Final = [
        json.loads(batch) for batch in await redis.pop(REDIS_DAILY_TEAM_SPEND_UPDATE_BUFFER_KEY, 10)
    ]
    await redis.push(
        REDIS_DAILY_TEAM_SPEND_UPDATE_BUFFER_KEY,
        [json.dumps(_added_up_by_an_older_release(drained_by_the_older_release))],
    )

    assert await _stored_team_rows(buffer) == [stored]


@pytest.mark.asyncio
async def test_team_usage_put_back_while_redis_was_down_is_added_to_what_came_after():
    redis: Final = MemoryTransactionBuffer()
    buffer: Final = RedisUpdateBuffer(buffer=TransactionBufferStore(redis))
    queue: Final = DailySpendUpdateQueue()
    await queue.add_update(_one_team_request("alice"))
    redis.down = True
    await _store_team_requests(buffer, queue)

    redis.down = False
    await queue.add_update(_one_team_request("alice"))
    await _store_team_requests(buffer, queue)

    assert await _stored_team_rows(buffer) == [("alice", 2)]


async def _spend_queue_with_one_update() -> SpendUpdateQueue:
    queue: Final = SpendUpdateQueue()
    await queue.add_update(
        SpendUpdateQueueItem(entity_type=Litellm_EntityType.KEY, entity_id="hashed-key", response_cost=0.25)
    )
    return queue


async def _daily_queue_with_one_update() -> DailySpendUpdateQueue:
    queue: Final = DailySpendUpdateQueue()
    await queue.add_update(_daily_tag_spend_update_transactions())
    return queue


async def _window_queue_with_one_update() -> WindowSpendUpdateQueue:
    queue: Final = WindowSpendUpdateQueue()
    await queue.add_update(
        build_window_spend_transaction(
            entity_type="key",
            entity_id="hashed-key",
            window_duration="30d",
            window_start=datetime(2026, 8, 1, tzinfo=timezone.utc),
            spend=0.25,
        )
    )
    return queue


@pytest.mark.asyncio
async def test_draining_the_buffer_leaves_no_redis_key_behind_for_any_queue_a_flush_wrote():
    redis: Final = MemoryTransactionBuffer()
    buffer: Final = RedisUpdateBuffer(buffer=TransactionBufferStore(redis))
    await buffer.store_in_memory_spend_updates_in_redis(
        spend_update_queue=await _spend_queue_with_one_update(),
        daily_spend_update_queue=await _daily_queue_with_one_update(),
        daily_team_spend_update_queue=await _daily_queue_with_one_update(),
        daily_org_spend_update_queue=await _daily_queue_with_one_update(),
        daily_end_user_spend_update_queue=await _daily_queue_with_one_update(),
        daily_agent_spend_update_queue=await _daily_queue_with_one_update(),
        daily_customer_member_spend_update_queue=await _daily_queue_with_one_update(),
        window_spend_update_queue=await _window_queue_with_one_update(),
    )
    buffered: Final = [queue for queue, values in redis.lists.items() if values]
    assert len(buffered) == 8, buffered

    await buffer.get_all_transactions_from_redis_buffer_pipeline()

    left_behind: Final = [queue for queue, values in redis.lists.items() if values]
    assert left_behind == [], f"buffer keys never drained, Redis grows by one list per flush: {left_behind}"


async def _daily_queue_holding(transaction_key: str) -> DailySpendUpdateQueue:
    queue: Final = DailySpendUpdateQueue()
    (transaction,) = _daily_tag_spend_update_transactions().values()
    await queue.add_update({transaction_key: transaction})
    return queue


@pytest.mark.asyncio
async def test_the_pipeline_drain_gives_every_daily_queue_back_what_that_queue_flushed():
    buffer: Final = RedisUpdateBuffer(buffer=TransactionBufferStore(MemoryTransactionBuffer()))
    await buffer.store_in_memory_spend_updates_in_redis(
        spend_update_queue=await _spend_queue_with_one_update(),
        daily_spend_update_queue=await _daily_queue_holding("user"),
        daily_team_spend_update_queue=await _daily_queue_holding("team"),
        daily_org_spend_update_queue=await _daily_queue_holding("org"),
        daily_end_user_spend_update_queue=await _daily_queue_holding("end_user"),
        daily_agent_spend_update_queue=await _daily_queue_holding("agent"),
        daily_customer_member_spend_update_queue=await _daily_queue_holding("customer_member"),
        window_spend_update_queue=await _window_queue_with_one_update(),
    )

    (
        _,
        user,
        team,
        org,
        end_user,
        agent,
        _,
        customer_member,
    ) = await buffer.get_all_transactions_from_redis_buffer_pipeline()

    drained: Final = (user, team, org, end_user, agent, customer_member)
    assert [tuple(transactions or ()) for transactions in drained] == [
        ("user",),
        ("team",),
        ("org",),
        ("end_user",),
        ("agent",),
        ("customer_member",),
    ]


@pytest.fixture
def mock_buffer() -> AsyncMock:
    return AsyncMock()


@pytest.fixture
def redis_update_buffer(mock_buffer: AsyncMock) -> RedisUpdateBuffer:
    return RedisUpdateBuffer(buffer=mock_buffer)


@pytest.mark.asyncio
async def test_store_in_memory_spend_updates_uses_pipeline(redis_update_buffer, mock_buffer):
    """
    Verify store_in_memory_spend_updates_in_redis calls async_rpush_pipeline once
    with the correct operations and skips empty queues.
    """
    mock_buffer.push_all = AsyncMock(return_value=[3, 5, 2])

    # Create mock queues - only 3 of 6 have data
    spend_update_queue = AsyncMock()
    spend_update_queue.flush_and_get_aggregated_db_spend_update_transactions = AsyncMock(
        return_value={"key_list_transactions": {"key1": 1.0}}
    )

    daily_spend_queue = AsyncMock()
    daily_spend_queue.flush_and_get_aggregated_daily_spend_update_transactions = AsyncMock(
        return_value={"user_key1": {"spend": 1.0}}
    )

    daily_team_queue = AsyncMock()
    daily_team_queue.flush_and_get_aggregated_daily_spend_update_transactions = AsyncMock(
        return_value={"team_key1": {"spend": 2.0}}
    )

    # Empty queues
    daily_org_queue = AsyncMock()
    daily_org_queue.flush_and_get_aggregated_daily_spend_update_transactions = AsyncMock(return_value={})

    daily_end_user_queue = AsyncMock()
    daily_end_user_queue.flush_and_get_aggregated_daily_spend_update_transactions = AsyncMock(return_value=None)

    daily_agent_queue = AsyncMock()
    daily_agent_queue.flush_and_get_aggregated_daily_spend_update_transactions = AsyncMock(return_value={})

    await redis_update_buffer.store_in_memory_spend_updates_in_redis(
        spend_update_queue=spend_update_queue,
        daily_spend_update_queue=daily_spend_queue,
        daily_team_spend_update_queue=daily_team_queue,
        daily_org_spend_update_queue=daily_org_queue,
        daily_end_user_spend_update_queue=daily_end_user_queue,
        daily_agent_spend_update_queue=daily_agent_queue,
        daily_customer_member_spend_update_queue=DailySpendUpdateQueue(),
    )

    # Should be called exactly once (pipeline)
    mock_buffer.push_all.assert_called_once()

    # Verify only 3 operations were included (empty ones skipped)
    call_args = mock_buffer.push_all.call_args
    rpush_list = call_args.args[0]
    assert len(rpush_list) == 3


@pytest.mark.asyncio
async def test_store_in_memory_spend_updates_restores_on_rpush_failure(redis_update_buffer, mock_buffer):
    """
    If async_rpush_pipeline raises, the already-drained transactions must be
    put back into the in-memory queues so the next scheduler tick retries.
    Without this, any transient Redis hiccup silently loses spend data.
    """
    from litellm.proxy._types import Litellm_EntityType
    from litellm.proxy.db.db_transaction_queue.daily_spend_update_queue import (
        DailySpendUpdateQueue,
    )
    from litellm.proxy.db.db_transaction_queue.spend_update_queue import (
        SpendUpdateQueue,
    )

    mock_buffer.push_all = AsyncMock(side_effect=RedisStoreError("transport", "redis went away"))

    spend_queue = SpendUpdateQueue()
    daily_user_queue = DailySpendUpdateQueue()
    daily_team_queue = DailySpendUpdateQueue()
    daily_org_queue = DailySpendUpdateQueue()
    daily_end_user_queue = DailySpendUpdateQueue()
    daily_agent_queue = DailySpendUpdateQueue()

    # Seed real queues with data so flush_and_get_aggregated returns it
    await spend_queue.add_update(
        {
            "entity_type": Litellm_EntityType.KEY,
            "entity_id": "key-abc",
            "response_cost": 1.5,
        }
    )
    await spend_queue.add_update(
        {
            "entity_type": Litellm_EntityType.TEAM,
            "entity_id": "team-xyz",
            "response_cost": 2.5,
        }
    )
    await daily_user_queue.add_update(
        {
            "user1_day_model": {
                "spend": 1.0,
                "prompt_tokens": 10,
                "completion_tokens": 20,
            }
        }
    )

    await redis_update_buffer.store_in_memory_spend_updates_in_redis(
        spend_update_queue=spend_queue,
        daily_spend_update_queue=daily_user_queue,
        daily_team_spend_update_queue=daily_team_queue,
        daily_org_spend_update_queue=daily_org_queue,
        daily_end_user_spend_update_queue=daily_end_user_queue,
        daily_agent_spend_update_queue=daily_agent_queue,
        daily_customer_member_spend_update_queue=DailySpendUpdateQueue(),
    )

    # After restore, the main spend queue should hold one item per
    # (entity_type, entity_id) pair with the aggregated cost
    restored_spend = await spend_queue.flush_and_get_aggregated_db_spend_update_transactions()
    assert restored_spend["key_list_transactions"] == {"key-abc": 1.5}
    assert restored_spend["team_list_transactions"] == {"team-xyz": 2.5}

    # Daily user queue should hold the same aggregated dict
    restored_daily = await daily_user_queue.flush_and_get_aggregated_daily_spend_update_transactions()
    assert restored_daily == {
        "user1_day_model": {
            "spend": 1.0,
            "prompt_tokens": 10,
            "completion_tokens": 20,
        }
    }


@pytest.mark.asyncio
async def test_store_in_memory_spend_updates_all_empty_returns_early(redis_update_buffer, mock_buffer):
    """
    When all queues are empty, pipeline should never be called.
    """
    mock_buffer.push_all = AsyncMock()

    # All queues return empty
    empty_queue = AsyncMock()
    empty_queue.flush_and_get_aggregated_db_spend_update_transactions = AsyncMock(return_value={})
    empty_daily_queue = AsyncMock()
    empty_daily_queue.flush_and_get_aggregated_daily_spend_update_transactions = AsyncMock(return_value={})

    await redis_update_buffer.store_in_memory_spend_updates_in_redis(
        spend_update_queue=empty_queue,
        daily_spend_update_queue=empty_daily_queue,
        daily_team_spend_update_queue=empty_daily_queue,
        daily_org_spend_update_queue=empty_daily_queue,
        daily_end_user_spend_update_queue=empty_daily_queue,
        daily_agent_spend_update_queue=empty_daily_queue,
        daily_customer_member_spend_update_queue=DailySpendUpdateQueue(),
    )

    mock_buffer.push_all.assert_not_called()


@pytest.mark.asyncio
async def test_get_all_transactions_from_redis_buffer_pipeline(redis_update_buffer, mock_buffer):
    """
    Verify get_all_transactions_from_redis_buffer_pipeline correctly parses
    and aggregates results from async_lpop_pipeline.
    """
    # Simulate pipeline results: slot 0 = spend updates, slots 1-5 = daily categories,
    # slot 6 = budget window spend
    db_spend_json = json.dumps(
        {
            "key_list_transactions": {"key1": 1.0, "key2": 2.0},
            "user_list_transactions": {"user1": 0.5},
            "end_user_list_transactions": {},
            "team_list_transactions": {},
            "team_member_list_transactions": {},
            "org_list_transactions": {},
            "tag_list_transactions": {},
        }
    )
    daily_user_json = json.dumps({"user_key1": {"spend": 1.0, "api_requests": 1}})
    daily_team_json = json.dumps({"team_key1": {"spend": 2.0, "api_requests": 2}})
    window_spend_json = json.dumps(
        [
            {
                "entity_type": "key",
                "entity_id": "hashed-token",
                "window_duration": "30d",
                "window_start": "2026-08-01T00:00:00.000000",
                "spend": 3.0,
                "started_at": None,
            }
        ]
    )

    mock_buffer.pop_all = AsyncMock(
        return_value=[
            [db_spend_json],  # slot 0: db spend updates
            [daily_user_json],  # slot 1: daily user
            [daily_team_json],  # slot 2: daily team
            [],  # slot 3: daily org (empty)
            [],  # slot 4: daily end-user (empty)
            [],  # slot 5: daily agent (empty)
            [window_spend_json, window_spend_json],  # slot 6: budget window spend
            [],  # slot 7: daily customer member (empty)
        ]
    )

    result = await redis_update_buffer.get_all_transactions_from_redis_buffer_pipeline()

    assert len(result) == 8
    (
        db_spend,
        daily_user,
        daily_team,
        daily_org,
        daily_end_user,
        daily_agent,
        window_spend,
        customer_spend,
    ) = result

    # Budget window spend from two pods is summed per window, not overwritten.
    assert window_spend is not None
    assert len(window_spend) == 1
    assert window_spend[0]["spend"] == 6.0
    assert window_spend[0]["entity_id"] == "hashed-token"

    # Verify db spend was parsed correctly
    assert db_spend is not None
    assert db_spend["key_list_transactions"]["key1"] == 1.0
    assert db_spend["key_list_transactions"]["key2"] == 2.0
    assert db_spend["user_list_transactions"]["user1"] == 0.5

    # Verify daily user was parsed
    assert daily_user is not None
    assert daily_user["user_key1"]["spend"] == 1.0

    # Verify daily team was parsed
    assert daily_team is not None
    assert daily_team["team_key1"]["spend"] == 2.0

    # Verify empty slots
    assert daily_org is None
    assert daily_end_user is None
    assert daily_agent is None

    # Verify pipeline was called once with correct keys
    mock_buffer.pop_all.assert_called_once()
    from litellm.constants import REDIS_WINDOW_SPEND_UPDATE_BUFFER_KEY

    popped_keys = [queue for queue, _count in mock_buffer.pop_all.call_args.args[0]]
    assert popped_keys[6] == REDIS_WINDOW_SPEND_UPDATE_BUFFER_KEY


@pytest.mark.asyncio
async def test_org_member_spend_is_summed_across_pods_and_restored_on_rpush_failure(
    redis_update_buffer: RedisUpdateBuffer, mock_buffer: AsyncMock
):
    from litellm.proxy._types import Litellm_EntityType
    from litellm.proxy.db.db_transaction_queue.daily_spend_update_queue import (
        DailySpendUpdateQueue,
    )
    from litellm.proxy.db.db_transaction_queue.spend_update_queue import (
        SpendUpdateQueue,
    )

    member_key: Final = "organization_id::org-1::user_id::user-1"
    pod_json: Final = json.dumps({"org_member_list_transactions": {member_key: 0.25}})
    mock_buffer.pop_all = AsyncMock(return_value=[[pod_json, pod_json], [], [], [], [], [], [], []])

    (db_spend, *_rest) = await redis_update_buffer.get_all_transactions_from_redis_buffer_pipeline()

    assert db_spend is not None
    assert db_spend["org_member_list_transactions"] == {member_key: 0.5}

    mock_buffer.push_all = AsyncMock(side_effect=RedisStoreError("transport", "redis went away"))
    spend_queue: Final = SpendUpdateQueue()
    await spend_queue.add_update(
        {
            "entity_type": Litellm_EntityType.ORGANIZATION_MEMBER,
            "entity_id": member_key,
            "response_cost": 1.5,
        }
    )
    await redis_update_buffer.store_in_memory_spend_updates_in_redis(
        spend_update_queue=spend_queue,
        daily_spend_update_queue=DailySpendUpdateQueue(),
        daily_team_spend_update_queue=DailySpendUpdateQueue(),
        daily_org_spend_update_queue=DailySpendUpdateQueue(),
        daily_end_user_spend_update_queue=DailySpendUpdateQueue(),
        daily_agent_spend_update_queue=DailySpendUpdateQueue(),
        daily_customer_member_spend_update_queue=DailySpendUpdateQueue(),
    )

    restored_spend: Final = await spend_queue.flush_and_get_aggregated_db_spend_update_transactions()
    assert restored_spend["org_member_list_transactions"] == {member_key: 1.5}


@pytest.mark.asyncio
async def test_a_single_parked_batch_with_a_nan_spend_drains_as_zero(
    redis_update_buffer: RedisUpdateBuffer, mock_buffer: AsyncMock
):
    mock_buffer.pop = AsyncMock(
        return_value=[json.dumps({"key_list_transactions": {"nan-key": float("nan"), "ok-key": 0.5}}, allow_nan=True)]
    )

    drained: Final = await redis_update_buffer.get_all_update_transactions_from_redis_buffer()

    assert drained is not None
    assert drained["key_list_transactions"] == {"nan-key": 0.0, "ok-key": 0.5}


PARKED_DAILY_KEY: Final = "user-1_2025-01-15_api-key-123_gpt-4o_openai_/chat/completions"


def _parked_daily_batch(spend: float) -> str:
    return json.dumps(
        {
            PARKED_DAILY_KEY: {
                "spend": spend,
                "prompt_tokens": 12,
                "completion_tokens": 7,
                "api_requests": 1,
                "successful_requests": 1,
                "failed_requests": 0,
            }
        },
        allow_nan=True,
    )


@pytest.mark.asyncio
async def test_a_nan_spend_parked_by_an_older_version_drains_from_the_pipeline_as_zero(
    redis_update_buffer: RedisUpdateBuffer, mock_buffer: AsyncMock
):
    entity_batch: Final = json.dumps({"key_list_transactions": {"hashed-key": float("nan")}}, allow_nan=True)
    window_batches: Final = tuple(
        json.dumps(
            [
                {
                    "entity_type": "key",
                    "entity_id": "hashed-key",
                    "window_duration": "30d",
                    "window_start": "2026-08-01T00:00:00.000000",
                    "spend": spend,
                    "started_at": None,
                }
            ],
            allow_nan=True,
        )
        for spend in (float("nan"), 3.0)
    )
    mock_buffer.pop_all = AsyncMock(
        return_value=[
            [entity_batch],
            [_parked_daily_batch(float("nan")), _parked_daily_batch(0.0042)],
            [],
            [],
            [],
            [],
            list(window_batches),
            [],
        ]
    )

    (
        db_spend,
        daily_user,
        *_rest,
        window_spend,
        customer_spend,
    ) = await redis_update_buffer.get_all_transactions_from_redis_buffer_pipeline()

    assert db_spend is not None
    assert db_spend["key_list_transactions"] == {"hashed-key": 0}
    assert daily_user is not None
    assert daily_user[PARKED_DAILY_KEY]["spend"] == 0.0042
    assert daily_user[PARKED_DAILY_KEY]["api_requests"] == 2
    assert window_spend is not None
    assert [transaction["spend"] for transaction in window_spend] == [3.0]


@pytest.mark.asyncio
async def test_a_nan_spend_parked_by_an_older_version_drains_from_a_daily_key_as_zero(
    redis_update_buffer: RedisUpdateBuffer, mock_buffer: AsyncMock, caplog: pytest.LogCaptureFixture
):
    mock_buffer.pop = AsyncMock(return_value=[_parked_daily_batch(float("inf")), _parked_daily_batch(0.0042)])

    with caplog.at_level(logging.WARNING, logger=verbose_proxy_logger.name):
        daily_tag: Final = await redis_update_buffer.get_all_daily_tag_spend_update_transactions_from_redis_buffer()

    assert daily_tag is not None
    assert daily_tag[PARKED_DAILY_KEY]["spend"] == 0.0042
    assert [record.getMessage() for record in caplog.records if "Infinity" in record.getMessage()] != []


@pytest.mark.asyncio
async def test_get_all_transactions_from_redis_buffer_pipeline_no_redis():
    buffer = RedisUpdateBuffer(buffer=None)
    result = await buffer.get_all_transactions_from_redis_buffer_pipeline()
    assert result == (None, None, None, None, None, None, None, None)


@pytest.mark.asyncio
async def test_restore_transactions_to_redis_pushes_only_provided(redis_update_buffer, mock_buffer):
    """
    restore_transactions_to_redis re-pushes only the transaction sets it was
    given, to their matching buffer keys, so uncommitted spend can be retried.
    """
    from litellm.constants import (
        REDIS_DAILY_SPEND_UPDATE_BUFFER_KEY,
        REDIS_UPDATE_BUFFER_KEY,
    )

    mock_buffer.push_all = AsyncMock(return_value=[1, 1])

    db_spend = {"key_list_transactions": {"key1": 1.0}}
    daily_user = {"user_key1": {"spend": 1.0}}

    await redis_update_buffer.restore_transactions_to_redis(
        db_spend_update_transactions=db_spend,
        daily_spend_update_transactions=daily_user,
    )

    mock_buffer.push_all.assert_called_once()
    rpush_list = mock_buffer.push_all.call_args.args[0]
    pushed_keys = {queue for queue, _values in rpush_list}
    assert pushed_keys == {
        REDIS_UPDATE_BUFFER_KEY,
        REDIS_DAILY_SPEND_UPDATE_BUFFER_KEY,
    }
    # Payloads round-trip through the same JSON encoding used on the store path
    payloads = {queue: json.loads(values[0]) for queue, values in rpush_list}
    assert payloads[REDIS_UPDATE_BUFFER_KEY] == db_spend
    assert payloads[REDIS_DAILY_SPEND_UPDATE_BUFFER_KEY] == daily_user


@pytest.mark.asyncio
@pytest.mark.parametrize("reset_at", [None, "2026-08-31T00:00:00+00:00"])
async def test_restored_window_spend_transactions_drain_back_unchanged(redis_update_buffer, mock_buffer, reset_at):
    """A window commit that fails after the destructive lpop must be re-pushed
    in the store path's encoding, so the next drain returns the same increments."""
    from litellm.constants import REDIS_WINDOW_SPEND_UPDATE_BUFFER_KEY
    from litellm.proxy.db.db_transaction_queue.window_spend_update_queue import (
        build_window_spend_transaction,
    )

    window_transactions = (
        build_window_spend_transaction(
            entity_type="key",
            entity_id="hashed-token",
            window_duration="30d",
            window_start=datetime(2026, 8, 1, tzinfo=timezone.utc),
            spend=3.0,
            started_at=datetime(2026, 8, 10, 12, 0, tzinfo=timezone.utc),
            reset_at=reset_at,
        ),
    )
    mock_buffer.push_all = AsyncMock(return_value=[1])

    await redis_update_buffer.restore_transactions_to_redis(window_spend_update_transactions=window_transactions)

    rpush_list = mock_buffer.push_all.call_args.args[0]
    assert [queue for queue, _values in rpush_list] == [REDIS_WINDOW_SPEND_UPDATE_BUFFER_KEY]
    assert json.loads(rpush_list[0][1][0]) == [{**window_transactions[0], "request_ids": []}]

    mock_buffer.pop_all = AsyncMock(return_value=[[], [], [], [], [], [], list(rpush_list[0][1]), []])
    drained = await redis_update_buffer.get_all_transactions_from_redis_buffer_pipeline()

    assert drained[6] == window_transactions


@pytest.mark.asyncio
async def test_restore_transactions_to_redis_noop_when_empty(redis_update_buffer, mock_buffer):
    """Nothing to restore -> no Redis call."""
    mock_buffer.push_all = AsyncMock()
    await redis_update_buffer.restore_transactions_to_redis()
    mock_buffer.push_all.assert_not_called()


@pytest.mark.asyncio
async def test_restore_transactions_to_redis_swallows_redis_error(redis_update_buffer, mock_buffer):
    """A Redis failure during restore must not propagate to the caller's finally block."""
    mock_buffer.push_all = AsyncMock(side_effect=RedisStoreError("transport", "redis down"))

    await redis_update_buffer.restore_transactions_to_redis(
        db_spend_update_transactions={"key_list_transactions": {"key1": 1.0}},
    )

    mock_buffer.push_all.assert_called_once()


def test_validate_redis_transaction_buffer_raises_without_redis():
    """
    When use_redis_transaction_buffer=true but no Redis cache is configured,
    the proxy should refuse to start with a clear error message.
    """
    with pytest.raises(ValueError, match="use_redis_transaction_buffer"):
        ProxyStartupEvent._validate_redis_transaction_buffer_config(
            general_settings={"use_redis_transaction_buffer": True},
            redis_usage_cache=None,
        )


def test_validate_redis_transaction_buffer_passes_with_redis():
    """
    When use_redis_transaction_buffer=true and Redis cache is configured,
    validation should pass without error.
    """
    # Should not raise
    ProxyStartupEvent._validate_redis_transaction_buffer_config(
        general_settings={"use_redis_transaction_buffer": True},
        redis_usage_cache=MagicMock(),
    )


def test_validate_redis_transaction_buffer_passes_when_disabled():
    """
    When use_redis_transaction_buffer is not set or false,
    validation should pass regardless of Redis configuration.
    """
    # Should not raise even without Redis
    ProxyStartupEvent._validate_redis_transaction_buffer_config(
        general_settings={},
        redis_usage_cache=None,
    )


def test_get_transaction_buffer_redis_cache_builds_from_env(monkeypatch):
    """
    When use_redis_transaction_buffer=true, a standalone RedisCache is built from
    REDIS_* environment variables so the buffer works without a Redis cache backend.
    """
    monkeypatch.setenv("REDIS_HOST", "localhost")
    monkeypatch.setenv("REDIS_PORT", "6379")

    with patch("litellm.proxy.proxy_server.RedisCache") as mock_redis_cache:
        result = ProxyStartupEvent._get_transaction_buffer_redis_cache(
            general_settings={"use_redis_transaction_buffer": True},
        )

    mock_redis_cache.assert_called_once()
    assert mock_redis_cache.call_args.kwargs["host"] == "localhost"
    assert result is mock_redis_cache.return_value


def test_get_transaction_buffer_redis_cache_none_when_disabled():
    """When use_redis_transaction_buffer is not enabled, no standalone cache is built."""
    result = ProxyStartupEvent._get_transaction_buffer_redis_cache(
        general_settings={},
    )
    assert result is None


def test_get_transaction_buffer_redis_cache_none_without_redis_env():
    """
    When use_redis_transaction_buffer=true but no REDIS_* env vars are set,
    no standalone cache is built (startup validation then raises the config error).
    """
    with patch("litellm._redis._redis_kwargs_from_environment", return_value={}):
        result = ProxyStartupEvent._get_transaction_buffer_redis_cache(
            general_settings={"use_redis_transaction_buffer": True},
        )
    assert result is None


def test_get_transaction_buffer_redis_cache_none_without_host_or_url():
    """
    A REDIS_* var that is not a connection target (e.g. REDIS_SOCKET_TIMEOUT) must not
    trigger a build. Without a host or url, get_redis_client raises, so return None and
    let startup validation surface the config error instead of crashing.
    """
    with patch(
        "litellm._redis._redis_kwargs_from_environment",
        return_value={"socket_timeout": 5.0},
    ):
        result = ProxyStartupEvent._get_transaction_buffer_redis_cache(
            general_settings={"use_redis_transaction_buffer": True},
        )
    assert result is None


def test_get_transaction_buffer_redis_cache_parses_string_flag(monkeypatch):
    """
    use_redis_transaction_buffer accepts a string value (e.g. from env/YAML); "true"
    is parsed to a bool before the standalone cache is built.
    """
    monkeypatch.setenv("REDIS_HOST", "localhost")

    with patch("litellm.proxy.proxy_server.RedisCache") as mock_redis_cache:
        result = ProxyStartupEvent._get_transaction_buffer_redis_cache(
            general_settings={"use_redis_transaction_buffer": "true"},
        )

    mock_redis_cache.assert_called_once()
    assert result is mock_redis_cache.return_value


@pytest.mark.asyncio
async def test_store_in_memory_spend_updates_pushes_budget_window_spend(redis_update_buffer, mock_buffer):
    """The budget window queue has to ride the same rpush as the daily queues,
    otherwise multi-pod deployments never persist per-window spend."""
    from datetime import datetime, timezone

    from litellm.constants import REDIS_WINDOW_SPEND_UPDATE_BUFFER_KEY
    from litellm.proxy.db.db_transaction_queue.window_spend_update_queue import (
        WindowSpendUpdateQueue,
        build_window_spend_transaction,
    )

    mock_buffer.push_all = AsyncMock(return_value=[1])

    empty_queue = AsyncMock()
    empty_queue.flush_and_get_aggregated_db_spend_update_transactions = AsyncMock(return_value={})
    empty_daily_queue = AsyncMock()
    empty_daily_queue.flush_and_get_aggregated_daily_spend_update_transactions = AsyncMock(return_value={})

    window_queue = WindowSpendUpdateQueue()
    await window_queue.add_update(
        build_window_spend_transaction(
            entity_type="key",
            entity_id="hashed-token",
            window_duration="30d",
            window_start=datetime(2026, 8, 1, tzinfo=timezone.utc),
            spend=1.25,
            started_at=datetime(2026, 8, 10, 12, 0, 0, tzinfo=timezone.utc),
        )
    )

    await redis_update_buffer.store_in_memory_spend_updates_in_redis(
        spend_update_queue=empty_queue,
        daily_spend_update_queue=empty_daily_queue,
        daily_team_spend_update_queue=empty_daily_queue,
        daily_org_spend_update_queue=empty_daily_queue,
        daily_end_user_spend_update_queue=empty_daily_queue,
        daily_agent_spend_update_queue=empty_daily_queue,
        window_spend_update_queue=window_queue,
        daily_customer_member_spend_update_queue=DailySpendUpdateQueue(),
    )

    rpush_list = mock_buffer.push_all.call_args.args[0]
    assert len(rpush_list) == 1
    assert rpush_list[0][0] == REDIS_WINDOW_SPEND_UPDATE_BUFFER_KEY
    pushed = json.loads(rpush_list[0][1][0])
    assert pushed == [
        {
            "entity_type": "key",
            "entity_id": "hashed-token",
            "window_duration": "30d",
            "window_start": "2026-08-01T00:00:00.000000",
            "spend": 1.25,
            "started_at": "2026-08-10T12:00:00.000000",
            "request_ids": [],
        }
    ]


@pytest.mark.asyncio
async def test_budget_window_payloads_keep_request_ids_for_older_workers(redis_update_buffer, mock_buffer):
    """A leader from before the field was dropped indexes request_ids while
    merging what it popped, and the pop is destructive, so a payload without
    the key would cost a rolling deploy those increments."""
    from datetime import datetime, timezone

    from litellm.proxy.db.db_transaction_queue.window_spend_update_queue import (
        WindowSpendUpdateQueue,
        build_window_spend_transaction,
    )

    mock_buffer.push_all = AsyncMock(return_value=[1])
    window_queue = WindowSpendUpdateQueue()
    await window_queue.add_update(
        build_window_spend_transaction(
            entity_type="key",
            entity_id="hashed-token",
            window_duration="30d",
            window_start=datetime(2026, 8, 1, tzinfo=timezone.utc),
            spend=1.25,
        )
    )

    await redis_update_buffer.restore_transactions_to_redis(
        window_spend_update_transactions=await window_queue.flush_and_get_aggregated_window_spend_transactions(),
    )

    rpush_list = mock_buffer.push_all.call_args.args[0]
    restored = json.loads(rpush_list[0][1][0])
    assert [payload["request_ids"] for payload in restored] == [[]]


@pytest.mark.asyncio
async def test_store_in_memory_spend_updates_restores_budget_window_spend_on_rpush_failure(
    redis_update_buffer, mock_buffer
):
    """The window queue is drained before the rpush, so a Redis hiccup would
    silently drop per-window spend without the restore."""
    from datetime import datetime, timezone

    from litellm.proxy.db.db_transaction_queue.window_spend_update_queue import (
        WindowSpendUpdateQueue,
        build_window_spend_transaction,
    )

    mock_buffer.push_all = AsyncMock(side_effect=RedisStoreError("transport", "redis went away"))

    empty_queue = AsyncMock()
    empty_queue.flush_and_get_aggregated_db_spend_update_transactions = AsyncMock(return_value={})
    empty_daily_queue = AsyncMock()
    empty_daily_queue.flush_and_get_aggregated_daily_spend_update_transactions = AsyncMock(return_value={})

    window_queue = WindowSpendUpdateQueue()
    await window_queue.add_update(
        build_window_spend_transaction(
            entity_type="team",
            entity_id="team-1",
            window_duration="7d",
            window_start=datetime(2026, 8, 1, tzinfo=timezone.utc),
            spend=4.0,
        )
    )

    await redis_update_buffer.store_in_memory_spend_updates_in_redis(
        spend_update_queue=empty_queue,
        daily_spend_update_queue=empty_daily_queue,
        daily_team_spend_update_queue=empty_daily_queue,
        daily_org_spend_update_queue=empty_daily_queue,
        daily_end_user_spend_update_queue=empty_daily_queue,
        daily_agent_spend_update_queue=empty_daily_queue,
        window_spend_update_queue=window_queue,
        daily_customer_member_spend_update_queue=DailySpendUpdateQueue(),
    )

    restored = await window_queue.flush_and_get_aggregated_window_spend_transactions()
    assert [payload["spend"] for payload in restored] == [4.0]
    assert [payload["entity_id"] for payload in restored] == ["team-1"]


@pytest.mark.asyncio
async def test_store_spend_logs_in_redis_drops_oldest_rows_past_the_cap():
    buffer = RedisUpdateBuffer(buffer=TransactionBufferStore(MemoryTransactionBuffer()))
    buffer.should_commit_spend_updates_to_redis = MagicMock(return_value=True)

    assert await buffer.store_spend_logs_in_redis([{"request_id": "old"}, {"request_id": "mid"}], max_rows=2) is True
    assert await buffer.store_spend_logs_in_redis([{"request_id": "new"}], max_rows=2) is True

    parked = await buffer.get_spend_logs_from_redis_buffer(limit=10)
    assert [row["request_id"] for row in parked] == ["mid", "new"]
    assert await buffer.get_spend_logs_from_redis_buffer(limit=10) == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("spend", [float("nan"), float("inf")])
async def test_a_non_finite_daily_spend_buffered_in_redis_drains_as_zero(spend: float):
    buffer: Final = RedisUpdateBuffer(buffer=TransactionBufferStore(MemoryTransactionBuffer()))
    queue: Final = DailySpendUpdateQueue()
    await queue.add_update(json.loads(_parked_daily_batch(spend)))
    await queue.add_update(json.loads(_parked_daily_batch(0.0042)))

    await buffer.store_in_memory_daily_tag_spend_updates_in_redis(queue)
    drained: Final = await buffer.get_all_daily_tag_spend_update_transactions_from_redis_buffer()

    assert drained is not None
    assert drained[PARKED_DAILY_KEY]["spend"] == 0.0
    assert drained[PARKED_DAILY_KEY]["api_requests"] == 2


@pytest.mark.asyncio
async def test_a_spend_log_row_parked_with_a_nan_spend_is_read_back_with_zero_spend():
    buffer: Final = RedisUpdateBuffer(buffer=TransactionBufferStore(MemoryTransactionBuffer()))
    buffer.should_commit_spend_updates_to_redis = MagicMock(return_value=True)

    assert await buffer.store_spend_logs_in_redis([{"request_id": "nan-row", "spend": float("nan")}]) is True

    assert await buffer.get_spend_logs_from_redis_buffer(limit=10) == ({"request_id": "nan-row", "spend": 0.0},)


@pytest.mark.asyncio
async def test_store_spend_logs_in_redis_reports_failure_without_redis():
    buffer = RedisUpdateBuffer(buffer=None)

    assert await buffer.store_spend_logs_in_redis([{"request_id": "a"}]) is False
    assert await buffer.get_spend_logs_from_redis_buffer(limit=10) == ()


@pytest.mark.asyncio
async def test_store_spend_logs_in_redis_is_off_unless_transaction_buffering_is_enabled():
    redis = MemoryTransactionBuffer()
    buffer = RedisUpdateBuffer(buffer=TransactionBufferStore(redis))
    buffer.should_commit_spend_updates_to_redis = MagicMock(return_value=False)

    assert await buffer.store_spend_logs_in_redis([{"request_id": "a"}]) is False
    assert redis.lists == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["transport", "timeout", "breaker_open", "rejected"])
async def test_tool_discoveries_go_back_on_the_queue_when_the_redis_push_fails(kind: str):
    buffer = AsyncMock()
    buffer.push_all = AsyncMock(side_effect=RedisStoreError(kind, "redis down"))
    queue = ToolDiscoveryQueue()
    queue.add_update({"tool_name": "get_weather", "origin": "user_defined"})
    queue.add_update({"tool_name": "get_weather", "origin": "user_defined"})

    await RedisUpdateBuffer(buffer=buffer).store_tool_discoveries_in_redis(queue)

    assert queue.flush() == [{"tool_name": "get_weather", "origin": "user_defined", "call_count": 2}]


@pytest.mark.asyncio
async def test_buffer_without_redis_installed_skips_redis_work_when_no_cache_is_configured(
    import_without_redis_installed: Callable[[str], ModuleType],
):
    module: Final = import_without_redis_installed("litellm.proxy.db.db_transaction_queue.redis_update_buffer")
    buffer: Final[RedisUpdateBuffer] = module.RedisUpdateBuffer(buffer=None)
    queue: Final = ToolDiscoveryQueue()
    queue.add_update({"tool_name": "get_weather", "origin": "user_defined"})

    await buffer.restore_transactions_to_redis(db_spend_update_transactions={"key_list_transactions": {"key1": 1.0}})
    await buffer.store_tool_discoveries_in_redis(queue)

    assert queue.flush() == [{"tool_name": "get_weather", "origin": "user_defined", "call_count": 1}]


@pytest.mark.asyncio
async def test_daily_tag_spend_drain_clears_queue_size_gauge(monkeypatch):
    import asyncio

    from litellm.proxy.db.db_transaction_queue import redis_update_buffer as rub

    emitted: list[tuple[ServiceTypes, int]] = []

    async def fake_hook(service, duration, call_type, event_metadata=None, **kwargs):
        if event_metadata and "gauge_value" in event_metadata:
            emitted.append((service, event_metadata["gauge_value"]))

    monkeypatch.setattr(rub.service_logger_obj, "async_service_success_hook", fake_hook)

    redis_cache = MagicMock()
    redis_cache.pop = AsyncMock(side_effect=[[_parked_daily_batch(0.0042)], []])
    buffer = RedisUpdateBuffer(buffer=redis_cache)

    drained = await buffer.get_all_daily_tag_spend_update_transactions_from_redis_buffer()
    empty = await buffer.get_all_daily_tag_spend_update_transactions_from_redis_buffer()
    await asyncio.sleep(0)

    assert drained is not None
    assert empty is None
    assert emitted == [
        (ServiceTypes.REDIS_DAILY_TAG_SPEND_UPDATE_QUEUE, 0),
        (ServiceTypes.REDIS_DAILY_TAG_SPEND_UPDATE_QUEUE, 0),
    ]


@pytest.mark.asyncio
async def test_spend_logs_gauge_refreshes_to_zero_on_non_draining_worker(monkeypatch):
    from litellm.proxy.db.db_transaction_queue import redis_update_buffer as rub

    emitted: list[tuple[ServiceTypes, int]] = []

    async def fake_hook(service, duration, call_type, event_metadata=None, **kwargs):
        if event_metadata and "gauge_value" in event_metadata:
            emitted.append((service, event_metadata["gauge_value"]))

    monkeypatch.setattr(rub.service_logger_obj, "async_service_success_hook", fake_hook)

    redis_cache = MagicMock()
    redis_cache.push_trimmed = AsyncMock(return_value=2)
    redis_cache.lengths = AsyncMock(return_value=(0,))
    buffer = RedisUpdateBuffer(buffer=redis_cache)
    monkeypatch.setattr(buffer, "should_commit_spend_updates_to_redis", lambda: True)

    assert await buffer.store_spend_logs_in_redis(rows=[{"request_id": "r1"}, {"request_id": "r2"}]) is True
    assert await buffer.store_spend_logs_in_redis(rows=[]) is False
    assert await buffer.store_spend_logs_in_redis(rows=[]) is False

    assert emitted == [
        (ServiceTypes.REDIS_SPEND_LOGS_QUEUE, 2),
        (ServiceTypes.REDIS_SPEND_LOGS_QUEUE, 0),
    ]
    redis_cache.lengths.assert_awaited_once_with((REDIS_SPEND_LOGS_BUFFER_KEY,))


@pytest.mark.asyncio
async def test_store_in_memory_spend_updates_caps_expires_warns_and_bounds_gauge(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    redis_update_buffer: RedisUpdateBuffer,
    mock_buffer: AsyncMock,
):
    from litellm.proxy.db.db_transaction_queue import redis_update_buffer as buf_mod

    monkeypatch.setattr(buf_mod, "REDIS_TRANSACTION_BUFFER_MAX_LEN", 2)
    monkeypatch.setattr(buf_mod, "REDIS_TRANSACTION_BUFFER_TTL_SECONDS", 3600)
    mock_buffer.push_all = AsyncMock(return_value=[4])
    emitted: list[tuple[ServiceTypes, int]] = []

    async def record_event(service: ServiceTypes, queue_size: int) -> None:
        emitted.append((service, queue_size))

    monkeypatch.setattr(redis_update_buffer, "_emit_new_item_added_to_redis_buffer_event", record_event)

    spend_queue: Final = await _spend_queue_with_one_update()
    with caplog.at_level("WARNING", logger="LiteLLM Proxy"):
        await redis_update_buffer.store_in_memory_spend_updates_in_redis(
            spend_update_queue=spend_queue,
            daily_spend_update_queue=DailySpendUpdateQueue(),
            daily_team_spend_update_queue=DailySpendUpdateQueue(),
            daily_org_spend_update_queue=DailySpendUpdateQueue(),
            daily_end_user_spend_update_queue=DailySpendUpdateQueue(),
            daily_agent_spend_update_queue=DailySpendUpdateQueue(),
            daily_customer_member_spend_update_queue=DailySpendUpdateQueue(),
        )

    call = mock_buffer.push_all.call_args
    assert len(call.args[0]) == 1
    assert call.kwargs == {"max_len": 2, "ttl": 3600}
    assert emitted == [(ServiceTypes.REDIS_SPEND_UPDATE_QUEUE, 2)]
    assert any(
        REDIS_UPDATE_BUFFER_KEY in record.message and "dropped 2 oldest" in record.message for record in caplog.records
    )


@pytest.mark.asyncio
async def test_spend_logs_and_daily_tag_pass_positive_ttl_and_emit_gauges(
    monkeypatch: pytest.MonkeyPatch,
):
    redis = MemoryTransactionBuffer()
    buffer = RedisUpdateBuffer(buffer=TransactionBufferStore(redis))
    buffer.should_commit_spend_updates_to_redis = MagicMock(return_value=True)
    emitted: list[tuple[ServiceTypes, int]] = []

    async def record_event(service: ServiceTypes, queue_size: int) -> None:
        emitted.append((service, queue_size))

    monkeypatch.setattr(buffer, "_emit_new_item_added_to_redis_buffer_event", record_event)

    assert await buffer.store_spend_logs_in_redis([{"request_id": "a"}, {"request_id": "b"}], max_rows=2) is True
    assert redis.ttls[REDIS_SPEND_LOGS_BUFFER_KEY] is not None
    assert redis.ttls[REDIS_SPEND_LOGS_BUFFER_KEY] > 0

    tag_queue = await _daily_queue_with_one_update()
    await buffer.store_in_memory_daily_tag_spend_updates_in_redis(tag_queue)
    assert redis.ttls[REDIS_DAILY_TAG_SPEND_UPDATE_BUFFER_KEY] is not None
    assert redis.ttls[REDIS_DAILY_TAG_SPEND_UPDATE_BUFFER_KEY] > 0
    assert emitted == [
        (ServiceTypes.REDIS_SPEND_LOGS_QUEUE, 2),
        (ServiceTypes.REDIS_DAILY_TAG_SPEND_UPDATE_QUEUE, 1),
    ]


_HELD_TAG_CREATED_AT: Final = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)


async def _queue_holding_tag_spend_billed_before_and_after_creation() -> SpendUpdateQueue:
    queue: Final = SpendUpdateQueue()
    for response_cost, billed_at in (
        (0.4, datetime(2026, 1, 1, 11, 59, tzinfo=timezone.utc)),
        (0.5, _HELD_TAG_CREATED_AT),
    ):
        await queue.add_update(
            SpendUpdateQueueItem(
                entity_type=Litellm_EntityType.TAG,
                entity_id="late-tag",
                response_cost=response_cost,
                billed_at=billed_at,
            )
        )
    await queue.flush_and_get_aggregated_db_spend_update_transactions(hold_timed_tag_spend=True)
    return queue


async def _late_tag_created_at(tag_names: object) -> dict[str, datetime]:
    return {"late-tag": _HELD_TAG_CREATED_AT}


@pytest.mark.asyncio
async def test_store_held_tag_spend_pushes_only_spend_billed_since_the_tag_was_created(
    redis_update_buffer, mock_buffer
) -> None:
    mock_buffer.push_all = AsyncMock(return_value=[1])
    queue: Final = await _queue_holding_tag_spend_billed_before_and_after_creation()

    await redis_update_buffer.store_held_tag_spend_in_redis(queue, _late_tag_created_at)

    ((redis_key, (pushed,)),) = mock_buffer.push_all.await_args.args[0]
    assert redis_key == REDIS_UPDATE_BUFFER_KEY
    assert json.loads(pushed)["tag_list_transactions"] == {"late-tag": 0.5}


@pytest.mark.asyncio
async def test_store_held_tag_spend_requeues_the_tag_spend_when_the_push_fails(
    redis_update_buffer, mock_buffer
) -> None:
    mock_buffer.push_all = AsyncMock(side_effect=RedisStoreError("transport", "redis went away"))
    queue: Final = await _queue_holding_tag_spend_billed_before_and_after_creation()

    await redis_update_buffer.store_held_tag_spend_in_redis(queue, _late_tag_created_at)

    requeued: Final = await queue.flush_and_get_aggregated_db_spend_update_transactions()
    assert requeued["tag_list_transactions"] == {"late-tag": 0.5}


@pytest.mark.asyncio
async def test_store_held_tag_spend_warns_about_dropped_entries_and_bounds_the_gauge(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    redis_update_buffer: RedisUpdateBuffer,
    mock_buffer: AsyncMock,
) -> None:
    from litellm.proxy.db.db_transaction_queue import redis_update_buffer as buf_mod

    monkeypatch.setattr(buf_mod, "REDIS_TRANSACTION_BUFFER_MAX_LEN", 2)
    mock_buffer.push_all = AsyncMock(return_value=[4])
    emitted: Final[list[tuple[ServiceTypes, int]]] = []

    async def record_event(service: ServiceTypes, queue_size: int) -> None:
        emitted.append((service, queue_size))

    monkeypatch.setattr(redis_update_buffer, "_emit_new_item_added_to_redis_buffer_event", record_event)
    queue: Final = await _queue_holding_tag_spend_billed_before_and_after_creation()

    with caplog.at_level("WARNING", logger="LiteLLM Proxy"):
        await redis_update_buffer.store_held_tag_spend_in_redis(queue, _late_tag_created_at)

    assert emitted == [(ServiceTypes.REDIS_SPEND_UPDATE_QUEUE, 2)]
    assert any(
        REDIS_UPDATE_BUFFER_KEY in record.message and "dropped 2 oldest" in record.message for record in caplog.records
    )

