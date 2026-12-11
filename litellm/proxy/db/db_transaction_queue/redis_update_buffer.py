"""
Handles buffering database `UPDATE` transactions in Redis before committing them to the database

This is to prevent deadlocks and improve reliability
"""

import asyncio
import json
from collections.abc import Mapping, Sequence
from datetime import datetime
from functools import partial, reduce
from itertools import chain
from typing import TYPE_CHECKING, Any, Final, Literal, TypeAlias, TypeVar, cast

from pydantic import TypeAdapter

from litellm._internal_context import with_service_target
from litellm._logging import verbose_proxy_logger
from litellm.caching import RedisCache
from litellm.constants import (
    MAX_REDIS_BUFFER_DEQUEUE_COUNT,
    REDIS_DAILY_AGENT_SPEND_UPDATE_BUFFER_KEY,
    REDIS_DAILY_CUSTOMER_MEMBER_SPEND_UPDATE_BUFFER_KEY,
    REDIS_DAILY_END_USER_SPEND_UPDATE_BUFFER_KEY,
    REDIS_DAILY_ORG_SPEND_UPDATE_BUFFER_KEY,
    REDIS_DAILY_SPEND_UPDATE_BUFFER_KEY,
    REDIS_DAILY_TAG_SPEND_UPDATE_BUFFER_KEY,
    REDIS_DAILY_TEAM_SPEND_UPDATE_BUFFER_KEY,
    REDIS_SPEND_LOGS_BUFFER_KEY,
    REDIS_SPEND_LOGS_BUFFER_MAX_ROWS,
    REDIS_TOOL_DISCOVERY_BUFFER_KEY,
    REDIS_TRANSACTION_BUFFER_MAX_LEN,
    REDIS_TRANSACTION_BUFFER_TTL_SECONDS,
    REDIS_UPDATE_BUFFER_KEY,
    REDIS_WINDOW_SPEND_UPDATE_BUFFER_KEY,
)
from litellm.integrations.otel.runtime import background_job_span
from litellm.litellm_core_utils.core_helpers import as_object_list, iter_items
from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.proxy._types import (
    BaseDailySpendTransaction,
    DailyAgentSpendTransaction,
    DailyCustomerMemberSpendTransaction,
    DailyEndUserSpendTransaction,
    DailyOrganizationSpendTransaction,
    DailyTagSpendTransaction,
    DailyTeamSpendTransaction,
    DailyUserSpendTransaction,
    DBSpendUpdateTransactions,
    Litellm_EntityType,
    SpendUpdateQueueItem,
    ToolDiscoveryQueueItem,
)
from litellm.proxy.db.db_transaction_queue.base_update_queue import service_logger_obj
from litellm.proxy.db.db_transaction_queue.daily_spend_update_queue import (
    DailySpendUpdateQueue,
)
from litellm.proxy.db.db_transaction_queue.spend_update_queue import SpendUpdateQueue
from litellm.proxy.db.db_transaction_queue.tool_discovery_queue import (
    ToolDiscoveryQueue,
    aggregate_tool_discoveries,
)
from litellm.proxy.db.db_transaction_queue.window_spend_update_queue import (
    WindowSpendTransaction,
    WindowSpendUpdateQueue,
    to_wire_payload,
)
from litellm.proxy.db.spend_log_batching import SpendLogRow
from litellm.secret_managers.main import str_to_bool
from litellm.types.caching import (
    RedisPipelineLpopOperation,
    RedisPipelineRpushOperation,
)
from litellm.types.services import ServiceTypes

SPEND_QUEUE_TARGET: Final = "spend_queue"

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient
else:
    PrismaClient = Any

BufferedSpendTransactions: TypeAlias = DBSpendUpdateTransactions | Mapping[str, BaseDailySpendTransaction]

_SpendTransactionField: TypeAlias = Literal[
    "app_group_list_transactions",
    "app_group_customer_org_list_transactions",
    "app_list_transactions",
    "app_customer_org_list_transactions",
    "app_customer_member_list_transactions",
    "user_list_transactions",
    "end_user_list_transactions",
    "key_list_transactions",
    "team_list_transactions",
    "team_member_list_transactions",
    "org_list_transactions",
    "org_member_list_transactions",
    "project_list_transactions",
    "tag_list_transactions",
    "agent_list_transactions",
    "model_access_group_list_transactions",
    "customer_org_list_transactions",
    "customer_team_list_transactions",
    "customer_member_list_transactions",
]

_SPEND_TRANSACTION_FIELDS: Final[tuple[_SpendTransactionField, ...]] = (
    "app_list_transactions",
    "app_customer_org_list_transactions",
    "app_customer_member_list_transactions",
    "user_list_transactions",
    "end_user_list_transactions",
    "key_list_transactions",
    "team_list_transactions",
    "team_member_list_transactions",
    "org_list_transactions",
    "org_member_list_transactions",
    "project_list_transactions",
    "tag_list_transactions",
    "agent_list_transactions",
    "model_access_group_list_transactions",
    "customer_org_list_transactions",
    "customer_team_list_transactions",
    "customer_member_list_transactions",
)

_ValueT = TypeVar("_ValueT")
_DECODED_JSON: Final = TypeAdapter(object)


def _zero_for_non_finite_constant(constant: str) -> float:
    verbose_proxy_logger.warning(
        "Redis spend buffer - reading a parked %s spend as 0, the spend it held is lost", constant
    )
    return 0.0


_load_buffered_transaction: Final = partial(json.loads, parse_constant=_zero_for_non_finite_constant)


def _spend_log_json_default(value: object) -> str:
    return value.isoformat() if isinstance(value, datetime) else str(value)


def _encode_spend_log_row(row: SpendLogRow) -> str:
    return json.dumps(row if isinstance(row, dict) else dict(row), default=_spend_log_json_default)


def _decode_spend_log_row(encoded: object) -> dict[str, object] | None:
    decoded: Final = _DECODED_JSON.validate_python(
        _load_buffered_transaction(encoded)  # pyright: ignore[reportArgumentType]  # loads raises
    )
    return decoded if isinstance(decoded, dict) else None


def _accumulated_spend(totals: Mapping[str, float], entities: Mapping[str, float]) -> dict[str, float]:
    return {**totals, **{entity_id: totals.get(entity_id, 0) + amount for entity_id, amount in entities.items()}}


def _entity_transactions(transaction: DBSpendUpdateTransactions, field: _SpendTransactionField) -> dict[str, float]:
    entities: Final[dict[str, float] | None] = transaction.get(field)
    return entities if isinstance(entities, dict) else {}


def _merged_entity_transactions(
    list_of_transactions: Sequence[DBSpendUpdateTransactions],
    field: _SpendTransactionField,
) -> dict[str, float]:
    return reduce(
        _accumulated_spend,
        (_entity_transactions(transaction, field) for transaction in list_of_transactions),
        {},
    )


_TOOL_DISCOVERY_ITEMS: Final = TypeAdapter(list[ToolDiscoveryQueueItem])


def _has_spend_update_transactions(transactions: DBSpendUpdateTransactions | None) -> bool:
    if transactions is None:
        return False
    return any(bool(v) for v in transactions.values())


def _bounded_buffer_length(redis_key: str, pre_trim_len: int, max_len: int) -> int:
    if max_len > 0 and pre_trim_len > max_len:
        verbose_proxy_logger.warning(
            "Redis transaction buffer %s exceeded cap of %d; dropped %d oldest entry(s)",
            redis_key,
            max_len,
            pre_trim_len - max_len,
        )
        return max_len
    return pre_trim_len


class RedisUpdateBuffer:
    """
    Handles buffering database `UPDATE` transactions in Redis before committing them to the database

    This is to prevent deadlocks and improve reliability
    """

    def __init__(
        self,
        redis_cache: RedisCache | None = None,
    ):
        self.redis_cache = redis_cache
        self._last_reported_queue_sizes: dict[ServiceTypes, int] = {}  # mutable-ok: idle gauge refresh

    @staticmethod
    def should_commit_spend_updates_to_redis() -> bool:
        """
        Checks if the Pod should commit spend updates to Redis

        This setting enables buffering database transactions in Redis
        to improve reliability and reduce database contention
        """
        from litellm.proxy.proxy_server import general_settings

        _use_redis_transaction_buffer: bool | str | None = general_settings.get("use_redis_transaction_buffer", False)
        if isinstance(_use_redis_transaction_buffer, str):
            _use_redis_transaction_buffer = str_to_bool(_use_redis_transaction_buffer)
        if _use_redis_transaction_buffer is None:
            return False
        return _use_redis_transaction_buffer

    _should_commit_spend_updates_to_redis = should_commit_spend_updates_to_redis

    @with_service_target(SPEND_QUEUE_TARGET)
    async def _store_transactions_in_redis(
        self,
        transactions: dict[str, BaseDailySpendTransaction] | None,  # mutable-ok: add_update requires dict
        redis_key: str,
        service_type: ServiceTypes,
        *,
        source_queue: DailySpendUpdateQueue,
    ) -> None:
        """
        Helper method to store transactions in Redis and emit an event

        Args:
            transactions: The transactions to store
            redis_key: The Redis key to store under
            service_type: The service type for event emission
            source_queue: The in-memory queue to restore transactions to if Redis push fails
        """
        if transactions is None or len(transactions) == 0:
            await self._refresh_nonzero_queue_gauges(((redis_key, service_type),))
            return

        list_of_transactions: Final = [safe_dumps(transactions)]
        if self.redis_cache is None:
            return
        try:
            pre_trim_buffer_size: Final = await self.redis_cache.async_rpush_and_trim(
                key=redis_key,
                values=list_of_transactions,
                max_len=REDIS_TRANSACTION_BUFFER_MAX_LEN,
                ttl=REDIS_TRANSACTION_BUFFER_TTL_SECONDS,
            )
        except Exception as e:
            verbose_proxy_logger.error(
                "Spend tracking - failed to push spend updates to Redis (redis_key=%s). "
                "Restoring them to the in-memory queue for retry on next tick. Error: %s",
                redis_key,
                str(e),
            )
            await source_queue.add_update(transactions)
        else:
            current_redis_buffer_size: Final = _bounded_buffer_length(
                redis_key=redis_key,
                pre_trim_len=pre_trim_buffer_size,
                max_len=REDIS_TRANSACTION_BUFFER_MAX_LEN,
            )
            verbose_proxy_logger.debug(
                "Spend tracking - pushed spend updates to Redis buffer. redis_key=%s, buffer_size=%s",
                redis_key,
                current_redis_buffer_size,
            )
            await self._emit_new_item_added_to_redis_buffer_event(
                queue_size=current_redis_buffer_size,
                service=service_type,
            )

    @with_service_target(SPEND_QUEUE_TARGET)
    async def store_in_memory_spend_updates_in_redis(
        self,
        spend_update_queue: SpendUpdateQueue,
        daily_spend_update_queue: DailySpendUpdateQueue,
        daily_team_spend_update_queue: DailySpendUpdateQueue,
        daily_org_spend_update_queue: DailySpendUpdateQueue,
        daily_end_user_spend_update_queue: DailySpendUpdateQueue,
        daily_agent_spend_update_queue: DailySpendUpdateQueue,
        daily_customer_member_spend_update_queue: DailySpendUpdateQueue,
        window_spend_update_queue: WindowSpendUpdateQueue | None = None,
    ):
        """
        Stores the in-memory spend updates to Redis

        Stores the following in memory data structures in Redis:
            - SpendUpdateQueue - Key, User, Team, TeamMember, Org, EndUser Spend updates
            - DailySpendUpdateQueue - Daily Spend updates Aggregate view

        For SpendUpdateQueue:
            Each transaction is a dict stored as following:
            - key is the entity id
            - value is the spend amount

                ```
                Redis List:
                key_list_transactions:
                [
                    "0929880201": 1.2,
                    "0929880202": 0.01,
                    "0929880203": 0.001,
                ]
                ```

        For DailySpendUpdateQueue:
            Each transaction is a Dict[str, DailyUserSpendTransaction] stored as following:
            - key is the daily_transaction_key
            - value is the DailyUserSpendTransaction

                ```
                Redis List:
                daily_spend_update_transactions:
                [
                    {
                        "user_keyhash_1_model_1": {
                            "spend": 1.2,
                            "prompt_tokens": 1000,
                            "completion_tokens": 1000,
                            "api_requests": 1000,
                            "successful_requests": 1000,
                        },

                    }
                ]
                ```
        """
        if self.redis_cache is None:
            verbose_proxy_logger.debug("redis_cache is None, skipping store_in_memory_spend_updates_in_redis")
            return

        # Get all transactions
        db_spend_update_transactions: Final = (
            await spend_update_queue.flush_and_get_aggregated_db_spend_update_transactions()
        )
        daily_spend_update_transactions: Final = (
            await daily_spend_update_queue.flush_and_get_aggregated_daily_spend_update_transactions()
        )
        daily_team_spend_update_transactions: Final = (
            await daily_team_spend_update_queue.flush_and_get_aggregated_daily_spend_update_transactions()
        )
        daily_org_spend_update_transactions: Final = (
            await daily_org_spend_update_queue.flush_and_get_aggregated_daily_spend_update_transactions()
        )
        daily_end_user_spend_update_transactions: Final = (
            await daily_end_user_spend_update_queue.flush_and_get_aggregated_daily_spend_update_transactions()
        )
        daily_agent_spend_update_transactions: Final = (
            await daily_agent_spend_update_queue.flush_and_get_aggregated_daily_spend_update_transactions()
        )
        daily_customer_member_spend_update_transactions: Final = (
            await daily_customer_member_spend_update_queue.flush_and_get_aggregated_daily_spend_update_transactions()
        )
        window_spend_update_transactions: Final = (
            await window_spend_update_queue.flush_and_get_aggregated_window_spend_transactions()
            if window_spend_update_queue is not None
            else ()
        )

        verbose_proxy_logger.debug("ALL DB SPEND UPDATE TRANSACTIONS: %s", db_spend_update_transactions)
        verbose_proxy_logger.debug("ALL DAILY SPEND UPDATE TRANSACTIONS: %s", daily_spend_update_transactions)

        # Build a list of rpush operations, skipping empty/None transaction sets
        _queue_configs: Final[list[tuple[BufferedSpendTransactions | None, str, ServiceTypes]]] = [
            (
                db_spend_update_transactions if _has_spend_update_transactions(db_spend_update_transactions) else None,
                REDIS_UPDATE_BUFFER_KEY,
                ServiceTypes.REDIS_SPEND_UPDATE_QUEUE,
            ),
            (
                daily_spend_update_transactions,
                REDIS_DAILY_SPEND_UPDATE_BUFFER_KEY,
                ServiceTypes.REDIS_DAILY_SPEND_UPDATE_QUEUE,
            ),
            (
                daily_team_spend_update_transactions,
                REDIS_DAILY_TEAM_SPEND_UPDATE_BUFFER_KEY,
                ServiceTypes.REDIS_DAILY_TEAM_SPEND_UPDATE_QUEUE,
            ),
            (
                daily_org_spend_update_transactions,
                REDIS_DAILY_ORG_SPEND_UPDATE_BUFFER_KEY,
                ServiceTypes.REDIS_DAILY_ORG_SPEND_UPDATE_QUEUE,
            ),
            (
                daily_end_user_spend_update_transactions,
                REDIS_DAILY_END_USER_SPEND_UPDATE_BUFFER_KEY,
                ServiceTypes.REDIS_DAILY_END_USER_SPEND_UPDATE_QUEUE,
            ),
            (
                daily_agent_spend_update_transactions,
                REDIS_DAILY_AGENT_SPEND_UPDATE_BUFFER_KEY,
                ServiceTypes.REDIS_DAILY_AGENT_SPEND_UPDATE_QUEUE,
            ),
            (
                daily_customer_member_spend_update_transactions,
                REDIS_DAILY_CUSTOMER_MEMBER_SPEND_UPDATE_BUFFER_KEY,
                ServiceTypes.REDIS_DAILY_CUSTOMER_MEMBER_SPEND_UPDATE_QUEUE,
            ),
            (
                tuple(map(to_wire_payload, window_spend_update_transactions)),
                REDIS_WINDOW_SPEND_UPDATE_BUFFER_KEY,
                ServiceTypes.REDIS_WINDOW_SPEND_UPDATE_QUEUE,
            ),
        ]

        rpush_list: Final[list[RedisPipelineRpushOperation]] = []
        service_types: Final[list[ServiceTypes]] = []
        skipped_key_services: Final[list[tuple[str, ServiceTypes]]] = [  # mutable-ok: local idle-refresh accumulator
            (REDIS_SPEND_LOGS_BUFFER_KEY, ServiceTypes.REDIS_SPEND_LOGS_QUEUE),
        ]
        for transactions, redis_key, service_type in _queue_configs:
            if transactions is None or len(transactions) == 0:
                skipped_key_services.append((redis_key, service_type))
                continue
            rpush_list.append(
                RedisPipelineRpushOperation(
                    key=redis_key,
                    values=[safe_dumps(transactions)],
                    max_len=REDIS_TRANSACTION_BUFFER_MAX_LEN,
                    ttl=REDIS_TRANSACTION_BUFFER_TTL_SECONDS,
                )
            )
            service_types.append(service_type)

        if skipped_key_services:
            await self._refresh_nonzero_queue_gauges(skipped_key_services)

        if len(rpush_list) == 0:
            return

        try:
            result_lengths: Final = await self.redis_cache.async_rpush_pipeline(
                rpush_list=rpush_list,
            )
        except Exception as e:
            # The in-memory queues were already drained above. If we let the
            # exception propagate without restoring, the aggregated spend is
            # permanently lost. Re-enqueue so the next scheduler tick retries.
            verbose_proxy_logger.error(
                "Spend tracking - failed to push aggregated spend updates to Redis. "
                "Restoring %d transaction sets to in-memory queues for retry on next tick. "
                "Error: %s",
                len(rpush_list),
                str(e),
            )
            await self._restore_spend_updates_to_in_memory_queues(
                db_spend_update_transactions=db_spend_update_transactions,
                daily_spend_update_transactions=daily_spend_update_transactions,
                daily_team_spend_update_transactions=daily_team_spend_update_transactions,
                daily_org_spend_update_transactions=daily_org_spend_update_transactions,
                daily_end_user_spend_update_transactions=daily_end_user_spend_update_transactions,
                daily_agent_spend_update_transactions=daily_agent_spend_update_transactions,
                daily_customer_member_spend_update_transactions=daily_customer_member_spend_update_transactions,
                window_spend_update_transactions=window_spend_update_transactions,
                spend_update_queue=spend_update_queue,
                daily_spend_update_queue=daily_spend_update_queue,
                daily_team_spend_update_queue=daily_team_spend_update_queue,
                daily_org_spend_update_queue=daily_org_spend_update_queue,
                daily_end_user_spend_update_queue=daily_end_user_spend_update_queue,
                daily_agent_spend_update_queue=daily_agent_spend_update_queue,
                daily_customer_member_spend_update_queue=daily_customer_member_spend_update_queue,
                window_spend_update_queue=window_spend_update_queue,
            )
            return

        # Emit gauge events for each queue
        for i, pre_trim_size in enumerate(result_lengths):
            if i < len(service_types):
                queue_size = _bounded_buffer_length(
                    redis_key=rpush_list[i]["key"],
                    pre_trim_len=pre_trim_size,
                    max_len=REDIS_TRANSACTION_BUFFER_MAX_LEN,
                )
                await self._emit_new_item_added_to_redis_buffer_event(
                    queue_size=queue_size,
                    service=service_types[i],
                )

    @staticmethod
    async def _restore_spend_updates_to_in_memory_queues(
        db_spend_update_transactions: DBSpendUpdateTransactions | None,
        daily_spend_update_transactions: dict[str, BaseDailySpendTransaction] | None,
        daily_team_spend_update_transactions: (dict[str, BaseDailySpendTransaction] | None),
        daily_org_spend_update_transactions: (dict[str, BaseDailySpendTransaction] | None),
        daily_end_user_spend_update_transactions: (dict[str, BaseDailySpendTransaction] | None),
        daily_agent_spend_update_transactions: (dict[str, BaseDailySpendTransaction] | None),
        daily_customer_member_spend_update_transactions: (Mapping[str, BaseDailySpendTransaction] | None),
        window_spend_update_transactions: tuple[WindowSpendTransaction, ...] | None,
        spend_update_queue: SpendUpdateQueue,
        daily_spend_update_queue: DailySpendUpdateQueue,
        daily_team_spend_update_queue: DailySpendUpdateQueue,
        daily_org_spend_update_queue: DailySpendUpdateQueue,
        daily_end_user_spend_update_queue: DailySpendUpdateQueue,
        daily_agent_spend_update_queue: DailySpendUpdateQueue,
        daily_customer_member_spend_update_queue: DailySpendUpdateQueue,
        window_spend_update_queue: WindowSpendUpdateQueue | None,
    ) -> None:
        """
        Put drained-but-unpushed transactions back into in-memory queues.

        Called when the Redis rpush pipeline raises. Without this, all spend
        data aggregated during the current scheduler tick is permanently lost
        because the source queues were already drained before the rpush.
        """
        if db_spend_update_transactions is not None:
            entity_entries: Final[list[tuple[Litellm_EntityType, Mapping[str, float] | None]]] = [
                (
                    Litellm_EntityType.USER,
                    db_spend_update_transactions.get("user_list_transactions"),
                ),
                (
                    Litellm_EntityType.END_USER,
                    db_spend_update_transactions.get("end_user_list_transactions"),
                ),
                (
                    Litellm_EntityType.KEY,
                    db_spend_update_transactions.get("key_list_transactions"),
                ),
                (
                    Litellm_EntityType.TEAM,
                    db_spend_update_transactions.get("team_list_transactions"),
                ),
                (
                    Litellm_EntityType.TEAM_MEMBER,
                    db_spend_update_transactions.get("team_member_list_transactions"),
                ),
                (
                    Litellm_EntityType.ORGANIZATION,
                    db_spend_update_transactions.get("org_list_transactions"),
                ),
                (
                    Litellm_EntityType.ORGANIZATION_MEMBER,
                    db_spend_update_transactions.get("org_member_list_transactions"),
                ),
                (
                    Litellm_EntityType.PROJECT,
                    db_spend_update_transactions.get("project_list_transactions"),
                ),
                (
                    Litellm_EntityType.TAG,
                    db_spend_update_transactions.get("tag_list_transactions"),
                ),
                (
                    Litellm_EntityType.AGENT,
                    db_spend_update_transactions.get("agent_list_transactions"),
                ),
                (
                    Litellm_EntityType.MODEL_ACCESS_GROUP,
                    db_spend_update_transactions.get("model_access_group_list_transactions"),
                ),
                (
                    Litellm_EntityType.CUSTOMER_ORG,
                    db_spend_update_transactions.get("customer_org_list_transactions"),
                ),
                (
                    Litellm_EntityType.CUSTOMER_TEAM,
                    db_spend_update_transactions.get("customer_team_list_transactions"),
                ),
                (
                    Litellm_EntityType.CUSTOMER_MEMBER,
                    db_spend_update_transactions.get("customer_member_list_transactions"),
                ),
                (
                    Litellm_EntityType.APP,
                    db_spend_update_transactions.get("app_list_transactions"),
                ),
                (Litellm_EntityType.APP_GROUP, db_spend_update_transactions.get("app_group_list_transactions")),
                (
                    Litellm_EntityType.APP_GROUP_CUSTOMER_ORG,
                    db_spend_update_transactions.get("app_group_customer_org_list_transactions"),
                ),
                (
                    Litellm_EntityType.APP_CUSTOMER_ORG,
                    db_spend_update_transactions.get("app_customer_org_list_transactions"),
                ),
                (
                    Litellm_EntityType.APP_CUSTOMER_MEMBER,
                    db_spend_update_transactions.get("app_customer_member_list_transactions"),
                ),
            ]
            for entity_type, entities in entity_entries:
                if not entities:
                    continue
                for entity_id, cost in entities.items():
                    await spend_update_queue.add_update(
                        SpendUpdateQueueItem(
                            entity_type=entity_type,
                            entity_id=entity_id,
                            response_cost=cost,
                        )
                    )

        daily_pairs: Final[list[tuple[Mapping[str, BaseDailySpendTransaction] | None, DailySpendUpdateQueue]]] = [
            (daily_spend_update_transactions, daily_spend_update_queue),
            (daily_team_spend_update_transactions, daily_team_spend_update_queue),
            (daily_org_spend_update_transactions, daily_org_spend_update_queue),
            (
                daily_end_user_spend_update_transactions,
                daily_end_user_spend_update_queue,
            ),
            (daily_agent_spend_update_transactions, daily_agent_spend_update_queue),
            (daily_customer_member_spend_update_transactions, daily_customer_member_spend_update_queue),
        ]
        for daily_txns, daily_queue in daily_pairs:
            if daily_txns:
                await daily_queue.update_queue.put(dict(daily_txns))

        if window_spend_update_transactions and window_spend_update_queue is not None:
            await window_spend_update_queue.update_queue.put(window_spend_update_transactions)

    @with_service_target(SPEND_QUEUE_TARGET)
    async def restore_transactions_to_redis(
        self,
        db_spend_update_transactions: DBSpendUpdateTransactions | None = None,
        daily_spend_update_transactions: Mapping[str, BaseDailySpendTransaction] | None = None,
        daily_team_spend_update_transactions: Mapping[str, BaseDailySpendTransaction] | None = None,
        daily_org_spend_update_transactions: Mapping[str, BaseDailySpendTransaction] | None = None,
        daily_end_user_spend_update_transactions: Mapping[str, BaseDailySpendTransaction] | None = None,
        daily_agent_spend_update_transactions: Mapping[str, BaseDailySpendTransaction] | None = None,
        daily_customer_member_spend_update_transactions: Mapping[str, BaseDailySpendTransaction] | None = None,
        daily_tag_spend_update_transactions: Mapping[str, BaseDailySpendTransaction] | None = None,
        window_spend_update_transactions: Sequence[WindowSpendTransaction] | None = None,
    ) -> None:
        """
        Re-push transactions that were popped from Redis but not committed to the DB.

        The leader drains the buffers with a destructive ``lpop`` before committing to
        the database. When a commit fails after its retries are exhausted, the popped
        transactions must be pushed back so a later scheduler tick can retry them;
        otherwise the aggregated spend is lost permanently. The re-pushed payloads use
        the same JSON encoding as the store path, so the next drain parses them normally.
        """
        if self.redis_cache is None:
            return

        restore_configs: Final = (
            (
                db_spend_update_transactions if _has_spend_update_transactions(db_spend_update_transactions) else None,
                REDIS_UPDATE_BUFFER_KEY,
                ServiceTypes.REDIS_SPEND_UPDATE_QUEUE,
            ),
            (
                daily_spend_update_transactions,
                REDIS_DAILY_SPEND_UPDATE_BUFFER_KEY,
                ServiceTypes.REDIS_DAILY_SPEND_UPDATE_QUEUE,
            ),
            (
                daily_team_spend_update_transactions,
                REDIS_DAILY_TEAM_SPEND_UPDATE_BUFFER_KEY,
                ServiceTypes.REDIS_DAILY_TEAM_SPEND_UPDATE_QUEUE,
            ),
            (
                daily_org_spend_update_transactions,
                REDIS_DAILY_ORG_SPEND_UPDATE_BUFFER_KEY,
                ServiceTypes.REDIS_DAILY_ORG_SPEND_UPDATE_QUEUE,
            ),
            (
                daily_end_user_spend_update_transactions,
                REDIS_DAILY_END_USER_SPEND_UPDATE_BUFFER_KEY,
                ServiceTypes.REDIS_DAILY_END_USER_SPEND_UPDATE_QUEUE,
            ),
            (
                daily_agent_spend_update_transactions,
                REDIS_DAILY_AGENT_SPEND_UPDATE_BUFFER_KEY,
                ServiceTypes.REDIS_DAILY_AGENT_SPEND_UPDATE_QUEUE,
            ),
            (
                daily_customer_member_spend_update_transactions,
                REDIS_DAILY_CUSTOMER_MEMBER_SPEND_UPDATE_BUFFER_KEY,
                ServiceTypes.REDIS_DAILY_CUSTOMER_MEMBER_SPEND_UPDATE_QUEUE,
            ),
            (
                daily_tag_spend_update_transactions,
                REDIS_DAILY_TAG_SPEND_UPDATE_BUFFER_KEY,
                ServiceTypes.REDIS_DAILY_TAG_SPEND_UPDATE_QUEUE,
            ),
            (
                None
                if window_spend_update_transactions is None
                else tuple(map(to_wire_payload, window_spend_update_transactions)),
                REDIS_WINDOW_SPEND_UPDATE_BUFFER_KEY,
                ServiceTypes.REDIS_WINDOW_SPEND_UPDATE_QUEUE,
            ),
        )

        restore_entries: Final = tuple(
            (
                RedisPipelineRpushOperation(
                    key=redis_key,
                    values=(safe_dumps(transactions),),
                    max_len=REDIS_TRANSACTION_BUFFER_MAX_LEN,
                    ttl=REDIS_TRANSACTION_BUFFER_TTL_SECONDS,
                ),
                service_type,
            )
            for transactions, redis_key, service_type in restore_configs
            if transactions
        )
        if not restore_entries:
            return
        rpush_list: Final = tuple(op for op, _ in restore_entries)
        service_types: Final = tuple(svc for _, svc in restore_entries)
        from redis.exceptions import RedisError

        try:
            result_lengths: Final = await self.redis_cache.async_rpush_pipeline(rpush_list=rpush_list)
            for i, pre_trim_size in enumerate(result_lengths):
                if i < len(service_types):
                    await self._emit_new_item_added_to_redis_buffer_event(
                        queue_size=_bounded_buffer_length(
                            redis_key=rpush_list[i]["key"],
                            pre_trim_len=pre_trim_size,
                            max_len=REDIS_TRANSACTION_BUFFER_MAX_LEN,
                        ),
                        service=service_types[i],
                    )
            verbose_proxy_logger.info(
                "Spend tracking - restored %d uncommitted transaction set(s) to Redis for retry on next tick.",
                len(rpush_list),
            )
        except RedisError as e:
            verbose_proxy_logger.error(
                "Spend tracking - failed to restore uncommitted transactions to Redis. "
                "These spend updates are lost. Error: %s",
                str(e),
            )

    @with_service_target(SPEND_QUEUE_TARGET)
    async def store_tool_discoveries_in_redis(self, tool_discovery_queue: ToolDiscoveryQueue) -> None:
        """Move this worker's pending tool rows to Redis so only the leader writes LiteLLM_ToolTable."""
        if self.redis_cache is None:
            return
        from redis.exceptions import RedisError

        items: Final = tool_discovery_queue.flush()
        if not items:
            await self._refresh_nonzero_queue_gauges(
                ((REDIS_TOOL_DISCOVERY_BUFFER_KEY, ServiceTypes.REDIS_TOOL_DISCOVERY_QUEUE),)
            )
            return
        try:
            result_lengths: Final = await self.redis_cache.async_rpush_pipeline(
                rpush_list=[
                    RedisPipelineRpushOperation(
                        key=REDIS_TOOL_DISCOVERY_BUFFER_KEY,
                        values=[safe_dumps(items)],
                        max_len=REDIS_TRANSACTION_BUFFER_MAX_LEN,
                        ttl=REDIS_TRANSACTION_BUFFER_TTL_SECONDS,
                    )
                ]
            )
        except (RedisError, OSError, asyncio.TimeoutError) as e:
            verbose_proxy_logger.error(
                "Tool discovery - failed to push %d tool rows to Redis, restoring them for the next tick. Error: %s",
                len(items),
                str(e),
            )
            for item in items:
                tool_discovery_queue.add_update(item)
        else:
            if result_lengths:
                queue_size: Final = _bounded_buffer_length(
                    redis_key=REDIS_TOOL_DISCOVERY_BUFFER_KEY,
                    pre_trim_len=result_lengths[0],
                    max_len=REDIS_TRANSACTION_BUFFER_MAX_LEN,
                )
                await self._emit_new_item_added_to_redis_buffer_event(
                    queue_size=queue_size,
                    service=ServiceTypes.REDIS_TOOL_DISCOVERY_QUEUE,
                )

    @with_service_target(SPEND_QUEUE_TARGET)
    async def restore_tool_discoveries_to_redis(self, items: Sequence[ToolDiscoveryQueueItem]) -> None:
        """Put drained tool rows back for the next drain after a write that provably did not apply."""
        if self.redis_cache is None or not items:
            return
        result_lengths: Final = await self.redis_cache.async_rpush_pipeline(
            rpush_list=[
                RedisPipelineRpushOperation(
                    key=REDIS_TOOL_DISCOVERY_BUFFER_KEY,
                    values=[safe_dumps(list(items))],
                    max_len=REDIS_TRANSACTION_BUFFER_MAX_LEN,
                    ttl=REDIS_TRANSACTION_BUFFER_TTL_SECONDS,
                )
            ]
        )
        if result_lengths:
            queue_size: Final = _bounded_buffer_length(
                redis_key=REDIS_TOOL_DISCOVERY_BUFFER_KEY,
                pre_trim_len=result_lengths[0],
                max_len=REDIS_TRANSACTION_BUFFER_MAX_LEN,
            )
            await self._emit_new_item_added_to_redis_buffer_event(
                queue_size=queue_size,
                service=ServiceTypes.REDIS_TOOL_DISCOVERY_QUEUE,
            )

    @with_service_target(SPEND_QUEUE_TARGET)
    async def get_all_tool_discoveries_from_redis_buffer(self) -> tuple[ToolDiscoveryQueueItem, ...]:
        """Drain every worker's tool rows and fold them to one row per tool_name."""
        if self.redis_cache is None:
            return ()
        popped: Final = await self.redis_cache.async_lpop_pipeline(
            lpop_list=[
                RedisPipelineLpopOperation(key=REDIS_TOOL_DISCOVERY_BUFFER_KEY, count=MAX_REDIS_BUFFER_DEQUEUE_COUNT)
            ]
        )
        entries: Final = popped[0] if popped else None
        if not entries or len(entries) < MAX_REDIS_BUFFER_DEQUEUE_COUNT:
            await self._emit_new_item_added_to_redis_buffer_event(
                queue_size=0,
                service=ServiceTypes.REDIS_TOOL_DISCOVERY_QUEUE,
            )
        if not entries:
            return ()
        batches: Final = tuple(_TOOL_DISCOVERY_ITEMS.validate_json(entry) for entry in entries)
        return aggregate_tool_discoveries(chain.from_iterable(batches))

    @with_service_target(SPEND_QUEUE_TARGET)
    async def store_spend_logs_in_redis(
        self,
        rows: Sequence[SpendLogRow],
        max_rows: int = REDIS_SPEND_LOGS_BUFFER_MAX_ROWS,
    ) -> bool:
        """Park spend-log rows in Redis so they outlive this pod, dropping the oldest past ``max_rows``."""
        if self.redis_cache is None or not self.should_commit_spend_updates_to_redis():
            return False
        if len(rows) == 0:
            await self._refresh_nonzero_queue_gauges(
                ((REDIS_SPEND_LOGS_BUFFER_KEY, ServiceTypes.REDIS_SPEND_LOGS_QUEUE),)
            )
            return False
        try:
            buffer_size: Final = await self.redis_cache.async_rpush_and_trim(
                key=REDIS_SPEND_LOGS_BUFFER_KEY,
                values=tuple(_encode_spend_log_row(row) for row in rows),
                max_len=max_rows,
                ttl=REDIS_TRANSACTION_BUFFER_TTL_SECONDS,
            )
            overflow: Final = buffer_size - max_rows
            if overflow > 0:
                verbose_proxy_logger.error(
                    "Spend tracking - Redis spend log buffer is at its %d row cap; dropped the %d oldest spend logs",
                    max_rows,
                    overflow,
                )
            current_size: Final = min(buffer_size, max_rows) if max_rows > 0 else buffer_size
            await self._emit_new_item_added_to_redis_buffer_event(
                queue_size=current_size,
                service=ServiceTypes.REDIS_SPEND_LOGS_QUEUE,
            )
        except Exception as e:  # noqa: BLE001  # the caller falls back to the in-memory queue on any Redis fault
            verbose_proxy_logger.error(
                "Spend tracking - failed to park %d spend log rows in Redis. Error: %s", len(rows), str(e)
            )
            return False
        verbose_proxy_logger.info("Spend tracking - parked %d spend log rows in Redis for a later flush", len(rows))
        return True

    @with_service_target(SPEND_QUEUE_TARGET)
    async def get_spend_logs_from_redis_buffer(self, limit: int) -> tuple[dict[str, object], ...]:
        """Atomically take up to ``limit`` parked spend-log rows out of Redis."""
        if self.redis_cache is None or not self.should_commit_spend_updates_to_redis():
            return ()
        with background_job_span("recover_parked_spend_logs"):
            popped: Final = await self.redis_cache.async_lpop(
                key=REDIS_SPEND_LOGS_BUFFER_KEY,
                count=limit,
            )
        if popped is None:
            await self._emit_new_item_added_to_redis_buffer_event(
                queue_size=0,
                service=ServiceTypes.REDIS_SPEND_LOGS_QUEUE,
            )
            return ()
        listed_rows: Final = as_object_list(popped)
        encoded_rows: Final = tuple(listed_rows) if listed_rows is not None else (popped,)
        if len(encoded_rows) < limit:
            await self._emit_new_item_added_to_redis_buffer_event(
                queue_size=0,
                service=ServiceTypes.REDIS_SPEND_LOGS_QUEUE,
            )
        decoded_rows: Final = (_decode_spend_log_row(encoded) for encoded in encoded_rows)
        return tuple(row for row in decoded_rows if row is not None)

    @staticmethod
    def _number_of_transactions_to_store_in_redis(
        db_spend_update_transactions: DBSpendUpdateTransactions,
    ) -> int:
        """
        Gets the number of transactions to store in Redis
        """
        return sum(
            len(_entity_transactions(db_spend_update_transactions, field)) for field in _SPEND_TRANSACTION_FIELDS
        )

    @staticmethod
    def _remove_prefix_from_keys(data: Mapping[str, _ValueT], prefix: str) -> dict[str, _ValueT]:
        """
        Removes the specified prefix from the keys of a dictionary.
        """
        return {key.replace(prefix, "", 1): value for key, value in data.items()}

    @with_service_target(SPEND_QUEUE_TARGET)
    async def get_all_update_transactions_from_redis_buffer(
        self,
    ) -> DBSpendUpdateTransactions | None:
        """
        Gets all the update transactions from Redis

        On Redis we store a list of transactions as a JSON string

        eg.
            [
                DBSpendUpdateTransactions(
                    user_list_transactions={
                        "user_id_1": 1.2,
                        "user_id_2": 0.01,
                    },
                    end_user_list_transactions={},
                    key_list_transactions={
                        "0929880201": 1.2,
                        "0929880202": 0.01,
                    },
                    team_list_transactions={},
                    team_member_list_transactions={},
                    org_list_transactions={},
                ),
                DBSpendUpdateTransactions(
                    user_list_transactions={
                        "user_id_3": 1.2,
                        "user_id_4": 0.01,
                    },
                    end_user_list_transactions={},
                    key_list_transactions={
                        "key_id_1": 1.2,
                        "key_id_2": 0.01,
                    },
                    team_list_transactions={},
                    team_member_list_transactions={},
                    org_list_transactions={},
            ]
        """
        if self.redis_cache is None:
            return None
        list_of_transactions: Final = await self.redis_cache.async_lpop(
            key=REDIS_UPDATE_BUFFER_KEY,
            count=MAX_REDIS_BUFFER_DEQUEUE_COUNT,
        )
        if list_of_transactions is None:
            await self._emit_new_item_added_to_redis_buffer_event(
                queue_size=0,
                service=ServiceTypes.REDIS_SPEND_UPDATE_QUEUE,
            )
            return None

        listed_transactions: Final = as_object_list(list_of_transactions)
        popped_count: Final = len(listed_transactions) if listed_transactions is not None else 1
        if popped_count < MAX_REDIS_BUFFER_DEQUEUE_COUNT:
            await self._emit_new_item_added_to_redis_buffer_event(
                queue_size=0,
                service=ServiceTypes.REDIS_SPEND_UPDATE_QUEUE,
            )
        verbose_proxy_logger.info(
            "Spend tracking - popped %d spend update batches from Redis buffer (key=%s). "
            "These items are now removed from Redis and must be committed to DB.",
            len(listed_transactions) if listed_transactions is not None else 1,
            REDIS_UPDATE_BUFFER_KEY,
        )

        # Parse the list of transactions from JSON strings
        parsed_transactions: Final = self._parse_list_of_transactions(list_of_transactions)

        # If there are no transactions, return None
        if len(parsed_transactions) == 0:
            return None

        # Combine all transactions into a single transaction
        combined_transaction: Final = self._combine_list_of_transactions(parsed_transactions)

        return combined_transaction

    @with_service_target(SPEND_QUEUE_TARGET)
    async def get_all_transactions_from_redis_buffer_pipeline(
        self,
    ) -> tuple[
        DBSpendUpdateTransactions | None,
        dict[str, DailyUserSpendTransaction] | None,
        dict[str, DailyTeamSpendTransaction] | None,
        dict[str, DailyOrganizationSpendTransaction] | None,
        dict[str, DailyEndUserSpendTransaction] | None,
        dict[str, DailyAgentSpendTransaction] | None,
        tuple[WindowSpendTransaction, ...] | None,
        dict[str, DailyCustomerMemberSpendTransaction] | None,
    ]:
        """
        Drains the main 8 Redis buffer queues in a single pipeline round-trip.

        Returns an 8-tuple of parsed results in this order:
            0: DBSpendUpdateTransactions
            1: daily user spend
            2: daily team spend
            3: daily org spend
            4: daily end-user spend
            5: daily agent spend
            6: budget window spend
            7: daily customer member spend
        """
        if self.redis_cache is None:
            return None, None, None, None, None, None, None, None

        lpop_list: Final[list[RedisPipelineLpopOperation]] = [
            RedisPipelineLpopOperation(key=REDIS_UPDATE_BUFFER_KEY, count=MAX_REDIS_BUFFER_DEQUEUE_COUNT),
            RedisPipelineLpopOperation(
                key=REDIS_DAILY_SPEND_UPDATE_BUFFER_KEY,
                count=MAX_REDIS_BUFFER_DEQUEUE_COUNT,
            ),
            RedisPipelineLpopOperation(
                key=REDIS_DAILY_TEAM_SPEND_UPDATE_BUFFER_KEY,
                count=MAX_REDIS_BUFFER_DEQUEUE_COUNT,
            ),
            RedisPipelineLpopOperation(
                key=REDIS_DAILY_ORG_SPEND_UPDATE_BUFFER_KEY,
                count=MAX_REDIS_BUFFER_DEQUEUE_COUNT,
            ),
            RedisPipelineLpopOperation(
                key=REDIS_DAILY_END_USER_SPEND_UPDATE_BUFFER_KEY,
                count=MAX_REDIS_BUFFER_DEQUEUE_COUNT,
            ),
            RedisPipelineLpopOperation(
                key=REDIS_DAILY_AGENT_SPEND_UPDATE_BUFFER_KEY,
                count=MAX_REDIS_BUFFER_DEQUEUE_COUNT,
            ),
            RedisPipelineLpopOperation(
                key=REDIS_WINDOW_SPEND_UPDATE_BUFFER_KEY,
                count=MAX_REDIS_BUFFER_DEQUEUE_COUNT,
            ),
            RedisPipelineLpopOperation(
                key=REDIS_DAILY_CUSTOMER_MEMBER_SPEND_UPDATE_BUFFER_KEY,
                count=MAX_REDIS_BUFFER_DEQUEUE_COUNT,
            ),
        ]

        raw_results: Final = await self.redis_cache.async_lpop_pipeline(lpop_list=lpop_list)

        # Pad with None if pipeline returned fewer results than expected
        while len(raw_results) < 8:
            raw_results.append(None)

        pipeline_services: Final = (
            ServiceTypes.REDIS_SPEND_UPDATE_QUEUE,
            ServiceTypes.REDIS_DAILY_SPEND_UPDATE_QUEUE,
            ServiceTypes.REDIS_DAILY_TEAM_SPEND_UPDATE_QUEUE,
            ServiceTypes.REDIS_DAILY_ORG_SPEND_UPDATE_QUEUE,
            ServiceTypes.REDIS_DAILY_END_USER_SPEND_UPDATE_QUEUE,
            ServiceTypes.REDIS_DAILY_AGENT_SPEND_UPDATE_QUEUE,
            ServiceTypes.REDIS_WINDOW_SPEND_UPDATE_QUEUE,
            ServiceTypes.REDIS_DAILY_CUSTOMER_MEMBER_SPEND_UPDATE_QUEUE,
        )
        for slot_idx, service_type in enumerate(pipeline_services):
            slot_val = raw_results[slot_idx]
            if slot_val is None or len(slot_val) < MAX_REDIS_BUFFER_DEQUEUE_COUNT:
                await self._emit_new_item_added_to_redis_buffer_event(
                    queue_size=0,
                    service=service_type,
                )

        # Slot 0: DBSpendUpdateTransactions
        db_spend: DBSpendUpdateTransactions | None = None
        if raw_results[0] is not None:
            parsed: Final = self._parse_list_of_transactions(raw_results[0])
            if len(parsed) > 0:
                db_spend = self._combine_list_of_transactions(parsed)

        # Slots 1-5: daily spend categories
        daily_results: Final[list[dict[str, BaseDailySpendTransaction] | None]] = []
        for slot in (1, 2, 3, 4, 5, 7):
            slot_result = raw_results[slot]
            if slot_result is None:
                daily_results.append(None)
            else:
                list_of_daily = [_load_buffered_transaction(t) for t in slot_result]
                aggregated = DailySpendUpdateQueue.get_aggregated_daily_spend_update_transactions(list_of_daily)
                daily_results.append(aggregated)

        window_spend: Final = (
            WindowSpendUpdateQueue.get_aggregated_window_spend_transactions(
                tuple(_load_buffered_transaction(transaction) for transaction in raw_results[6])
            )
            if raw_results[6] is not None
            else None
        )

        return (
            db_spend,
            cast(dict[str, DailyUserSpendTransaction] | None, daily_results[0]),
            cast(dict[str, DailyTeamSpendTransaction] | None, daily_results[1]),
            cast(dict[str, DailyOrganizationSpendTransaction] | None, daily_results[2]),
            cast(dict[str, DailyEndUserSpendTransaction] | None, daily_results[3]),
            cast(dict[str, DailyAgentSpendTransaction] | None, daily_results[4]),
            window_spend,
            cast(  # cast-ok: dedicated customer queue contains the three validated identity fields
                dict[str, DailyCustomerMemberSpendTransaction] | None, daily_results[5]
            ),
        )

    async def store_in_memory_daily_tag_spend_updates_in_redis(
        self,
        daily_tag_spend_update_queue: DailySpendUpdateQueue,
    ) -> None:
        """
        Flush in-memory daily tag spend updates and append them to Redis.
        """
        daily_tag_spend_update_transactions: Final = (
            await daily_tag_spend_update_queue.flush_and_get_aggregated_daily_spend_update_transactions()
        )
        await self._store_transactions_in_redis(
            transactions=daily_tag_spend_update_transactions,
            redis_key=REDIS_DAILY_TAG_SPEND_UPDATE_BUFFER_KEY,
            service_type=ServiceTypes.REDIS_DAILY_TAG_SPEND_UPDATE_QUEUE,
            source_queue=daily_tag_spend_update_queue,
        )

    @with_service_target(SPEND_QUEUE_TARGET)
    async def _lpop_daily_spend_transactions(
        self,
        redis_key: str,
    ) -> list[dict[str, BaseDailySpendTransaction]] | None:
        """
        Drains a daily spend buffer key and parses each popped item as JSON.
        """
        if self.redis_cache is None:
            return None
        service_by_key: Final = {
            REDIS_DAILY_SPEND_UPDATE_BUFFER_KEY: ServiceTypes.REDIS_DAILY_SPEND_UPDATE_QUEUE,
            REDIS_DAILY_TEAM_SPEND_UPDATE_BUFFER_KEY: ServiceTypes.REDIS_DAILY_TEAM_SPEND_UPDATE_QUEUE,
            REDIS_DAILY_ORG_SPEND_UPDATE_BUFFER_KEY: ServiceTypes.REDIS_DAILY_ORG_SPEND_UPDATE_QUEUE,
            REDIS_DAILY_END_USER_SPEND_UPDATE_BUFFER_KEY: ServiceTypes.REDIS_DAILY_END_USER_SPEND_UPDATE_QUEUE,
            REDIS_DAILY_AGENT_SPEND_UPDATE_BUFFER_KEY: ServiceTypes.REDIS_DAILY_AGENT_SPEND_UPDATE_QUEUE,
            REDIS_DAILY_TAG_SPEND_UPDATE_BUFFER_KEY: ServiceTypes.REDIS_DAILY_TAG_SPEND_UPDATE_QUEUE,
            REDIS_DAILY_CUSTOMER_MEMBER_SPEND_UPDATE_BUFFER_KEY: ServiceTypes.REDIS_DAILY_CUSTOMER_MEMBER_SPEND_UPDATE_QUEUE,
        }
        service_type: Final = service_by_key.get(redis_key)
        list_of_transactions: Final = await self.redis_cache.async_lpop(
            key=redis_key,
            count=MAX_REDIS_BUFFER_DEQUEUE_COUNT,
        )
        if list_of_transactions is None:
            if service_type is not None:
                await self._emit_new_item_added_to_redis_buffer_event(
                    queue_size=0,
                    service=service_type,
                )
            return None
        parsed: Final = [
            _load_buffered_transaction(transaction)  # pyright: ignore[reportArgumentType]  # loads raises
            for transaction in iter_items(list_of_transactions)
        ]
        if service_type is not None and len(parsed) < MAX_REDIS_BUFFER_DEQUEUE_COUNT:
            await self._emit_new_item_added_to_redis_buffer_event(
                queue_size=0,
                service=service_type,
            )
        return parsed

    async def get_all_daily_spend_update_transactions_from_redis_buffer(
        self,
    ) -> dict[str, DailyUserSpendTransaction] | None:
        """
        Gets all the daily spend update transactions from Redis
        """
        if self.redis_cache is None:
            return None
        list_of_daily_spend_update_transactions: Final = await self._lpop_daily_spend_transactions(
            REDIS_DAILY_SPEND_UPDATE_BUFFER_KEY
        )
        if list_of_daily_spend_update_transactions is None:
            return None
        return cast(
            dict[str, DailyUserSpendTransaction],
            DailySpendUpdateQueue.get_aggregated_daily_spend_update_transactions(
                list_of_daily_spend_update_transactions
            ),
        )

    async def get_all_daily_team_spend_update_transactions_from_redis_buffer(
        self,
    ) -> dict[str, DailyTeamSpendTransaction] | None:
        """
        Gets all the daily team spend update transactions from Redis
        """
        if self.redis_cache is None:
            return None
        list_of_daily_spend_update_transactions: Final = await self._lpop_daily_spend_transactions(
            REDIS_DAILY_TEAM_SPEND_UPDATE_BUFFER_KEY
        )
        if list_of_daily_spend_update_transactions is None:
            return None
        return cast(
            dict[str, DailyTeamSpendTransaction],
            DailySpendUpdateQueue.get_aggregated_daily_spend_update_transactions(
                list_of_daily_spend_update_transactions
            ),
        )

    async def get_all_daily_org_spend_update_transactions_from_redis_buffer(
        self,
    ) -> dict[str, DailyOrganizationSpendTransaction] | None:
        """
        Gets all the daily organization spend update transactions from Redis
        """
        if self.redis_cache is None:
            return None
        list_of_daily_spend_update_transactions: Final = await self._lpop_daily_spend_transactions(
            REDIS_DAILY_ORG_SPEND_UPDATE_BUFFER_KEY
        )
        if list_of_daily_spend_update_transactions is None:
            return None
        return cast(
            dict[str, DailyOrganizationSpendTransaction],
            DailySpendUpdateQueue.get_aggregated_daily_spend_update_transactions(
                list_of_daily_spend_update_transactions
            ),
        )

    async def get_all_daily_end_user_spend_update_transactions_from_redis_buffer(
        self,
    ) -> dict[str, DailyEndUserSpendTransaction] | None:
        """
        Gets all the daily end-user spend update transactions from Redis
        """
        if self.redis_cache is None:
            return None
        list_of_daily_spend_update_transactions: Final = await self._lpop_daily_spend_transactions(
            REDIS_DAILY_END_USER_SPEND_UPDATE_BUFFER_KEY
        )
        if list_of_daily_spend_update_transactions is None:
            return None
        return cast(
            dict[str, DailyEndUserSpendTransaction],
            DailySpendUpdateQueue.get_aggregated_daily_spend_update_transactions(
                list_of_daily_spend_update_transactions
            ),
        )

    async def get_all_daily_agent_spend_update_transactions_from_redis_buffer(
        self,
    ) -> dict[str, DailyAgentSpendTransaction] | None:
        """
        Gets all the daily agent spend update transactions from Redis
        """
        if self.redis_cache is None:
            return None
        list_of_daily_spend_update_transactions: Final = await self._lpop_daily_spend_transactions(
            REDIS_DAILY_AGENT_SPEND_UPDATE_BUFFER_KEY
        )
        if list_of_daily_spend_update_transactions is None:
            return None
        return cast(
            dict[str, DailyAgentSpendTransaction],
            DailySpendUpdateQueue.get_aggregated_daily_spend_update_transactions(
                list_of_daily_spend_update_transactions
            ),
        )

    async def get_all_daily_tag_spend_update_transactions_from_redis_buffer(
        self,
    ) -> dict[str, DailyTagSpendTransaction] | None:
        """
        Gets all the daily tag spend update transactions from Redis
        """
        if self.redis_cache is None:
            return None
        list_of_daily_spend_update_transactions: Final = await self._lpop_daily_spend_transactions(
            REDIS_DAILY_TAG_SPEND_UPDATE_BUFFER_KEY
        )
        if list_of_daily_spend_update_transactions is None:
            return None
        return cast(
            dict[str, DailyTagSpendTransaction],
            DailySpendUpdateQueue.get_aggregated_daily_spend_update_transactions(
                list_of_daily_spend_update_transactions
            ),
        )

    @staticmethod
    def _parse_list_of_transactions(
        list_of_transactions: object,
    ) -> list[DBSpendUpdateTransactions]:
        """
        Parses the list of transactions from Redis
        """
        listed_transactions: Final = as_object_list(list_of_transactions)
        if listed_transactions is not None:
            return [
                _load_buffered_transaction(transaction)  # pyright: ignore[reportArgumentType]  # loads raises
                for transaction in listed_transactions
            ]
        else:
            return [
                _load_buffered_transaction(list_of_transactions)  # pyright: ignore[reportArgumentType]  # loads raises
            ]

    @staticmethod
    def _combine_list_of_transactions(
        list_of_transactions: list[DBSpendUpdateTransactions],
    ) -> DBSpendUpdateTransactions:
        """
        Combines the list of transactions into a single DBSpendUpdateTransactions object
        """
        return DBSpendUpdateTransactions(
            user_list_transactions=_merged_entity_transactions(list_of_transactions, "user_list_transactions"),
            end_user_list_transactions=_merged_entity_transactions(list_of_transactions, "end_user_list_transactions"),
            key_list_transactions=_merged_entity_transactions(list_of_transactions, "key_list_transactions"),
            team_list_transactions=_merged_entity_transactions(list_of_transactions, "team_list_transactions"),
            team_member_list_transactions=_merged_entity_transactions(
                list_of_transactions, "team_member_list_transactions"
            ),
            org_list_transactions=_merged_entity_transactions(list_of_transactions, "org_list_transactions"),
            org_member_list_transactions=_merged_entity_transactions(
                list_of_transactions, "org_member_list_transactions"
            ),
            project_list_transactions=_merged_entity_transactions(list_of_transactions, "project_list_transactions"),
            tag_list_transactions=_merged_entity_transactions(list_of_transactions, "tag_list_transactions"),
            agent_list_transactions=_merged_entity_transactions(list_of_transactions, "agent_list_transactions"),
            model_access_group_list_transactions=_merged_entity_transactions(
                list_of_transactions, "model_access_group_list_transactions"
            ),
            customer_org_list_transactions=_merged_entity_transactions(
                list_of_transactions, "customer_org_list_transactions"
            ),
            customer_team_list_transactions=_merged_entity_transactions(
                list_of_transactions, "customer_team_list_transactions"
            ),
            customer_member_list_transactions=_merged_entity_transactions(
                list_of_transactions, "customer_member_list_transactions"
            ),
            **(
                {
                    "app_list_transactions": _merged_entity_transactions(list_of_transactions, "app_list_transactions"),
                    "app_group_list_transactions": _merged_entity_transactions(
                        list_of_transactions, "app_group_list_transactions"
                    ),
                    "app_group_customer_org_list_transactions": _merged_entity_transactions(
                        list_of_transactions, "app_group_customer_org_list_transactions"
                    ),
                    "app_customer_org_list_transactions": _merged_entity_transactions(
                        list_of_transactions, "app_customer_org_list_transactions"
                    ),
                    "app_customer_member_list_transactions": _merged_entity_transactions(
                        list_of_transactions, "app_customer_member_list_transactions"
                    ),
                }
                if any("app_list_transactions" in row for row in list_of_transactions)
                else {}
            ),
        )

    async def _refresh_nonzero_queue_gauges(
        self,
        key_services: Sequence[tuple[str, ServiceTypes]],
    ) -> None:
        if self.redis_cache is None:
            return
        pending: Final = tuple(
            (redis_key, service_type)
            for redis_key, service_type in key_services
            if self._last_reported_queue_sizes.get(service_type, 0) > 0
        )
        if not pending:
            return
        try:
            lengths: Final = await self.redis_cache.async_llen_pipeline([key for key, _ in pending])
        except Exception:  # noqa: BLE001 -- metric refresh must not disrupt idle flush ticks
            return
        for (_, service_type), queue_len in zip(pending, lengths):
            await self._emit_new_item_added_to_redis_buffer_event(
                queue_size=queue_len,
                service=service_type,
            )

    async def _emit_new_item_added_to_redis_buffer_event(
        self,
        service: ServiceTypes,
        queue_size: int,
    ):
        try:
            await service_logger_obj.async_service_success_hook(
                service=service,
                duration=0,
                call_type="_emit_new_item_added_to_queue_event",
                event_metadata={
                    "gauge_labels": service,
                    "gauge_value": queue_size,
                },
            )
        except Exception:  # noqa: BLE001 -- metric hook failure must not disrupt buffer writes or drains
            return
        self._last_reported_queue_sizes[service] = queue_size
