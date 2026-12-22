import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import datetime
from typing import Final, Literal, TypeAlias

from litellm._logging import verbose_proxy_logger
from litellm.constants import LITELLM_ASYNCIO_QUEUE_MAXSIZE
from litellm.proxy._types import (
    DBSpendUpdateTransactions,
    Litellm_EntityType,
    SpendUpdateQueueItem,
)
from litellm.proxy.db.db_transaction_queue.base_update_queue import (
    BaseUpdateQueue,
    service_logger_obj,
)
from litellm.types.services import ServiceTypes

SpendTableName = Literal[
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
    "model_access_group_list_transactions",
    "agent_list_transactions",
    "customer_org_list_transactions",
    "customer_team_list_transactions",
    "customer_member_list_transactions",
]

_DICT_KEY_BY_ENTITY_TYPE: Final[Mapping[Litellm_EntityType, SpendTableName]] = {
    Litellm_EntityType.USER: "user_list_transactions",
    Litellm_EntityType.END_USER: "end_user_list_transactions",
    Litellm_EntityType.KEY: "key_list_transactions",
    Litellm_EntityType.TEAM: "team_list_transactions",
    Litellm_EntityType.TEAM_MEMBER: "team_member_list_transactions",
    Litellm_EntityType.ORGANIZATION: "org_list_transactions",
    Litellm_EntityType.ORGANIZATION_MEMBER: "org_member_list_transactions",
    Litellm_EntityType.PROJECT: "project_list_transactions",
    Litellm_EntityType.TAG: "tag_list_transactions",
    Litellm_EntityType.AGENT: "agent_list_transactions",
    Litellm_EntityType.MODEL_ACCESS_GROUP: "model_access_group_list_transactions",
    Litellm_EntityType.CUSTOMER_ORG: "customer_org_list_transactions",
    Litellm_EntityType.CUSTOMER_TEAM: "customer_team_list_transactions",
    Litellm_EntityType.CUSTOMER_MEMBER: "customer_member_list_transactions",
    Litellm_EntityType.APP: "app_list_transactions",
    Litellm_EntityType.APP_GROUP: "app_group_list_transactions",
    Litellm_EntityType.APP_GROUP_CUSTOMER_ORG: "app_group_customer_org_list_transactions",
    Litellm_EntityType.APP_CUSTOMER_ORG: "app_customer_org_list_transactions",
    Litellm_EntityType.APP_CUSTOMER_MEMBER: "app_customer_member_list_transactions",
}

ReadTagCreationTimes: TypeAlias = Callable[[Sequence[str]], Awaitable[Mapping[str, datetime]]]


def _charges(update: SpendUpdateQueueItem) -> tuple[tuple[datetime | None, float], ...]:
    """Each charge in ``update`` with the time it was billed. A merged update holds one per request."""
    return update.get("charges") or ((update.get("billed_at"), update.get("response_cost") or 0),)


def _has_timed_tag_spend(update: SpendUpdateQueueItem) -> bool:
    return update.get("entity_type") == Litellm_EntityType.TAG and any(
        billed_at is not None for billed_at, _ in _charges(update)
    )


def _since_tag_creation(
    update: SpendUpdateQueueItem, created_at: Mapping[str, datetime]
) -> SpendUpdateQueueItem | None:
    if not _has_timed_tag_spend(update):
        return update
    tag_created_at: Final = created_at.get(update.get("entity_id") or "")
    counted: Final = tuple(
        cost
        for billed_at, cost in _charges(update)
        if billed_at is None or (tag_created_at is not None and tag_created_at <= billed_at)
    )
    return {**update, "response_cost": sum(counted)} if counted else None


class SpendUpdateQueue(BaseUpdateQueue):
    """
    In memory buffer for spend updates that should be committed to the database
    """

    TAG_CREATION_READ_TIMEOUT_SECONDS: float = 5.0

    def __init__(self):
        super().__init__()
        self.update_queue: asyncio.Queue[SpendUpdateQueueItem] = asyncio.Queue(maxsize=LITELLM_ASYNCIO_QUEUE_MAXSIZE)
        # tag spend waiting for its tag's creation time, kept outside the queue because the queue may fill up
        self._held_tag_spend: tuple[SpendUpdateQueueItem, ...] = ()

    async def flush_and_get_aggregated_db_spend_update_transactions(
        self,
        hold_timed_tag_spend: bool = False,
    ) -> DBSpendUpdateTransactions:
        """Flush all updates from the queue and return all updates aggregated by entity type.

        With ``hold_timed_tag_spend``, tag spend that carries a billing time is held back for
        ``flush_held_tag_spend``, so no other entity's spend waits on the read of tag creation times.
        """
        drained: Final[list[SpendUpdateQueueItem]] = (  # mutable-ok: the drained queue, only read here
            await self.flush_all_updates_from_in_memory_queue()
        )
        held: Final = tuple(update for update in drained if hold_timed_tag_spend and _has_timed_tag_spend(update))
        self._held_tag_spend = (*self._held_tag_spend, *held)
        updates: Final = [update for update in drained if not (hold_timed_tag_spend and _has_timed_tag_spend(update))]
        await self._emit_new_item_added_to_queue_event(queue_size=self.update_queue.qsize())
        if len(drained) > 0:
            verbose_proxy_logger.info(
                "Spend tracking - flushed %d spend update items from in-memory queue",
                len(drained),
            )
        verbose_proxy_logger.debug("Aggregating updates by entity type: %s", updates)
        return self.get_aggregated_db_spend_update_transactions(updates)

    async def flush_held_tag_spend(self, read_tag_creation_times: ReadTagCreationTimes) -> DBSpendUpdateTransactions:
        """The held tag spend, aggregated, less what was billed before its tag's row was created: that spend
        would otherwise be added to a row that is meant to start at zero. All of it is kept when the creation
        times cannot be read within ``TAG_CREATION_READ_TIMEOUT_SECONDS``."""
        held: Final = self._held_tag_spend
        self._held_tag_spend = ()
        if not held:
            return self.get_aggregated_db_spend_update_transactions([])
        try:
            created_at: Final = await asyncio.wait_for(
                read_tag_creation_times(tuple(sorted({update.get("entity_id") or "" for update in held}))),
                timeout=self.TAG_CREATION_READ_TIMEOUT_SECONDS,
            )
        except asyncio.CancelledError:
            self._held_tag_spend = (*held, *self._held_tag_spend)
            raise
        except Exception as e:  # noqa: BLE001  # a failed or slow read must not lose the held spend
            verbose_proxy_logger.warning("Spend tracking - could not read tag creation times, keeping all: %s", e)
            return self.get_aggregated_db_spend_update_transactions(list(held))
        return self.get_aggregated_db_spend_update_transactions(
            [counted for update in held if (counted := _since_tag_creation(update, created_at)) is not None]
        )

    async def add_update(self, update: SpendUpdateQueueItem):
        """Enqueue an update to the spend update queue"""
        verbose_proxy_logger.debug("Adding update to queue: %s", update)
        await self.update_queue.put(update)

        # if the queue is full, aggregate the updates
        if self.update_queue.qsize() >= self.MAX_SIZE_IN_MEMORY_QUEUE:
            verbose_proxy_logger.warning(
                "Spend update queue is full. Aggregating all entries in queue to concatenate entries."
            )
            await self.aggregate_queue_updates()
        await self._emit_new_item_added_to_queue_event(queue_size=self.update_queue.qsize())

    async def requeue_transactions(self, transactions: DBSpendUpdateTransactions) -> None:
        """Put spend that was not saved back on the queue"""
        for entity_type, dict_key in _DICT_KEY_BY_ENTITY_TYPE.items():
            rows = transactions.get(dict_key)
            if rows is None:
                continue
            for entity_id, response_cost in rows.items():
                await self.add_update(
                    SpendUpdateQueueItem(entity_type=entity_type, entity_id=entity_id, response_cost=response_cost)
                )

    async def aggregate_queue_updates(self):
        """Concatenate all updates in the queue to reduce the size of in-memory queue"""
        updates: Final[list[SpendUpdateQueueItem]] = await self.flush_all_updates_from_in_memory_queue()
        aggregated_updates: Final = self._get_aggregated_spend_update_queue_item(updates)
        for update in aggregated_updates:
            await self.update_queue.put(update)
        await self._emit_new_item_added_to_queue_event(queue_size=self.update_queue.qsize())

    def _get_aggregated_spend_update_queue_item(
        self, updates: list[SpendUpdateQueueItem]
    ) -> list[SpendUpdateQueueItem]:
        """
        This is used to reduce the size of the in-memory queue by aggregating updates by entity type + id


        Aggregate updates by entity type + id

        eg.

        ```
        [
            {
                "entity_type": "user",
                "entity_id": "123",
                "response_cost": 100
            },
            {
                "entity_type": "user",
                "entity_id": "123",
                "response_cost": 200
            }
        ]

        ```

        becomes

        ```

        [
            {
                "entity_type": "user",
                "entity_id": "123",
                "response_cost": 300
            }
        ]

        ```
        """
        verbose_proxy_logger.debug(
            "Aggregating spend updates, current queue size: %s",
            self.update_queue.qsize(),
        )
        aggregated_spend_updates: Final[list[SpendUpdateQueueItem]] = []

        _in_memory_map: Final[dict[str, SpendUpdateQueueItem]] = {}
        """
        Used for combining several updates into a single update
        Key=entity_type:entity_id
        Value=SpendUpdateQueueItem
        """
        # one time per charge, so a tag created between two merged requests is only charged for the later one
        tag_charges: Final[dict[str, list[tuple[datetime | None, float]]]] = {}  # mutable-ok: local accumulator
        for update in updates:
            _key = f"{update.get('entity_type')}:{update.get('entity_id')}"
            if _key not in _in_memory_map:
                # avoid mutating caller-owned dicts while aggregating queue entries
                _in_memory_map[_key] = update.copy()
            else:
                current_cost = _in_memory_map[_key].get("response_cost", 0) or 0
                update_cost = update.get("response_cost", 0) or 0
                _in_memory_map[_key]["response_cost"] = current_cost + update_cost
            if update.get("entity_type") == Litellm_EntityType.TAG:
                tag_charges.setdefault(_key, []).extend(_charges(update))

        for _key, update in _in_memory_map.items():
            aggregated_spend_updates.append(
                {**update, "charges": tuple(tag_charges[_key])} if _key in tag_charges else update
            )

        verbose_proxy_logger.debug("Aggregated spend updates: %s", aggregated_spend_updates)
        return aggregated_spend_updates

    def get_aggregated_db_spend_update_transactions(
        self, updates: list[SpendUpdateQueueItem]
    ) -> DBSpendUpdateTransactions:
        """Aggregate updates by entity type."""
        # Initialize all transaction lists as empty dicts
        db_spend_update_transactions: Final = DBSpendUpdateTransactions(
            user_list_transactions={},
            end_user_list_transactions={},
            key_list_transactions={},
            team_list_transactions={},
            team_member_list_transactions={},
            org_list_transactions={},
            org_member_list_transactions={},
            project_list_transactions={},
            tag_list_transactions={},
            agent_list_transactions={},
            model_access_group_list_transactions={},
            customer_org_list_transactions={},
            customer_team_list_transactions={},
            customer_member_list_transactions={},
            **(
                {
                    "app_list_transactions": dict[str, float](),
                    "app_group_list_transactions": dict[str, float](),
                    "app_group_customer_org_list_transactions": dict[str, float](),
                    "app_customer_org_list_transactions": dict[str, float](),
                    "app_customer_member_list_transactions": dict[str, float](),
                }
                if any(
                    update.get("entity_type")
                    in (
                        Litellm_EntityType.APP,
                        Litellm_EntityType.APP_GROUP,
                        Litellm_EntityType.APP_GROUP_CUSTOMER_ORG,
                        Litellm_EntityType.APP_CUSTOMER_ORG,
                        Litellm_EntityType.APP_CUSTOMER_MEMBER,
                    )
                    for update in updates
                )
                else {}
            ),
        )

        for update in updates:
            entity_type = update.get("entity_type")
            entity_id = update.get("entity_id") or ""
            response_cost = update.get("response_cost") or 0

            if entity_type is None:
                verbose_proxy_logger.debug(
                    "Skipping update spend for update: %s, because entity_type is None",
                    update,
                )
                continue

            dict_key = _DICT_KEY_BY_ENTITY_TYPE.get(entity_type)
            if dict_key is None:
                verbose_proxy_logger.debug(
                    "Skipping update spend for update: %s, because entity_type is not in _DICT_KEY_BY_ENTITY_TYPE",
                    update,
                )
                continue  # Skip unknown entity types

            # Type-safe access using if/elif statements
            if dict_key == "user_list_transactions":
                transactions_dict = db_spend_update_transactions["user_list_transactions"]
            elif dict_key == "end_user_list_transactions":
                transactions_dict = db_spend_update_transactions["end_user_list_transactions"]
            elif dict_key == "key_list_transactions":
                transactions_dict = db_spend_update_transactions["key_list_transactions"]
            elif dict_key == "team_list_transactions":
                transactions_dict = db_spend_update_transactions["team_list_transactions"]
            elif dict_key == "team_member_list_transactions":
                transactions_dict = db_spend_update_transactions["team_member_list_transactions"]
            elif dict_key == "org_list_transactions":
                transactions_dict = db_spend_update_transactions["org_list_transactions"]
            elif dict_key == "org_member_list_transactions":
                transactions_dict = db_spend_update_transactions["org_member_list_transactions"]
            elif dict_key == "project_list_transactions":
                transactions_dict = db_spend_update_transactions["project_list_transactions"]
            elif dict_key == "tag_list_transactions":
                transactions_dict = db_spend_update_transactions["tag_list_transactions"]
            elif dict_key == "agent_list_transactions":
                transactions_dict = db_spend_update_transactions["agent_list_transactions"]
            elif dict_key == "model_access_group_list_transactions":
                transactions_dict = db_spend_update_transactions["model_access_group_list_transactions"]
            elif dict_key == "customer_org_list_transactions":
                transactions_dict = db_spend_update_transactions["customer_org_list_transactions"]
            elif dict_key == "customer_team_list_transactions":
                transactions_dict = db_spend_update_transactions["customer_team_list_transactions"]
            elif dict_key == "customer_member_list_transactions":
                transactions_dict = db_spend_update_transactions["customer_member_list_transactions"]
            elif dict_key == "app_group_list_transactions":
                transactions_dict = db_spend_update_transactions.get("app_group_list_transactions")
            elif dict_key == "app_group_customer_org_list_transactions":
                transactions_dict = db_spend_update_transactions.get("app_group_customer_org_list_transactions")
            elif dict_key == "app_list_transactions":
                transactions_dict = db_spend_update_transactions.get("app_list_transactions")
            elif dict_key == "app_customer_org_list_transactions":
                transactions_dict = db_spend_update_transactions.get("app_customer_org_list_transactions")
            elif dict_key == "app_customer_member_list_transactions":
                transactions_dict = db_spend_update_transactions.get("app_customer_member_list_transactions")
            else:
                continue

            if transactions_dict is None:
                transactions_dict = {}

                # type ignore: dict_key is guaranteed to be one of "one of ("user_list_transactions", "end_user_list_transactions", "key_list_transactions", "team_list_transactions", "team_member_list_transactions", "org_list_transactions")"
                db_spend_update_transactions[dict_key] = transactions_dict

            if entity_id not in transactions_dict:
                transactions_dict[entity_id] = 0

            transactions_dict[entity_id] += response_cost or 0

        return db_spend_update_transactions

    async def _emit_new_item_added_to_queue_event(
        self,
        queue_size: int | None = None,
    ):
        asyncio.create_task(
            service_logger_obj.async_service_success_hook(
                service=ServiceTypes.IN_MEMORY_SPEND_UPDATE_QUEUE,
                duration=0,
                call_type="_emit_new_item_added_to_queue_event",
                event_metadata={
                    "gauge_labels": ServiceTypes.IN_MEMORY_SPEND_UPDATE_QUEUE,
                    "gauge_value": queue_size,
                },
            )
        )
