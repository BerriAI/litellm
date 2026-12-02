"""
Module responsible for

1. Writing spend increments to either in memory list of transactions or to redis
2. Reading increments from redis or in memory list of transactions and committing them to db
"""

import asyncio
import copy
import dataclasses
import json
import os
import random
import time
import uuid
from collections.abc import AsyncGenerator, Callable, Coroutine, Iterable, Mapping, Sequence
from contextlib import asynccontextmanager
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from functools import reduce
from types import MappingProxyType, TracebackType
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol, TypeAlias, TypeVar, cast, overload
from urllib.parse import quote, unquote

from pydantic import ConfigDict, TypeAdapter, ValidationError
from typing_extensions import LiteralString, ReadOnly, TypedDict

import litellm
from litellm._internal_context import service_target, with_service_target
from litellm._logging import verbose_proxy_logger
from litellm.accounting.metrics import Cadence
from litellm.caching import RedisCache
from litellm.constants import (
    BILLED_RETRY_ATTEMPT_METADATA_KEY,
    DB_DAILY_TAG_SPEND_UPDATE_JOB_NAME,
    DB_SPEND_UPDATE_JOB_NAME,
    INTERNAL_CALL_ORIGIN_METADATA_KEY,
)
from litellm.litellm_core_utils.batch_utils import BATCH_COST_REQUEST_ID_SUFFIX
from litellm.litellm_core_utils.core_helpers import as_str_mapping, finite_cost, require_attributes, single_log_line
from litellm.litellm_core_utils.litellm_logging import coerce_model_access_groups
from litellm.litellm_core_utils.llm_cost_calc.guardrail_cost import guardrail_share_of_spend
from litellm.litellm_core_utils.safe_json_loads import safe_json_loads
from litellm.proxy._types import (
    DB_RETRY_SAFE_ERROR_TYPES,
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
    SpendLogsMetadata,
    SpendLogsPayload,
    SpendUpdateQueueItem,
    ToolDiscoveryQueueItem,
)
from litellm.proxy.common_utils.user_api_key_cache import AUTH_OBJECTS_TARGET
from litellm.proxy.db.daily_spend_bulk_upsert import (
    DAILY_SPEND_TABLES,
    build_bulk_upsert,
    conflict_key,
    daily_spend_entity_ids,
    merge_by_conflict_key,
)
from litellm.proxy.db.db_span import db_span
from litellm.proxy.db.db_transaction_queue.daily_spend_update_queue import (
    DailySpendUpdateQueue,
)
from litellm.proxy.db.db_transaction_queue.pod_lock_manager import PodLockManager
from litellm.proxy.db.db_transaction_queue.redis_update_buffer import RedisUpdateBuffer
from litellm.proxy.db.db_transaction_queue.spend_update_queue import SpendUpdateQueue
from litellm.proxy.db.db_transaction_queue.tool_discovery_queue import (
    ToolDiscoveryQueue,
)
from litellm.proxy.db.db_transaction_queue.window_spend_update_queue import (
    WindowSpendTransaction,
    WindowSpendUpdateQueue,
)
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler, db_write_failure_is_requeue_safe
from litellm.proxy.db.model_usage_rollup import build_model_usage_transaction, utc_date_from_start_time
from litellm.proxy.db.request_error_tracking import request_error_accumulator
from litellm.proxy.db.rollup_lock_timeout import apply_rollup_lock_timeout
from litellm.proxy.route_llm_request import spend_endpoint
from litellm.proxy.spend_tracking.agent_budget import AgentBudgetStore
from litellm.proxy.spend_tracking.ai_tool_budget import (
    AI_TOOL_SPEND_KEY,
    AI_TOOL_WINDOW_KEY,
    AIToolBudgetStore,
    ai_tool_counter,
    ai_tool_spend_key,
    ai_tool_window_counter,
    ai_tool_window_key,
    alert_ai_tool_budget,
    spend_ai_tool_id,
)
from litellm.proxy.spend_tracking.compression_savings import (
    extract_compression_saved_tokens,
)
from litellm.proxy.spend_tracking.customer_budget_alerts import CustomerBudgetAlerting
from litellm.proxy.spend_tracking.customer_cache_cost import recorded_customer_cache_cost
from litellm.proxy.spend_tracking.customer_cost_margin import customer_margin_share_of_spend
from litellm.proxy.spend_tracking.savings import (
    compute_savings_spend,
    extract_cache_creation_tokens,
    extract_cache_read_tokens,
    marks_gateway_injection,
)
from litellm.proxy.spend_tracking.session_spend_total import SessionSpendTotals
from litellm.proxy.spend_tracking.spend_log_error_logger import spend_log_error
from litellm.proxy.spend_tracking.spend_logs_ledger_setting import spend_logs_ledger_enabled
from litellm.redis.stores.auth_cache import AuthObject
from litellm.repositories.chunked_in import find_many_in
from litellm.repositories.prisma_protocols import BatchTable
from litellm.responses.streaming_iterator import spawn_logging_task
from litellm.types.proxy.auth.customer_hierarchy import (
    CustomerHierarchyIds,
    customer_budget_scopes_from_request,
    customer_hierarchy_ids_from_request,
)
from litellm.types.utils import CallTypes
from litellm.types.videos.utils import VIDEO_COST_REQUEST_ID_SUFFIX, VIDEO_STATUS_CALL_TYPES

if TYPE_CHECKING:
    from prisma.models import LiteLLM_TeamMembership, LiteLLM_TeamTable

    from litellm.accounting.projection import Contribution
    from litellm.proxy.db.autorouter_session_rollup import AutoRouterTurnTransaction
    from litellm.proxy.db.baseline_accounting import DailyBaselineAttribution
    from litellm.proxy.spend_tracking.budget_reservation import BudgetCounter
    from litellm.proxy.utils import PrismaClient, ProxyLogging
    from litellm.repositories.prisma_protocols import TableActions
    from litellm.router import Router
else:
    PrismaClient = Any
    ProxyLogging = Any


RESPONSES_SESSION_CALL_TYPES: Final = frozenset({CallTypes.responses.value, CallTypes.aresponses.value})
_SPEND_METADATA_ADAPTER: Final = TypeAdapter(Mapping[str, object])
_CALL_KWARG_VALUE: Final = TypeAdapter(object)
_JsonPayload: TypeAlias = Mapping[str, object] | Sequence[object] | str | int | float | bool | None
_JSON_VALUE_ADAPTER: Final[TypeAdapter[_JsonPayload]] = TypeAdapter(
    _JsonPayload, config=ConfigDict(strict=True, hide_input_in_errors=True)
)


def _parsed_request_tags(request_tags: object) -> Iterable[object] | TypeError | None:
    if isinstance(request_tags, list):
        return request_tags
    if not isinstance(request_tags, str):
        return None
    parsed: Final = _JSON_VALUE_ADAPTER.validate_python(safe_json_loads(request_tags, default=[]))
    if not parsed:
        verbose_proxy_logger.debug("Failed to parse request_tags JSON: %s", request_tags)
        return None
    if isinstance(parsed, (Sequence, Mapping)):
        return parsed
    return TypeError(f"'{type(parsed).__name__}' object is not iterable")


def _turn_chains_through_the_db(payload: Mapping[str, object], llm_router: "Router | None") -> bool:
    """A Responses turn the chat-completions bridge replays from its spend log on the next `previous_response_id`.

    Native Responses providers hold the conversation themselves, so their rows can wait for the batch write.
    A row with no router deployment behind it is treated as bridged, which keeps today's immediate flush.
    A native Foundry model router row is written at once too, as when every router turn was bridged,
    because its follow-up can land on a router entry in the same group that still bridges.
    """
    if payload.get("call_type") not in RESPONSES_SESSION_CALL_TYPES:
        return False
    from litellm.llms.azure_ai.common_utils import is_foundry_v1_model_router
    from litellm.responses.main import answered_by_the_chat_bridge, provider_stores_the_conversation

    if answered_by_the_chat_bridge(payload.get("request_id")):
        return True
    model_id: Final = payload.get("model_id")
    deployment: Final = (
        llm_router.registry().deployment(model_id) if llm_router is not None and isinstance(model_id, str) else None
    )
    if deployment is None:
        return True
    litellm_params: Final = deployment.litellm_params
    if is_foundry_v1_model_router(litellm_params.model, litellm_params.api_base) and (
        litellm.get_llm_provider(model=litellm_params.model, custom_llm_provider=litellm_params.custom_llm_provider)[1]
        == "azure_ai"
    ):
        return True
    return not provider_stores_the_conversation(
        litellm_params.model,
        litellm_params.custom_llm_provider,
        {
            "use_chat_completions_api": litellm_params.use_chat_completions_api,
            "model_info": deployment.model_info.model_dump(),
            "api_base": litellm_params.api_base,
        },
    )


def _org_member_transaction_key(org_id: str, user_id: str) -> str:
    return f"organization_id::{quote(org_id, safe='')}::user_id::{quote(user_id, safe='')}"


ACCOUNTING_LEDGER_KWARG: Final = "accounting_ledger"


def _persistable_api_key(token: str | None, logged_api_key: str) -> str | None:
    from litellm.litellm_core_utils.litellm_logging import is_valid_sha256_hash
    from litellm.proxy.spend_tracking.spend_tracking_utils import redact_logged_api_key

    if token is None or token == logged_api_key or is_valid_sha256_hash(token):
        return token
    return redact_logged_api_key(token)


async def _track_guardrail_usage_of_cost_row(
    payload: SpendLogsPayload, prisma_client: "PrismaClient", disable_spend_logs: bool
) -> None:
    """A job's cost row skips the spend log queue, so its guardrail runs are counted here instead of at the flush."""
    if disable_spend_logs:
        return
    from litellm.proxy.guardrails.usage_tracking import process_spend_logs_guardrail_usage

    try:
        await process_spend_logs_guardrail_usage(prisma_client=prisma_client, logs_to_process=(payload,))
    except Exception as e:  # noqa: BLE001  # guardrail usage is best effort, as at the spend log flush
        verbose_proxy_logger.warning(
            "Guardrail usage tracking failed for spend row %s (non-fatal): %s", payload["request_id"], e
        )


def _is_settle_once_cost_row(payload: Mapping[str, object]) -> bool:
    """A poll of a job whose cost is charged once, by the first poll that sees it, however often it is polled.

    A batch's cost is known only when a retrieve sees it finished (LIT-7048). A video's cost is
    charged at create by the built-in providers, but a custom provider may report it on the
    status poll that sees the video completed. Only a row carrying the job's cost suffix settles
    the job, so a poll that pays only its guardrails, under an id that client call ids cannot
    turn into the job's, is charged like any other request.
    """
    if payload.get("status") != "success":
        return False
    call_type: Final = payload.get("call_type")
    request_id: Final = payload.get("request_id")
    if not isinstance(request_id, str):
        return False
    if call_type == CallTypes.aretrieve_batch.value:
        return request_id.endswith(BATCH_COST_REQUEST_ID_SUFFIX)
    return call_type in VIDEO_STATUS_CALL_TYPES and request_id.endswith(VIDEO_COST_REQUEST_ID_SUFFIX)


_COST_CLAIM_FIELDS: Final = frozenset({"request_id", "call_type", "spend", "startTime", "endTime", "status"})


def legacy_cost_receipt(payload: Mapping[str, object]) -> Mapping[str, object]:
    return MappingProxyType({field: value for field, value in payload.items() if field in _COST_CLAIM_FIELDS})


def _cost_row_to_write(payload: SpendLogsPayload, disable_spend_logs: bool) -> Mapping[str, object]:
    """Reduce a job's cost row to what tells its polls apart when logging is off.

    A legacy proxy run with spend logs disabled still needs one row per job to charge it once,
    so the row is written either way, but it carries no request of its own: no metadata,
    no requester IP, no key, model, or token counts (LIT-7048). A ledger batch is deduplicated
    by its delivery row instead, so it writes no local row when logging is off.
    """
    if disable_spend_logs is False:
        return payload
    if "accounting_payload" in payload:
        return {
            "request_id": payload["request_id"],
            "call_type": payload["call_type"],
            "accounting_payload": payload["accounting_payload"],
            "accounting_log_disabled": True,
        }
    return legacy_cost_receipt(payload)


class _SpendIncrement(TypedDict):
    increment: ReadOnly[float]


class _MemberSpendRow(TypedDict):
    user_id: ReadOnly[str]
    team_id: ReadOnly[str]
    cost: ReadOnly[float]


class SpendUpsertTable(Protocol):
    def upsert(self, *, where: Mapping[str, object], data: Mapping[str, object]) -> None: ...


class _SpendBatch(Protocol):
    @property
    def litellm_usertable(self) -> BatchTable: ...

    @property
    def litellm_endusertable(self) -> SpendUpsertTable: ...

    @property
    def litellm_dailymodelusage(self) -> SpendUpsertTable: ...

    def execute_raw(self, query: LiteralString, *args: object) -> None: ...

    @property
    def litellm_verificationtoken(self) -> BatchTable: ...

    @property
    def litellm_teamtable(self) -> BatchTable: ...

    @property
    def litellm_teammembership(self) -> BatchTable: ...

    @property
    def litellm_organizationtable(self) -> BatchTable: ...

    @property
    def litellm_organizationmembership(self) -> BatchTable: ...

    @property
    def litellm_projecttable(self) -> BatchTable: ...

    @property
    def litellm_tagtable(self) -> BatchTable: ...

    @property
    def litellm_agentstable(self) -> BatchTable: ...

    @property
    def litellm_modelaccessgroupbudgettable(self) -> BatchTable: ...

    @property
    def litellm_customerorganizationtable(self) -> BatchTable: ...

    @property
    def litellm_customerteamtable(self) -> BatchTable: ...

    @property
    def litellm_customermembertable(self) -> BatchTable: ...


class _AppSpendBatch(Protocol):
    @property
    def litellm_appgrouptable(self) -> BatchTable: ...

    @property
    def litellm_appgroupcustomerorgtable(self) -> BatchTable: ...

    @property
    def litellm_apptable(self) -> BatchTable: ...

    @property
    def litellm_appcustomerorgtable(self) -> BatchTable: ...

    @property
    def litellm_appcustomermembertable(self) -> BatchTable: ...


_EntitySpendTable: TypeAlias = Literal[
    "litellm_tagtable", "litellm_agentstable", "litellm_modelaccessgroupbudgettable", "litellm_projecttable"
]


_ENTITY_SPEND_TABLES: Final[Mapping[_EntitySpendTable, Callable[[_SpendBatch], BatchTable]]] = MappingProxyType(
    {
        "litellm_tagtable": lambda batcher: batcher.litellm_tagtable,
        "litellm_agentstable": lambda batcher: batcher.litellm_agentstable,
        "litellm_modelaccessgroupbudgettable": lambda batcher: batcher.litellm_modelaccessgroupbudgettable,
        "litellm_projecttable": lambda batcher: batcher.litellm_projecttable,
    }
)


def _entity_spend_table(batcher: _SpendBatch, table_accessor: _EntitySpendTable) -> BatchTable:
    return _ENTITY_SPEND_TABLES[table_accessor](batcher)


class SpendBatchManager(Protocol):
    async def __aenter__(self) -> _SpendBatch: ...

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
        /,
    ) -> bool | None: ...


class _AIToolSpendDatabase(Protocol):
    @property
    def litellm_teamtable(self) -> "TableActions[LiteLLM_TeamTable]": ...

    @property
    def litellm_teammembership(self) -> "TableActions[LiteLLM_TeamMembership]": ...

    @property
    def litellm_teamaitoolspend(self) -> "TableActions[object]": ...

    @property
    def litellm_teammemberaitoolspend(self) -> "TableActions[object]": ...


class _AIToolSpendBatch(Protocol):
    @property
    def litellm_teamaitoolspend(self) -> BatchTable: ...

    @property
    def litellm_teammemberaitoolspend(self) -> BatchTable: ...


class _SpendTransaction(Protocol):
    def batch_(self) -> SpendBatchManager: ...

    async def execute_raw(self, query: LiteralString, *args: object) -> int: ...


class _SpendTransactionManager(Protocol):
    async def __aenter__(self) -> _SpendTransaction: ...

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
        /,
    ) -> bool | None: ...


_DailySpendTransactionT = TypeVar("_DailySpendTransactionT", bound=BaseDailySpendTransaction)


class _DailySpendCommit(Protocol[_DailySpendTransactionT]):
    async def __call__(
        self,
        *,
        n_retry_times: int,
        prisma_client: PrismaClient,
        proxy_logging_obj: ProxyLogging,
        daily_spend_transactions: dict[str, _DailySpendTransactionT],
    ) -> None: ...


_SpendTableName = Literal[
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
    "ai_tool_list_transactions",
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
_SPEND_TABLE_COMMIT_ORDER: Final[tuple[_SpendTableName, ...]] = (
    "org_list_transactions",
    "org_member_list_transactions",
    "team_list_transactions",
    "user_list_transactions",
    "end_user_list_transactions",
    "team_member_list_transactions",
    "ai_tool_list_transactions",
    "key_list_transactions",
    "project_list_transactions",
    "tag_list_transactions",
    "model_access_group_list_transactions",
    "agent_list_transactions",
    "app_group_list_transactions",
    "app_group_customer_org_list_transactions",
    "app_list_transactions",
    "app_customer_org_list_transactions",
    "app_customer_member_list_transactions",
    "customer_org_list_transactions",
    "customer_team_list_transactions",
    "customer_member_list_transactions",
)


@dataclasses.dataclass(frozen=True, slots=True)
class _CustomerHierarchyLevel:
    transactions: _SpendTableName
    table: str
    batch_table: Callable[[_SpendBatch], BatchTable]
    id_column: str
    customer_column: str | None = None


_CUSTOMER_HIERARCHY_LEVELS: Final = (
    _CustomerHierarchyLevel(
        "app_group_list_transactions",
        "LiteLLM_AppGroupTable",
        lambda batcher: require_attributes(batcher, _AppSpendBatch, "litellm_appgrouptable").litellm_appgrouptable,
        "app_group_id",
    ),
    _CustomerHierarchyLevel(
        "app_group_customer_org_list_transactions",
        "LiteLLM_AppGroupCustomerOrgTable",
        lambda batcher: (
            require_attributes(
                batcher, _AppSpendBatch, "litellm_appgroupcustomerorgtable"
            ).litellm_appgroupcustomerorgtable
        ),
        "app_group_id",
        "customer_org_id",
    ),
    _CustomerHierarchyLevel(
        "app_list_transactions",
        "LiteLLM_AppTable",
        lambda batcher: require_attributes(batcher, _AppSpendBatch, "litellm_apptable").litellm_apptable,
        "app_id",
    ),
    _CustomerHierarchyLevel(
        "app_customer_org_list_transactions",
        "LiteLLM_AppCustomerOrgTable",
        lambda batcher: (
            require_attributes(batcher, _AppSpendBatch, "litellm_appcustomerorgtable").litellm_appcustomerorgtable
        ),
        "app_id",
        "customer_org_id",
    ),
    _CustomerHierarchyLevel(
        "app_customer_member_list_transactions",
        "LiteLLM_AppCustomerMemberTable",
        lambda batcher: (
            require_attributes(batcher, _AppSpendBatch, "litellm_appcustomermembertable").litellm_appcustomermembertable
        ),
        "app_id",
        "customer_member_id",
    ),
    _CustomerHierarchyLevel(
        "customer_org_list_transactions",
        "LiteLLM_CustomerOrganizationTable",
        lambda batcher: batcher.litellm_customerorganizationtable,
        "customer_org_id",
    ),
    _CustomerHierarchyLevel(
        "customer_team_list_transactions",
        "LiteLLM_CustomerTeamTable",
        lambda batcher: batcher.litellm_customerteamtable,
        "customer_team_id",
    ),
    _CustomerHierarchyLevel(
        "customer_member_list_transactions",
        "LiteLLM_CustomerMemberTable",
        lambda batcher: batcher.litellm_customermembertable,
        "customer_member_id",
    ),
)


def _customer_spend_where(level: _CustomerHierarchyLevel, entity_id: str) -> Mapping[str, str]:
    if level.customer_column is None:
        return {level.id_column: entity_id}
    app_id, _, customer_id = entity_id.partition(":")
    return {level.id_column: app_id, level.customer_column: customer_id}


def _spend_tables_left_to_send(
    transactions: DBSpendUpdateTransactions,
    committed: Sequence[_SpendTableName],
    failure: Exception,
) -> DBSpendUpdateTransactions | None:
    in_flight: Final[_SpendTableName | None] = (
        _SPEND_TABLE_COMMIT_ORDER[len(committed)] if len(committed) < len(_SPEND_TABLE_COMMIT_ORDER) else None
    )
    dropped: Final[frozenset[_SpendTableName]] = (
        frozenset() if in_flight is None or db_write_failure_is_requeue_safe(failure) else frozenset({in_flight})
    )
    if dropped and in_flight is not None:
        spend_log_error(
            "Spend tracking - dropped %d %s increments: the failed statement may have applied or the "
            "database refused the data, so re-sending it is not safe. Error: %s",
            len(cast(dict[str, dict[str, float] | None], transactions).get(in_flight) or ()),
            in_flight,
            str(failure),
            exc=failure,
        )
    remaining: Final = {
        name: (None if name in committed or name in dropped else txns) for name, txns in transactions.items()
    }
    return cast(DBSpendUpdateTransactions, remaining) if any(remaining.values()) else None


class _SpendRestore(TypedDict, total=False):
    db_spend_update_transactions: ReadOnly[DBSpendUpdateTransactions]
    daily_spend_update_transactions: ReadOnly[Mapping[str, BaseDailySpendTransaction]]
    daily_team_spend_update_transactions: ReadOnly[Mapping[str, BaseDailySpendTransaction]]
    daily_org_spend_update_transactions: ReadOnly[Mapping[str, BaseDailySpendTransaction]]
    daily_end_user_spend_update_transactions: ReadOnly[Mapping[str, BaseDailySpendTransaction]]
    daily_agent_spend_update_transactions: ReadOnly[Mapping[str, BaseDailySpendTransaction]]
    daily_customer_member_spend_update_transactions: ReadOnly[Mapping[str, BaseDailySpendTransaction]]
    window_spend_update_transactions: ReadOnly[Sequence[WindowSpendTransaction]]


def _merged_spend_restore(first: _SpendRestore, second: _SpendRestore) -> _SpendRestore:
    return {**first, **second}


def _report_spend_update_step_failure(step_name: str, *, payload: Mapping[str, object], exc: Exception) -> None:
    spend_log_error(
        "Spend tracking - %s failed, this request is missing from that spend rollup. request_id=%s api_key=%s",
        step_name,
        payload.get("request_id"),
        payload.get("api_key"),
        exc=exc,
    )


_EMPTY_SPEND_LOG_METADATA: Final = cast(SpendLogsMetadata, MappingProxyType({}))  # cast-ok: empty read-only metadata


def _parse_spend_log_metadata(payload: Mapping[str, object]) -> SpendLogsMetadata:
    """Malformed metadata costs the request its metadata-derived fields, never its daily rollup row."""
    raw: Final = payload.get("metadata")
    if not isinstance(raw, str):
        return _EMPTY_SPEND_LOG_METADATA
    try:
        parsed: Final[SpendLogsMetadata] = json.loads(raw)
    except json.JSONDecodeError as e:
        spend_log_error(
            "Spend tracking - unreadable spend log metadata, rollups for this request are written without "
            "metadata-derived fields. request_id=%s api_key=%s",
            payload.get("request_id"),
            payload.get("api_key"),
            exc=e,
        )
        return _EMPTY_SPEND_LOG_METADATA
    return parsed


def _is_billed_retry_attempt(metadata: SpendLogsMetadata) -> bool:
    """An earlier billed retry attempt's own spend row, not a request the caller sent."""
    return BILLED_RETRY_ATTEMPT_METADATA_KEY in metadata and metadata[BILLED_RETRY_ATTEMPT_METADATA_KEY] is True


def _timed_request_duration_ms(
    payload: Mapping[str, object],
    request_status: Literal["success", "failure"],
    is_internal_call: bool,
) -> int | None:
    if is_internal_call or request_status != "success":
        return None
    duration_ms: Final = payload.get("request_duration_ms")
    if not isinstance(duration_ms, int) or duration_ms < 0:
        return None
    return duration_ms


_ENTITY_SPEND_MODELS: Final[Mapping[_EntitySpendTable, str]] = MappingProxyType(
    {
        "litellm_tagtable": "LiteLLM_TagTable",
        "litellm_agentstable": "LiteLLM_AgentsTable",
        "litellm_modelaccessgroupbudgettable": "LiteLLM_ModelAccessGroupBudgetTable",
        "litellm_projecttable": "LiteLLM_ProjectTable",
    }
)


@asynccontextmanager
async def _spend_update_tx(
    prisma_client: PrismaClient,
    table: str,
    call_type: str = "commit_spend_updates",
    outer_transaction: _SpendTransaction | None = None,
) -> AsyncGenerator[_SpendTransaction]:
    if outer_transaction is not None:
        yield outer_transaction
        return
    tx: Final[_SpendTransactionManager] = prisma_client.db.tx(timeout=timedelta(seconds=60))
    async with db_span(call_type, table), tx as transaction:
        await apply_rollup_lock_timeout(transaction)
        yield transaction


_daily_spend_commit_started: Final[ContextVar[asyncio.Event | None]] = ContextVar(
    "_daily_spend_commit_started", default=None
)


def _mark_daily_spend_commit_started() -> None:
    started: Final = _daily_spend_commit_started.get()
    if started is not None:
        started.set()


def _mark_daily_spend_commit_finished() -> None:
    started: Final = _daily_spend_commit_started.get()
    if started is not None:
        started.clear()


def _start_daily_spend_commit(
    commit_started: asyncio.Event, commit: Callable[[], Coroutine[object, object, None]]
) -> "asyncio.Task[None]":
    token: Final = _daily_spend_commit_started.set(commit_started)
    try:
        return asyncio.ensure_future(commit())
    finally:
        _daily_spend_commit_started.reset(token)


def _track_interrupted_commit(commits: set[asyncio.Task[None]], settle: Coroutine[object, object, None]) -> None:
    task: Final = asyncio.ensure_future(settle)
    commits.add(task)
    task.add_done_callback(commits.discard)


async def _settle_interrupted_commits(commits: set[asyncio.Task[None]]) -> None:
    while commits:
        await asyncio.wait(tuple(commits))


async def _restore_tag_spend_the_commit_left_behind(
    commit_task: "asyncio.Task[None]",
    redis_update_buffer: RedisUpdateBuffer,
    transactions: dict[str, DailyTagSpendTransaction],
) -> None:
    await asyncio.wait({commit_task})
    if commit_task.cancelled() or commit_task.exception() is None:
        return
    await redis_update_buffer.restore_transactions_to_redis(
        daily_tag_spend_update_transactions=transactions,
    )


async def _requeue_daily_spend_the_commit_left_behind(
    commit_task: "asyncio.Task[None]",
    queue: DailySpendUpdateQueue,
    entity_type: str,
    transactions: dict[str, BaseDailySpendTransaction],
) -> None:
    await asyncio.wait({commit_task})
    if commit_task.cancelled() or not transactions:
        return
    failure: Final = commit_task.exception()
    if failure is None:
        return
    spend_log_error(
        "Spend tracking - daily %s spend commit interrupted by shutdown failed. Re-queued %d rows for the "
        "shutdown flush. Error: %s",
        entity_type,
        len(transactions),
        str(failure),
        exc=failure,
    )
    await queue.add_update(transactions)


# The per-team advisory lock the team endpoints hold while changing a roster (TEAM_ADVISORY_LOCK_SQL),
# so the roster check below cannot interleave with their writes. A row lock would deadlock with the
# access-group endpoints, which lock a team row after an access-group lock.
_TEAM_ADVISORY_LOCK_SQL: Final = "SELECT pg_advisory_xact_lock(hashtext($1)) IS NULL AS locked"

# One statement adds every member's cost to their membership row. A missing row is created only
# while the user is still on the team's roster, so a spend flush landing after a removal never
# recreates the member. The rows travel as one JSON document, not as a numeric array: Prisma
# types a raw array parameter from the first batch a connection sees, so after an all-$0 batch
# (integers) every later fractional batch on that connection failed with "improper binary format".
# total_spend is floored at spend before adding: rows written before total_spend existed (migration
# 20260421135425, default 0) carry their history only in spend, so a plain increment keeps them behind forever.
_TEAM_MEMBER_SPEND_SQL: Final = """
INSERT INTO "LiteLLM_TeamMembership" (user_id, team_id, spend, total_spend)
SELECT member.user_id, member.team_id, member.cost, member.cost
FROM jsonb_to_recordset($1::jsonb) AS member(user_id text, team_id text, cost float8)
WHERE EXISTS (
    SELECT 1 FROM "LiteLLM_TeamTable" t
    WHERE t.team_id = member.team_id
      AND t.members_with_roles @> jsonb_build_array(jsonb_build_object('user_id', member.user_id))
)
   OR EXISTS (
    SELECT 1 FROM "LiteLLM_TeamMembership" m
    WHERE m.user_id = member.user_id AND m.team_id = member.team_id
)
ON CONFLICT (user_id, team_id) DO UPDATE
SET spend = "LiteLLM_TeamMembership".spend + EXCLUDED.spend,
    total_spend = GREATEST("LiteLLM_TeamMembership".total_spend, "LiteLLM_TeamMembership".spend) + EXCLUDED.total_spend
"""


async def _write_ai_tool_spend(transaction: _SpendTransaction, updates: Mapping[str, float]) -> None:
    database: Final = require_attributes(
        transaction,
        _AIToolSpendDatabase,
        "litellm_teamtable",
        "litellm_teammembership",
        "litellm_teamaitoolspend",
        "litellm_teammemberaitoolspend",
    )
    charges: Final = tuple(
        (AI_TOOL_SPEND_KEY.validate_json(key), updates[key]) for key in sorted(updates) if _is_lifetime_ai_tool_key(key)
    )
    team_ids: Final = (team_id for (team_id, _, _), _ in charges)
    teams: Final = await find_many_in(database.litellm_teamtable, "team_id", team_ids)
    member_keys: Final = tuple(
        {"team_id": team_id, "user_id": user_id} for (team_id, user_id, _), _ in charges if user_id is not None
    )
    members: Final = await database.litellm_teammembership.find_many(where={"OR": member_keys}) if member_keys else ()
    existing_teams: Final = frozenset(team.team_id for team in teams)
    existing_members: Final = frozenset((member.team_id, member.user_id) for member in members)
    team_rows: Final = tuple(
        {"team_id": team_id, "tool_id": tool_id}
        for (team_id, user_id, tool_id), _ in charges
        if user_id is None and team_id in existing_teams
    )
    member_rows: Final = tuple(
        {"team_id": team_id, "user_id": user_id, "tool_id": tool_id}
        for (team_id, user_id, tool_id), _ in charges
        if user_id is not None and (team_id, user_id) in existing_members
    )
    if team_rows:
        _ = await database.litellm_teamaitoolspend.create_many(data=team_rows, skip_duplicates=True)
    if member_rows:
        _ = await database.litellm_teammemberaitoolspend.create_many(data=member_rows, skip_duplicates=True)
    async with transaction.batch_() as batcher:
        tool_batch: Final = require_attributes(
            batcher, _AIToolSpendBatch, "litellm_teamaitoolspend", "litellm_teammemberaitoolspend"
        )
        for identity, cost in charges:
            _queue_ai_tool_lifetime_spend(tool_batch, identity, cost)
        for key in sorted(updates):
            if not _is_lifetime_ai_tool_key(key):
                _queue_ai_tool_window_spend(tool_batch, key, updates[key])


def _queue_ai_tool_lifetime_spend(
    batcher: _AIToolSpendBatch, identity: tuple[str, str | None, str], cost: float
) -> None:
    team_id, user_id, tool_id = identity
    table: Final = batcher.litellm_teamaitoolspend if user_id is None else batcher.litellm_teammemberaitoolspend
    where: Final = {"team_id": team_id, "tool_id": tool_id, **({"user_id": user_id} if user_id is not None else {})}
    table.update_many(where=where, data={"spend": {"increment": cost}})


def _queue_ai_tool_window_spend(batcher: _AIToolSpendBatch, key: str, cost: float) -> None:
    team_id, user_id, tool_id, duration, reset_at = AI_TOOL_WINDOW_KEY.validate_json(key)
    table: Final = batcher.litellm_teamaitoolspend if user_id is None else batcher.litellm_teammemberaitoolspend
    where: Final = {
        "team_id": team_id,
        "tool_id": tool_id,
        "budget_duration": duration,
        **({"user_id": user_id} if user_id is not None else {}),
    }
    table.update_many(where={**where, "window_end": reset_at}, data={"window_spend": {"increment": cost}})
    table.update_many(
        where={**where, "OR": ({"window_end": None}, {"window_end": {"lt": reset_at}})},
        data={"window_end": reset_at, "window_spend": cost},
    )


def _is_lifetime_ai_tool_key(key: str) -> bool:
    try:
        AI_TOOL_SPEND_KEY.validate_json(key)
    except ValidationError:
        return False
    return True


async def _increment_ai_tool_counter(prisma_client: PrismaClient, counter_key: str, spend: float) -> float | None:
    from litellm.proxy.db.spend_counter_reseed import SpendCounterReseed
    from litellm.proxy.proxy_server import increment_spend_counter, spend_counter_store

    try:
        await SpendCounterReseed.coalesced(prisma_client, spend_counter_store, counter_key, require_cache_warm=True)
        return await increment_spend_counter(counter_key, spend)
    except Exception:  # noqa: BLE001  # a counter outage must not prevent the durable spend update
        verbose_proxy_logger.exception("Failed to increment AI tool spend counter")
        return None


def _org_members_in_key_order(spend_by_member_key: Mapping[str, float]) -> tuple[tuple[tuple[str, str], float], ...]:
    """Sorted by the decoded (organization_id, user_id), the order every other writer locks these rows in, since
    the percent-encoded key does not sort the same way."""
    decoded: Final = (
        ((unquote(key.split("::")[1]), unquote(key.split("::")[3])), cost) for key, cost in spend_by_member_key.items()
    )
    return tuple(sorted(decoded))


def _charged_team_ids(updates: DBSpendUpdateTransactions) -> tuple[str, ...]:
    members: Final = updates.get("team_member_list_transactions") or {}
    return tuple(
        sorted(
            {*(updates.get("team_list_transactions") or {}), *(key.split("::")[1] for key in members)},
        )
    )


async def _write_team_member_spend(transaction: _SpendTransaction, spend_by_member_key: Mapping[str, float]) -> None:
    # key is "team_id::<value>::user_id::<value>"; locks are taken in sorted team_id order like the team endpoints
    rows: Final = sorted((key.split("::")[1], key.split("::")[3], cost) for key, cost in spend_by_member_key.items())
    for team_id in dict.fromkeys(team_id for team_id, _user_id, _cost in rows):
        _ = await transaction.execute_raw(_TEAM_ADVISORY_LOCK_SQL, team_id)
    members: Final = tuple(
        _MemberSpendRow(user_id=user_id, team_id=team_id, cost=cost) for team_id, user_id, cost in rows
    )
    _ = await transaction.execute_raw(_TEAM_MEMBER_SPEND_SQL, json.dumps(members))


def get_llm_router():
    """The proxy's router, or None outside a running proxy.

    Injected rather than imported where it is used, so the savings computation stays
    a pure function of its arguments and the caller owns where the router comes from.
    """
    try:
        from litellm.proxy.proxy_server import llm_router

        return llm_router
    except Exception:  # noqa: BLE001  # no proxy in scope; savings degrade to zero
        return None


class _DeploymentRegistry(Protocol):
    def deployment_dict(self, id: str) -> Mapping[str, object] | None: ...


class _DeploymentLookup(Protocol):
    def registry(self) -> _DeploymentRegistry: ...


def _served_model_access_groups(
    router: _DeploymentLookup | None,
    served_model_id: str | None,
) -> frozenset[str] | None:
    """Access groups declared by the deployment that actually served the request.

    None when the served deployment cannot be identified, in which case the set
    attributed at auth time stands unchanged.
    """
    if router is None or not served_model_id:
        return None
    deployment: Final = router.registry().deployment_dict(served_model_id)
    if deployment is None:
        return None
    model_info: Final = as_str_mapping(deployment.get("model_info"))
    if model_info is None:
        return None
    declared: Final = model_info.get("access_groups")
    if not isinstance(declared, (list, tuple)):
        return frozenset()
    return frozenset(group for group in declared if isinstance(group, str))


def debitable_model_access_groups(
    attributed: Sequence[str] | None,
    served_model_id: str | None,
    router: _DeploymentLookup | None,
) -> tuple[str, ...]:
    """Groups to debit: the set attributed at auth time, narrowed to those the served model belongs to.

    The router may fall back to a model outside the pool auth reserved against, so the
    attributed set is the hard upper bound: a group absent from it is never debited.
    """
    ordered: Final = coerce_model_access_groups(attributed)
    if not ordered:
        return ()
    served: Final = _served_model_access_groups(router=router, served_model_id=served_model_id)
    if served is None:
        return ordered
    return tuple(group for group in ordered if group in served)


def _billable_cost(response_cost: float | None, payload: SpendLogsPayload) -> float | None:
    billable_cost: Final = finite_cost(response_cost)
    if response_cost is not None and billable_cost is None:
        verbose_proxy_logger.warning(
            "Spend tracking - recording a non-finite response_cost=%s as 0 for request_id=%s",
            response_cost,
            single_log_line(payload["request_id"]),
        )
    return billable_cost


def _iso_timestamp(value: datetime | str) -> str:
    return value.isoformat() if isinstance(value, datetime) else value


class DBSpendUpdateWriter:
    """
    Module responsible for

    1. Writing spend increments to either in memory list of transactions or to redis
    2. Reading increments from redis or in memory list of transactions and committing them to db
    """

    def __init__(
        self,
        redis_cache: RedisCache | None = None,
        accounting_clock: Callable[[], float] = time.monotonic,
        session_spend_totals: SessionSpendTotals | None = None,
    ):
        self.redis_cache = redis_cache
        self.session_spend_totals: Final = session_spend_totals
        self.accounting_storage_checks = Cadence(accounting_clock)
        self.accounting_delay_alerts = Cadence(accounting_clock)
        self.redis_update_buffer = RedisUpdateBuffer(redis_cache=self.redis_cache)
        self.pod_lock_manager = PodLockManager()
        self.spend_update_queue = SpendUpdateQueue()
        self.tool_discovery_queue = ToolDiscoveryQueue()
        self.daily_spend_update_queue = DailySpendUpdateQueue()
        self.daily_team_spend_update_queue = DailySpendUpdateQueue()
        self.daily_end_user_spend_update_queue = DailySpendUpdateQueue()
        self.daily_agent_spend_update_queue = DailySpendUpdateQueue()
        self.daily_customer_member_spend_update_queue = DailySpendUpdateQueue()
        self.daily_org_spend_update_queue = DailySpendUpdateQueue()
        self.daily_tag_spend_update_queue = DailySpendUpdateQueue()
        self.window_spend_update_queue = WindowSpendUpdateQueue()
        self.interrupted_tag_commits: set[asyncio.Task[None]] = set()

    async def update_database(
        # LiteLLM management object fields
        self,
        token: str | None,
        user_id: str | None,
        end_user_id: str | None,
        team_id: str | None,
        org_id: str | None,
        # Completion object fields
        kwargs: dict[str, object] | None,
        completion_response: object,
        start_time: datetime,
        end_time: datetime,
        response_cost: float | None,
        project_id: str | None = None,
        customer_counters: "Sequence[BudgetCounter] | None" = None,
    ) -> bool:
        """Record the request's spend, answering whether its cost still needs charging.

        False only for a batch or video poll whose cost row another poll already wrote,
        so the caller leaves the key, team, and user counters alone (LIT-7048).
        """
        from litellm.proxy.proxy_server import (
            accounting_window_keys,
            customer_accounting_counters,
            disable_spend_logs,
            general_settings,  # pyright: ignore[reportUnknownVariableType]  # legacy proxy configuration is narrowed below
            litellm_proxy_budget_name,
            prisma_client,
        )
        from litellm.proxy.utils import ProxyUpdateSpend, hash_token

        proxy_settings: Final = cast(  # cast-ok: proxy settings use string keys
            Mapping[str, object], general_settings
        )
        use_ledger: Final = spend_logs_ledger_enabled(proxy_settings)
        request_fields: Final = _SPEND_METADATA_ADAPTER.validate_python(kwargs or {})
        customer_hierarchy: Final = customer_hierarchy_ids_from_request(request_fields)
        if kwargs is not None:
            kwargs[ACCOUNTING_LEDGER_KWARG] = use_ledger  # rebind-ok: spend counters leave ledger windows to the worker
        try:
            verbose_proxy_logger.debug(
                "Enters prisma db call, response_cost: %s, token: %s; user_id: %s; team_id: %s",
                response_cost,
                token,
                user_id,
                team_id,
            )
            if ProxyUpdateSpend.disable_spend_updates() is True:
                return True
            hashed_token: Final = (
                hash_token(token=token) if isinstance(token, str) and token.startswith("sk-") else token
            )

            ## CREATE SPEND LOG PAYLOAD ##
            from litellm.proxy.spend_tracking.spend_tracking_utils import (
                get_logging_payload_async,
                get_request_model_access_groups,
            )

            llm_router: Final = get_llm_router()
            payload: Final = await get_logging_payload_async(
                kwargs=_SPEND_METADATA_ADAPTER.validate_python(kwargs) if kwargs is not None else None,
                response_obj=completion_response,
                start_time=start_time,
                end_time=end_time,
                llm_router=llm_router,
            )
            billable_cost: Final = _billable_cost(response_cost, payload)
            if (
                proxy_settings.get("disable_responses_id_security") is True
                and payload["call_type"] in {"aget_responses", "acancel_responses"}
                and payload["status"] == "success"
                and not billable_cost
            ):
                return True
            payload["spend"] = billable_cost or 0.0
            payload["startTime"] = _iso_timestamp(payload["startTime"])
            payload["endTime"] = _iso_timestamp(payload["endTime"])
            if org_id:
                payload["organization_id"] = org_id
            if team_id:
                payload["team_id"] = team_id

            if use_ledger:
                from litellm.proxy.spend_tracking.rust_spend_log_rows import LedgerRowInput, ledger_columns

                columns: Final = ledger_columns(
                    payload,
                    LedgerRowInput(
                        billable_cost=billable_cost,
                        delivery_id=uuid.uuid4().hex,
                        entities={
                            "api_key": _persistable_api_key(hashed_token, payload.get("api_key") or ""),
                            "user": user_id,
                            "end_user": end_user_id,
                            "team_id": team_id,
                            "organization_id": org_id,
                            "project_id": project_id,
                            **(customer_hierarchy.entities() if customer_hierarchy is not None else {}),
                            "agent_id": payload["agent_id"],
                            "proxy_budget_name": litellm_proxy_budget_name if litellm.max_budget > 0 else None,
                        },
                        model_access_groups=debitable_model_access_groups(
                            get_request_model_access_groups(request_fields), payload["model_id"], llm_router
                        ),
                        windows=await accounting_window_keys(
                            hashed_token,
                            team_id,
                            customer_counters
                            if customer_counters is not None
                            else await customer_accounting_counters(
                                customer_hierarchy, customer_budget_scopes_from_request(request_fields)
                            ),
                            user_id=user_id,
                        )
                        if billable_cost
                        else (),
                        router=get_llm_router,
                    ),
                )
                payload["spend"] = columns["spend"]
                if columns["accounting_delivery_id"] is not None:
                    payload["accounting_delivery_id"] = columns["accounting_delivery_id"]
                payload["accounting_payload"] = columns["accounting_payload"]
            keep_spend_logs: Final = disable_spend_logs is False and not (
                "status" in payload
                and payload["status"] == "failure"
                and proxy_settings.get("disable_error_logs") is True
            )
            if not await self._record_spend_log(
                payload=payload,
                prisma_client=prisma_client,
                disable_spend_logs=not keep_spend_logs,
                llm_router=llm_router,
            ):
                return False

            await self.record_ai_tool_spend(prisma_client, team_id, user_id, billable_cost, request_fields)
            payload_agent_id: Final[object] = TypeAdapter(Mapping[str, object]).validate_python(payload).get("agent_id")
            await self.record_agent_spend(
                prisma_client,
                payload_agent_id if isinstance(payload_agent_id, str) else None,
                team_id,
                user_id,
                billable_cost,
            )

            # The auto-router router-day rollup is an aggregate like the daily spend tables, so it is
            # written whether or not per-request spend logs are kept; per-session rows are not.
            await self._enqueue_autorouter_turn_transaction(
                payload=payload,
                prisma_client=prisma_client,
                spend_logs_kept=keep_spend_logs,
            )
            await self._record_session_spend(hashed_token, billable_cost or 0.0, request_fields)
            if keep_spend_logs:
                await self._enqueue_tool_usage_transaction(
                    payload=payload,
                    completion_response=completion_response,
                    prisma_client=prisma_client,
                    kwargs=kwargs,
                )
            else:
                verbose_proxy_logger.debug(
                    "disable_spend_logs=True. Skipping writing spend logs to db. Other spend updates - Key/User/Team table will still occur."
                )

            if not use_ledger:
                spawn_logging_task(
                    asyncio.get_running_loop(),
                    self._batch_database_updates(
                        response_cost=billable_cost,
                        user_id=user_id,
                        hashed_token=hashed_token,
                        team_id=team_id,
                        org_id=org_id,
                        project_id=project_id,
                        end_user_id=end_user_id,
                        prisma_client=prisma_client,
                        litellm_proxy_budget_name=litellm_proxy_budget_name,
                        payload=payload,
                        request_model_access_groups=get_request_model_access_groups(request_fields),
                        customer_hierarchy=customer_hierarchy,
                    ),
                    task_name="spend rollups",
                )
            else:
                self._record_request_error_safely(payload=payload, prisma_client=prisma_client)
            self._enqueue_tool_registry_upsert(
                kwargs=kwargs,
                completion_response=completion_response,
                hashed_token=hashed_token,
                team_id=team_id,
            )

            verbose_proxy_logger.debug("Runs spend update on all tables")
            return True
        except Exception:
            spend_log_error(
                "Spend tracking - update_database failed. Spend log insertion or daily transaction enqueue "
                "may not have completed for this request. "
                "response_cost=%s, token=%s, user_id=%s, team_id=%s, org_id=%s, end_user_id=%s",
                response_cost,
                token,
                user_id,
                team_id,
                org_id,
                end_user_id,
            )
            return True

    async def record_after_ledger_row(
        self,
        payload: SpendLogsPayload,
        prisma_client: "PrismaClient | None",
        kwargs: Mapping[str, object],
        completion_response: object,
        hashed_token: str | None,
        team_id: str | None,
        billable_cost: float,
        spend_logs_kept: bool,
        claimed: bool,
    ) -> None:
        if claimed and prisma_client is not None:
            await _track_guardrail_usage_of_cost_row(payload, prisma_client, not spend_logs_kept)
        await self._enqueue_autorouter_turn_transaction(
            payload=payload, prisma_client=prisma_client, spend_logs_kept=spend_logs_kept
        )
        await self._record_session_spend(hashed_token, billable_cost, _SPEND_METADATA_ADAPTER.validate_python(kwargs))
        if spend_logs_kept:
            await self._enqueue_tool_usage_transaction(  # pyright: ignore[reportUnknownMemberType]  # the step takes the untyped kwargs dict
                payload=payload,
                completion_response=completion_response,
                prisma_client=prisma_client,
                kwargs=dict(kwargs),
            )
        self._record_request_error_safely(payload=payload, prisma_client=prisma_client)
        self._enqueue_tool_registry_upsert(  # pyright: ignore[reportUnknownMemberType]  # the step takes the untyped kwargs dict
            kwargs=dict(kwargs), completion_response=completion_response, hashed_token=hashed_token, team_id=team_id
        )

    async def record_agent_spend(
        self,
        prisma_client: "PrismaClient | None",
        agent_id: str | None,
        team_id: str | None,
        user_id: str | None,
        spend: float | None,
    ) -> None:
        if prisma_client is None or not agent_id:
            return
        if not spend or spend <= 0:
            return
        try:
            await AgentBudgetStore(prisma_client).record_spend(
                agent_id=agent_id,
                team_id=team_id,
                user_id=user_id,
                spend=spend,
            )
        except Exception:  # noqa: BLE001  # optional agent spend accounting cannot interrupt core spend updates
            verbose_proxy_logger.debug("Failed to record agent budget spend for agent_id=%s", agent_id)

    async def record_ai_tool_spend(
        self,
        prisma_client: PrismaClient | None,
        team_id: str | None,
        user_id: str | None,
        spend: float | None,
        kwargs: Mapping[str, object],
    ) -> None:
        if prisma_client is None or not team_id:
            return
        if spend is None or spend <= 0:
            return
        tool_id: Final = spend_ai_tool_id(kwargs)
        if tool_id is None:
            return
        store: Final = AIToolBudgetStore(prisma_client)
        default_limit: Final = await self._record_ai_tool_scope(store, team_id, None, tool_id, spend)
        if user_id:
            await self._record_ai_tool_scope(store, team_id, user_id, tool_id, spend, default_limit)

    async def _record_ai_tool_scope(
        self,
        store: AIToolBudgetStore,
        team_id: str,
        user_id: str | None,
        tool_id: str,
        spend: float,
        default_limit: float | None = None,
    ) -> float | None:
        from litellm.proxy.proxy_server import proxy_logging_obj

        key: Final = ai_tool_spend_key(team_id, user_id, tool_id)
        lifetime: Final = await _increment_ai_tool_counter(
            store.prisma, ai_tool_counter(team_id, user_id, tool_id), spend
        )
        await self._enqueue_ai_tool_cost(key, spend)
        try:
            row: Final = await store.get(team_id, user_id, tool_id)
        except Exception:  # noqa: BLE001  # optional periodic accounting cannot interrupt the next scope
            verbose_proxy_logger.exception("Failed to load AI tool budget duration")
            return None
        if row is None:
            return None
        now: Final = datetime.now(timezone.utc)
        budget: Final = row.for_period(now)
        key_for_period: Final = (
            ai_tool_window_key(team_id, user_id, tool_id, budget.budget_duration, budget.budget_reset_at)
            if budget.budget_duration is not None and budget.budget_reset_at is not None
            else None
        )
        total: Final = (
            await _increment_ai_tool_counter(store.prisma, ai_tool_window_counter(user_id, key_for_period), spend)
            if key_for_period is not None
            else lifetime
        )
        if key_for_period is not None:
            await self._enqueue_ai_tool_cost(key_for_period, spend)
        limit: Final = budget.max_budget if budget.max_budget is not None else default_limit
        if total is not None and limit is not None:
            await alert_ai_tool_budget(
                proxy_logging_obj, team_id, user_id, budget.model_copy(update={"max_budget": limit}), total, now
            )
        return row.default_member_max_budget

    async def _enqueue_ai_tool_cost(self, key: str, spend: float) -> None:
        try:
            await self.spend_update_queue.add_update(
                SpendUpdateQueueItem(
                    entity_type=Litellm_EntityType.TEAM_MEMBER_AI_TOOL, entity_id=key, response_cost=spend
                )
            )
        except Exception:  # noqa: BLE001  # tool attribution must not interrupt request accounting or alerts
            verbose_proxy_logger.exception("Failed to enqueue AI tool spend")

    async def _record_session_spend(
        self, api_key: str | None, spend: float, request_fields: Mapping[str, object]
    ) -> None:
        from litellm.proxy.spend_tracking.spend_tracking_utils import caller_session_for_accounting

        totals: Final = self.session_spend_totals
        if totals is None or not api_key or spend <= 0:
            return
        session_id: Final = caller_session_for_accounting(request_fields)
        if session_id is None:
            return
        await totals.record(api_key=api_key, session_id=session_id, spend=spend)

    async def _record_spend_log(
        self,
        payload: SpendLogsPayload,
        prisma_client: "PrismaClient | None",
        disable_spend_logs: bool,
        llm_router: "Router | None" = None,
    ) -> bool:
        if prisma_client is not None and _is_settle_once_cost_row(payload):
            return await self._claim_settle_once_cost_row(
                payload=payload, prisma_client=prisma_client, disable_spend_logs=disable_spend_logs
            )
        if "accounting_payload" in payload:
            from litellm.proxy.utils import accounting_only_spend_log

            await self._insert_spend_log_to_db(
                payload=accounting_only_spend_log(payload)
                if disable_spend_logs
                else {**payload, "accounting_log_disabled": False},
                prisma_client=prisma_client,
                llm_router=llm_router,
            )
        elif disable_spend_logs is False:
            await self._insert_spend_log_to_db(payload=payload, prisma_client=prisma_client, llm_router=llm_router)
        return True

    async def _claim_settle_once_cost_row(
        self, payload: SpendLogsPayload, prisma_client: "PrismaClient", disable_spend_logs: bool
    ) -> bool:
        """Write the job's cost row now, or learn that another poll already did.

        Every poll of one batch or video shares this row, so the insert that lands first owns
        the charge and every later one finds the row and charges nothing (LIT-7048). Only
        a row that recorded a charge counts: a failed poll, a request whose client
        picked the job id as its call id, and the $0 row a poll left behind
        while the job was still running all leave the charge to be made. A ledger job
        is owned by its delivery row, keyed by its cost row id, in every logging mode, and a
        $0 poll records no delivery so it cannot block the poll that carries the cost.
        """
        from litellm.repositories.spend_logs_repository import SpendLogsRepository

        request_id: Final = payload["request_id"]
        from litellm.proxy.spend_tracking.spend_tracking_utils import (
            configured_spend_logs_metadata_fields,
            spend_log_row_with_retained_metadata,
        )

        row: Final = spend_log_row_with_retained_metadata(
            _cost_row_to_write(payload, disable_spend_logs), configured_spend_logs_metadata_fields()
        )
        repository: Final = SpendLogsRepository(prisma_client)
        try:
            if "accounting_payload" in payload:
                if payload["spend"] <= 0:
                    return True
                accepted: Final = await repository.insert_with_deliveries([prisma_client.jsonify_object(row)]) == 1
                if accepted:
                    await _track_guardrail_usage_of_cost_row(payload, prisma_client, disable_spend_logs)
                return accepted
            if await repository.has_delivery(request_id):
                return False
            claimed: Final = await repository.table.create_many(
                data=[prisma_client.jsonify_object(row)],
                skip_duplicates=True,
            )
            existing: Final = (
                None if claimed == 1 else await repository.table.find_unique(where={"request_id": request_id})
            )
        except Exception as e:  # noqa: BLE001  # prisma raises its own hierarchy; an unreachable DB queues the row like any other spend log
            verbose_proxy_logger.warning(
                "Could not claim spend row %s for a job's cost, queueing it: %s", request_id, e
            )
            await self._insert_spend_log_to_db(payload=prisma_client.jsonify_object(row), prisma_client=prisma_client)
            return True
        if claimed == 1:
            await _track_guardrail_usage_of_cost_row(payload, prisma_client, disable_spend_logs)
            return True
        if existing is None or existing.call_type != payload["call_type"] or existing.status != "success":
            verbose_proxy_logger.warning(
                "Spend row %s belongs to a %s request, so this job's cost is charged without a row of its own",
                request_id,
                getattr(existing, "call_type", None),
            )
            return True
        if existing.spend > 0:
            verbose_proxy_logger.debug("Cost tracking skipped: spend row %s already charged this job", request_id)
            return False
        taken_over: Final = await self._take_over_uncharged_cost_row(
            payload=payload, prisma_client=prisma_client, row=row
        )
        if taken_over:
            await _track_guardrail_usage_of_cost_row(payload, prisma_client, disable_spend_logs)
        return taken_over

    async def _take_over_uncharged_cost_row(
        self, payload: SpendLogsPayload, prisma_client: "PrismaClient", row: Mapping[str, object]
    ) -> bool:
        """Take the job's cost row over from the poll that left it charging nothing.

        A poll that saw the job still running wrote that row at $0, so the charge is still to be
        made and the row still has to end up carrying it. The row stops matching the moment it carries a charge, so it is one poll that
        takes it over and charges, and every later one reads the charge and charges nothing.
        """
        from litellm.repositories.spend_logs_repository import SpendLogsRepository

        request_id: Final = payload["request_id"]
        if payload["spend"] <= 0:
            verbose_proxy_logger.debug(
                "Cost tracking skipped: this job costs nothing and spend row %s says so", request_id
            )
            return False
        try:
            taken_over: Final = await SpendLogsRepository(prisma_client).table.update_many(
                data=prisma_client.jsonify_object(
                    MappingProxyType({field: value for field, value in row.items() if field != "request_id"})
                ),
                where={
                    "request_id": request_id,
                    "call_type": payload["call_type"],
                    "status": "success",
                    "spend": 0.0,
                },
            )
        except Exception as e:  # noqa: BLE001  # prisma raises its own hierarchy; the next retrieve takes the row over
            verbose_proxy_logger.warning(
                "Could not take over spend row %s, leaving this job's cost to the next poll: %s", request_id, e
            )
            return False
        if taken_over == 0:
            verbose_proxy_logger.debug("Cost tracking skipped: spend row %s already charged this job", request_id)
            return False
        return True

    async def _enqueue_tool_usage_transaction(
        self,
        payload: SpendLogsPayload,
        completion_response: object,
        prisma_client: "PrismaClient | None",
        kwargs: "Mapping[str, object] | None" = None,
    ) -> None:
        try:
            if prisma_client is None:
                return
            from litellm.proxy.db.spend_log_tool_index import (
                build_tool_usage_transaction,
                logged_full_tool_names,
            )

            litellm_params: Final = as_str_mapping((kwargs or {}).get("litellm_params"))
            metadata: Final = as_str_mapping(litellm_params.get("metadata")) if litellm_params is not None else None
            key_alias: Final = metadata.get("user_api_key_alias") if metadata is not None else None
            transaction: Final = build_tool_usage_transaction(
                request_id=payload["request_id"],
                start_time_iso=str(payload["startTime"]),
                mcp_namespaced_tool_name=payload.get("mcp_namespaced_tool_name"),
                spend=payload["spend"],
                total_tokens=payload["total_tokens"],
                completion_response=completion_response,
                realtime_tool_calls=_CALL_KWARG_VALUE.validate_python((kwargs or {}).get("realtime_tool_calls")),
                full_names=logged_full_tool_names(_CALL_KWARG_VALUE.validate_python(kwargs or {})),
                key_alias=key_alias if isinstance(key_alias, str) else None,
            )
            if transaction is None:
                return
            async with prisma_client._tool_usage_transactions_lock:
                prisma_client.tool_usage_transactions.append(transaction)
        except Exception as e:
            verbose_proxy_logger.debug("_enqueue_tool_usage_transaction error (non-blocking): %s", e)

    async def _enqueue_model_usage_transaction(
        self,
        payload: SpendLogsPayload,
        prisma_client: PrismaClient,
    ) -> None:
        try:
            transaction: Final = build_model_usage_transaction(payload)
            if transaction is None:
                return
            async with prisma_client._model_usage_transactions_lock:
                prisma_client.model_usage_transactions.append(transaction)
        except Exception as e:
            verbose_proxy_logger.debug("_enqueue_model_usage_transaction error (non-blocking): %s", e)

    async def _enqueue_autorouter_turn_transaction(
        self,
        payload: SpendLogsPayload,
        prisma_client: "PrismaClient | None",
        spend_logs_kept: bool = True,
    ) -> None:
        try:
            if prisma_client is None:
                return
            metadata_raw: Final = payload.get("metadata")
            if not metadata_raw:
                return
            metadata: Final = _SPEND_METADATA_ADAPTER.validate_json(metadata_raw)
            routing_decision: Final = as_str_mapping(metadata.get("routing_decision"))
            if not routing_decision:
                return
            from litellm.proxy.db.autorouter_session_rollup import (
                build_autorouter_turn_transaction,
            )

            usage_object: Final = as_str_mapping(metadata.get("usage_object"))
            cost_breakdown: Final = as_str_mapping(metadata.get("cost_breakdown"))
            savings_estimate: Final = as_str_mapping(metadata.get("autorouter_savings_estimate"))
            savings_spend: Final = compute_savings_spend(
                model=payload.get("model"),
                custom_llm_provider=payload.get("custom_llm_provider"),
                compression_saved_tokens=0,
                gateway_injected_cache=marks_gateway_injection(metadata, payload.get("model_id")),
                routing_decision=routing_decision,
                usage_object=usage_object,
                model_id=payload.get("model_id"),
                llm_router=get_llm_router,
                cost_breakdown=cost_breakdown,
                recorded_autorouter_savings=metadata.get("autorouter_savings"),
                recorded_autorouter_savings_estimate=savings_estimate,
                billed_at=payload.get("endTime"),
            )
            transaction: Final = build_autorouter_turn_transaction(
                payload=payload,
                metadata=metadata,
                saved_spend=savings_spend.autorouter,
            )
            try:
                # A baseline observation publishes only once its spend log exists, so without spend logs
                # it could never publish; the plain turn still carries this request's recorded savings.
                if spend_logs_kept and await self._enqueue_baseline_accounting(
                    payload, metadata, transaction, prisma_client
                ):
                    return
            except Exception:  # noqa: BLE001  # optional baseline capture must preserve the original actual-spend rollup
                verbose_proxy_logger.warning("Auto-router baseline observation was unavailable; actual turn retained")
            if transaction is None:
                return
            # Without spend logs only the router-day aggregate is kept: an empty session id makes the
            # session upserts skip the row, so no per-session record is stored.
            kept: Final = transaction if spend_logs_kept else dataclasses.replace(transaction, session_id="")
            async with prisma_client._autorouter_turn_transactions_lock:
                prisma_client.autorouter_turn_transactions.append(kept)
        except Exception as e:  # noqa: BLE001  # a metrics enqueue must never fail the spend write
            verbose_proxy_logger.debug("_enqueue_autorouter_turn_transaction error (non-blocking): %s", e)

    async def _enqueue_baseline_accounting(
        self,
        payload: SpendLogsPayload,
        metadata: Mapping[str, object],
        turn: "AutoRouterTurnTransaction | None",
        prisma_client: "PrismaClient",
    ) -> bool:
        from litellm.proxy.db.baseline_accounting import (
            BaselineAccountingRecord,
        )
        from litellm.proxy.hooks.autorouter_baseline_cache import CapturedBaselineObservation
        from litellm.proxy.spend_tracking.savings import baseline_cost_snapshot

        serialized: Final = metadata.get("autorouter_baseline_observation")
        if not isinstance(serialized, str):
            return False
        captured: Final = CapturedBaselineObservation.model_validate_json(serialized)
        if captured.api_key != payload["api_key"] or captured.session_id != payload["session_id"]:
            return False
        decision: Final = _SPEND_METADATA_ADAPTER.validate_python(
            metadata.get("routing_decision") or MappingProxyType({})
        )
        breakdown: Final = _SPEND_METADATA_ADAPTER.validate_python(
            metadata.get("cost_breakdown") or MappingProxyType({})
        )
        daily: Final = await self._baseline_daily_attribution(payload, prisma_client)
        record: Final = BaselineAccountingRecord(
            scope=captured.scope,
            api_key=captured.api_key,
            session_id=captured.session_id,
            router_name=captured.router_name,
            baseline_model=captured.baseline_model,
            observation=captured.observation.model_copy(update=MappingProxyType({"request_id": payload["request_id"]})),
            pricing=baseline_cost_snapshot(captured.model, captured.prices, payload["spend"], breakdown, decision),
            turn=turn,
            daily=daily,
        )
        async with prisma_client.baseline_accounting_lock:
            if len(prisma_client.baseline_accounting_transactions) >= 10000:
                verbose_proxy_logger.warning("Auto-router baseline observation queue is full")
                return False
            prisma_client.baseline_accounting_transactions.append(record)
        from litellm.proxy.utils import request_spend_log_flush

        request_spend_log_flush(prisma_client)
        return True

    async def _baseline_daily_attribution(
        self,
        payload: SpendLogsPayload,
        prisma_client: "PrismaClient",
    ) -> "DailyBaselineAttribution | None":
        from litellm.proxy.db.baseline_accounting import DailyBaselineAttribution, DailyBaselineTarget

        normalized: Final = cast(SpendLogsPayload, MappingProxyType({**payload, "end_user_id": payload["end_user"]}))
        bases: Final = tuple(
            zip(
                DAILY_SPEND_TABLES,
                await asyncio.gather(
                    *(
                        self._common_add_spend_log_transaction_to_daily_transaction(  # pyright: ignore[reportUnknownMemberType]  # legacy payload union; this caller supplies a validated spend payload
                            normalized,
                            prisma_client,
                            "request_tags" if entity == "tag" else entity,
                        )
                        for entity in DAILY_SPEND_TABLES
                    )
                ),
            )
        )
        base: Final = next((base for _, base in bases if base is not None), None)
        if base is None:
            return None
        return DailyBaselineAttribution(
            date=base["date"],
            api_key=base["api_key"],
            model=base.get("model"),
            custom_llm_provider=base.get("custom_llm_provider"),
            model_group=base.get("model_group"),
            endpoint=base.get("endpoint"),
            mcp_namespaced_tool_name=base.get("mcp_namespaced_tool_name"),
            targets=tuple(
                DailyBaselineTarget(entity=entity, entity_id=identity)
                for entity, values in bases
                if values is not None
                for identity in daily_spend_entity_ids(payload, entity)
            ),
        )

    def _enqueue_tool_registry_upsert(
        self,
        kwargs: dict | None,
        completion_response: object,
        hashed_token: str | None = None,
        team_id: str | None = None,
    ) -> None:
        """
        Extract tool names from the LLM request and response and enqueue them
        for upsert into LiteLLM_ToolTable via ToolDiscoveryQueue.

        Handles four sources:
        - MCP tools: standard_logging_object.mcp_tool_call_metadata.namespaced_tool_name
        - Response tool_calls (OpenAI / Anthropic pass-through converted to OpenAI format):
            completion_response.choices[].message.tool_calls[].function.name
        - Request tools array (OpenAI format): kwargs["tools"][].function.name
        - Request tools array (Anthropic /messages format): kwargs["passthrough_logging_payload"]
            ["request_body"]["tools"][].name
        """
        try:
            if kwargs is None:
                return

            # Extract key_alias from kwargs metadata if available
            key_alias: str | None = None
            _litellm_params: Final = kwargs.get("litellm_params") or {}
            _metadata: Final = _litellm_params.get("metadata") or {}
            key_alias = _metadata.get("user_api_key_alias") or None
            user_agent: Final = _metadata.get("user_agent") or None
            from litellm.proxy.db.spend_log_tool_index import (
                logged_full_tool_names,
                response_tool_call_names,
                tool_name_fits_index,
            )

            full_names: Final = logged_full_tool_names(_CALL_KWARG_VALUE.validate_python(kwargs or {}))

            def _enqueue(tool_name: str, origin: str = "user_defined") -> None:
                if not tool_name_fits_index(tool_name, key_alias if isinstance(key_alias, str) else None):
                    return
                self.tool_discovery_queue.add_update(
                    ToolDiscoveryQueueItem(
                        tool_name=tool_name,
                        origin=origin,
                        key_hash=hashed_token,
                        team_id=team_id,
                        key_alias=key_alias,
                        user_agent=user_agent,
                    )
                )

            # --- MCP tool calls ---
            sl_object: Final = kwargs.get("standard_logging_object")
            if sl_object is not None:
                mcp_metadata: Final = (sl_object.get("metadata", {}) or {}).get("mcp_tool_call_metadata")
                if mcp_metadata and isinstance(mcp_metadata, dict):
                    tool_name = mcp_metadata.get("namespaced_tool_name") or mcp_metadata.get("name")
                    mcp_server_name: Final = mcp_metadata.get("mcp_server_name")
                    if tool_name:
                        _enqueue(tool_name, origin=mcp_server_name or "user_defined")

            # --- Tools from request body (OpenAI format: tools[].function.name) ---
            request_tools: Final = kwargs.get("tools") or []
            for tool_def in request_tools:
                if not isinstance(tool_def, dict):
                    continue
                fn = tool_def.get("function") or {}
                name = fn.get("name") if isinstance(fn, dict) else None
                if isinstance(name, str) and name:
                    _enqueue(full_names.get(name, name))

            # --- Tools from Anthropic /messages pass-through request body
            #     (Anthropic format: tools[].name, no "function" wrapper) ---
            passthrough_payload: Final = kwargs.get("passthrough_logging_payload") or {}
            request_body: Final = (
                passthrough_payload.get("request_body") if isinstance(passthrough_payload, dict) else None
            ) or {}
            for tool_def in request_body.get("tools") or []:
                if not isinstance(tool_def, dict):
                    continue
                name = tool_def.get("name")
                if name:
                    _enqueue(name)

            # --- Response tool_calls (OpenAI format; Anthropic pass-through converts tool_use here) ---
            for tool_name in response_tool_call_names(completion_response, full_names):
                _enqueue(tool_name)
        except Exception as e:
            verbose_proxy_logger.debug("_enqueue_tool_registry_upsert error (non-blocking): %s", e)

    async def _batch_database_updates(
        self,
        *,
        response_cost: float | None,
        user_id: str | None,
        hashed_token: str | None,
        team_id: str | None,
        org_id: str | None,
        end_user_id: str | None,
        prisma_client: PrismaClient | None,
        litellm_proxy_budget_name: str | None,
        payload: SpendLogsPayload,
        request_model_access_groups: Sequence[str] = (),
        project_id: str | None = None,
        customer_hierarchy: CustomerHierarchyIds | None = None,
    ):
        """
        Runs every spend-update helper for one request. Each helper goes through
        _run_spend_update_step so one failure never skips the sibling writes. The deepcopy
        isolates the daily spend helpers' payload from the spend-log queue entry and the caller.
        """
        payload_copy: Final = copy.deepcopy(payload)
        request_tags: Final = payload_copy.get("request_tags")
        await self._run_spend_update_step(
            "_update_user_db",
            self._update_user_db(
                response_cost=response_cost,
                user_id=user_id,
                prisma_client=prisma_client,
                litellm_proxy_budget_name=litellm_proxy_budget_name,
                end_user_id=end_user_id,
            ),
            payload=payload_copy,
        )
        await self._run_spend_update_step(
            "_update_key_db",
            self._update_key_db(response_cost=response_cost, hashed_token=hashed_token, prisma_client=prisma_client),
            payload=payload_copy,
        )
        await self._run_spend_update_step(
            "_update_team_db",
            self._update_team_db(
                response_cost=response_cost, team_id=team_id, user_id=user_id, prisma_client=prisma_client
            ),
            payload=payload_copy,
        )
        await self._run_spend_update_step(
            "_update_org_db",
            self._update_org_db(
                response_cost=response_cost, org_id=org_id, user_id=user_id, prisma_client=prisma_client
            ),
            payload=payload_copy,
        )
        await self._run_spend_update_step(
            "_update_project_db",
            self._update_project_db(response_cost=response_cost, project_id=project_id, prisma_client=prisma_client),
            payload=payload_copy,
        )
        await self._run_spend_update_step(
            "_update_customer_hierarchy_db",
            self._update_customer_hierarchy_db(
                response_cost=response_cost, customer_hierarchy=customer_hierarchy, prisma_client=prisma_client
            ),
            payload=payload_copy,
        )
        await self._run_spend_update_step(
            "_update_tag_db",
            self._update_tag_db(response_cost=response_cost, request_tags=request_tags, prisma_client=prisma_client),
            payload=payload_copy,
        )
        await self._update_model_access_group_db(
            response_cost=response_cost,
            request_model_access_groups=request_model_access_groups,
            served_model_id=payload_copy.get("model_id"),
            prisma_client=prisma_client,
            router=get_llm_router(),
        )
        await self._run_spend_update_step(
            "add_spend_log_transaction_to_daily_customer_member_transaction",
            self.add_spend_log_transaction_to_daily_customer_member_transaction(
                payload_copy, customer_hierarchy, prisma_client
            ),
            payload=payload_copy,
        )
        await self._run_spend_update_step(
            "_update_agent_db",
            self._update_agent_db(
                response_cost=response_cost, agent_id=payload_copy.get("agent_id"), prisma_client=prisma_client
            ),
            payload=payload_copy,
        )
        await self._run_spend_update_step(
            "add_spend_log_transaction_to_daily_user_transaction",
            self.add_spend_log_transaction_to_daily_user_transaction(payload=payload_copy, prisma_client=prisma_client),
            payload=payload_copy,
        )
        await self._run_spend_update_step(
            "add_spend_log_transaction_to_daily_end_user_transaction",
            self.add_spend_log_transaction_to_daily_end_user_transaction(
                payload=payload_copy, prisma_client=prisma_client
            ),
            payload=payload_copy,
        )
        await self._run_spend_update_step(
            "add_spend_log_transaction_to_daily_agent_transaction",
            self.add_spend_log_transaction_to_daily_agent_transaction(
                payload=payload_copy, prisma_client=prisma_client
            ),
            payload=payload_copy,
        )
        await self._run_spend_update_step(
            "add_spend_log_transaction_to_daily_team_transaction",
            self.add_spend_log_transaction_to_daily_team_transaction(payload=payload_copy, prisma_client=prisma_client),
            payload=payload_copy,
        )
        self._record_request_error_safely(payload=payload_copy, prisma_client=prisma_client)
        await self._run_spend_update_step(
            "add_spend_log_transaction_to_daily_org_transaction",
            self.add_spend_log_transaction_to_daily_org_transaction(
                payload=payload_copy, org_id=org_id, prisma_client=prisma_client
            ),
            payload=payload_copy,
        )
        await self._run_spend_update_step(
            "add_spend_log_transaction_to_daily_tag_transaction",
            self.add_spend_log_transaction_to_daily_tag_transaction(payload=payload_copy, prisma_client=prisma_client),
            payload=payload_copy,
        )
        await self._enqueue_model_usage_transaction(payload=payload_copy, prisma_client=prisma_client)

    @staticmethod
    async def _run_spend_update_step(
        step_name: str, step: Coroutine[object, object, object], *, payload: SpendLogsPayload
    ) -> None:
        try:
            await step
        except Exception as e:  # noqa: BLE001  # one helper failing must not skip the sibling spend writes
            _report_spend_update_step_failure(step_name, payload=payload, exc=e)

    async def _update_key_db(
        self,
        response_cost: float | None,
        hashed_token: str | None,
        prisma_client: PrismaClient | None,
    ):
        try:
            if hashed_token is None or prisma_client is None:
                return

            await self.spend_update_queue.add_update(
                update=SpendUpdateQueueItem(
                    entity_type=Litellm_EntityType.KEY,
                    entity_id=hashed_token,
                    response_cost=response_cost,
                )
            )
        except Exception as e:
            spend_log_error("Update Key DB Call failed to execute - %s", str(e), exc=e)
            raise e

    async def _update_user_db(
        self,
        response_cost: float | None,
        user_id: str | None,
        prisma_client: PrismaClient | None,
        litellm_proxy_budget_name: str | None,
        end_user_id: str | None = None,
    ):
        """
        - Update that user's row
        - Update litellm-proxy-budget row (global proxy spend)
        """
        try:
            if prisma_client is not None:  # update
                user_ids: Final = [user_id]
                if litellm.max_budget > 0:  # track global proxy budget, if user set max budget
                    user_ids.append(litellm_proxy_budget_name)

                for _id in user_ids:
                    if _id is not None:
                        await self.spend_update_queue.add_update(
                            update=SpendUpdateQueueItem(
                                entity_type=Litellm_EntityType.USER,
                                entity_id=_id,
                                response_cost=response_cost,
                            )
                        )

                if end_user_id is not None:
                    await self.spend_update_queue.add_update(
                        update=SpendUpdateQueueItem(
                            entity_type=Litellm_EntityType.END_USER,
                            entity_id=end_user_id,
                            response_cost=response_cost,
                        )
                    )
        except Exception as e:
            spend_log_error(
                "Spend tracking - failed to enqueue user spend update. "
                "user_id=%s, end_user_id=%s, response_cost=%s - %s",
                user_id,
                end_user_id,
                response_cost,
                str(e),
                exc=e,
            )

    async def _update_team_db(
        self,
        response_cost: float | None,
        team_id: str | None,
        user_id: str | None,
        prisma_client: PrismaClient | None,
    ):
        try:
            if team_id is None or prisma_client is None:
                verbose_proxy_logger.debug(
                    "track_cost_callback: team_id is None or prisma_client is None. Not tracking spend for team"
                )
                return

            await self.spend_update_queue.add_update(
                update=SpendUpdateQueueItem(
                    entity_type=Litellm_EntityType.TEAM,
                    entity_id=team_id,
                    response_cost=response_cost,
                )
            )

            try:
                # Track spend of the team member within this team
                if user_id is not None:
                    # key is "team_id::<value>::user_id::<value>"
                    team_member_key: Final = f"team_id::{team_id}::user_id::{user_id}"
                    await self.spend_update_queue.add_update(
                        update=SpendUpdateQueueItem(
                            entity_type=Litellm_EntityType.TEAM_MEMBER,
                            entity_id=team_member_key,
                            response_cost=response_cost,
                        )
                    )
            except Exception as e:
                spend_log_error(
                    "Spend tracking - failed to enqueue team member spend update. "
                    "team_id=%s, user_id=%s, response_cost=%s - %s",
                    team_id,
                    user_id,
                    response_cost,
                    str(e),
                    exc=e,
                )
        except Exception as e:
            spend_log_error(
                "Spend tracking - failed to enqueue team spend update. team_id=%s, response_cost=%s - %s",
                team_id,
                response_cost,
                str(e),
                exc=e,
            )
            raise e

    async def _update_customer_hierarchy_db(
        self,
        response_cost: float | None,
        customer_hierarchy: CustomerHierarchyIds | None,
        prisma_client: PrismaClient | None,
    ) -> None:
        if customer_hierarchy is None or prisma_client is None:
            return
        for entity_type, entity_id in customer_hierarchy.spend_entities():
            await self.spend_update_queue.add_update(
                update=SpendUpdateQueueItem(entity_type=entity_type, entity_id=entity_id, response_cost=response_cost)
            )

    async def _update_org_db(
        self,
        response_cost: float | None,
        org_id: str | None,
        user_id: str | None,
        prisma_client: PrismaClient | None,
    ):
        try:
            if org_id is None or prisma_client is None:
                verbose_proxy_logger.debug(
                    "track_cost_callback: org_id is None or prisma_client is None. Not tracking spend for org"
                )
                return

            await self.spend_update_queue.add_update(
                update=SpendUpdateQueueItem(
                    entity_type=Litellm_EntityType.ORGANIZATION,
                    entity_id=org_id,
                    response_cost=response_cost,
                )
            )

            if user_id is not None:
                await self.spend_update_queue.add_update(
                    update=SpendUpdateQueueItem(
                        entity_type=Litellm_EntityType.ORGANIZATION_MEMBER,
                        entity_id=_org_member_transaction_key(org_id, user_id),
                        response_cost=response_cost,
                    )
                )
        except Exception as e:
            spend_log_error(
                "Spend tracking - failed to enqueue org spend update. org_id=%s, response_cost=%s - %s",
                org_id,
                response_cost,
                str(e),
                exc=e,
            )
            raise e

    async def _update_project_db(
        self,
        response_cost: float | None,
        project_id: str | None,
        prisma_client: PrismaClient | None,
    ) -> None:
        if project_id is None or prisma_client is None:
            return
        try:
            await self.spend_update_queue.add_update(
                update=SpendUpdateQueueItem(
                    entity_type=Litellm_EntityType.PROJECT,
                    entity_id=project_id,
                    response_cost=response_cost,
                )
            )
        except Exception as e:
            spend_log_error(
                "Spend tracking - failed to enqueue project spend update. project_id=%s, response_cost=%s - %s",
                project_id,
                response_cost,
                str(e),
                exc=e,
            )
            raise e

    async def _update_agent_db(
        self,
        response_cost: float | None,
        agent_id: str | None,
        prisma_client: PrismaClient | None,
    ):
        try:
            if agent_id is None or prisma_client is None:
                return

            await self.spend_update_queue.add_update(
                update=SpendUpdateQueueItem(
                    entity_type=Litellm_EntityType.AGENT,
                    entity_id=agent_id,
                    response_cost=response_cost,
                )
            )
        except Exception as e:
            spend_log_error(
                "Spend tracking - failed to enqueue agent spend update. agent_id=%s, response_cost=%s - %s",
                agent_id,
                response_cost,
                str(e),
                exc=e,
            )
            raise e

    async def _update_tag_db(
        self,
        response_cost: float | None,
        request_tags: str | None,
        prisma_client: PrismaClient | None,
    ):
        """
        Update spend for all tags in the request.

        Args:
            response_cost: Cost of the request
            request_tags: JSON string of tags list e.g. '["prod-tag", "test-tag"]'
            prisma_client: Prisma client instance
        """
        try:
            if request_tags is None or prisma_client is None:
                return

            # Parse tags from JSON string
            tags: Final[Iterable[object] | TypeError | None] = _parsed_request_tags(request_tags)
            if tags is None:
                return
            if isinstance(tags, TypeError):
                raise tags

            # Update spend for each tag
            for tag_name in tags:
                if tag_name and isinstance(tag_name, str):
                    await self.spend_update_queue.add_update(
                        update=SpendUpdateQueueItem(
                            entity_type=Litellm_EntityType.TAG,
                            entity_id=tag_name,
                            response_cost=response_cost,
                        )
                    )
        except Exception as e:
            spend_log_error(
                "Spend tracking - failed to enqueue tag spend update. request_tags=%s, response_cost=%s - %s",
                request_tags,
                response_cost,
                str(e),
                exc=e,
            )
            raise e

    async def _update_model_access_group_db(
        self,
        response_cost: float | None,
        request_model_access_groups: Sequence[str] | None,
        served_model_id: str | None,
        prisma_client: PrismaClient | None,
        router: _DeploymentLookup | None = None,
    ) -> None:
        """
        Update spend for every model access group this request is billed against.

        Args:
            response_cost: Cost of the request, charged in full to each group
            request_model_access_groups: Groups attributed at auth time, the upper bound on what may be debited
            served_model_id: Deployment id actually served, used to narrow the attributed set
            prisma_client: Prisma client instance
            router: Deployment lookup used to re-resolve groups after a fallback
        """
        try:
            if prisma_client is None:
                return

            for model_access_group in debitable_model_access_groups(
                attributed=request_model_access_groups,
                served_model_id=served_model_id,
                router=router,
            ):
                await self.spend_update_queue.add_update(
                    update=SpendUpdateQueueItem(
                        entity_type=Litellm_EntityType.MODEL_ACCESS_GROUP,
                        entity_id=model_access_group,
                        response_cost=response_cost,
                    )
                )
        except Exception as e:  # noqa: BLE001  # isolation: a helper failure must not stop the batch
            spend_log_error(
                "Spend tracking - failed to enqueue model access group spend update. "
                "model_access_groups=%s, response_cost=%s - %s",
                request_model_access_groups,
                response_cost,
                str(e),
                exc=e,
            )

    async def _insert_spend_log_to_db(
        self,
        payload: Mapping[str, object],
        prisma_client: PrismaClient | None = None,
        spend_logs_url: str | None = os.getenv("SPEND_LOGS_URL"),
        llm_router: "Router | None" = None,
    ) -> PrismaClient | None:
        verbose_proxy_logger.debug(
            "Writing spend log to db - request_id: {}, spend: {}".format(
                payload.get("request_id"), payload.get("spend")
            )
        )
        if prisma_client is not None and spend_logs_url is not None or prisma_client is not None:
            from litellm.proxy.utils import enqueue_spend_logs, request_spend_log_flush

            await enqueue_spend_logs(prisma_client, (payload,))
            if _turn_chains_through_the_db(_SPEND_METADATA_ADAPTER.validate_python(payload), llm_router):
                request_spend_log_flush(prisma_client)
        else:
            verbose_proxy_logger.debug("prisma_client is None. Skipping writing spend logs to db.")

        return prisma_client

    async def db_update_spend_transaction_handler(
        self,
        prisma_client: PrismaClient,
        n_retry_times: int,
        proxy_logging_obj: ProxyLogging,
    ):
        """
        Handles commiting update spend transactions to db

        `UPDATES` can lead to deadlocks, hence we handle them separately

        Args:
            prisma_client: PrismaClient object
            n_retry_times: int, number of retry times
            proxy_logging_obj: ProxyLogging object

        How this works:
        - Check `general_settings.use_redis_transaction_buffer`
            - If enabled, write in-memory transactions to Redis
            - Check if this Pod should read from the DB
        else:
            - Regular flow of this method
        """
        from litellm.accounting.worker import flush_accounting_deliveries

        try:
            await flush_accounting_deliveries(self, prisma_client, proxy_logging_obj)
        except Exception:  # noqa: BLE001  # pending deliveries survive outages while legacy queues must still drain
            verbose_proxy_logger.exception("Accounting delivery flush failed; pending work will retry")

        if RedisUpdateBuffer.should_commit_spend_updates_to_redis():
            await self._commit_spend_updates_to_db_with_redis(
                prisma_client=prisma_client,
                n_retry_times=n_retry_times,
                proxy_logging_obj=proxy_logging_obj,
            )

        else:
            await self._commit_spend_updates_to_db_without_redis_buffer(
                prisma_client=prisma_client,
                n_retry_times=n_retry_times,
                proxy_logging_obj=proxy_logging_obj,
            )

    async def _commit_spend_updates_to_db_with_redis(
        self,
        prisma_client: PrismaClient,
        n_retry_times: int,
        proxy_logging_obj: ProxyLogging,
    ):
        """
        Handler to commit spend updates to Redis and attempt to acquire lock to commit to db

        This is a v2 scalable approach to first commit spend updates to redis, then commit to db

        This minimizes DB Deadlocks since
            - All pods only need to write their spend updates to redis
            - Only 1 pod will commit to db at a time (based on if it can acquire the lock over writing to DB)
        """
        await self.redis_update_buffer.store_in_memory_spend_updates_in_redis(
            spend_update_queue=self.spend_update_queue,
            daily_spend_update_queue=self.daily_spend_update_queue,
            daily_team_spend_update_queue=self.daily_team_spend_update_queue,
            daily_org_spend_update_queue=self.daily_org_spend_update_queue,
            daily_end_user_spend_update_queue=self.daily_end_user_spend_update_queue,
            daily_agent_spend_update_queue=self.daily_agent_spend_update_queue,
            daily_customer_member_spend_update_queue=self.daily_customer_member_spend_update_queue,
            window_spend_update_queue=self.window_spend_update_queue,
        )

        # Only commit from redis to db if this pod is the leader
        if await self.pod_lock_manager.acquire_lock(
            cronjob_id=DB_SPEND_UPDATE_JOB_NAME,
        ):
            verbose_proxy_logger.debug("acquired lock for spend updates")

            uncommitted: dict[str, _SpendRestore] = {}  # mutable-ok: tracks popped categories still needing commit
            committed_spend_tables: Final[list[_SpendTableName]] = []  # mutable-ok: filled as each table lands

            try:
                (
                    db_spend_update_transactions,
                    daily_spend_update_transactions,
                    daily_team_spend_update_transactions,
                    daily_org_spend_update_transactions,
                    daily_end_user_spend_update_transactions,
                    daily_agent_spend_update_transactions,
                    window_spend_update_transactions,
                    daily_customer_member_spend_update_transactions,
                ) = await self.redis_update_buffer.get_all_transactions_from_redis_buffer_pipeline()

                uncommitted = {
                    "db_spend_update_transactions": (
                        {}
                        if db_spend_update_transactions is None
                        else {"db_spend_update_transactions": db_spend_update_transactions}
                    ),
                    "daily_spend_update_transactions": (
                        {}
                        if daily_spend_update_transactions is None
                        else {"daily_spend_update_transactions": daily_spend_update_transactions}
                    ),
                    "daily_team_spend_update_transactions": (
                        {}
                        if daily_team_spend_update_transactions is None
                        else {"daily_team_spend_update_transactions": daily_team_spend_update_transactions}
                    ),
                    "daily_org_spend_update_transactions": (
                        {}
                        if daily_org_spend_update_transactions is None
                        else {"daily_org_spend_update_transactions": daily_org_spend_update_transactions}
                    ),
                    "daily_end_user_spend_update_transactions": (
                        {}
                        if daily_end_user_spend_update_transactions is None
                        else {"daily_end_user_spend_update_transactions": daily_end_user_spend_update_transactions}
                    ),
                    "daily_agent_spend_update_transactions": (
                        {}
                        if daily_agent_spend_update_transactions is None
                        else {"daily_agent_spend_update_transactions": daily_agent_spend_update_transactions}
                    ),
                    "daily_customer_member_spend_update_transactions": (
                        {}
                        if daily_customer_member_spend_update_transactions is None
                        else {
                            "daily_customer_member_spend_update_transactions": daily_customer_member_spend_update_transactions
                        }
                    ),
                    "window_spend_update_transactions": (
                        {}
                        if window_spend_update_transactions is None
                        else {"window_spend_update_transactions": window_spend_update_transactions}
                    ),
                }

                if db_spend_update_transactions is not None:
                    verbose_proxy_logger.info(
                        "Spend tracking - committing spend updates from Redis to DB: "
                        "keys=%d, users=%d, teams=%d, orgs=%d, end_users=%d, team_members=%d, org_members=%d, "
                        "projects=%d, tags=%d, agents=%d, model_access_groups=%d, customer_members=%d",
                        len(db_spend_update_transactions.get("key_list_transactions") or ()),
                        len(db_spend_update_transactions.get("user_list_transactions") or ()),
                        len(db_spend_update_transactions.get("team_list_transactions") or ()),
                        len(db_spend_update_transactions.get("org_list_transactions") or ()),
                        len(db_spend_update_transactions.get("end_user_list_transactions") or ()),
                        len(db_spend_update_transactions.get("team_member_list_transactions") or ()),
                        len(db_spend_update_transactions.get("org_member_list_transactions") or ()),
                        len(db_spend_update_transactions.get("project_list_transactions") or ()),
                        len(db_spend_update_transactions.get("tag_list_transactions") or ()),
                        len(db_spend_update_transactions.get("agent_list_transactions") or ()),
                        len(db_spend_update_transactions.get("model_access_group_list_transactions") or ()),
                        len(db_spend_update_transactions.get("customer_member_list_transactions") or ()),
                    )
                    try:
                        await self._commit_spend_updates_to_db(
                            prisma_client=prisma_client,
                            n_retry_times=n_retry_times,
                            proxy_logging_obj=proxy_logging_obj,
                            db_spend_update_transactions=db_spend_update_transactions,
                            on_table_committed=committed_spend_tables.append,
                        )
                    except Exception as e:
                        left_to_send: Final = _spend_tables_left_to_send(
                            db_spend_update_transactions, committed_spend_tables, e
                        )
                        uncommitted["db_spend_update_transactions"] = (
                            {} if left_to_send is None else {"db_spend_update_transactions": left_to_send}
                        )
                        raise
                uncommitted.pop("db_spend_update_transactions", None)

                if daily_spend_update_transactions is not None:
                    await DBSpendUpdateWriter.update_daily_user_spend(
                        n_retry_times=n_retry_times,
                        prisma_client=prisma_client,
                        proxy_logging_obj=proxy_logging_obj,
                        daily_spend_transactions=daily_spend_update_transactions,
                    )
                uncommitted.pop("daily_spend_update_transactions", None)

                if daily_team_spend_update_transactions is not None:
                    await DBSpendUpdateWriter.update_daily_team_spend(
                        n_retry_times=n_retry_times,
                        prisma_client=prisma_client,
                        proxy_logging_obj=proxy_logging_obj,
                        daily_spend_transactions=daily_team_spend_update_transactions,
                    )
                uncommitted.pop("daily_team_spend_update_transactions", None)

                if daily_org_spend_update_transactions is not None:
                    await DBSpendUpdateWriter.update_daily_org_spend(
                        n_retry_times=n_retry_times,
                        prisma_client=prisma_client,
                        proxy_logging_obj=proxy_logging_obj,
                        daily_spend_transactions=daily_org_spend_update_transactions,
                    )
                uncommitted.pop("daily_org_spend_update_transactions", None)

                if daily_end_user_spend_update_transactions is not None:
                    await DBSpendUpdateWriter.update_daily_end_user_spend(
                        n_retry_times=n_retry_times,
                        prisma_client=prisma_client,
                        proxy_logging_obj=proxy_logging_obj,
                        daily_spend_transactions=daily_end_user_spend_update_transactions,
                    )
                uncommitted.pop("daily_end_user_spend_update_transactions", None)

                if daily_agent_spend_update_transactions is not None:
                    await DBSpendUpdateWriter.update_daily_agent_spend(
                        n_retry_times=n_retry_times,
                        prisma_client=prisma_client,
                        proxy_logging_obj=proxy_logging_obj,
                        daily_spend_transactions=daily_agent_spend_update_transactions,
                    )
                uncommitted.pop("daily_agent_spend_update_transactions", None)

                if daily_customer_member_spend_update_transactions is not None:
                    await DBSpendUpdateWriter.update_daily_customer_member_spend(
                        n_retry_times=n_retry_times,
                        prisma_client=prisma_client,
                        proxy_logging_obj=proxy_logging_obj,
                        daily_spend_transactions=daily_customer_member_spend_update_transactions,
                    )
                uncommitted.pop("daily_customer_member_spend_update_transactions", None)
                if window_spend_update_transactions is not None:
                    try:
                        await DBSpendUpdateWriter._commit_window_spend_updates(
                            prisma_client=prisma_client,
                            window_spend_transactions=window_spend_update_transactions,
                            proxy_logging_obj=proxy_logging_obj,
                        )
                    except Exception as e:
                        if not db_write_failure_is_requeue_safe(e):
                            uncommitted.pop("window_spend_update_transactions", None)
                            spend_log_error(
                                "Spend tracking - dropped %d budget window increments: the failed statement may have "
                                "applied or the database refused the data, so re-sending it is not safe. Error: %s",
                                len(window_spend_update_transactions),
                                str(e),
                                exc=e,
                            )
                        raise
                uncommitted.pop("window_spend_update_transactions", None)
            except Exception as e:
                spend_log_error(
                    "Spend tracking - failed to commit spend updates from Redis to DB. "
                    "Re-queuing uncommitted transactions to Redis for retry on next tick. Error: %s",
                    str(e),
                    exc=e,
                )
            finally:
                to_restore: Final = reduce(_merged_spend_restore, uncommitted.values(), _SpendRestore())
                if to_restore:
                    await self.redis_update_buffer.restore_transactions_to_redis(**to_restore)
                await self.pod_lock_manager.release_lock(
                    cronjob_id=DB_SPEND_UPDATE_JOB_NAME,
                )

    async def _flush_daily_spend_queue(
        self,
        queue: DailySpendUpdateQueue,
        entity_type: Literal["user", "team", "org", "tag", "end_user", "agent", "customer_member"],
        commit: _DailySpendCommit[_DailySpendTransactionT],
        n_retry_times: int,
        prisma_client: PrismaClient,
        proxy_logging_obj: ProxyLogging,
    ) -> None:
        transactions: Final = await queue.flush_and_get_aggregated_daily_spend_update_transactions()
        commit_started: Final = asyncio.Event()
        commit_task: Final = _start_daily_spend_commit(
            commit_started,
            lambda: commit(
                n_retry_times=n_retry_times,
                prisma_client=prisma_client,
                proxy_logging_obj=proxy_logging_obj,
                daily_spend_transactions=cast(dict[str, _DailySpendTransactionT], transactions),
            ),
        )
        try:
            await asyncio.shield(commit_task)
        except asyncio.CancelledError:
            if commit_started.is_set():
                queue.track_interrupted_commit(
                    _requeue_daily_spend_the_commit_left_behind(commit_task, queue, entity_type, transactions)
                )
                raise
            commit_task.cancel()
            if transactions:
                await queue.add_update(transactions)
            raise
        except Exception as e:  # noqa: BLE001  # whatever failed here, the other tables must still flush
            if not transactions:
                return
            spend_log_error(
                "Spend tracking - failed to commit daily %s spend updates. "
                "Re-queued %d rows for retry on next tick. Error: %s",
                entity_type,
                len(transactions),
                str(e),
                exc=e,
            )
            await queue.add_update(transactions)

    async def _commit_spend_updates_to_db_without_redis_buffer(
        self,
        prisma_client: PrismaClient,
        n_retry_times: int,
        proxy_logging_obj: ProxyLogging,
    ):
        """
        Commits all the spend `UPDATE` transactions to the Database

        This is the regular flow of committing to db without using a redis buffer

        Note: This flow causes Deadlocks in production (1K RPS+). Use self._commit_spend_updates_to_db_with_redis() instead if you expect 1K+ RPS.
        """

        # Aggregate all in memory spend updates (key, user, end_user, team, team_member, org) and commit to db
        ################## Spend Update Transactions ##################
        db_spend_update_transactions: Final = (
            await self.spend_update_queue.flush_and_get_aggregated_db_spend_update_transactions()
        )
        committed: Final[list[_SpendTableName]] = []  # mutable-ok: the commit callback appends completed tables
        try:
            await self._commit_spend_updates_to_db(
                prisma_client=prisma_client,
                n_retry_times=n_retry_times,
                proxy_logging_obj=proxy_logging_obj,
                db_spend_update_transactions=db_spend_update_transactions,
                on_table_committed=committed.append,
            )
        except Exception as error:  # noqa: BLE001  # requeue only tool spend known not to have committed
            remaining: Final = _spend_tables_left_to_send(db_spend_update_transactions, committed, error)
            for key, spend in ((remaining or {}).get("ai_tool_list_transactions") or {}).items():
                await self.spend_update_queue.add_update(
                    SpendUpdateQueueItem(
                        entity_type=Litellm_EntityType.TEAM_MEMBER_AI_TOOL, entity_id=key, response_cost=spend
                    )
                )
            raise

        ################## Daily Spend Update Transactions ##################
        # Aggregate all in memory daily spend transactions and commit to db
        await self._flush_daily_spend_queue(
            queue=self.daily_spend_update_queue,
            entity_type="user",
            commit=DBSpendUpdateWriter.update_daily_user_spend,
            n_retry_times=n_retry_times,
            prisma_client=prisma_client,
            proxy_logging_obj=proxy_logging_obj,
        )

        ################## Daily Team Spend Update Transactions ##################
        # Aggregate all in memory daily team spend transactions and commit to db
        await self._flush_daily_spend_queue(
            queue=self.daily_team_spend_update_queue,
            entity_type="team",
            commit=DBSpendUpdateWriter.update_daily_team_spend,
            n_retry_times=n_retry_times,
            prisma_client=prisma_client,
            proxy_logging_obj=proxy_logging_obj,
        )

        ################## Daily Organization Spend Update Transactions ##################
        # Aggregate all in memory daily org spend transactions and commit to db
        await self._flush_daily_spend_queue(
            queue=self.daily_org_spend_update_queue,
            entity_type="org",
            commit=DBSpendUpdateWriter.update_daily_org_spend,
            n_retry_times=n_retry_times,
            prisma_client=prisma_client,
            proxy_logging_obj=proxy_logging_obj,
        )

        ################## Daily End-User Spend Update Transactions ##################
        # Aggregate all in memory daily end-user spend transactions and commit to db
        await self._flush_daily_spend_queue(
            queue=self.daily_end_user_spend_update_queue,
            entity_type="end_user",
            commit=DBSpendUpdateWriter.update_daily_end_user_spend,
            n_retry_times=n_retry_times,
            prisma_client=prisma_client,
            proxy_logging_obj=proxy_logging_obj,
        )

        ################## Daily Agent Spend Update Transactions ##################
        # Aggregate all in memory daily agent spend transactions and commit to db
        await self._flush_daily_spend_queue(
            queue=self.daily_agent_spend_update_queue,
            entity_type="agent",
            commit=DBSpendUpdateWriter.update_daily_agent_spend,
            n_retry_times=n_retry_times,
            prisma_client=prisma_client,
            proxy_logging_obj=proxy_logging_obj,
        )

        await self._flush_daily_spend_queue(
            queue=self.daily_customer_member_spend_update_queue,
            entity_type="customer_member",
            commit=DBSpendUpdateWriter.update_daily_customer_member_spend,
            n_retry_times=n_retry_times,
            prisma_client=prisma_client,
            proxy_logging_obj=proxy_logging_obj,
        )

        ################## Budget Window Spend Update Transactions ##################
        # Aggregate all in memory budget window spend transactions and commit to db
        window_spend_update_transactions: Final = (
            await self.window_spend_update_queue.flush_and_get_aggregated_window_spend_transactions()
        )

        try:
            await DBSpendUpdateWriter._commit_window_spend_updates(
                prisma_client=prisma_client,
                window_spend_transactions=window_spend_update_transactions,
                proxy_logging_obj=proxy_logging_obj,
            )
        except Exception as e:  # noqa: BLE001  # the increments go back on the queue; the rest of the flush must run
            if db_write_failure_is_requeue_safe(e):
                spend_log_error(
                    "Spend tracking - failed to commit budget window spend updates. "
                    "Re-queued %d window increments for retry on next tick. Error: %s",
                    len(window_spend_update_transactions),
                    str(e),
                    exc=e,
                )
                await self.window_spend_update_queue.update_queue.put(window_spend_update_transactions)
            else:
                spend_log_error(
                    "Spend tracking - dropped %d budget window increments: the failed statement may have "
                    "applied or the database refused the data, so re-sending it is not safe. Error: %s",
                    len(window_spend_update_transactions),
                    str(e),
                    exc=e,
                )

    async def commit_daily_tag_spend_to_db(
        self,
        prisma_client: PrismaClient,
        n_retry_times: int,
        proxy_logging_obj: ProxyLogging,
    ) -> None:
        """
        Commit only tag spend updates to database.
        This is called by a separate scheduler job at a longer interval.
        """
        await self._flush_daily_spend_queue(
            queue=self.daily_tag_spend_update_queue,
            entity_type="tag",
            commit=DBSpendUpdateWriter.update_daily_tag_spend,
            n_retry_times=n_retry_times,
            prisma_client=prisma_client,
            proxy_logging_obj=proxy_logging_obj,
        )

    _commit_daily_tag_spend_to_db = commit_daily_tag_spend_to_db

    async def commit_daily_tag_spend_to_db_with_redis(
        self,
        prisma_client: PrismaClient,
        n_retry_times: int,
        proxy_logging_obj: ProxyLogging,
    ) -> None:
        """
        Commit daily tag spend updates using Redis buffering.

        This lets the dedicated daily tag scheduler drain both in-memory and
        Redis-backed tag transactions.
        """
        await self.redis_update_buffer.store_in_memory_daily_tag_spend_updates_in_redis(
            daily_tag_spend_update_queue=self.daily_tag_spend_update_queue,
        )

        if await self.pod_lock_manager.acquire_lock(
            cronjob_id=DB_DAILY_TAG_SPEND_UPDATE_JOB_NAME,
        ):
            verbose_proxy_logger.debug("acquired lock for daily tag spend updates")
            try:
                await self._drain_and_commit_daily_tag_spend_from_redis(
                    prisma_client=prisma_client,
                    n_retry_times=n_retry_times,
                    proxy_logging_obj=proxy_logging_obj,
                )
            except Exception as e:
                spend_log_error(
                    "Spend tracking - failed to commit daily tag spend updates from Redis to DB. "
                    "Re-queuing to Redis for retry on next tick. Error: %s",
                    str(e),
                    exc=e,
                )
            finally:
                await self.pod_lock_manager.release_lock(
                    cronjob_id=DB_DAILY_TAG_SPEND_UPDATE_JOB_NAME,
                )

    _commit_daily_tag_spend_to_db_with_redis = commit_daily_tag_spend_to_db_with_redis

    @staticmethod
    async def _commit_window_spend_updates(
        prisma_client: PrismaClient,
        window_spend_transactions: Sequence[WindowSpendTransaction],
        proxy_logging_obj: ProxyLogging | None = None,
    ) -> None:
        """
        Commit per-budget-window spend increments to LiteLLM_BudgetWindowSpend.

        Raises on failure so the caller re-queues the increments: budget
        enforcement trusts a current row without reconciling it against
        LiteLLM_SpendLogs, so a dropped increment would let the entity spend
        past its window limit after the next counter reseed.
        """
        from litellm.proxy.db.budget_window_spend_writer import (
            commit_window_spend_updates,
        )

        committed: Final = await commit_window_spend_updates(
            prisma_client=prisma_client,
            transactions=window_spend_transactions,
            capture_spend=proxy_logging_obj is not None and bool(CustomerBudgetAlerting.callbacks()),
        )
        if proxy_logging_obj is not None:
            await CustomerBudgetAlerting.detect_committed_windows(
                committed, prisma_client, proxy_logging_obj.internal_usage_cache.dual_cache
            )

    async def _drain_and_commit_daily_tag_spend_from_redis(
        self,
        prisma_client: PrismaClient,
        n_retry_times: int,
        proxy_logging_obj: ProxyLogging,
    ) -> None:
        """
        Drain the Redis tag spend buffer and commit it, restoring the drained transactions if the commit fails.

        The drain is destructive, so a failed commit must push the transactions back for the next tick
        or their spend is lost permanently.
        """
        await _settle_interrupted_commits(self.interrupted_tag_commits)
        daily_tag_spend_update_transactions: Final = (
            await self.redis_update_buffer.get_all_daily_tag_spend_update_transactions_from_redis_buffer()
        )
        if not daily_tag_spend_update_transactions:
            return

        commit_started: Final = asyncio.Event()
        commit_task: Final = _start_daily_spend_commit(
            commit_started,
            lambda: DBSpendUpdateWriter.update_daily_tag_spend(
                n_retry_times=n_retry_times,
                prisma_client=prisma_client,
                proxy_logging_obj=proxy_logging_obj,
                daily_spend_transactions=daily_tag_spend_update_transactions,
            ),
        )
        try:
            await asyncio.shield(commit_task)
        except BaseException:  # noqa: BLE001  # a cancel must restore the drained rows before its rollback returns
            if commit_started.is_set():
                _track_interrupted_commit(
                    self.interrupted_tag_commits,
                    _restore_tag_spend_the_commit_left_behind(
                        commit_task,
                        self.redis_update_buffer,
                        daily_tag_spend_update_transactions,
                    ),
                )
                raise
            commit_task.cancel()
            await self.redis_update_buffer.restore_transactions_to_redis(
                daily_tag_spend_update_transactions=daily_tag_spend_update_transactions,
            )
            raise

    @staticmethod
    async def handle_spend_update_failure(
        e: Exception,
        attempt: int,
        n_retry_times: int,
        start_time: float,
        proxy_logging_obj: ProxyLogging,
    ) -> None:
        """Retry a failed spend-update transaction on connection errors, deadlocks or a rollup
        ``lock_timeout`` (55P03), else re-raise. All three roll the transaction back before any
        increment applied, so re-sending the same batch cannot double-count."""
        from litellm.proxy.utils import raise_failed_update_spend_exception

        is_retryable = (
            isinstance(e, DB_RETRY_SAFE_ERROR_TYPES)
            or PrismaDBExceptionHandler.is_deadlock_error(e)
            or PrismaDBExceptionHandler.is_lock_timeout_error(e)
        )
        if not is_retryable or attempt >= n_retry_times:
            raise_failed_update_spend_exception(e=e, start_time=start_time, proxy_logging_obj=proxy_logging_obj)
        verbose_proxy_logger.warning(
            "Retrying spend update after retryable DB error (attempt %s/%s): %s",
            attempt + 1,
            n_retry_times,
            e,
        )
        await asyncio.sleep(random.uniform(2.0**attempt, 2.0 ** (attempt + 1)))

    _handle_spend_update_failure = handle_spend_update_failure

    @staticmethod
    async def invalidate_accounting_entities(
        contributions: tuple["Contribution", ...], proxy_logging_obj: ProxyLogging
    ) -> None:
        await DBSpendUpdateWriter._invalidate_project_caches(
            tuple(dict(item.key)["project_id"] for item in contributions if item.table == "LiteLLM_ProjectTable"),
            proxy_logging_obj,
        )
        from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

        details: Final = _SPEND_METADATA_ADAPTER.validate_python(
            proxy_logging_obj.call_details  # pyright: ignore[reportUnknownMemberType]  # legacy logging metadata is validated at this boundary
        )
        user_api_key_cache: Final = details.get("user_api_key_cache")
        if isinstance(user_api_key_cache, UserApiKeyCache):
            with service_target(AUTH_OBJECTS_TARGET):
                for item in contributions:
                    if item.table == "LiteLLM_TeamMembership":
                        await user_api_key_cache.async_delete_cache(
                            key=AuthObject.team_membership_reservation(
                                user_id=dict(item.key)["user_id"], team_id=dict(item.key)["team_id"]
                            ).key
                        )

    async def apply_accounting_entities(
        self,
        prisma_client: PrismaClient,
        proxy_logging_obj: ProxyLogging,
        transaction: _SpendTransaction,
        updates: DBSpendUpdateTransactions,
    ) -> None:
        """Every team advisory lock is taken before the first row lock, the order the team roster writers use, so
        applying a batch of charges cannot deadlock with a concurrent roster change."""
        for team_id in _charged_team_ids(updates):
            _ = await transaction.execute_raw(_TEAM_ADVISORY_LOCK_SQL, team_id)
        await self._commit_spend_updates_to_db(
            prisma_client, 0, proxy_logging_obj, updates, outer_transaction=transaction
        )

    async def _commit_spend_updates_to_db(
        self,
        prisma_client: PrismaClient,
        n_retry_times: int,
        proxy_logging_obj: ProxyLogging,
        db_spend_update_transactions: DBSpendUpdateTransactions,
        on_table_committed: Callable[[_SpendTableName], None] | None = None,
        outer_transaction: _SpendTransaction | None = None,
    ):
        """
        Commits all the spend `UPDATE` transactions to the Database

        """
        from litellm.proxy.utils import ProxyUpdateSpend

        ### UPDATE ORG TABLE ###
        org_list_transactions: Final = db_spend_update_transactions["org_list_transactions"]
        verbose_proxy_logger.debug("Org Spend transactions: %s", org_list_transactions)
        if org_list_transactions is not None and len(org_list_transactions.keys()) > 0:
            for i in range(n_retry_times + 1):
                start_time = time.time()
                try:
                    async with _spend_update_tx(
                        prisma_client, "LiteLLM_OrganizationTable", outer_transaction=outer_transaction
                    ) as transaction:
                        async with transaction.batch_() as batcher:
                            # Sort by org_id for consistent lock ordering across pods to prevent deadlocks.
                            for org_id, response_cost in sorted(org_list_transactions.items()):
                                batcher.litellm_organizationtable.update_many(  # 'update_many' prevents error from being raised if no row exists
                                    where={"organization_id": org_id},
                                    data={"spend": {"increment": response_cost}},
                                )
                    break
                except Exception as e:
                    if outer_transaction is not None:
                        raise
                    await self.handle_spend_update_failure(
                        e=e,
                        attempt=i,
                        n_retry_times=n_retry_times,
                        start_time=start_time,
                        proxy_logging_obj=proxy_logging_obj,
                    )
        if on_table_committed is not None:
            on_table_committed("org_list_transactions")

        org_member_list_transactions: Final = db_spend_update_transactions.get("org_member_list_transactions")
        verbose_proxy_logger.debug("Org Membership Spend transactions: %s", org_member_list_transactions)
        if org_member_list_transactions is not None and len(org_member_list_transactions.keys()) > 0:
            for i in range(n_retry_times + 1):
                start_time = time.time()
                try:
                    async with (
                        _spend_update_tx(
                            prisma_client, "LiteLLM_OrganizationMembership", outer_transaction=outer_transaction
                        ) as transaction,
                        transaction.batch_() as batcher,
                    ):
                        for (org_id, member_id), response_cost in _org_members_in_key_order(
                            org_member_list_transactions
                        ):
                            batcher.litellm_organizationmembership.update_many(
                                where={"organization_id": org_id, "user_id": member_id},
                                data={"spend": {"increment": response_cost}},
                            )
                    break
                except Exception as e:
                    if outer_transaction is not None:
                        raise
                    await self.handle_spend_update_failure(
                        e=e,
                        attempt=i,
                        n_retry_times=n_retry_times,
                        start_time=start_time,
                        proxy_logging_obj=proxy_logging_obj,
                    )
        if on_table_committed is not None:
            on_table_committed("org_member_list_transactions")

        ### UPDATE TEAM TABLE ###
        team_list_transactions: Final = db_spend_update_transactions["team_list_transactions"]
        verbose_proxy_logger.debug("Team Spend transactions: %s", team_list_transactions)
        if team_list_transactions is not None and len(team_list_transactions.keys()) > 0:
            for i in range(n_retry_times + 1):
                start_time = time.time()
                try:
                    async with _spend_update_tx(
                        prisma_client, "LiteLLM_TeamTable", outer_transaction=outer_transaction
                    ) as transaction:
                        async with transaction.batch_() as batcher:
                            # Sort by team_id for consistent lock ordering across pods to prevent deadlocks.
                            for team_id, response_cost in sorted(team_list_transactions.items()):
                                verbose_proxy_logger.debug(
                                    "Updating spend for team id=%s by %s", team_id, response_cost
                                )
                                batcher.litellm_teamtable.update_many(  # 'update_many' prevents error from being raised if no row exists
                                    where={"team_id": team_id},
                                    data={"spend": {"increment": response_cost}},
                                )
                    break
                except Exception as e:
                    if outer_transaction is not None:
                        raise
                    await self.handle_spend_update_failure(
                        e=e,
                        attempt=i,
                        n_retry_times=n_retry_times,
                        start_time=start_time,
                        proxy_logging_obj=proxy_logging_obj,
                    )
        if on_table_committed is not None:
            on_table_committed("team_list_transactions")

        ### UPDATE USER TABLE ###
        user_list_transactions: Final = db_spend_update_transactions["user_list_transactions"]
        verbose_proxy_logger.debug("User Spend transactions: %s", user_list_transactions)
        if user_list_transactions is not None and len(user_list_transactions.keys()) > 0:
            for i in range(n_retry_times + 1):
                start_time = time.time()
                try:
                    async with _spend_update_tx(
                        prisma_client, "LiteLLM_UserTable", outer_transaction=outer_transaction
                    ) as transaction:
                        async with transaction.batch_() as batcher:
                            # Sort by ID for consistent lock ordering across pods to prevent deadlocks.
                            # batch_() issues statements sequentially within the tx, so iteration
                            # order = lock acquisition order.
                            for user_id, response_cost in sorted(user_list_transactions.items()):
                                batcher.litellm_usertable.update_many(
                                    where={"user_id": user_id},
                                    data={"spend": {"increment": response_cost}},
                                )
                    break
                except Exception as e:
                    if outer_transaction is not None:
                        raise
                    await self.handle_spend_update_failure(
                        e=e,
                        attempt=i,
                        n_retry_times=n_retry_times,
                        start_time=start_time,
                        proxy_logging_obj=proxy_logging_obj,
                    )
        if on_table_committed is not None:
            on_table_committed("user_list_transactions")

        ### UPDATE END-USER TABLE ###
        end_user_list_transactions: Final = db_spend_update_transactions["end_user_list_transactions"]
        verbose_proxy_logger.debug("End-User Spend transactions: %s", end_user_list_transactions)
        if end_user_list_transactions is not None and len(end_user_list_transactions.keys()) > 0:
            await ProxyUpdateSpend.update_end_user_spend(
                n_retry_times=n_retry_times,
                prisma_client=prisma_client,
                proxy_logging_obj=proxy_logging_obj,
                end_user_list_transactions=end_user_list_transactions,
                outer_transaction=outer_transaction,
            )
        if on_table_committed is not None:
            on_table_committed("end_user_list_transactions")

        ### UPDATE TEAM Membership TABLE with spend ###
        team_member_list_transactions: Final = db_spend_update_transactions["team_member_list_transactions"]
        verbose_proxy_logger.debug("Team Membership Spend transactions: %s", team_member_list_transactions)
        if team_member_list_transactions is not None and len(team_member_list_transactions.keys()) > 0:
            # Track which team memberships will be updated for cache invalidation
            team_memberships_to_invalidate: Final[list[tuple[str, str]]] = []
            for key in team_member_list_transactions:
                # key is "team_id::<value>::user_id::<value>"
                team_id = key.split("::")[1]
                user_id = key.split("::")[3]
                team_memberships_to_invalidate.append((user_id, team_id))

            for i in range(n_retry_times + 1):
                start_time = time.time()
                try:
                    async with _spend_update_tx(
                        prisma_client, "LiteLLM_TeamMembership", outer_transaction=outer_transaction
                    ) as transaction:
                        await _write_team_member_spend(transaction, team_member_list_transactions)
                    # Transaction succeeded, break out of retry loop
                    break
                except Exception as e:
                    if outer_transaction is not None:
                        raise
                    await self.handle_spend_update_failure(
                        e=e,
                        attempt=i,
                        n_retry_times=n_retry_times,
                        start_time=start_time,
                        proxy_logging_obj=proxy_logging_obj,
                    )
            if on_table_committed is not None:
                on_table_committed("team_member_list_transactions")

            # Invalidate cache for updated team memberships
            # This ensures budget checks read fresh spend data from the database
            if outer_transaction is None and team_memberships_to_invalidate and proxy_logging_obj is not None:
                user_api_key_cache: Final = proxy_logging_obj.call_details.get("user_api_key_cache")
                if user_api_key_cache is not None:
                    with service_target(AUTH_OBJECTS_TARGET):
                        for user_id, team_id in team_memberships_to_invalidate:
                            await user_api_key_cache.async_delete_cache(
                                key=AuthObject.team_membership_reservation(user_id=user_id, team_id=team_id).key
                            )
                            verbose_proxy_logger.debug(
                                "Invalidated team membership cache for user_id=%s, team_id=%s", user_id, team_id
                            )
        elif on_table_committed is not None:
            on_table_committed("team_member_list_transactions")

        ai_tools: Final = db_spend_update_transactions.get("ai_tool_list_transactions")
        if ai_tools:
            for attempt in range(n_retry_times + 1):
                started = time.time()
                try:
                    async with _spend_update_tx(
                        prisma_client, "LiteLLM_TeamMemberAIToolSpend", outer_transaction=outer_transaction
                    ) as transaction:
                        await _write_ai_tool_spend(transaction, ai_tools)
                    break
                except Exception as error:
                    if outer_transaction is not None:
                        raise
                    await self.handle_spend_update_failure(error, attempt, n_retry_times, started, proxy_logging_obj)
        if on_table_committed is not None:
            on_table_committed("ai_tool_list_transactions")

        ### UPDATE KEY TABLE ###
        key_list_transactions: Final = db_spend_update_transactions["key_list_transactions"]
        verbose_proxy_logger.debug("KEY Spend transactions: %s", key_list_transactions)
        if key_list_transactions is not None and len(key_list_transactions.keys()) > 0:
            for i in range(n_retry_times + 1):
                start_time = time.time()
                try:
                    async with _spend_update_tx(
                        prisma_client, "LiteLLM_VerificationToken", outer_transaction=outer_transaction
                    ) as transaction:
                        async with transaction.batch_() as batcher:
                            # Sort by token for consistent lock ordering across pods to prevent deadlocks.
                            for token, response_cost in sorted(key_list_transactions.items()):
                                spend_increment: _SpendIncrement = {"increment": response_cost}
                                batcher.litellm_verificationtoken.update_many(  # 'update_many' prevents error from being raised if no row exists
                                    where={"token": token},
                                    data={
                                        "spend": spend_increment,
                                        "total_spend": spend_increment,
                                        "last_active": datetime.now(timezone.utc),
                                    },
                                )
                    break
                except Exception as e:
                    if outer_transaction is not None:
                        raise
                    await self.handle_spend_update_failure(
                        e=e,
                        attempt=i,
                        n_retry_times=n_retry_times,
                        start_time=start_time,
                        proxy_logging_obj=proxy_logging_obj,
                    )
        if on_table_committed is not None:
            on_table_committed("key_list_transactions")

        ### UPDATE PROJECT TABLE ###
        project_list_transactions: Final = db_spend_update_transactions.get("project_list_transactions")
        await DBSpendUpdateWriter._update_entity_spend_in_db(
            entity_name="Project",
            transactions=project_list_transactions,
            outer_transaction=outer_transaction,
            table_accessor="litellm_projecttable",
            where_field="project_id",
            n_retry_times=n_retry_times,
            prisma_client=prisma_client,
            proxy_logging_obj=proxy_logging_obj,
        )
        if on_table_committed is not None:
            on_table_committed("project_list_transactions")
        if outer_transaction is None:
            await DBSpendUpdateWriter._invalidate_project_caches(
                project_ids=tuple(project_list_transactions or ()),
                proxy_logging_obj=proxy_logging_obj,
            )

        ### UPDATE TAG TABLE ###
        tag_list_transactions: Final = db_spend_update_transactions["tag_list_transactions"]
        await DBSpendUpdateWriter._update_entity_spend_in_db(
            entity_name="Tag",
            transactions=tag_list_transactions,
            outer_transaction=outer_transaction,
            table_accessor="litellm_tagtable",
            where_field="tag_name",
            n_retry_times=n_retry_times,
            prisma_client=prisma_client,
            proxy_logging_obj=proxy_logging_obj,
        )
        if on_table_committed is not None:
            on_table_committed("tag_list_transactions")

        ### UPDATE MODEL ACCESS GROUP TABLE ###
        model_access_group_list_transactions: Final = db_spend_update_transactions.get(
            "model_access_group_list_transactions"
        )
        await DBSpendUpdateWriter._update_entity_spend_in_db(
            entity_name="Model access group",
            transactions=model_access_group_list_transactions,
            outer_transaction=outer_transaction,
            table_accessor="litellm_modelaccessgroupbudgettable",
            where_field="access_group_name",
            n_retry_times=n_retry_times,
            prisma_client=prisma_client,
            proxy_logging_obj=proxy_logging_obj,
        )
        if on_table_committed is not None:
            on_table_committed("model_access_group_list_transactions")

        ### UPDATE AGENT TABLE ###
        agent_list_transactions: Final = db_spend_update_transactions["agent_list_transactions"]
        await DBSpendUpdateWriter._update_entity_spend_in_db(
            entity_name="Agent",
            transactions=agent_list_transactions,
            outer_transaction=outer_transaction,
            table_accessor="litellm_agentstable",
            where_field="agent_id",
            n_retry_times=n_retry_times,
            prisma_client=prisma_client,
            proxy_logging_obj=proxy_logging_obj,
        )
        if on_table_committed is not None:
            on_table_committed("agent_list_transactions")

        await self._commit_customer_hierarchy_spend(
            db_spend_update_transactions,
            prisma_client=prisma_client,
            n_retry_times=n_retry_times,
            proxy_logging_obj=proxy_logging_obj,
            outer_transaction=outer_transaction,
            on_table_committed=on_table_committed,
        )

    @staticmethod
    async def _commit_customer_hierarchy_spend(
        db_spend_update_transactions: DBSpendUpdateTransactions,
        *,
        prisma_client: PrismaClient,
        n_retry_times: int,
        proxy_logging_obj: ProxyLogging,
        outer_transaction: _SpendTransaction | None,
        on_table_committed: Callable[[_SpendTableName], None] | None,
    ) -> None:
        """Increment the customer org, team and member rows a request ran under, one table per commit so a
        partial failure re-sends only the tables still owed."""
        for level in _CUSTOMER_HIERARCHY_LEVELS:
            if level.transactions.startswith("app_") and level.transactions not in db_spend_update_transactions:
                continue
            await DBSpendUpdateWriter._commit_customer_hierarchy_level(
                level,
                db_spend_update_transactions.get(level.transactions),
                prisma_client=prisma_client,
                n_retry_times=n_retry_times,
                proxy_logging_obj=proxy_logging_obj,
                outer_transaction=outer_transaction,
            )
            if on_table_committed is not None:
                on_table_committed(level.transactions)
            if outer_transaction is None and db_spend_update_transactions.get(level.transactions):
                await CustomerBudgetAlerting.detect_committed_batch(
                    {level.transactions: db_spend_update_transactions.get(level.transactions)},
                    prisma_client,
                    proxy_logging_obj.internal_usage_cache.dual_cache,
                )

    @staticmethod
    async def _commit_customer_hierarchy_level(
        level: _CustomerHierarchyLevel,
        transactions: Mapping[str, float] | None,
        *,
        prisma_client: PrismaClient,
        n_retry_times: int,
        proxy_logging_obj: ProxyLogging,
        outer_transaction: _SpendTransaction | None,
    ) -> None:
        if not transactions:
            return
        for attempt in range(n_retry_times + 1):
            if await DBSpendUpdateWriter._commit_customer_hierarchy_level_once(
                level,
                transactions,
                attempt=attempt,
                prisma_client=prisma_client,
                n_retry_times=n_retry_times,
                proxy_logging_obj=proxy_logging_obj,
                outer_transaction=outer_transaction,
            ):
                return

    @staticmethod
    async def _commit_customer_hierarchy_level_once(
        level: _CustomerHierarchyLevel,
        transactions: Mapping[str, float],
        *,
        attempt: int,
        prisma_client: PrismaClient,
        n_retry_times: int,
        proxy_logging_obj: ProxyLogging,
        outer_transaction: _SpendTransaction | None,
    ) -> bool:
        """One attempt at the level's increments; False means the attempt failed and was reported for retry."""
        start_time: Final = time.time()
        try:
            async with (
                _spend_update_tx(prisma_client, level.table, outer_transaction=outer_transaction) as tx,
                tx.batch_() as batcher,
            ):
                for entity_id, response_cost in sorted(transactions.items()):
                    level.batch_table(batcher).update_many(
                        where=_customer_spend_where(level, entity_id),
                        data={"spend": {"increment": response_cost}},
                    )
        except Exception as e:
            if outer_transaction is not None:
                raise
            await DBSpendUpdateWriter.handle_spend_update_failure(
                e=e,
                attempt=attempt,
                n_retry_times=n_retry_times,
                start_time=start_time,
                proxy_logging_obj=proxy_logging_obj,
            )
            return False
        return True

    @staticmethod
    @with_service_target(AUTH_OBJECTS_TARGET)
    async def _invalidate_project_caches(project_ids: Sequence[str], proxy_logging_obj: ProxyLogging | None) -> None:
        if not project_ids or proxy_logging_obj is None:
            return
        user_api_key_cache: Final = proxy_logging_obj.call_details.get("user_api_key_cache")
        if user_api_key_cache is None:
            return
        for project_id in project_ids:
            await user_api_key_cache.async_delete_cache(key=AuthObject.project(project_id).key)

    @staticmethod
    async def _update_entity_spend_in_db(
        entity_name: str,
        transactions: dict[str, float] | None,
        table_accessor: _EntitySpendTable,
        where_field: str,
        n_retry_times: int,
        prisma_client: PrismaClient,
        proxy_logging_obj: ProxyLogging,
        outer_transaction: _SpendTransaction | None = None,
    ):
        """
        Helper function to update spend for any entity type (team, org, tag, etc).

        Args:
            entity_name: Name of entity for logging (e.g., "Team", "Org", "Tag")
            transactions: Dictionary of {entity_id: response_cost}
            table_accessor: Prisma table accessor (e.g., prisma_client.db.litellm_teamtable)
            where_field: Field name for where clause (e.g., "team_id", "organization_id", "tag_name")
            n_retry_times: Number of retries on failure
            prisma_client: Prisma client instance
            proxy_logging_obj: Proxy logging object
            outer_transaction: Existing ledger transaction owning the complete delivery update
        """
        verbose_proxy_logger.debug("%s Spend transactions: %s", entity_name, transactions)
        if transactions is not None and len(transactions.keys()) > 0:
            for i in range(n_retry_times + 1):
                start_time = time.time()
                try:
                    async with _spend_update_tx(
                        prisma_client, _ENTITY_SPEND_MODELS[table_accessor], outer_transaction=outer_transaction
                    ) as transaction:
                        async with transaction.batch_() as batcher:
                            # Sort by entity_id for consistent lock ordering across pods to prevent deadlocks.
                            for entity_id, response_cost in sorted(transactions.items()):
                                verbose_proxy_logger.debug(
                                    "Updating spend for %s %s=%s by %s",
                                    entity_name,
                                    where_field,
                                    entity_id,
                                    response_cost,
                                )
                                _entity_spend_table(batcher, table_accessor).update_many(
                                    where={where_field: entity_id},
                                    data={"spend": {"increment": response_cost}},
                                )
                    break
                except Exception as e:
                    if outer_transaction is not None:
                        raise
                    await DBSpendUpdateWriter.handle_spend_update_failure(
                        e=e,
                        attempt=i,
                        n_retry_times=n_retry_times,
                        start_time=start_time,
                        proxy_logging_obj=proxy_logging_obj,
                    )

    # fmt: off

    @overload
    @staticmethod
    async def _update_daily_spend(
        n_retry_times: int,
        prisma_client: PrismaClient,
        proxy_logging_obj: ProxyLogging,
        daily_spend_transactions: dict[str, DailyUserSpendTransaction],
        entity_type: Literal["user"],
        entity_id_field: str,
    ) -> None: 
        ...

    @overload
    @staticmethod
    async def _update_daily_spend(
        n_retry_times: int,
        prisma_client: PrismaClient,
        proxy_logging_obj: ProxyLogging,
        daily_spend_transactions: dict[str, DailyTeamSpendTransaction],
        entity_type: Literal["team"],
        entity_id_field: str,
    ) -> None:
        ...

    @overload
    @staticmethod
    async def _update_daily_spend(
        n_retry_times: int,
        prisma_client: PrismaClient,
        proxy_logging_obj: ProxyLogging,
        daily_spend_transactions: dict[str, DailyOrganizationSpendTransaction],
        entity_type: Literal["org"],
        entity_id_field: str,
    ) -> None:
        ...

    @overload
    @staticmethod
    async def _update_daily_spend(
        n_retry_times: int,
        prisma_client: PrismaClient,
        proxy_logging_obj: ProxyLogging,
        daily_spend_transactions: dict[str, DailyEndUserSpendTransaction],
        entity_type: Literal["end_user"],
        entity_id_field: str,
    ) -> None:
        ...

    @overload
    @staticmethod
    async def _update_daily_spend(
        n_retry_times: int,
        prisma_client: PrismaClient,
        proxy_logging_obj: ProxyLogging,
        daily_spend_transactions: dict[str, DailyAgentSpendTransaction],
        entity_type: Literal["agent"],
        entity_id_field: str,
    ) -> None:
        ...

    @overload
    @staticmethod
    async def _update_daily_spend(
        n_retry_times: int,
        prisma_client: PrismaClient,
        proxy_logging_obj: ProxyLogging,
        daily_spend_transactions: dict[str, DailyCustomerMemberSpendTransaction],  # mutable-ok: shared writer removes committed batches for safe requeue
        entity_type: Literal["customer_member"],
        entity_id_field: str,
    ) -> None:
        ...

    @overload
    @staticmethod
    async def _update_daily_spend(
        n_retry_times: int,
        prisma_client: PrismaClient,
        proxy_logging_obj: ProxyLogging,
        daily_spend_transactions: dict[str, DailyTagSpendTransaction],
        entity_type: Literal["tag"],
        entity_id_field: str,
    ) -> None: 
        ...
    # fmt: on

    @staticmethod
    async def _update_daily_spend(
        n_retry_times: int,
        prisma_client: PrismaClient,
        proxy_logging_obj: ProxyLogging,
        daily_spend_transactions: dict[str, DailyUserSpendTransaction]
        | dict[str, DailyTeamSpendTransaction]
        | dict[str, DailyTagSpendTransaction]
        | dict[str, DailyOrganizationSpendTransaction]
        | dict[str, DailyEndUserSpendTransaction]
        | dict[str, DailyAgentSpendTransaction]
        | dict[str, DailyCustomerMemberSpendTransaction],
        entity_type: Literal["user", "team", "org", "tag", "end_user", "agent", "customer_member"],
        entity_id_field: str,
    ) -> None:
        """
        Generic function to update daily spend for any entity type (user, team, org, tag, end_user, agent)
        """
        from litellm.proxy.utils import raise_failed_update_spend_exception

        verbose_proxy_logger.debug(
            "Daily %s Spend transactions: %s", entity_type.capitalize(), len(daily_spend_transactions)
        )
        BATCH_SIZE: Final = 100
        start_time: Final = time.time()

        try:
            while daily_spend_transactions:
                for i in range(n_retry_times + 1):
                    try:
                        # Sort the transactions to minimize the probability of deadlocks by reducing the chance of concurrent
                        # trasactions locking the same rows/ranges in different orders.
                        transactions_to_process = dict(
                            sorted(
                                daily_spend_transactions.items(),
                                # Normally to avoid deadlocks we would sort by the index, but since we have sprinkled indexes
                                # on our schema like we're discount Salt Bae, we just sort by all fields that have an index,
                                # in an ad-hoc (but hopefully sensible) order of indexes. The actual ordering matters less than
                                # ensuring that all concurrent transactions sort in the same order.
                                # We could in theory use the dict key, as it contains basically the same fields, but this is more
                                # robust to future changes in the key format.
                                # If _update_daily_spend ever gets the ability to write to multiple tables at once, the sorting
                                # should sort by the table first.
                                key=lambda x: (
                                    x[1].get("date") or "",
                                    x[1].get(entity_id_field) or "",
                                    x[1].get("api_key") or "",
                                    x[1].get("model") or "",
                                    x[1].get("custom_llm_provider") or "",
                                ),
                            )[:BATCH_SIZE]
                        )

                        if len(transactions_to_process) == 0:
                            verbose_proxy_logger.debug(
                                "No new transactions to process for daily %s spend update", entity_type
                            )
                            return

                        table = DAILY_SPEND_TABLES[entity_type]
                        try:
                            # One statement per batch rather than per key: the same rows are
                            # aggregated, but concurrent writers no longer hold a batch's worth
                            # of row locks across a hundred round trips.
                            merged_batch = merge_by_conflict_key(
                                table=table, transactions=tuple(transactions_to_process.values())
                            )
                            sql, params = build_bulk_upsert(table=table, batch=merged_batch)
                            async with _spend_update_tx(prisma_client, table.name, "upsert_daily_spend") as transaction:
                                await transaction.execute_raw(sql, *params)
                                _mark_daily_spend_commit_started()
                            _mark_daily_spend_commit_finished()
                        except Exception as batch_error:
                            if db_write_failure_is_requeue_safe(batch_error):
                                spend_log_error(
                                    "Daily %s spend batch upsert failed. Table: %s, Rows: %d, Error: %s",
                                    entity_type,
                                    table.name,
                                    len(transactions_to_process),
                                    str(batch_error),
                                    exc=batch_error,
                                )
                                raise
                            for key in transactions_to_process:
                                daily_spend_transactions.pop(key, None)
                            spend_log_error(
                                "Spend tracking - dropped %d daily %s spend rows: the failed statement may have "
                                "applied or the database refused the data, so re-sending it is not safe. "
                                "Table: %s, Error: %s",
                                len(transactions_to_process),
                                entity_type,
                                table.name,
                                str(batch_error),
                                exc=batch_error,
                            )
                            raise

                        verbose_proxy_logger.debug(
                            f"Processed {len(transactions_to_process)} daily {entity_type} transactions in {time.time() - start_time:.2f}s"
                        )

                        # Remove processed transactions
                        for key in transactions_to_process:
                            daily_spend_transactions.pop(key, None)

                        break

                    except Exception as e:
                        from litellm.proxy.db.exception_handler import (
                            PrismaDBExceptionHandler,
                        )

                        is_retryable = (
                            isinstance(e, DB_RETRY_SAFE_ERROR_TYPES)
                            or PrismaDBExceptionHandler.is_deadlock_error(e)
                            or PrismaDBExceptionHandler.is_lock_timeout_error(e)
                        )
                        if not is_retryable:
                            raise
                        if i >= n_retry_times:
                            raise_failed_update_spend_exception(
                                e=e,
                                start_time=start_time,
                                proxy_logging_obj=proxy_logging_obj,
                            )
                        await asyncio.sleep(
                            # Sleep a random amount to avoid retrying and deadlocking again: when two transactions deadlock they are
                            # cancelled basically at the same time, so if they wait the same time they will also retry at the same time
                            # and thus they are more likely to deadlock again.
                            # Instead, we sleep a random amount so that they retry at slightly different times, lowering the chance of
                            # repeated deadlocks, and therefore of exceeding the retry limit.
                            random.uniform(2.0**i, 2.0 ** (i + 1))
                        )

        except Exception as e:
            raise_failed_update_spend_exception(e=e, start_time=start_time, proxy_logging_obj=proxy_logging_obj)

    @staticmethod
    async def update_daily_user_spend(
        n_retry_times: int,
        prisma_client: PrismaClient,
        proxy_logging_obj: ProxyLogging,
        daily_spend_transactions: dict[str, DailyUserSpendTransaction],
    ):
        """
        Batch job to update LiteLLM_DailyUserSpend table using in-memory daily_spend_transactions
        """
        await DBSpendUpdateWriter._update_daily_spend(
            n_retry_times=n_retry_times,
            prisma_client=prisma_client,
            proxy_logging_obj=proxy_logging_obj,
            daily_spend_transactions=daily_spend_transactions,
            entity_type="user",
            entity_id_field="user_id",
        )

    @staticmethod
    async def update_daily_team_spend(
        n_retry_times: int,
        prisma_client: PrismaClient,
        proxy_logging_obj: ProxyLogging,
        daily_spend_transactions: dict[str, DailyTeamSpendTransaction],
    ):
        """
        Batch job to update LiteLLM_DailyTeamSpend table using in-memory daily_spend_transactions
        """
        await DBSpendUpdateWriter._update_daily_spend(
            n_retry_times=n_retry_times,
            prisma_client=prisma_client,
            proxy_logging_obj=proxy_logging_obj,
            daily_spend_transactions=daily_spend_transactions,
            entity_type="team",
            entity_id_field="team_id",
        )

    @staticmethod
    async def update_daily_org_spend(
        n_retry_times: int,
        prisma_client: PrismaClient,
        proxy_logging_obj: ProxyLogging,
        daily_spend_transactions: dict[str, DailyOrganizationSpendTransaction],
    ):
        """
        Batch job to update LiteLLM_DailyOrganizationSpend table using in-memory daily_spend_transactions
        """
        await DBSpendUpdateWriter._update_daily_spend(
            n_retry_times=n_retry_times,
            prisma_client=prisma_client,
            proxy_logging_obj=proxy_logging_obj,
            daily_spend_transactions=daily_spend_transactions,
            entity_type="org",
            entity_id_field="organization_id",
        )

    @staticmethod
    async def update_daily_end_user_spend(
        n_retry_times: int,
        prisma_client: PrismaClient,
        proxy_logging_obj: ProxyLogging,
        daily_spend_transactions: dict[str, DailyEndUserSpendTransaction],
    ):
        """
        Batch job to update LiteLLM_DailyEndUserSpend table using in-memory daily_spend_transactions
        """
        await DBSpendUpdateWriter._update_daily_spend(
            n_retry_times=n_retry_times,
            prisma_client=prisma_client,
            proxy_logging_obj=proxy_logging_obj,
            daily_spend_transactions=daily_spend_transactions,
            entity_type="end_user",
            entity_id_field="end_user_id",
        )

    @staticmethod
    async def update_daily_agent_spend(
        n_retry_times: int,
        prisma_client: PrismaClient,
        proxy_logging_obj: ProxyLogging,
        daily_spend_transactions: dict[str, DailyAgentSpendTransaction],
    ):
        """
        Batch job to update LiteLLM_DailyAgentSpend table using in-memory daily_spend_transactions
        """
        await DBSpendUpdateWriter._update_daily_spend(
            n_retry_times=n_retry_times,
            prisma_client=prisma_client,
            proxy_logging_obj=proxy_logging_obj,
            daily_spend_transactions=daily_spend_transactions,
            entity_type="agent",
            entity_id_field="agent_id",
        )

    @staticmethod
    async def update_daily_customer_member_spend(
        n_retry_times: int,
        prisma_client: PrismaClient,
        proxy_logging_obj: ProxyLogging,
        daily_spend_transactions: dict[  # mutable-ok: shared writer removes committed batches for safe requeue
            str, DailyCustomerMemberSpendTransaction
        ],
    ) -> None:
        await DBSpendUpdateWriter._update_daily_spend(
            n_retry_times=n_retry_times,
            prisma_client=prisma_client,
            proxy_logging_obj=proxy_logging_obj,
            daily_spend_transactions=daily_spend_transactions,
            entity_type="customer_member",
            entity_id_field="customer_member_id",
        )

    @staticmethod
    async def update_daily_tag_spend(
        n_retry_times: int,
        prisma_client: PrismaClient,
        proxy_logging_obj: ProxyLogging,
        daily_spend_transactions: dict[str, DailyTagSpendTransaction],
    ):
        """
        Batch job to update LiteLLM_DailyTagSpend table using in-memory daily_spend_transactions
        """
        await DBSpendUpdateWriter._update_daily_spend(
            n_retry_times=n_retry_times,
            prisma_client=prisma_client,
            proxy_logging_obj=proxy_logging_obj,
            daily_spend_transactions=daily_spend_transactions,
            entity_type="tag",
            entity_id_field="tag",
        )

    def _record_request_error_safely(self, *, payload: SpendLogsPayload, prisma_client: PrismaClient | None) -> None:
        try:
            self._record_request_error(payload=payload, prisma_client=prisma_client)
        except Exception as error:  # noqa: BLE001  # error rollup failure must not skip sibling writes
            _report_spend_update_step_failure("_record_request_error", payload=payload, exc=error)

    @staticmethod
    def _record_request_error(*, payload: SpendLogsPayload, prisma_client: PrismaClient | None) -> None:
        if prisma_client is None:
            return
        start_time: Final = payload["startTime"]
        date: Final = start_time.isoformat() if isinstance(start_time, datetime) else str(start_time or "")
        if not date:
            return
        metadata: Final = _parse_spend_log_metadata(payload)
        internal_origin: Final = bool(metadata.get(INTERNAL_CALL_ORIGIN_METADATA_KEY))  # pyright: ignore[reportUnknownMemberType]  # TypedDict.get overloads carry Any defaults
        request_error_accumulator.record(
            payload=payload,
            request_status=prisma_client.get_request_status(payload),  # pyright: ignore[reportUnknownMemberType]  # legacy payload union; this caller supplies a typed spend payload
            date=date.split("T")[0],
            is_internal_call=internal_origin or _is_billed_retry_attempt(metadata),
        )

    async def _common_add_spend_log_transaction_to_daily_transaction(
        self,
        payload: dict | SpendLogsPayload,
        prisma_client: PrismaClient,
        type: Literal["user", "team", "org", "request_tags", "end_user", "agent", "customer_member"] = "user",
    ) -> BaseDailySpendTransaction | None:
        entity: Final = "tag" if type == "request_tags" else type
        identity_payload: Final = (
            MappingProxyType({**payload, "end_user": payload.get("end_user_id")}) if type == "end_user" else payload
        )
        if not daily_spend_entity_ids(identity_payload, entity):
            return None
        expected_keys: Final = ("startTime", "api_key")
        if not all(key in payload for key in expected_keys):
            verbose_proxy_logger.debug(
                "Missing expected keys: %s, in payload, skipping from daily_user_spend_transactions", expected_keys
            )
            return None

        any_expected_keys: Final = ["model", "mcp_namespaced_tool_name"]
        if not any(key in payload for key in any_expected_keys):
            verbose_proxy_logger.debug(
                "Missing any expected keys: %s, in payload, skipping from daily_user_spend_transactions",
                any_expected_keys,
            )
            return None
        elif "mcp_namespaced_tool_name" in payload:
            pass
        elif "model" in payload and ("custom_llm_provider" not in payload or "model_group" not in payload):
            verbose_proxy_logger.debug(
                "Missing custom_llm_provider or model_group in payload, skipping from daily_user_spend_transactions"
            )
            return None

        # TODO: remove the successful_requests/failed_requests counters below once the
        # admin UI has fully migrated to LiteLLM_DailyGatewayRequests, which is now the
        # source of truth for SGR. This path derives the counts from spend-log metadata
        # rather than from what the gateway answered, so the two intentionally disagree
        # (see litellm/proxy/middleware/billable_request_metrics_middleware.py). The
        # spend, token and per-entity columns written here stay either way.
        request_status: Final = prisma_client.get_request_status(payload)
        verbose_proxy_logger.debug("Logged request status: %s", request_status)
        _metadata: Final = _parse_spend_log_metadata(payload)
        usage_obj: Final = _metadata.get("usage_object", {}) or {}
        if isinstance(payload["startTime"], datetime):
            start_time: Final = payload["startTime"].isoformat()
            date = start_time.split("T")[0]
        elif isinstance(payload["startTime"], str):
            date = payload["startTime"].split("T")[0]
        else:
            verbose_proxy_logger.debug(
                "Invalid start time: %s, skipping from daily_user_spend_transactions", payload["startTime"]
            )
            return None
        try:
            call_type: Final = payload.get("call_type", None)
            endpoint: Final = spend_endpoint(call_type, _metadata) if call_type else None

            is_internal_call: Final = bool(_metadata.get(INTERNAL_CALL_ORIGIN_METADATA_KEY))
            caller_request: Final = not is_internal_call and not _is_billed_retry_attempt(_metadata)
            cache_read_input_tokens: Final = extract_cache_read_tokens(usage_obj)
            compression_saved_tokens: Final = extract_compression_saved_tokens(_metadata)
            cost_breakdown: Final = _metadata.get("cost_breakdown")
            savings_spend: Final = compute_savings_spend(
                model=payload.get("model", None),
                custom_llm_provider=payload.get("custom_llm_provider", None),
                compression_saved_tokens=compression_saved_tokens,
                gateway_injected_cache=marks_gateway_injection(_metadata, payload.get("model_id")),
                routing_decision=_metadata.get("routing_decision"),
                model_id=payload.get("model_id"),
                llm_router=get_llm_router,
                usage_object=usage_obj,
                cost_breakdown=cost_breakdown,
                recorded_autorouter_savings=_metadata.get("autorouter_savings"),
                recorded_autorouter_savings_estimate=_metadata.get("autorouter_savings_estimate"),
                billed_at=payload.get("endTime"),
            )
            timed_duration_ms: Final = _timed_request_duration_ms(payload, request_status, is_internal_call)

            daily_transaction: Final = BaseDailySpendTransaction(
                date=date,
                api_key=payload["api_key"],
                model=payload.get("model", None),
                model_group=payload.get("model_group", None),
                mcp_namespaced_tool_name=payload.get("mcp_namespaced_tool_name", None),
                custom_llm_provider=payload.get("custom_llm_provider", None),
                endpoint=endpoint,
                prompt_tokens=payload["prompt_tokens"],
                completion_tokens=payload["completion_tokens"],
                spend=payload["spend"],
                # Internal sub-calls (auto-router classifier, shadow eval's shadow and
                # judge) bill real spend and tokens to the key, but they are not
                # requests the caller made: counting them inflates request-volume
                # readers, and an auto-router savings figure computed on a shadow
                # duplicate credits savings for traffic no user sent.
                api_requests=1 if caller_request else 0,
                successful_requests=1 if caller_request and request_status == "success" else 0,
                failed_requests=1 if caller_request and request_status != "success" else 0,
                cache_read_input_tokens=cache_read_input_tokens,
                cache_creation_input_tokens=extract_cache_creation_tokens(usage_obj),
                compression_saved_tokens=compression_saved_tokens,
                compression_savings_spend=savings_spend.compression,
                prompt_caching_savings_spend=savings_spend.prompt_caching,
                gateway_injected_caching_savings_spend=savings_spend.gateway_injected_caching,
                autorouter_savings_spend=0.0 if is_internal_call else savings_spend.autorouter,
                guardrail_spend=guardrail_share_of_spend(
                    _metadata,
                    payload["spend"],  # pyright: ignore[reportUnknownArgumentType]  # legacy dict | SpendLogsPayload union
                ),
                customer_margin_spend=customer_margin_share_of_spend(
                    _metadata,
                    payload["spend"],  # pyright: ignore[reportUnknownArgumentType]  # legacy dict | SpendLogsPayload union
                ),
                total_response_time_ms=timed_duration_ms or 0,
                timed_requests=0 if timed_duration_ms is None else 1,
            )
            if type != "customer_member":
                return daily_transaction
            cache_cost, priced_cache_tokens = recorded_customer_cache_cost(
                cost_breakdown,
                daily_transaction["cache_read_input_tokens"],
                daily_transaction["cache_creation_input_tokens"],
            )
            return {**daily_transaction, "cache_cost": cache_cost, "priced_cache_tokens": priced_cache_tokens}
        except Exception as e:
            raise e

    async def add_spend_log_transaction_to_daily_user_transaction(
        self,
        payload: dict | SpendLogsPayload,
        prisma_client: PrismaClient | None = None,
    ):
        """
        Add a spend log transaction to the `daily_spend_update_queue`

        Key = @@unique([user_id, date, api_key, model, custom_llm_provider])    )

        If key exists, update the transaction with the new spend and usage
        """
        if prisma_client is None:
            verbose_proxy_logger.debug("prisma_client is None. Skipping writing spend logs to db.")
            return

        base_daily_transaction: Final = await self._common_add_spend_log_transaction_to_daily_transaction(
            payload, prisma_client, "user"
        )
        if base_daily_transaction is None:
            return

        endpoint_str: Final = base_daily_transaction.get("endpoint") or ""
        daily_transaction_key = f"{payload['user']}_{base_daily_transaction['date']}_{payload['api_key']}_{payload['model']}_{payload['custom_llm_provider']}_{endpoint_str}"
        daily_transaction: Final = DailyUserSpendTransaction(user_id=payload["user"], **base_daily_transaction)
        await self.daily_spend_update_queue.add_update(update={daily_transaction_key: daily_transaction})

    async def add_spend_log_transaction_to_daily_team_transaction(
        self,
        payload: SpendLogsPayload,
        prisma_client: PrismaClient | None = None,
    ) -> None:
        if prisma_client is None:
            verbose_proxy_logger.debug("prisma_client is None. Skipping writing spend logs to db.")
            return

        base_daily_transaction: Final = await self._common_add_spend_log_transaction_to_daily_transaction(
            payload, prisma_client, "team"
        )
        if base_daily_transaction is None:
            return
        if payload["team_id"] is None:
            verbose_proxy_logger.debug("team_id is None for request. Skipping incrementing team spend.")
            return

        endpoint_str: Final = base_daily_transaction.get("endpoint") or ""
        daily_transaction_key = f"{payload['team_id']}_{base_daily_transaction['date']}_{payload['api_key']}_{payload['model']}_{payload['custom_llm_provider']}_{endpoint_str}"
        daily_transaction: Final = DailyTeamSpendTransaction(team_id=payload["team_id"], **base_daily_transaction)
        await self.daily_team_spend_update_queue.add_update(update={daily_transaction_key: daily_transaction})

    async def add_spend_log_transaction_to_daily_org_transaction(
        self,
        payload: SpendLogsPayload,
        prisma_client: PrismaClient | None = None,
        org_id: str | None = None,
    ) -> None:
        if prisma_client is None:
            verbose_proxy_logger.debug("prisma_client is None. Skipping writing spend logs to db.")
            return

        if org_id is None:
            verbose_proxy_logger.debug("organization_id is None for request. Skipping incrementing organization spend.")
            return

        payload_with_org: Final = cast(
            SpendLogsPayload,
            {
                **payload,
                "organization_id": org_id,
            },
        )

        base_daily_transaction: Final = await self._common_add_spend_log_transaction_to_daily_transaction(
            payload_with_org, prisma_client, "org"
        )
        if base_daily_transaction is None:
            return

        endpoint_str: Final = base_daily_transaction.get("endpoint") or ""
        daily_transaction_key = f"{org_id}_{base_daily_transaction['date']}_{payload_with_org['api_key']}_{payload_with_org['model']}_{payload_with_org['custom_llm_provider']}_{endpoint_str}"
        daily_transaction: Final = DailyOrganizationSpendTransaction(organization_id=org_id, **base_daily_transaction)
        await self.daily_org_spend_update_queue.add_update(update={daily_transaction_key: daily_transaction})

    async def add_spend_log_transaction_to_daily_end_user_transaction(
        self,
        payload: SpendLogsPayload,
        prisma_client: PrismaClient | None = None,
    ) -> None:
        if prisma_client is None:
            verbose_proxy_logger.debug("prisma_client is None. Skipping writing spend logs to db.")
            return

        end_user_id: Final = payload.get("end_user")
        if end_user_id is None or end_user_id == "":
            verbose_proxy_logger.debug("end_user is None or empty for request. Skipping incrementing end user spend.")
            return

        payload_with_end_user_id: Final = cast(
            SpendLogsPayload,
            {
                **payload,
                "end_user_id": end_user_id,
            },
        )

        base_daily_transaction: Final = await self._common_add_spend_log_transaction_to_daily_transaction(
            payload_with_end_user_id, prisma_client, "end_user"
        )
        if base_daily_transaction is None:
            return

        endpoint_str: Final = base_daily_transaction.get("endpoint") or ""
        daily_transaction_key = f"{end_user_id}_{base_daily_transaction['date']}_{payload_with_end_user_id['api_key']}_{payload_with_end_user_id['model']}_{payload_with_end_user_id['custom_llm_provider']}_{endpoint_str}"
        daily_transaction: Final = DailyEndUserSpendTransaction(end_user_id=end_user_id, **base_daily_transaction)
        await self.daily_end_user_spend_update_queue.add_update(update={daily_transaction_key: daily_transaction})

    async def add_spend_log_transaction_to_daily_customer_member_transaction(
        self,
        payload: SpendLogsPayload,
        customer_hierarchy: CustomerHierarchyIds | None,
        prisma_client: PrismaClient | None = None,
    ) -> None:
        if prisma_client is None or customer_hierarchy is None or customer_hierarchy.customer_org_id is None:
            return
        member_id: Final = customer_hierarchy.customer_member_id or ""
        team_id: Final = customer_hierarchy.customer_team_id or ""
        org_id: Final = customer_hierarchy.customer_org_id
        base: Final = await self._common_add_spend_log_transaction_to_daily_transaction(  # pyright: ignore[reportUnknownMemberType]  # existing helper accepts legacy untyped payloads
            {**payload, "customer_member_id": member_id, "customer_team_id": team_id, "customer_org_id": org_id},
            prisma_client,
            "customer_member",
        )
        if base is None:
            return
        date: Final = utc_date_from_start_time(payload["startTime"])
        if date is None:
            return
        transaction: Final[DailyCustomerMemberSpendTransaction] = {
            **base,
            "date": date,
            "customer_member_id": member_id,
            "customer_team_id": team_id,
            "customer_org_id": org_id,
            "app_group_id": customer_hierarchy.app_group_id or "",
        }
        attributed: Final[DailyCustomerMemberSpendTransaction] = (
            {**transaction, "app_id": customer_hierarchy.app_id} if customer_hierarchy.app_id else transaction
        )
        table: Final = DAILY_SPEND_TABLES["customer_member"]
        key: Final = json.dumps(conflict_key(table, attributed))
        await self.daily_customer_member_spend_update_queue.add_update({key: attributed})

    async def add_spend_log_transaction_to_daily_agent_transaction(
        self,
        payload: SpendLogsPayload,
        prisma_client: PrismaClient | None = None,
    ) -> None:
        if prisma_client is None:
            verbose_proxy_logger.debug("prisma_client is None. Skipping writing spend logs to db.")
            return
        if payload["agent_id"] is None:
            return
        payload_with_agent_id: Final = cast(
            SpendLogsPayload,
            {
                **payload,
                "agent_id": payload["agent_id"],
            },
        )
        base_daily_transaction: Final = await self._common_add_spend_log_transaction_to_daily_transaction(
            payload_with_agent_id, prisma_client, "agent"
        )
        if base_daily_transaction is None:
            return
        endpoint_str: Final = base_daily_transaction.get("endpoint") or ""
        daily_transaction_key = f"{payload['agent_id']}_{base_daily_transaction['date']}_{payload_with_agent_id['api_key']}_{payload_with_agent_id['model']}_{payload_with_agent_id['custom_llm_provider']}_{endpoint_str}"
        daily_transaction: Final = DailyAgentSpendTransaction(agent_id=payload["agent_id"], **base_daily_transaction)
        await self.daily_agent_spend_update_queue.add_update(update={daily_transaction_key: daily_transaction})

    async def add_spend_log_transaction_to_daily_tag_transaction(
        self,
        payload: SpendLogsPayload,
        prisma_client: PrismaClient | None = None,
    ) -> None:
        if prisma_client is None:
            verbose_proxy_logger.debug("prisma_client is None. Skipping writing spend logs to db.")
            return

        base_daily_transaction: Final = await self._common_add_spend_log_transaction_to_daily_transaction(
            payload, prisma_client, "request_tags"
        )
        if base_daily_transaction is None:
            return
        if payload["request_tags"] is None:
            verbose_proxy_logger.debug("request_tags is None for request. Skipping incrementing tag spend.")
            return

        request_tags: Final = daily_spend_entity_ids(payload, "tag")
        for tag in request_tags:
            if tag is None:
                continue
            endpoint_str = base_daily_transaction.get("endpoint") or ""
            daily_transaction_key = f"{tag}_{base_daily_transaction['date']}_{payload['api_key']}_{payload['model']}_{payload['custom_llm_provider']}_{endpoint_str}"
            daily_transaction = DailyTagSpendTransaction(
                tag=tag, **base_daily_transaction, request_id=payload["request_id"]
            )

            await self.daily_tag_spend_update_queue.add_update(update={daily_transaction_key: daily_transaction})
