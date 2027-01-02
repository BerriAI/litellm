#### SPEND MANAGEMENT #####
import asyncio
import collections
import json
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from functools import partial, reduce
from itertools import groupby
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Final,
    Literal,
    NamedTuple,
    Protocol,
    TypeAlias,
    TypeVar,
    cast,  # noqa: TID251  # custom-logger and cold-storage payloads are untyped JSON
)

import fastapi
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.params import Depends as Dependency
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, TypeAdapter
from starlette.routing import Match
from starlette.types import Scope
from typing_extensions import ReadOnly, TypedDict, assert_never

import litellm
from litellm._internal_context import with_service_target
from litellm._logging import verbose_proxy_logger
from litellm.constants import (
    EMPTY_MAPPING,
    LITELLM_TRUNCATED_PAYLOAD_FIELD,
    LITTELM_INTERNAL_HEALTH_SERVICE_ACCOUNT_NAME,
    SPEND_CAPTURE_RATE_MAX_RANGE_DAYS,
)
from litellm.litellm_core_utils.classifier_logging import classifier_audit_fields, classifier_input_snapshot
from litellm.litellm_core_utils.core_helpers import as_str_mapping, float_of, require_get, sum_of
from litellm.proxy._types import *
from litellm.proxy._types import ProviderBudgetResponse, ProviderBudgetResponseObject
from litellm.proxy.auth.auth_checks import get_key_object
from litellm.proxy.auth.authorization import (
    AllRows,
    OwnedRows,
    ReadScope,
    can_read_log_owner,
    can_read_team_logs,
    resolve_owned_read_scope,
)
from litellm.proxy.auth.authorization_dependencies import (
    LogTeamLookup,
    LogTeamLookupDependency,
)
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.cache_invalidation_pubsub import broadcast_evictions
from litellm.proxy.common_utils.client_disconnect import stops_when_client_disconnects
from litellm.proxy.common_utils.openai_error_payload import error_status_code, openai_error_param, openai_error_type
from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup
from litellm.proxy.spend_tracking.committed_spend import drop_committed_spend
from litellm.proxy.spend_tracking.experimental_cost_features import (
    SPEND_RECONCILIATION_DISABLED_DETAIL,
    spend_reconciliation_flag_enabled,
)
from litellm.proxy.spend_tracking.session_page import (
    AGENT_CALL_TYPE_SQL,
    MCP_CALL_TYPES_SQL,
    REPORTING_SESSION_KEY_EXPR,
    SESSION_KEY_EXPR,
    SESSION_REPRESENTATIVE_ORDER_SQL,
    read_session_page,
)
from litellm.proxy.spend_tracking.spend_capture_rate import (
    BedrockBillingScope,
    ProviderBillingCredentialMissing,
    ProviderBillingRequestFailed,
    capture_rate_report,
)

# NOTE: Avoid module-level import from common_utils: proxy_server imports this
# module while common_utils may pull proxy_server during init, which can leave
# those names undefined. Import the helpers locally where they are used.
from litellm.proxy.spend_tracking.spend_log_api_key_scope import (
    spend_log_api_keys_for_teams,
    spend_log_api_keys_for_user,
)
from litellm.proxy.spend_tracking.spend_tracking_utils import (
    get_spend_by_team,
    get_spend_by_team_and_customer,
    spend_log_equality_filters,
)
from litellm.proxy.utils import handle_exception_on_proxy, hash_token_if_needed, query_raw_within_statement_timeout
from litellm.redis.stores.spend_counters import SPEND_COUNTERS_TARGET, key_counter, team_counter
from litellm.repositories.prisma_protocols import TableActions
from litellm.repositories.spend_log_insert import replicated_budget_entity_id
from litellm.repositories.spend_logs_repository import SpendLogsRepository
from litellm.repositories.table_repositories import OrganizationMembershipRepository, SpendLogReplicationRepository
from litellm.repositories.team_repository import TeamRepository
from litellm.types.proxy.spend_capture_rate import (
    CaptureRateReport,
    SpendCaptureProvider,
    SpendCaptureRateCheckSettings,
)

if TYPE_CHECKING:
    from prisma import models as prisma_models

    from litellm.proxy.proxy_server import PrismaClient
    from litellm.proxy.spend_tracking.cold_storage_handler import ColdStorageHandler
else:
    PrismaClient = Any

router: Final = APIRouter()

SPEND_LOGS_PAGINATION_COUNT_CAP: Final = 10000
_DECODED_JSON: Final = TypeAdapter(object)

_BATCH_CALL_TYPES_SQL: Final = "('acreate_batch', 'create_batch', 'aretrieve_batch', 'retrieve_batch')"
_ERROR_CODE_SQL: Final = "metadata->'error_information'->>'error_code'"
_INDEXED_ERROR_CODE_PREFIX_LENGTH: Final = 128
_INDEXED_ERROR_CODE_PREFIX_SQL: Final = f"left({_ERROR_CODE_SQL}, {_INDEXED_ERROR_CODE_PREFIX_LENGTH})"
_ERROR_CODE_INDEX_READY_SQL: Final = (
    "SELECT EXISTS (SELECT 1 FROM pg_index "
    "WHERE indexrelid = to_regclass('\"LiteLLM_SpendLogs_error_code_startTime_idx\"') AND indisvalid) AS ready"
)
_SPAN_TYPE_SQL_CONDITIONS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "mcp": f"call_type IN {MCP_CALL_TYPES_SQL}",
        "agent": f"call_type = {AGENT_CALL_TYPE_SQL}",
        "batch": f"call_type IN {_BATCH_CALL_TYPES_SQL}",
        "llm": (
            f"(call_type NOT IN {MCP_CALL_TYPES_SQL} AND call_type != {AGENT_CALL_TYPE_SQL} "
            f"AND call_type NOT IN {_BATCH_CALL_TYPES_SQL})"
        ),
    }
)
_SPEND_LOG_LIST_COLUMNS: Final = """
                request_id, call_type, api_key, spend, total_tokens,
                prompt_tokens, completion_tokens, "startTime", "endTime",
                "completionStartTime", model, model_id, model_group,
                custom_llm_provider, api_base, "user", metadata,
                cache_hit, cache_key, request_tags, team_id,
                organization_id, end_user, requester_ip_address,
                session_id, status, mcp_namespaced_tool_name, agent_id,
                litellm_call_id,
                COALESCE(request_duration_ms,
                    (EXTRACT(EPOCH FROM ("endTime" - "startTime")) * 1000)::INTEGER) AS request_duration_ms
"""

_INTERNAL_HEALTH_CHECK_API_KEYS: Final = (
    LITTELM_INTERNAL_HEALTH_SERVICE_ACCOUNT_NAME,
    hash_token(token=LITTELM_INTERNAL_HEALTH_SERVICE_ACCOUNT_NAME),
)

_RowT = TypeVar("_RowT")


class _SupportsModelDump(Protocol):
    def model_dump(self) -> Mapping[str, object]: ...


class _DeploymentEntry(Protocol):
    def get(self, key: str, /) -> object: ...


class _DeploymentRegistry(Protocol):
    def aliases(self) -> Mapping[str, object] | None: ...

    def all(self) -> Iterable[_DeploymentEntry]: ...


def _registered_deployment(registry: _DeploymentRegistry, model: str) -> _DeploymentEntry | None:
    model_group_alias: Final = registry.aliases()
    model_name: Final = (
        model_group_alias[model] if model_group_alias is not None and model in model_group_alias else model
    )
    matches: Final = [deployment for deployment in registry.all() if deployment.get("model_name") == model_name]
    return matches[-1] if matches else None


class _SpendLogsCountRow(TypedDict):
    total_count: int


class _SessionSpendRow(TypedDict):
    session_id: str
    api_key: ReadOnly[str]
    session_total_count: ReadOnly[int]
    session_total_spend: float
    session_total_duration_ms: ReadOnly[int]
    mcp_tool_call_count: int
    mcp_tool_call_spend: float
    session_cache_hit_count: ReadOnly[int]
    session_llm_count: ReadOnly[int]
    session_agent_count: ReadOnly[int]
    session_total_prompt_tokens: ReadOnly[int]
    session_total_completion_tokens: ReadOnly[int]
    session_total_tokens: ReadOnly[int]
    session_models: ReadOnly[Sequence[str]]


async def _error_code_index_is_ready(prisma_client: PrismaClient) -> bool:
    rows: Final = await _query_raw(prisma_client, _ERROR_CODE_INDEX_READY_SQL)
    return bool(rows) and rows[0].get("ready") is True


def _error_code_condition(placeholder: str, error_code: str, index_ready: bool) -> str:
    if not index_ready:
        return f"{_ERROR_CODE_SQL} = {placeholder}"
    if len(error_code.encode()) < _INDEXED_ERROR_CODE_PREFIX_LENGTH:
        return f"{_INDEXED_ERROR_CODE_PREFIX_SQL} = {placeholder}"
    return (
        f"{_INDEXED_ERROR_CODE_PREFIX_SQL} = left({placeholder}, {_INDEXED_ERROR_CODE_PREFIX_LENGTH}) "
        f"AND {_ERROR_CODE_SQL} = {placeholder}"
    )


_SESSION_MODELS_LIMIT: Final = 10
_MAX_SQL_LIMIT: Final = 2**63 - 1
_SESSION_MODEL_NAME_MAX_LEN: Final = 256


class _SessionSpendStats(NamedTuple):
    session_total_count: int
    session_total_spend: float
    session_total_duration_ms: int
    mcp_tool_call_count: int
    mcp_tool_call_spend: float
    session_cache_hit_count: int
    session_llm_count: int
    session_agent_count: int
    session_total_prompt_tokens: int
    session_total_completion_tokens: int
    session_total_tokens: int
    session_models: Sequence[str]
    session_models_truncated: bool


_SessionSpendMap: TypeAlias = Mapping[tuple[str, str], _SessionSpendStats]


async def _query_raw(prisma_client: PrismaClient, sql_query: str, *args: object) -> Sequence[Mapping[str, object]]:
    """Run a raw read query and return its rows."""
    return await prisma_client.db.query_raw(sql_query, *args)


def _iso_text(value: object) -> str:
    if isinstance(value, str):
        return value
    raise TypeError("fromisoformat: argument must be str")


def _display_date(row: Mapping[str, object]) -> str:
    return datetime.fromisoformat(_iso_text(row["date"])).strftime("%b %d")


def _display_dated_rows(rows: Sequence[Mapping[str, object]]) -> Sequence[Mapping[str, object]]:
    dated_rows: Final = sorted(((_display_date(row), row) for row in rows), key=lambda dated: dated[0])
    return [{**row, "date": display_date} for display_date, row in dated_rows]


def _column_total(rows: Sequence[Mapping[str, object]], column: str) -> object:
    return reduce(sum_of, (row.get(column, 0) for row in rows), 0)


def _rounded_spend(value: object) -> float:
    if isinstance(value, (int, float)):
        return round(value, 2)
    raise TypeError(f"type {type(value).__name__} doesn't define __round__ method")


class SpendLogReplicationStatus(BaseModel):
    model_config = ConfigDict(frozen=True)

    region: str
    enabled: bool


class SpendLogReplicationUpdate(BaseModel):
    model_config = ConfigDict(frozen=True)

    enabled: bool


_replication_auth: Final = Dependency(
    cast("Callable[..., object]", user_api_key_auth)  # cast-ok: ddtrace obscures the wrapped auth dependency signature
)


@router.get("/spend/logs/replication")
async def get_spend_log_replication(
    auth: Annotated[UserAPIKeyAuth, _replication_auth],
) -> SpendLogReplicationStatus | None:
    """Return the regional request-log capture state, or null before a worker configures it."""
    from prisma.errors import TableNotFoundError

    from litellm.proxy.proxy_server import prisma_client

    if auth.user_role not in (LitellmUserRoles.PROXY_ADMIN, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY):
        raise HTTPException(status_code=403, detail="Proxy admin access required")
    if prisma_client is None:
        return None
    repository: Final = SpendLogReplicationRepository(prisma_client, use_writer=True)
    try:
        row: Final = await repository.table.find_unique(where={"id": 1})
    except TableNotFoundError:
        return None
    return None if row is None else SpendLogReplicationStatus(region=row.region, enabled=row.enabled)


@router.patch("/spend/logs/replication")
async def set_spend_log_replication(
    update: SpendLogReplicationUpdate,
    auth: Annotated[UserAPIKeyAuth, _replication_auth],
) -> SpendLogReplicationStatus:
    """Pause or resume capture of new local request-log metadata."""
    from prisma.errors import RecordNotFoundError, TableNotFoundError

    from litellm.proxy.proxy_server import prisma_client

    if auth.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(status_code=403, detail="Proxy admin access required")
    worker_missing: Final = "Start a regional replication worker first"
    if prisma_client is None:
        raise HTTPException(status_code=409, detail=worker_missing)
    repository: Final = SpendLogReplicationRepository(prisma_client, use_writer=True)
    try:
        row: Final = await repository.table.update(where={"id": 1}, data={"enabled": update.enabled})
    except (RecordNotFoundError, TableNotFoundError) as error:
        raise HTTPException(status_code=409, detail=worker_missing) from error
    if row is None:
        raise HTTPException(status_code=409, detail=worker_missing)
    return SpendLogReplicationStatus(region=row.region, enabled=row.enabled)


async def _scope_api_keys(
    prisma_client: PrismaClient, *, where_conditions: Mapping[str, object], start: datetime | None, end: datetime | None
) -> tuple[str, ...] | None:
    """The api_keys behind a ``"user"`` / ``team_id`` filter, so the unindexed column is only checked on rows the
    ``(api_key, "startTime")`` index already picked."""
    if start is None or end is None or isinstance(where_conditions.get("api_key"), str):
        return None
    user_id: Final = where_conditions.get("user")
    if isinstance(user_id, str):
        return await spend_log_api_keys_for_user(prisma_client, user_id, start.date(), end.date())
    team_id: Final = where_conditions.get("team_id")
    if isinstance(team_id, str):
        return await spend_log_api_keys_for_teams(prisma_client, (team_id,), start.date(), end.date())
    return None


async def _query_raw_or_none(
    prisma_client: PrismaClient, sql_query: str, *args: object
) -> Sequence[Mapping[str, object]] | None:
    """``_query_raw`` for the call sites that guard the result against ``None``."""
    return await _query_raw(prisma_client, sql_query, *args)


async def _query_spend_logs(prisma_client: PrismaClient, sql_query: str, *args: object) -> Sequence[_RowT]:
    return cast(  # cast-ok: callers declare the row shape their SELECT list produces
        "Sequence[_RowT]", await query_raw_within_statement_timeout(prisma_client, sql_query, *args)
    )


_SpendLogIdColumn: TypeAlias = Literal["request_id", "litellm_call_id"]
_SpendLogReadRelation: TypeAlias = Literal['"LiteLLM_SpendLogs"', '"LiteLLM_SpendLogReporting"']


async def _has_spend_log_reporting(prisma_client: PrismaClient) -> bool:
    rows: Final = await query_raw_within_statement_timeout(
        prisma_client, """SELECT to_regclass('"LiteLLM_SpendLogReporting"') IS NOT NULL AS reporting_available"""
    )
    return bool(rows and rows[0].get("reporting_available") is True)


@dataclass(frozen=True, slots=True)
class _SpendLogWindow:
    start: datetime | None = None
    end: datetime | None = None


_UNBOUNDED_SPEND_LOG_WINDOW: Final = _SpendLogWindow()


def _spend_log_id_filter(
    id_column: _SpendLogIdColumn, lookup_id: str, window: _SpendLogWindow
) -> tuple[str, tuple[object, ...]]:
    match id_column:
        case "request_id":
            return "request_id = $1", (lookup_id,)
        case "litellm_call_id":
            bounds: Final = tuple(
                (operator, bound.isoformat())
                for operator, bound in ((">=", window.start), ("<=", window.end))
                if bound is not None
            )
            bound_sql: Final = "".join(
                f""" AND "startTime" {operator} (${index}::timestamptz AT TIME ZONE 'UTC')"""
                for index, (operator, _) in enumerate(bounds, start=2)
            )
            return f"litellm_call_id = $1{bound_sql}", (lookup_id, *(bound for _, bound in bounds))


def _spend_log_lookup_timeout_hint(id_column: _SpendLogIdColumn) -> str:
    match id_column:
        case "request_id":
            return "Try again"
        case "litellm_call_id":
            return (
                "Pass a narrower start_date and end_date, or ask an admin to check that the "
                "LiteLLM_SpendLogs_litellm_call_id_idx index exists and is valid"
            )


async def _query_spend_logs_by_id(
    prisma_client: PrismaClient, id_column: _SpendLogIdColumn, sql_query: str, *args: object
) -> Sequence[Mapping[str, object]]:
    return await query_raw_within_statement_timeout(
        prisma_client,
        sql_query,
        *args,
        what=f"Spend log lookup by {id_column}",
        hint=_spend_log_lookup_timeout_hint(id_column),
    )


@dataclass(frozen=True, slots=True)
class _SpendLogsReader:
    prisma_client: PrismaClient
    relation: _SpendLogReadRelation = '"LiteLLM_SpendLogs"'

    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]:
        return await query_raw_within_statement_timeout(
            self.prisma_client, query.replace('"LiteLLM_SpendLogs"', self.relation), *args
        )


class _TeamTable(Protocol):
    """The subset of the Prisma team table API this module uses."""

    async def find_unique(self, *, where: Mapping[str, object]) -> _SupportsModelDump | None: ...

    async def find_many(self, *, where: Mapping[str, object]) -> Sequence[_SupportsModelDump]: ...

    async def update_many(self, *, data: Mapping[str, float], where: Mapping[str, object]) -> int: ...


def _spend_logs_table(prisma_client: PrismaClient) -> TableActions["prisma_models.LiteLLM_SpendLogs"]:
    return SpendLogsRepository(prisma_client).table


async def _org_admin_organization_ids(
    prisma_client: PrismaClient, user_api_key_dict: UserAPIKeyAuth, *, route: str
) -> tuple[str, ...] | None:
    if user_api_key_dict.user_role != LitellmUserRoles.ORG_ADMIN or _reads_spend_logs_as_key(
        user_api_key_dict, route=route
    ):
        return None
    if user_api_key_dict.user_id is None:
        return ()
    memberships: Final = await OrganizationMembershipRepository(prisma_client).table.find_many(
        where={"user_id": user_api_key_dict.user_id}
    )
    return tuple(
        membership.organization_id
        for membership in memberships
        if membership.user_role == LitellmUserRoles.ORG_ADMIN.value
    )


_LOCK_ALL_TEAMS_SQL: Final = (
    'SELECT 1 AS locked FROM "LiteLLM_TeamTable" WHERE TRUE ORDER BY team_id COLLATE "C" FOR UPDATE'
)
_LOCK_ALL_KEYS_SQL: Final = (
    'SELECT 1 AS locked FROM "LiteLLM_VerificationToken" WHERE TRUE ORDER BY token COLLATE "C" FOR UPDATE'
)


def _team_table(prisma_client: PrismaClient) -> _TeamTable:
    return TeamRepository(prisma_client).table


def _spend_logs_daily_summary_sql(
    *,
    start_date_iso: str,
    last_instant_of_end_date_iso: str,
    api_key: str | None,
    request_id: str | None,
    user_id: str | None,
    organization_ids: tuple[str, ...] | None = None,
) -> tuple[str, tuple[object, ...]]:
    filter_params: Final[tuple[tuple[str, object], ...]] = tuple(
        (column, value)
        for column, value in (
            ("api_key", api_key),
            ("request_id", request_id),
            ('"user"', user_id),
        )
        if value is not None
    )
    filter_clauses: Final[tuple[str, ...]] = tuple(
        f"AND {column} = ${index}" for index, (column, _) in enumerate(filter_params, start=3)
    )
    filter_sql: Final = "\n".join(filter_clauses)
    organization_param: Final = 3 + len(filter_params)
    organization_clause: Final = (
        f'AND "organization_id" = ANY(${organization_param}::text[])' if organization_ids is not None else ""
    )
    sql_query: Final = f"""
SELECT
    to_char(date_trunc('day', "startTime"), 'YYYY-MM-DD') AS day,
    api_key,
    "user",
    model,
    SUM(spend) AS spend
FROM "LiteLLM_SpendLogs"
WHERE "startTime" >= ($1::timestamptz AT TIME ZONE 'UTC') AND "startTime" <= ($2::timestamptz AT TIME ZONE 'UTC')
{filter_sql}
{organization_clause}
GROUP BY 1, 2, 3, 4
ORDER BY 1
"""
    params: Final[tuple[object, ...]] = (
        start_date_iso,
        last_instant_of_end_date_iso,
        *(value for _, value in filter_params),
        *((organization_ids,) if organization_ids is not None else ()),
    )
    return sql_query, params


def _sum_spend_by(
    rows: Sequence[Mapping[str, object]], column: Literal["api_key", "user", "model"]
) -> Mapping[object, float]:
    spends: Final[dict[object, list[float]]] = {}  # mutable-ok: built and summed here, never handed out
    for row in rows:
        spends.setdefault(row[column], []).append(float_of(row["spend"]))
    return {key: sum(values) for key, values in spends.items()}


def _daily_summary_item(summary_date: date, rows: Sequence[Mapping[str, object]]) -> Mapping[str, object]:
    api_key_spend: Final = {key: value for key, value in _sum_spend_by(rows, "api_key").items() if isinstance(key, str)}
    return {
        **api_key_spend,
        "startTime": summary_date,
        "spend": sum(float_of(row["spend"]) for row in rows),
        "users": _sum_spend_by(rows, "user"),
        "models": _sum_spend_by(rows, "model"),
    }


async def _find_spend_logs(
    prisma_client: PrismaClient,
    where: Mapping[str, object],
    order: Mapping[str, str],
    take: int,
    http_response: Response,
) -> Sequence[_SupportsModelDump]:
    """Read spend log rows as Prisma model instances, capped at ``take`` rows."""
    rows: Final = await _spend_logs_table(prisma_client).find_many(where=where, order=order, take=take)
    if len(rows) == take:
        http_response.headers["x-litellm-spend-logs-truncated"] = "true"
        verbose_proxy_logger.warning(
            "/spend/logs result truncated to the %s most recent rows; use /spend/logs/v2 for paginated access",
            take,
        )
    return rows


class _RequestIdEquals(TypedDict):
    request_id: ReadOnly[str]


class _LitellmCallIdEquals(TypedDict):
    litellm_call_id: ReadOnly[str]


def _request_id_or_call_id_clause(request_id: str) -> tuple[_RequestIdEquals, _LitellmCallIdEquals]:
    request_id_clause: Final[_RequestIdEquals] = {"request_id": request_id}
    call_id_clause: Final[_LitellmCallIdEquals] = {"litellm_call_id": request_id}
    return (request_id_clause, call_id_clause)


async def _find_spend_log_owners(
    prisma_client: PrismaClient, id_column: _SpendLogIdColumn, lookup_id: str, window: _SpendLogWindow
) -> frozenset[tuple[str | None, str | None]]:
    """Read the distinct ``(user, team_id)`` owner pairs across every spend log row
    whose ``id_column`` is ``lookup_id``.

    ``litellm_call_id`` is populated from the client-settable ``x-litellm-call-id``
    request header, so it is not guaranteed unique to one tenant: any number of rows
    can match one id. The read is uncapped because a flood of another tenant's rows
    carrying the caller's id could otherwise push the caller's own owner pair past a
    row-sample cap and lock them out of their own lookup.
    """
    id_filter, id_params = _spend_log_id_filter(id_column, lookup_id, window)
    rows: Final = await _query_spend_logs_by_id(
        prisma_client,
        id_column,
        f'SELECT DISTINCT "user", team_id FROM "LiteLLM_SpendLogs" WHERE {id_filter}',
        *id_params,
    )
    return frozenset(_fetched_row_owner(row) for row in rows)


async def _count_spend_logs(prisma_client: PrismaClient, where: Mapping[str, object]) -> int:
    """Count the spend log rows matching ``where``."""
    return await _spend_logs_table(prisma_client).count(where=where)


async def _find_team_row(prisma_client: PrismaClient, team_id: str) -> _SupportsModelDump | None:
    """Read a single team row as a Prisma model instance."""
    return await _team_table(prisma_client).find_unique(where={"team_id": team_id})


@router.get(
    "/spend/keys",
    tags=["Budget & Spend Tracking"],
    dependencies=[Depends(user_api_key_auth)],
    include_in_schema=False,
)
async def spend_key_fn(
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    View keys created, ordered by spend.

    - Admin callers (PROXY_ADMIN / PROXY_ADMIN_VIEW_ONLY) see every key in
      the database.
    - All other callers (INTERNAL_USER / INTERNAL_USER_VIEW_ONLY, etc.) are
      scoped to keys they own (``user_id == caller``). A caller with no
      ``user_id`` has no scope and receives an empty list rather than the
      full table.

    Example Request:
    ```
    curl -X GET "http://0.0.0.0:8000/spend/keys" \
-H "Authorization: Bearer $LITELLM_MASTER_KEY"
    ```
    """

    from litellm.proxy.proxy_server import prisma_client

    try:
        if prisma_client is None:
            raise Exception(
                "Database not connected. Connect a database to your proxy - https://docs.litellm.ai/docs/simple_proxy#managing-auth---virtual-keys"
            )

        if is_admin_view_safe(user_api_key_dict=user_api_key_dict):
            return await prisma_client.get_data(table_name="key", query_type="find_all")

        caller_user_id: Final = user_api_key_dict.user_id
        if not caller_user_id:
            return []
        return await prisma_client.get_data(
            table_name="key",
            query_type="find_all",
            user_id=caller_user_id,
        )

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": str(e)},
        )


def _strip_password_from_users(users: object) -> None:
    """Strip password field from a list of user objects."""
    for user in users if isinstance(users, list) else [users]:
        if user and hasattr(user, "__dict__"):
            user.__dict__.pop("password", None)
        elif isinstance(user, dict):
            user.pop("password", None)


@router.get(
    "/spend/users",
    tags=["Budget & Spend Tracking"],
    dependencies=[Depends(user_api_key_auth)],
    include_in_schema=False,
)
async def spend_user_fn(
    user_id: str | None = fastapi.Query(
        default=None,
        description="Get User Table row for user_id",
    ),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    View users created, ordered by spend.

    - Admin callers (PROXY_ADMIN / PROXY_ADMIN_VIEW_ONLY) see every user, or
      a specific user when ``user_id`` is supplied.
    - All other callers may only read their own row. If they supply a
      ``user_id`` query parameter that does not match their authenticated
      ``user_id`` the request is rejected with HTTP 403; supplying their
      own id (or none at all) returns just their row. A caller with no
      ``user_id`` on their key has no scope and receives an empty list
      rather than the full table.

    Example Request:
    ```
    curl -X GET "http://0.0.0.0:8000/spend/users" \
-H "Authorization: Bearer $LITELLM_MASTER_KEY"
    ```

    View User Table row for user_id
    ```
    curl -X GET "http://0.0.0.0:8000/spend/users?user_id=1234" \
-H "Authorization: Bearer $LITELLM_MASTER_KEY"
    ```
    """
    from litellm.proxy.proxy_server import prisma_client

    try:
        if prisma_client is None:
            raise Exception(
                "Database not connected. Connect a database to your proxy - https://docs.litellm.ai/docs/simple_proxy#managing-auth---virtual-keys"
            )

        if not is_admin_view_safe(user_api_key_dict=user_api_key_dict):
            caller_user_id: Final = user_api_key_dict.user_id
            if not caller_user_id:
                return []
            if user_id is not None and user_id != caller_user_id:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail={"error": "Not authorized to view spend for another user."},
                )
            user_id = caller_user_id

        if user_id is not None:
            user_info = await prisma_client.get_data(table_name="user", query_type="find_unique", user_id=user_id)
            result = [user_info]
        else:
            user_info = await prisma_client.get_data(table_name="user", query_type="find_all")
            result = user_info

        _strip_password_from_users(result)
        return result

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": str(e)},
        )


def _parse_utc_day(value: str | None, param_name: str) -> datetime | None:
    """Parse an optional YYYY-MM-DD query param to a UTC datetime, so the SQL
    day window never depends on the database session timezone."""
    if value is None:
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": f"{param_name} must be a YYYY-MM-DD date, got {value!r}"},
        )


@router.get(
    "/spend/tags",
    tags=["Budget & Spend Tracking"],
    dependencies=[Depends(user_api_key_auth)],
    responses={
        200: {"model": list[LiteLLM_SpendLogs]},
    },
)
async def view_spend_tags(
    log_team_lookup: LogTeamLookupDependency,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    start_date: str | None = fastapi.Query(
        default=None,
        description="Time from which to start viewing key spend",
    ),
    end_date: str | None = fastapi.Query(
        default=None,
        description="Time till which to view key spend",
    ),
):
    """
    LiteLLM Enterprise - View Spend Per Request Tag

    - Admin callers (PROXY_ADMIN / PROXY_ADMIN_VIEW_ONLY) see tag aggregates
      across every spend log.
    - All other callers see aggregates over their own spend logs and those of
      teams they may view, exactly like ``/spend/logs/ui``.

    Example Request:
    ```
    curl -X GET "http://0.0.0.0:8000/spend/tags" \
-H "Authorization: Bearer $LITELLM_MASTER_KEY"
    ```

    Spend with Start Date and End Date
    ```
    curl -X GET "http://0.0.0.0:8000/spend/tags?start_date=2022-01-01&end_date=2022-02-01" \
-H "Authorization: Bearer $LITELLM_MASTER_KEY"
    ```
    """

    from litellm.proxy.proxy_server import prisma_client

    try:
        if prisma_client is None:
            raise Exception(
                "Database not connected. Connect a database to your proxy - https://docs.litellm.ai/docs/simple_proxy#managing-auth---virtual-keys"
            )

        read_scope: Final = (
            AllRows()
            if is_admin_view_safe(user_api_key_dict=user_api_key_dict)
            else await _spend_log_read_scope(user_api_key_dict, log_team_lookup)
            if _can_user_view_spend_log(user_api_key_dict=user_api_key_dict)
            else OwnedRows(user_api_key_dict.user_id)
        )
        response: Final = await get_spend_by_tags(
            prisma_client=prisma_client,
            read_scope=read_scope,
            start_date=_parse_utc_day(start_date, "start_date"),
            end_date=_parse_utc_day(end_date, "end_date"),
        )

        return response
    except Exception as e:
        if isinstance(e, HTTPException):
            raise ProxyException(
                message=getattr(e, "detail", f"/spend/tags Error({e})"),
                type="internal_error",
                param=openai_error_param(e),
                code=getattr(e, "status_code", status.HTTP_500_INTERNAL_SERVER_ERROR),
            )
        elif isinstance(e, ProxyException):
            raise e
        raise ProxyException(
            message="/spend/tags Error" + str(e),
            type="internal_error",
            param=openai_error_param(e),
            code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )


async def get_global_activity_internal_user(
    user_api_key_dict: UserAPIKeyAuth, start_date: datetime, end_date: datetime
):
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=500, detail={"error": "No db connected"})

    user_id: Final = user_api_key_dict.user_id
    if user_id is None:
        raise HTTPException(status_code=500, detail={"error": "No user_id found"})

    sql_query: Final = """
    SELECT
        date_trunc('day', "startTime") AS date,
        COUNT(*) AS api_requests,
        SUM(total_tokens) AS total_tokens
    FROM "LiteLLM_SpendLogs"
    WHERE "startTime" >= ($1::timestamptz AT TIME ZONE 'UTC')
      AND "startTime" <  (($2::timestamptz + INTERVAL '1 day') AT TIME ZONE 'UTC')
    AND "user" = $3
    GROUP BY date_trunc('day', "startTime")
    """
    db_response: Final[Sequence[Mapping[str, object]] | None] = await _query_raw_or_none(
        prisma_client, sql_query, start_date, end_date, user_id
    )

    return db_response


@router.get(
    "/global/activity",
    tags=["Budget & Spend Tracking"],
    dependencies=[Depends(user_api_key_auth)],
    responses={
        200: {"model": list[LiteLLM_SpendLogs]},
    },
    include_in_schema=False,
)
async def get_global_activity(
    start_date: str | None = fastapi.Query(
        default=None,
        description="Time from which to start viewing spend",
    ),
    end_date: str | None = fastapi.Query(
        default=None,
        description="Time till which to view spend",
    ),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Get number of API Requests, total tokens through proxy

    {
        "daily_data": [
                const chartdata = [
                {
                date: 'Jan 22',
                api_requests: 10,
                total_tokens: 2000
                },
                {
                date: 'Jan 23',
                api_requests: 10,
                total_tokens: 12
                },
        ],
        "sum_api_requests": 20,
        "sum_total_tokens": 2012
    }
    """

    if start_date is None or end_date is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "Please provide start_date and end_date"},
        )

    start_date_obj: Final = datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end_date_obj: Final = datetime.strptime(end_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)

    from litellm.proxy.proxy_server import prisma_client

    try:
        if prisma_client is None:
            raise Exception(
                "Database not connected. Connect a database to your proxy - https://docs.litellm.ai/docs/simple_proxy#managing-auth---virtual-keys"
            )

        db_response: Sequence[Mapping[str, object]] | None
        if (
            user_api_key_dict.user_role == LitellmUserRoles.INTERNAL_USER
            or user_api_key_dict.user_role == LitellmUserRoles.INTERNAL_USER_VIEW_ONLY
        ):
            db_response = await get_global_activity_internal_user(user_api_key_dict, start_date_obj, end_date_obj)
        else:
            sql_query: Final = """
            SELECT
                date_trunc('day', "startTime") AS date,
                COUNT(*) AS api_requests,
                SUM(total_tokens) AS total_tokens
            FROM "LiteLLM_SpendLogs"
            WHERE "startTime" >= ($1::timestamptz AT TIME ZONE 'UTC')
              AND "startTime" <  (($2::timestamptz + INTERVAL '1 day') AT TIME ZONE 'UTC')
            GROUP BY date_trunc('day', "startTime")
            """
            db_response = await _query_raw_or_none(prisma_client, sql_query, start_date_obj, end_date_obj)

        if db_response is None:
            return []

        data_to_return: Final = {
            "daily_data": _display_dated_rows(db_response),
            "sum_api_requests": _column_total(db_response, "api_requests"),
            "sum_total_tokens": _column_total(db_response, "total_tokens"),
        }

        return data_to_return

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": str(e)},
        )


async def get_global_activity_model_internal_user(
    user_api_key_dict: UserAPIKeyAuth, start_date: datetime, end_date: datetime
):
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=500, detail={"error": "No db connected"})

    user_id: Final = user_api_key_dict.user_id
    if user_id is None:
        raise HTTPException(status_code=500, detail={"error": "No user_id found"})

    sql_query: Final = """
    SELECT
        model_group,
        date_trunc('day', "startTime") AS date,
        COUNT(*) AS api_requests,
        SUM(total_tokens) AS total_tokens
    FROM "LiteLLM_SpendLogs"
    WHERE "startTime" >= ($1::timestamptz AT TIME ZONE 'UTC')
      AND "startTime" <  (($2::timestamptz + INTERVAL '1 day') AT TIME ZONE 'UTC')
    AND "user" = $3
    GROUP BY model_group, date_trunc('day', "startTime")
    """
    db_response: Final[Sequence[Mapping[str, object]] | None] = await _query_raw_or_none(
        prisma_client, sql_query, start_date, end_date, user_id
    )

    return db_response


@router.get(
    "/global/activity/model",
    tags=["Budget & Spend Tracking"],
    dependencies=[Depends(user_api_key_auth)],
    responses={
        200: {"model": list[LiteLLM_SpendLogs]},
    },
    include_in_schema=False,
)
async def get_global_activity_model(
    start_date: str | None = fastapi.Query(
        default=None,
        description="Time from which to start viewing spend",
    ),
    end_date: str | None = fastapi.Query(
        default=None,
        description="Time till which to view spend",
    ),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Get number of API Requests, total tokens through proxy - Grouped by MODEL

    [
        {
            "model": "gpt-4",
            "daily_data": [
                    const chartdata = [
                    {
                    date: 'Jan 22',
                    api_requests: 10,
                    total_tokens: 2000
                    },
                    {
                    date: 'Jan 23',
                    api_requests: 10,
                    total_tokens: 12
                    },
            ],
            "sum_api_requests": 20,
            "sum_total_tokens": 2012

        },
        {
            "model": "azure/gpt-4-turbo",
            "daily_data": [
                    const chartdata = [
                    {
                    date: 'Jan 22',
                    api_requests: 10,
                    total_tokens: 2000
                    },
                    {
                    date: 'Jan 23',
                    api_requests: 10,
                    total_tokens: 12
                    },
            ],
            "sum_api_requests": 20,
            "sum_total_tokens": 2012

        },
    ]
    """

    if start_date is None or end_date is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "Please provide start_date and end_date"},
        )

    start_date_obj: Final = datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end_date_obj: Final = datetime.strptime(end_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)

    from litellm.proxy.proxy_server import prisma_client

    try:
        if prisma_client is None:
            raise Exception(
                "Database not connected. Connect a database to your proxy - https://docs.litellm.ai/docs/simple_proxy#managing-auth---virtual-keys"
            )

        db_response: Sequence[Mapping[str, object]] | None
        if (
            user_api_key_dict.user_role == LitellmUserRoles.INTERNAL_USER
            or user_api_key_dict.user_role == LitellmUserRoles.INTERNAL_USER_VIEW_ONLY
        ):
            db_response = await get_global_activity_model_internal_user(user_api_key_dict, start_date_obj, end_date_obj)
        else:
            sql_query: Final = """
            SELECT
                model_group,
                date_trunc('day', "startTime") AS date,
                COUNT(*) AS api_requests,
                SUM(total_tokens) AS total_tokens
            FROM "LiteLLM_SpendLogs"
            WHERE "startTime" >= ($1::timestamptz AT TIME ZONE 'UTC')
              AND "startTime" <  (($2::timestamptz + INTERVAL '1 day') AT TIME ZONE 'UTC')
            GROUP BY model_group, date_trunc('day', "startTime")
            """
            db_response = await _query_raw_or_none(prisma_client, sql_query, start_date_obj, end_date_obj)
        if db_response is None:
            return []

        model_ui_data: dict = {}  # {"gpt-4": {"daily_data": [], "sum_api_requests": 0, "sum_total_tokens": 0}}

        for row in db_response:
            _model = row["model_group"]
            if _model not in model_ui_data:
                model_ui_data[_model] = {
                    "daily_data": [],
                    "sum_api_requests": 0,
                    "sum_total_tokens": 0,
                }
            model_ui_data[_model]["daily_data"].append({**row, "date": _display_date(row)})
            model_ui_data[_model]["sum_api_requests"] += row.get("api_requests", 0)
            model_ui_data[_model]["sum_total_tokens"] += row.get("total_tokens", 0)

        # sort mode ui data by sum_api_requests -> get top 10 models
        model_ui_data = dict(
            sorted(
                model_ui_data.items(),
                key=lambda x: x[1]["sum_api_requests"],
                reverse=True,
            )[:10]
        )

        response: Final = []
        for model, data in model_ui_data.items():
            _sort_daily_data = sorted(data["daily_data"], key=lambda x: x["date"])

            response.append(
                {
                    "model": model,
                    "daily_data": _sort_daily_data,
                    "sum_api_requests": data["sum_api_requests"],
                    "sum_total_tokens": data["sum_total_tokens"],
                }
            )

        return response

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": str(e)},
        )


@router.get(
    "/global/activity/exceptions/deployment",
    tags=["Budget & Spend Tracking"],
    dependencies=[Depends(user_api_key_auth)],
    responses={
        200: {"model": list[LiteLLM_SpendLogs]},
    },
    include_in_schema=False,
)
async def get_global_activity_exceptions_per_deployment(
    model_group: str = fastapi.Query(
        description="Filter by model group",
    ),
    start_date: str | None = fastapi.Query(
        default=None,
        description="Time from which to start viewing spend",
    ),
    end_date: str | None = fastapi.Query(
        default=None,
        description="Time till which to view spend",
    ),
):
    """
    Get number of 429 errors - Grouped by deployment

    [
        {
            "deployment": "https://azure-us-east-1.openai.azure.com/",
            "daily_data": [
                    const chartdata = [
                    {
                    date: 'Jan 22',
                    num_rate_limit_exceptions: 10
                    },
                    {
                    date: 'Jan 23',
                    num_rate_limit_exceptions: 12
                    },
            ],
            "sum_num_rate_limit_exceptions": 20,

        },
        {
            "deployment": "https://azure-us-east-1.openai.azure.com/",
            "daily_data": [
                    const chartdata = [
                    {
                    date: 'Jan 22',
                    num_rate_limit_exceptions: 10,
                    },
                    {
                    date: 'Jan 23',
                    num_rate_limit_exceptions: 12
                    },
            ],
            "sum_num_rate_limit_exceptions": 20,

        },
    ]
    """

    if start_date is None or end_date is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "Please provide start_date and end_date"},
        )

    start_date_obj: Final = datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end_date_obj: Final = datetime.strptime(end_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)

    from litellm.proxy.proxy_server import prisma_client

    try:
        if prisma_client is None:
            raise Exception(
                "Database not connected. Connect a database to your proxy - https://docs.litellm.ai/docs/simple_proxy#managing-auth---virtual-keys"
            )

        sql_query: Final = """
        SELECT
            api_base,
            date_trunc('day', "startTime")::date AS date,
            COUNT(*) AS num_rate_limit_exceptions
        FROM
            "LiteLLM_ErrorLogs"
        WHERE
            "startTime" >= ($1::timestamptz AT TIME ZONE 'UTC')
            AND "startTime" <  (($2::timestamptz + INTERVAL '1 day') AT TIME ZONE 'UTC')
            AND model_group = $3
            AND status_code = '429'
        GROUP BY
            api_base,
            date_trunc('day', "startTime")
        ORDER BY
            date;
        """
        db_response: Final[Sequence[Mapping[str, object]] | None] = await _query_raw_or_none(
            prisma_client, sql_query, start_date_obj, end_date_obj, model_group
        )
        if db_response is None:
            return []

        model_ui_data: dict = {}  # {"gpt-4": {"daily_data": [], "sum_api_requests": 0, "sum_total_tokens": 0}}

        for row in db_response:
            _model = row["api_base"]
            if _model not in model_ui_data:
                model_ui_data[_model] = {
                    "daily_data": [],
                    "sum_num_rate_limit_exceptions": 0,
                }
            model_ui_data[_model]["daily_data"].append({**row, "date": _display_date(row)})
            model_ui_data[_model]["sum_num_rate_limit_exceptions"] += row.get("num_rate_limit_exceptions", 0)

        # sort mode ui data by sum_api_requests -> get top 10 models
        model_ui_data = dict(
            sorted(
                model_ui_data.items(),
                key=lambda x: x[1]["sum_num_rate_limit_exceptions"],
                reverse=True,
            )[:10]
        )

        response: Final = []
        for model, data in model_ui_data.items():
            _sort_daily_data = sorted(data["daily_data"], key=lambda x: x["date"])

            response.append(
                {
                    "api_base": model,
                    "daily_data": _sort_daily_data,
                    "sum_num_rate_limit_exceptions": data["sum_num_rate_limit_exceptions"],
                }
            )

        return response

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": str(e)},
        )


@router.get(
    "/global/activity/exceptions",
    tags=["Budget & Spend Tracking"],
    dependencies=[Depends(user_api_key_auth)],
    responses={
        200: {"model": list[LiteLLM_SpendLogs]},
    },
    include_in_schema=False,
)
async def get_global_activity_exceptions(
    model_group: str = fastapi.Query(
        description="Filter by model group",
    ),
    start_date: str | None = fastapi.Query(
        default=None,
        description="Time from which to start viewing spend",
    ),
    end_date: str | None = fastapi.Query(
        default=None,
        description="Time till which to view spend",
    ),
):
    """
    Get number of API Requests, total tokens through proxy

    {
        "daily_data": [
                const chartdata = [
                {
                date: 'Jan 22',
                num_rate_limit_exceptions: 10,
                },
                {
                date: 'Jan 23',
                num_rate_limit_exceptions: 10,
                },
        ],
        "sum_api_exceptions": 20,
    }
    """

    if start_date is None or end_date is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "Please provide start_date and end_date"},
        )

    start_date_obj: Final = datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end_date_obj: Final = datetime.strptime(end_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)

    from litellm.proxy.proxy_server import prisma_client

    try:
        if prisma_client is None:
            raise Exception(
                "Database not connected. Connect a database to your proxy - https://docs.litellm.ai/docs/simple_proxy#managing-auth---virtual-keys"
            )

        sql_query: Final = """
        SELECT
            date_trunc('day', "startTime")::date AS date,
            COUNT(*) AS num_rate_limit_exceptions
        FROM
            "LiteLLM_ErrorLogs"
        WHERE
            "startTime" >= ($1::timestamptz AT TIME ZONE 'UTC')
            AND "startTime" <  (($2::timestamptz + INTERVAL '1 day') AT TIME ZONE 'UTC')
            AND model_group = $3
            AND status_code = '429'
        GROUP BY
            date_trunc('day', "startTime")
        ORDER BY
            date;
        """
        db_response: Final[Sequence[Mapping[str, object]] | None] = await _query_raw_or_none(
            prisma_client, sql_query, start_date_obj, end_date_obj, model_group
        )

        if db_response is None:
            return []

        data_to_return: Final = {
            "daily_data": _display_dated_rows(db_response),
            "sum_num_rate_limit_exceptions": _column_total(db_response, "num_rate_limit_exceptions"),
        }

        return data_to_return

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": str(e)},
        )


@router.get(
    "/spend/capture_rate",
    tags=["Budget & Spend Tracking"],
    dependencies=(Depends(user_api_key_auth),),
    response_model=CaptureRateReport,
)
async def get_spend_capture_rate(
    start_date: Annotated[date, fastapi.Query(description="First UTC day of the range, YYYY-MM-DD")],
    end_date: Annotated[date, fastapi.Query(description="Last UTC day of the range, YYYY-MM-DD, inclusive")],
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    provider: Annotated[
        SpendCaptureProvider,
        fastapi.Query(
            description=(
                "Provider whose bill to compare against. openai needs OPENAI_ADMIN_KEY and anthropic needs "
                "ANTHROPIC_ADMIN_KEY set on the proxy, anthropic scoped by "
                "spend_capture_rate_check.anthropic_workspace_ids; bedrock reads "
                "AWS Cost Explorer with the proxy's AWS credentials, scoped by "
                "general_settings.spend_capture_rate_check"
            )
        ),
    ] = "openai",
    threshold: Annotated[
        float, fastapi.Query(gt=0, le=1, description="Ratio under which the report flags below_threshold")
    ] = 0.9,
    upper_threshold: Annotated[
        float, fastapi.Query(gt=1, description="Ratio over which the report flags above_threshold")
    ] = 1.1,
    project_ids: Annotated[
        list[str] | None,
        fastapi.Query(
            description=(
                "Scope the OpenAI bill to these project ids; omit to use spend_capture_rate_check.openai_project_ids, "
                "or the whole organization when that is unset. Captured spend is never scoped, so pass every project "
                "LiteLLM's OpenAI keys belong to"
            )
        ),
    ] = None,
) -> CaptureRateReport:
    """
    Compare the spend LiteLLM captured for a provider against that provider's own bill, per UTC day.

    Admin only. Reads the provider's billing API with the billing credential set on the proxy
    (OpenAI: `OPENAI_ADMIN_KEY`; Anthropic: `ANTHROPIC_ADMIN_KEY`; Bedrock: the proxy's AWS credentials with `ce:GetCostAndUsage`) and sums `LiteLLM_DailyUserSpend` for the same days.

    Example:
    ```
    curl -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
      "http://localhost:4000/spend/capture_rate?provider=openai&start_date=2026-09-17&end_date=2026-09-23"
    ```
    """
    from litellm.proxy.proxy_server import general_settings_view, prisma_client

    if not is_admin_view_safe(user_api_key_dict):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Only proxy admins can read the capture rate")
    if not spend_reconciliation_flag_enabled():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=SPEND_RECONCILIATION_DISABLED_DETAIL)
    if prisma_client is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=CommonProxyErrors.db_not_connected_error.value
        )
    if end_date < start_date:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="end_date must not be before start_date")
    if (end_date - start_date).days >= SPEND_CAPTURE_RATE_MAX_RANGE_DAYS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Date range too large; maximum is {SPEND_CAPTURE_RATE_MAX_RANGE_DAYS} days",
        )
    configured: Final = SpendCaptureRateCheckSettings.model_validate(
        general_settings_view().get("spend_capture_rate_check") or {}
    )
    result: Final = await capture_rate_report(
        prisma_client,
        provider=provider,
        start_date=start_date,
        end_date=end_date,
        threshold=threshold,
        upper_threshold=upper_threshold,
        openai_project_ids=tuple(project_ids) if project_ids else configured.openai_project_ids,
        anthropic_workspace_ids=configured.anthropic_workspace_ids,
        bedrock_scope=BedrockBillingScope(
            configured.bedrock_cost_explorer_services, configured.bedrock_linked_account_ids
        ),
        use_stored_bill=True,
    )
    match result:
        case ProviderBillingCredentialMissing(env_var=env_var):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"{env_var} is not set on the proxy, so the {provider} bill cannot be read",
            )
        case ProviderBillingRequestFailed(detail=detail):
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY, detail=f"Could not read the {provider} bill: {detail}"
            )
        case CaptureRateReport():
            return result
        case _:
            assert_never(result)


@router.get(
    "/global/spend/provider",
    tags=["Budget & Spend Tracking"],
    dependencies=[Depends(user_api_key_auth)],
    include_in_schema=False,
    responses={
        200: {"model": list[LiteLLM_SpendLogs]},
    },
)
async def get_global_spend_provider(
    start_date: str | None = fastapi.Query(
        default=None,
        description="Time from which to start viewing spend",
    ),
    end_date: str | None = fastapi.Query(
        default=None,
        description="Time till which to view spend",
    ),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Get breakdown of spend per provider
    [
        {
            "provider": "Azure OpenAI",
            "spend": 20
        },
        {
            "provider": "OpenAI",
            "spend": 10
        },
        {
            "provider": "VertexAI",
            "spend": 30
        }
    ]
    """
    from collections import defaultdict

    if start_date is None or end_date is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "Please provide start_date and end_date"},
        )

    start_date_obj: Final = datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end_date_obj: Final = datetime.strptime(end_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)

    from litellm.proxy.proxy_server import llm_router, prisma_client

    try:
        if prisma_client is None:
            raise Exception(
                "Database not connected. Connect a database to your proxy - https://docs.litellm.ai/docs/simple_proxy#managing-auth---virtual-keys"
            )

        db_response: Sequence[Mapping[str, object]] | None
        if (
            user_api_key_dict.user_role == LitellmUserRoles.INTERNAL_USER
            or user_api_key_dict.user_role == LitellmUserRoles.INTERNAL_USER_VIEW_ONLY
        ):
            user_id: Final = user_api_key_dict.user_id
            if user_id is None:
                raise HTTPException(status_code=400, detail={"error": "No user_id found"})

            sql_query = """
            SELECT
            model_id,
            SUM(spend) AS spend
            FROM "LiteLLM_SpendLogs"
            WHERE "startTime" >= ($1::timestamptz AT TIME ZONE 'UTC')
              AND "startTime" <  (($2::timestamptz + INTERVAL '1 day') AT TIME ZONE 'UTC')
            AND length(model_id) > 0
            AND "user" = $3
            GROUP BY model_id
            """
            db_response = await _query_raw_or_none(prisma_client, sql_query, start_date_obj, end_date_obj, user_id)
        else:
            sql_query = """
            SELECT
            model_id,
            SUM(spend) AS spend
            FROM "LiteLLM_SpendLogs"
            WHERE "startTime" >= ($1::timestamptz AT TIME ZONE 'UTC')
              AND "startTime" <  (($2::timestamptz + INTERVAL '1 day') AT TIME ZONE 'UTC')
              AND length(model_id) > 0
            GROUP BY model_id
            """
            db_response = await _query_raw_or_none(prisma_client, sql_query, start_date_obj, end_date_obj)

        if db_response is None:
            return []

        ###################################
        # Convert model_id -> to Provider #
        ###################################

        # we use the in memory router for this
        ui_response: Final = []
        provider_spend_mapping: Final[defaultdict] = defaultdict(int)
        for row in db_response:
            _model_id = row["model_id"]
            _provider = "Unknown"
            if llm_router is not None and isinstance(_model_id, str):
                _deployment = llm_router.registry().deployment(_model_id)
                if _deployment is not None:
                    try:
                        _, _provider, _, _ = litellm.get_llm_provider(
                            model=_deployment.litellm_params.model,
                            custom_llm_provider=_deployment.litellm_params.custom_llm_provider,
                            api_base=_deployment.litellm_params.api_base,
                            litellm_params=_deployment.litellm_params,
                        )
                        provider_spend_mapping[_provider] += row["spend"]
                    except Exception:
                        pass

        for provider, spend in provider_spend_mapping.items():
            ui_response.append({"provider": provider, "spend": spend})

        return ui_response

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": str(e)},
        )


@router.get(
    "/global/spend/report",
    tags=["Budget & Spend Tracking"],
    dependencies=[Depends(user_api_key_auth)],
    responses={
        200: {"model": list[LiteLLM_SpendLogs]},
    },
)
async def get_global_spend_report(
    start_date: str | None = fastapi.Query(
        default=None,
        description="Time from which to start viewing spend",
    ),
    end_date: str | None = fastapi.Query(
        default=None,
        description="Time till which to view spend",
    ),
    group_by: Literal["team", "customer", "api_key"] | None = fastapi.Query(
        default="team",
        description="Group spend by internal team or customer or api_key",
    ),
    api_key: str | None = fastapi.Query(
        default=None,
        description=(
            "View spend for a specific api_key. Pass the key's sha256 hash so the raw key stays "
            "out of URLs and access logs. Example api_key='d5345c0ecc68ae6295c69f91926b2bd379e25481a40c34b5884d157a9f65d8fa'"
        ),
    ),
    internal_user_id: str | None = fastapi.Query(
        default=None,
        description="View spend for a specific internal_user_id. Example internal_user_id='1234",
    ),
    team_id: str | None = fastapi.Query(
        default=None,
        description="View spend for a specific team_id. Example team_id='1234",
    ),
    customer_id: str | None = fastapi.Query(
        default=None,
        description="View spend for a specific customer_id. Example customer_id='1234. Can be used in conjunction with team_id as well.",
    ),
):
    """
    Get Daily Spend per Team, based on specific startTime and endTime. Per team, view usage by each key, model
    [
        {
            "group-by-day": "2024-05-10",
            "teams": [
                {
                    "team_name": "team-1"
                    "spend": 10,
                    "keys": [
                        "key": "1213",
                        "usage": {
                            "model-1": {
                                    "cost": 12.50,
                                    "input_tokens": 1000,
                                    "output_tokens": 5000,
                                    "requests": 100
                                },
                                "audio-modelname1": {
                                "cost": 25.50,
                                "seconds": 25,
                                "requests": 50
                        },
                        }
                    }
            ]
        ]
    }
    """
    if start_date is None or end_date is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "Please provide start_date and end_date"},
        )

    start_date_obj: Final = datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end_date_obj: Final = datetime.strptime(end_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)

    from litellm.proxy.proxy_server import premium_user, prisma_client

    try:
        if prisma_client is None:
            raise Exception(
                "Database not connected. Connect a database to your proxy - https://docs.litellm.ai/docs/simple_proxy#managing-auth---virtual-keys"
            )

        if premium_user is not True:
            verbose_proxy_logger.debug("accessing /spend/report but not a premium user")
            raise ValueError("/spend/report endpoint " + CommonProxyErrors.not_premium_user.value)
        customer_filter: Final = customer_id or None
        filters_from_3: Final = spend_log_equality_filters(team_id or None, customer_filter, first_param=3)
        filters_from_4: Final = spend_log_equality_filters(team_id or None, customer_filter, first_param=4)
        db_response: Sequence[Mapping[str, object]] | None
        if api_key is not None:
            verbose_proxy_logger.debug("Getting /spend for api_key: [set=%s]", api_key is not None)
            if api_key.startswith("sk-"):
                api_key = hash_token(token=api_key)
            sql_query = f"""
                WITH SpendByModelApiKey AS (
                    SELECT
                        sl.api_key,
                        sl.model,
                        SUM(sl.spend) AS model_cost,
                        SUM(sl.prompt_tokens) AS model_input_tokens,
                        SUM(sl.completion_tokens) AS model_output_tokens
                    FROM
                        "LiteLLM_SpendLogs" sl
                    WHERE
                        sl."startTime" >= ($1::timestamptz AT TIME ZONE 'UTC')
                        AND sl."startTime" <  (($2::timestamptz + INTERVAL '1 day') AT TIME ZONE 'UTC')
                        AND sl.api_key = $3
                        {filters_from_4.sql}
                    GROUP BY
                        sl.api_key,
                        sl.model
                )
                SELECT
                    api_key,
                    SUM(model_cost) AS total_cost,
                    SUM(model_input_tokens) AS total_input_tokens,
                    SUM(model_output_tokens) AS total_output_tokens,
                    jsonb_agg(jsonb_build_object(
                        'model', model,
                        'total_cost', model_cost,
                        'total_input_tokens', model_input_tokens,
                        'total_output_tokens', model_output_tokens
                    )) AS model_details
                FROM
                    SpendByModelApiKey
                GROUP BY
                    api_key
                ORDER BY
                    total_cost DESC;
            """
            db_response = await _query_spend_logs(
                prisma_client, sql_query, start_date_obj, end_date_obj, api_key, *filters_from_4.params
            )
            return db_response
        elif internal_user_id is not None:
            verbose_proxy_logger.debug("Getting /spend for internal_user_id: %s", internal_user_id)
            sql_query = f"""
                WITH SpendByModelApiKey AS (
                    SELECT
                        sl.api_key,
                        sl.model,
                        SUM(sl.spend) AS model_cost,
                        SUM(sl.prompt_tokens) AS model_input_tokens,
                        SUM(sl.completion_tokens) AS model_output_tokens
                    FROM
                        "LiteLLM_SpendLogs" sl
                    WHERE
                        sl."startTime" >= ($1::timestamptz AT TIME ZONE 'UTC')
                        AND sl."startTime" <  (($2::timestamptz + INTERVAL '1 day') AT TIME ZONE 'UTC')
                        AND sl.user = $3
                        {filters_from_4.sql}
                    GROUP BY
                        sl.api_key,
                        sl.model
                )
                SELECT
                    api_key,
                    SUM(model_cost) AS total_cost,
                    SUM(model_input_tokens) AS total_input_tokens,
                    SUM(model_output_tokens) AS total_output_tokens,
                    jsonb_agg(jsonb_build_object(
                        'model', model,
                        'total_cost', model_cost,
                        'total_input_tokens', model_input_tokens,
                        'total_output_tokens', model_output_tokens
                    )) AS model_details
                FROM
                    SpendByModelApiKey
                GROUP BY
                    api_key
                ORDER BY
                    total_cost DESC;
            """
            db_response = await _query_spend_logs(
                prisma_client, sql_query, start_date_obj, end_date_obj, internal_user_id, *filters_from_4.params
            )
            return db_response
        # Beside the other one, a blank team or customer has always selected the spend that has none.
        elif team_id is not None and customer_id is not None:
            return await get_spend_by_team_and_customer(
                start_date_obj, end_date_obj, team_id, customer_id, prisma_client
            )
        if group_by == "team":
            return await get_spend_by_team(start_date_obj, end_date_obj, team_id, prisma_client, customer_filter)

        elif group_by == "customer":
            sql_query = f"""

            WITH SpendByModelApiKey AS (
                SELECT
                    date_trunc('day', sl."startTime") AS group_by_day,
                    sl.end_user AS customer,
                    sl.model,
                    sl.api_key,
                    SUM(sl.spend) AS model_api_spend,
                    SUM(sl.total_tokens) AS model_api_tokens
                FROM
                    "LiteLLM_SpendLogs" sl
                WHERE
                    sl."startTime" >= ($1::timestamptz AT TIME ZONE 'UTC')
                    AND sl."startTime" <  (($2::timestamptz + INTERVAL '1 day') AT TIME ZONE 'UTC')
                    {filters_from_3.sql}
                GROUP BY
                    date_trunc('day', sl."startTime"),
                    customer,
                    sl.model,
                    sl.api_key
            )
            SELECT
                group_by_day,
                jsonb_agg(jsonb_build_object(
                    'customer', customer,
                    'total_spend', total_spend,
                    'metadata', metadata
                )) AS customers
            FROM
                (
                    SELECT
                        group_by_day,
                        customer,
                        SUM(model_api_spend) AS total_spend,
                        jsonb_agg(jsonb_build_object(
                            'model', model,
                            'api_key', api_key,
                            'spend', model_api_spend,
                            'total_tokens', model_api_tokens
                        )) AS metadata
                    FROM
                        SpendByModelApiKey
                    GROUP BY
                        group_by_day,
                        customer
                ) AS aggregated
            GROUP BY
                group_by_day
            ORDER BY
                group_by_day;
                """

            db_response = await _query_spend_logs(
                prisma_client, sql_query, start_date_obj, end_date_obj, *filters_from_3.params
            )
            return db_response
        elif group_by == "api_key":
            sql_query = f"""
                WITH SpendByModelApiKey AS (
                    SELECT
                        sl.api_key,
                        sl.model,
                        SUM(sl.spend) AS model_cost,
                        SUM(sl.prompt_tokens) AS model_input_tokens,
                        SUM(sl.completion_tokens) AS model_output_tokens
                    FROM
                        "LiteLLM_SpendLogs" sl
                    WHERE
                        sl."startTime" >= ($1::timestamptz AT TIME ZONE 'UTC')
                        AND sl."startTime" <  (($2::timestamptz + INTERVAL '1 day') AT TIME ZONE 'UTC')
                        {filters_from_3.sql}
                    GROUP BY
                        sl.api_key,
                        sl.model
                )
                SELECT
                    api_key,
                    SUM(model_cost) AS total_cost,
                    SUM(model_input_tokens) AS total_input_tokens,
                    SUM(model_output_tokens) AS total_output_tokens,
                    jsonb_agg(jsonb_build_object(
                        'model', model,
                        'total_cost', model_cost,
                        'total_input_tokens', model_input_tokens,
                        'total_output_tokens', model_output_tokens
                    )) AS model_details
                FROM
                    SpendByModelApiKey
                GROUP BY
                    api_key
                ORDER BY
                    total_cost DESC;
            """
            db_response = await _query_spend_logs(
                prisma_client, sql_query, start_date_obj, end_date_obj, *filters_from_3.params
            )
            return db_response

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": str(e)},
        )


_SPEND_REPORT_SCOPE_COLUMNS = frozenset({"api_key", "user", "team_id"})

_SPEND_REPORT_MAX_RANGE_DAYS = 366


def _scoped_spend_report_sql(scope_column: str) -> str:
    """Spend grouped by api_key with a per-model breakdown, cut to one scope column.

    ``scope_column`` is interpolated into the SQL, so it must come from
    ``_SPEND_REPORT_SCOPE_COLUMNS`` — never from caller input. Scope values are
    always bound as ``$3``.
    """
    if scope_column not in _SPEND_REPORT_SCOPE_COLUMNS:
        raise ValueError(f"Unsupported spend report scope column: {scope_column!r}")
    return f"""
        WITH SpendByModelApiKey AS (
            SELECT
                sl.api_key,
                sl.model,
                SUM(sl.spend) AS model_cost,
                SUM(sl.prompt_tokens) AS model_input_tokens,
                SUM(sl.completion_tokens) AS model_output_tokens
            FROM
                "LiteLLM_SpendLogs" sl
            WHERE
                sl."startTime" >= ($1::timestamptz AT TIME ZONE 'UTC')
                AND sl."startTime" <  (($2::timestamptz + INTERVAL '1 day') AT TIME ZONE 'UTC')
                AND sl.{scope_column} = $3
            GROUP BY
                sl.api_key,
                sl.model
        )
        SELECT
            api_key,
            SUM(model_cost) AS total_cost,
            SUM(model_input_tokens) AS total_input_tokens,
            SUM(model_output_tokens) AS total_output_tokens,
            jsonb_agg(jsonb_build_object(
                'model', model,
                'total_cost', model_cost,
                'total_input_tokens', model_input_tokens,
                'total_output_tokens', model_output_tokens
            )) AS model_details
        FROM
            SpendByModelApiKey
        GROUP BY
            api_key
        ORDER BY
            total_cost DESC;
    """


_ORG_SPEND_REPORT_SQL = """
    WITH SpendByModelApiKey AS (
        SELECT
            sl.api_key,
            sl.team_id,
            sl.model,
            SUM(sl.spend) AS model_cost,
            SUM(sl.prompt_tokens) AS model_input_tokens,
            SUM(sl.completion_tokens) AS model_output_tokens
        FROM
            "LiteLLM_SpendLogs" sl
        WHERE
            sl."startTime" >= ($1::timestamptz AT TIME ZONE 'UTC')
            AND sl."startTime" <  (($2::timestamptz + INTERVAL '1 day') AT TIME ZONE 'UTC')
            AND (
                sl.organization_id = $3
                OR (
                    (sl.organization_id IS NULL OR sl.organization_id = '')
                    AND sl.team_id = ANY($4::text[])
                )
            )
        GROUP BY
            sl.api_key,
            sl.team_id,
            sl.model
    )
    SELECT
        api_key,
        SUM(model_cost) AS total_cost,
        SUM(model_input_tokens) AS total_input_tokens,
        SUM(model_output_tokens) AS total_output_tokens,
        jsonb_agg(jsonb_build_object(
            'team_id', team_id,
            'model', model,
            'total_cost', model_cost,
            'total_input_tokens', model_input_tokens,
            'total_output_tokens', model_output_tokens
        )) AS model_details
    FROM
        SpendByModelApiKey
    GROUP BY
        api_key
    ORDER BY
        total_cost DESC;
"""


def _spend_report_prereqs() -> PrismaClient:
    from litellm.proxy.proxy_server import premium_user, prisma_client

    if prisma_client is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=CommonProxyErrors.db_not_connected_error.value,
        )
    if premium_user is not True:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="/spend/report endpoint " + CommonProxyErrors.not_premium_user.value,
        )
    return prisma_client


def _parse_spend_report_date_range(start_date: str | None, end_date: str | None) -> tuple[datetime, datetime]:
    if start_date is None or end_date is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please provide start_date and end_date",
        )
    try:
        parsed = (
            datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=timezone.utc),
            datetime.strptime(end_date, "%Y-%m-%d").replace(tzinfo=timezone.utc),
        )
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="start_date and end_date must be in YYYY-MM-DD format",
        )
    start_date_obj, end_date_obj = parsed
    if end_date_obj < start_date_obj:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="start_date must be on or before end_date",
        )
    if end_date_obj - start_date_obj > timedelta(days=_SPEND_REPORT_MAX_RANGE_DAYS):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Date range too large; maximum is {_SPEND_REPORT_MAX_RANGE_DAYS} days",
        )
    return parsed


def _resolve_spend_report_scope(
    user_api_key_dict: UserAPIKeyAuth,
    requested: str | None,
    caller_value: str | None,
    scope_name: str,
) -> str:
    """Return the scope value the caller may query spend for.

    Non-admin callers are clamped to their own identity: a ``requested`` value
    that differs from ``caller_value`` is a 403. Proxy admins (and admin
    viewers) may request any scope.
    """
    if requested:
        if requested != caller_value and not is_admin_view_safe(user_api_key_dict=user_api_key_dict):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Not authorized to view spend for a {scope_name} other than your own",
            )
        return requested
    if caller_value is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"No {scope_name} associated with this API key; pass a {scope_name} query param",
        )
    return caller_value


async def _resolve_org_spend_report_scope(
    user_api_key_dict: UserAPIKeyAuth,
    organization_id: str | None,
    prisma_client: PrismaClient,
) -> tuple[str, tuple[str, ...]]:
    """Return the organization to report on and the team_ids belonging to it.

    Callable by proxy admins (any organization) and org admins of the target
    organization; every other caller is a 403 from ``_verify_org_access``.
    """
    from litellm.proxy.management_endpoints.organization_endpoints import verify_org_access

    target_org = organization_id or user_api_key_dict.org_id
    if target_org is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No organization_id associated with this API key; pass an organization_id query param",
        )
    await verify_org_access(
        organization_id=target_org,
        user_api_key_dict=user_api_key_dict,
        prisma_client=prisma_client,
    )
    teams = await TeamRepository(prisma_client).find_by_organization_id(organization_id=target_org)
    return target_org, tuple(team.team_id for team in teams)


@router.get(
    "/key/spend/report",
    tags=("Budget & Spend Tracking",),
)
async def get_key_spend_report(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    start_date: Annotated[
        str | None, fastapi.Query(description="Time from which to start viewing spend (YYYY-MM-DD)")
    ] = None,
    end_date: Annotated[str | None, fastapi.Query(description="Time till which to view spend (YYYY-MM-DD)")] = None,
    api_key: Annotated[
        str | None,
        fastapi.Query(
            description=(
                "View spend for a specific api_key. Proxy admin only; other callers are scoped to their "
                "own key. Pass the key's sha256 hash so the raw key stays out of URLs and access logs. "
                "Example api_key='d5345c0ecc68ae6295c69f91926b2bd379e25481a40c34b5884d157a9f65d8fa'"
            )
        ),
    ] = None,
) -> Sequence[Mapping[str, object]]:
    """
    Get spend for the calling api_key over a date range, with a per-model breakdown.

    Same row shape as `/global/spend/report?api_key=...`, but callable by any key:
    non-admin callers are always scoped to their own api_key, while proxy admins
    may pass `?api_key=` to view any key.
    """
    prisma_client = _spend_report_prereqs()
    start_date_obj, end_date_obj = _parse_spend_report_date_range(start_date=start_date, end_date=end_date)
    requested = hash_token(token=api_key) if api_key is not None and api_key.startswith("sk-") else api_key
    scoped_api_key = _resolve_spend_report_scope(
        user_api_key_dict=user_api_key_dict,
        requested=requested,
        caller_value=LiteLLMProxyRequestSetup.get_logged_api_key(user_api_key_dict),
        scope_name="api_key",
    )
    db_response: Sequence[Mapping[str, object]] = await _query_spend_logs(
        prisma_client,
        _scoped_spend_report_sql(scope_column="api_key"),
        start_date_obj,
        end_date_obj,
        scoped_api_key,
    )
    return db_response or ()


@router.get(
    "/user/spend/report",
    tags=("Budget & Spend Tracking",),
)
async def get_user_spend_report(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    start_date: Annotated[
        str | None, fastapi.Query(description="Time from which to start viewing spend (YYYY-MM-DD)")
    ] = None,
    end_date: Annotated[str | None, fastapi.Query(description="Time till which to view spend (YYYY-MM-DD)")] = None,
    internal_user_id: Annotated[
        str | None,
        fastapi.Query(
            description="View spend for a specific internal_user_id. Proxy admin only; other callers are scoped to their own user_id."
        ),
    ] = None,
) -> Sequence[Mapping[str, object]]:
    """
    Get spend for the calling user over a date range, grouped by api_key with a per-model breakdown.

    Same row shape as `/global/spend/report?internal_user_id=...`, but callable by
    any key with a user: non-admin callers are always scoped to their own user_id,
    while proxy admins may pass `?internal_user_id=` to view any user.
    """
    prisma_client = _spend_report_prereqs()
    start_date_obj, end_date_obj = _parse_spend_report_date_range(start_date=start_date, end_date=end_date)
    scoped_user_id = _resolve_spend_report_scope(
        user_api_key_dict=user_api_key_dict,
        requested=internal_user_id,
        caller_value=user_api_key_dict.user_id,
        scope_name="internal_user_id",
    )
    db_response: Sequence[Mapping[str, object]] = await _query_spend_logs(
        prisma_client,
        _scoped_spend_report_sql(scope_column="user"),
        start_date_obj,
        end_date_obj,
        scoped_user_id,
    )
    return db_response or ()


@router.get(
    "/team/spend/report",
    tags=("Budget & Spend Tracking",),
)
async def get_team_spend_report(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    start_date: Annotated[
        str | None, fastapi.Query(description="Time from which to start viewing spend (YYYY-MM-DD)")
    ] = None,
    end_date: Annotated[str | None, fastapi.Query(description="Time till which to view spend (YYYY-MM-DD)")] = None,
    team_id: Annotated[
        str | None,
        fastapi.Query(
            description="View spend for a specific team_id. Proxy admin only; other callers are scoped to their key's team."
        ),
    ] = None,
) -> Sequence[Mapping[str, object]]:
    """
    Get spend for the calling key's team over a date range, grouped by api_key with a per-model breakdown.

    Callable by any key that belongs to a team: non-admin callers are always
    scoped to their key's team_id, while proxy admins may pass `?team_id=` to
    view any team.
    """
    prisma_client = _spend_report_prereqs()
    start_date_obj, end_date_obj = _parse_spend_report_date_range(start_date=start_date, end_date=end_date)
    scoped_team_id = _resolve_spend_report_scope(
        user_api_key_dict=user_api_key_dict,
        requested=team_id,
        caller_value=user_api_key_dict.team_id,
        scope_name="team_id",
    )
    db_response: Sequence[Mapping[str, object]] = await _query_spend_logs(
        prisma_client,
        _scoped_spend_report_sql(scope_column="team_id"),
        start_date_obj,
        end_date_obj,
        scoped_team_id,
    )
    return db_response or ()


@router.get(
    "/organization/spend/report",
    tags=("Budget & Spend Tracking",),
)
async def get_organization_spend_report(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    start_date: Annotated[
        str | None, fastapi.Query(description="Time from which to start viewing spend (YYYY-MM-DD)")
    ] = None,
    end_date: Annotated[str | None, fastapi.Query(description="Time till which to view spend (YYYY-MM-DD)")] = None,
    organization_id: Annotated[
        str | None,
        fastapi.Query(
            description="View spend for a specific organization_id. Proxy admins may pass any organization; org admins are scoped to organizations they administer."
        ),
    ] = None,
) -> Sequence[Mapping[str, object]]:
    """
    Get spend for an organization over a date range, grouped by api_key with a per-model and per-team breakdown.

    Covers spend logged against the organization directly and against any of its
    teams. Callable by proxy admins (any organization) and org admins (their own
    organizations). Defaults to the calling key's organization_id when
    `?organization_id=` is omitted.
    """
    prisma_client = _spend_report_prereqs()
    start_date_obj, end_date_obj = _parse_spend_report_date_range(start_date=start_date, end_date=end_date)
    target_org, team_ids = await _resolve_org_spend_report_scope(
        user_api_key_dict=user_api_key_dict,
        organization_id=organization_id,
        prisma_client=prisma_client,
    )
    db_response: Sequence[Mapping[str, object]] = await _query_spend_logs(
        prisma_client,
        _ORG_SPEND_REPORT_SQL,
        start_date_obj,
        end_date_obj,
        target_org,
        team_ids,
    )
    return db_response or ()


@router.get(
    "/global/spend/all_tag_names",
    tags=["Budget & Spend Tracking"],
    dependencies=[Depends(user_api_key_auth)],
    include_in_schema=False,
    responses={
        200: {"model": list[LiteLLM_SpendLogs]},
    },
)
async def global_get_all_tag_names():
    try:
        from litellm.proxy.proxy_server import prisma_client

        if prisma_client is None:
            raise Exception(
                "Database not connected. Connect a database to your proxy - https://docs.litellm.ai/docs/simple_proxy#managing-auth---virtual-keys"
            )

        sql_query: Final = """
        SELECT DISTINCT
            jsonb_array_elements_text(request_tags) AS individual_request_tag
        FROM "LiteLLM_SpendLogs";
        """

        db_response: Final[Sequence[Mapping[str, object]] | None] = await _query_raw_or_none(prisma_client, sql_query)
        if db_response is None:
            return []

        _tag_names: Final = []
        for row in db_response:
            _tag_names.append(row.get("individual_request_tag"))

        return {"tag_names": _tag_names}

    except Exception as e:
        if isinstance(e, HTTPException):
            raise ProxyException(
                message=getattr(e, "detail", f"/spend/all_tag_names Error({e})"),
                type="internal_error",
                param=openai_error_param(e),
                code=getattr(e, "status_code", status.HTTP_500_INTERNAL_SERVER_ERROR),
            )
        elif isinstance(e, ProxyException):
            raise e
        raise ProxyException(
            message="/spend/all_tag_names Error" + str(e),
            type="internal_error",
            param=openai_error_param(e),
            code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )


@router.get(
    "/global/spend/tags",
    tags=["Budget & Spend Tracking"],
    dependencies=[Depends(user_api_key_auth)],
    responses={
        200: {"model": list[LiteLLM_SpendLogs]},
    },
)
async def global_view_spend_tags(
    start_date: str | None = fastapi.Query(
        default=None,
        description="Time from which to start viewing key spend",
    ),
    end_date: str | None = fastapi.Query(
        default=None,
        description="Time till which to view key spend",
    ),
    tags: str | None = fastapi.Query(
        default=None,
        description="comman separated tags to filter on",
    ),
):
    """
    LiteLLM Enterprise - View Spend Per Request Tag. Used by LiteLLM UI

    Example Request:
    ```
    curl -X GET "http://0.0.0.0:4000/spend/tags" \
-H "Authorization: Bearer $LITELLM_MASTER_KEY"
    ```

    Spend with Start Date and End Date
    ```
    curl -X GET "http://0.0.0.0:4000/spend/tags?start_date=2022-01-01&end_date=2022-02-01" \
-H "Authorization: Bearer $LITELLM_MASTER_KEY"
    ```
    """
    import traceback

    from litellm.proxy.proxy_server import prisma_client

    try:
        if prisma_client is None:
            raise Exception(
                "Database not connected. Connect a database to your proxy - https://docs.litellm.ai/docs/simple_proxy#managing-auth---virtual-keys"
            )

        if end_date is None or start_date is None:
            raise ProxyException(
                message="Please provide start_date and end_date",
                type="bad_request",
                param=None,
                code=status.HTTP_400_BAD_REQUEST,
            )
        response: Final = await ui_get_spend_by_tags(
            start_date=start_date,
            end_date=end_date,
            tags_str=tags,
            prisma_client=prisma_client,
        )

        return response
    except Exception as e:
        error_trace: Final = traceback.format_exc()
        error_str: Final = str(e) + "\n" + error_trace
        if isinstance(e, HTTPException):
            raise ProxyException(
                message=getattr(e, "detail", f"/spend/tags Error({error_str})"),
                type="internal_error",
                param=openai_error_param(e),
                code=getattr(e, "status_code", status.HTTP_500_INTERNAL_SERVER_ERROR),
            )
        elif isinstance(e, ProxyException):
            raise e
        raise ProxyException(
            message="/spend/tags Error" + error_str,
            type="internal_error",
            param=openai_error_param(e),
            code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )


async def get_spend_report_for_time_range(
    start_date: str,
    end_date: str,
) -> tuple[Sequence[Mapping[str, object]] | None, Sequence[Mapping[str, object]] | None] | None:
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        verbose_proxy_logger.error(
            "Database not connected. Connect a database to your proxy for weekly, monthly spend reports"
        )
        return None

    # Normalize string inputs to tz-aware UTC datetimes so Prisma serializes
    # them with an explicit +00:00 suffix. Raw strings get bound as untyped
    # text, which forces Postgres to parse `::timestamptz` using the DB
    # session timezone and drifts the window by the offset even with the
    # AT TIME ZONE 'UTC' wrap below.
    start_date_obj: Final = datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end_date_obj: Final = datetime.strptime(end_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)

    try:
        sql_query = """
        SELECT
            t.team_alias,
            SUM(s.spend) AS total_spend
        FROM
            "LiteLLM_SpendLogs" s
        LEFT JOIN
            "LiteLLM_TeamTable" t ON s.team_id = t.team_id
        WHERE
            s."startTime" >= ($1::timestamptz AT TIME ZONE 'UTC')
            AND s."startTime" <  (($2::timestamptz + INTERVAL '1 day') AT TIME ZONE 'UTC')
        GROUP BY
            t.team_alias
        ORDER BY
            total_spend DESC;
        """
        response: Final[Sequence[Mapping[str, object]] | None] = await _query_raw_or_none(
            prisma_client, sql_query, start_date_obj, end_date_obj
        )

        # get spend per tag for today
        sql_query = """
        SELECT
        jsonb_array_elements_text(request_tags) AS individual_request_tag,
        SUM(spend) AS total_spend
        FROM "LiteLLM_SpendLogs"
        WHERE "startTime" >= ($1::timestamptz AT TIME ZONE 'UTC')
          AND "startTime" <  (($2::timestamptz + INTERVAL '1 day') AT TIME ZONE 'UTC')
        GROUP BY individual_request_tag
        ORDER BY total_spend DESC;
        """

        spend_per_tag: Final[Sequence[Mapping[str, object]] | None] = await _query_raw_or_none(
            prisma_client, sql_query, start_date_obj, end_date_obj
        )

        return response, spend_per_tag
    except Exception as e:
        verbose_proxy_logger.error("Exception in _get_daily_spend_reports %s", e)


_get_spend_report_for_time_range: Final = get_spend_report_for_time_range


@router.post(
    "/spend/calculate",
    tags=["Budget & Spend Tracking"],
    dependencies=[Depends(user_api_key_auth)],
    responses={
        200: {
            "description": "The calculated cost",
            "content": {
                "application/json": {
                    "schema": {
                        "type": "object",
                        "properties": {
                            "cost": {
                                "type": "number",
                                "description": "The calculated cost",
                                "example": 0.0,
                            }
                        },
                    }
                }
            },
        }
    },
)
async def calculate_spend(request: SpendCalculateRequest):
    """
    Accepts all the params of completion_cost.

    Calculate spend **before** making call:

    Note: If you see a spend of $0.0 you need to set custom_pricing for your model: https://docs.litellm.ai/docs/proxy/custom_pricing

    ```
    curl --location 'http://localhost:4000/spend/calculate'
    --header "Authorization: Bearer $LITELLM_MASTER_KEY"
    --header 'Content-Type: application/json'
    --data '{
        "model": "anthropic.claude-v2",
        "messages": [{"role": "user", "content": "Hey, how'''s it going?"}]
    }'
    ```

    Calculate spend **after** making call:

    ```
    curl --location 'http://localhost:4000/spend/calculate'
    --header "Authorization: Bearer $LITELLM_MASTER_KEY"
    --header 'Content-Type: application/json'
    --data '{
        "completion_response": {
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "created": 1677652288,
            "model": "gpt-3.5-turbo-0125",
            "system_fingerprint": "fp_44709d6fcb",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Hello there, how may I assist you today?"
                },
                "logprobs": null,
                "finish_reason": "stop"
            }]
            "usage": {
                "prompt_tokens": 9,
                "completion_tokens": 12,
                "total_tokens": 21
            }
        }
    }'
    ```
    """
    try:
        from litellm import completion_cost
        from litellm.proxy.proxy_server import llm_router

        _cost = None
        if request.model is not None:
            if request.messages is None:
                raise HTTPException(
                    status_code=400,
                    detail="Bad Request - messages must be provided if 'model' is provided",
                )

            # check if model in llm_router
            _model_in_llm_router: Final = (
                None if llm_router is None else _registered_deployment(llm_router.registry(), request.model)
            )

            """
            3 cases for /spend/calculate

            1. user passes model, and model is defined on litellm config.yaml or in DB. use info on config or in DB in this case
            2. user passes model, and model is not defined on litellm config.yaml or in DB. Pass model as is to litellm.completion_cost
            3. user passes completion_response
            
            """
            if _model_in_llm_router is not None:
                _litellm_params: Final = require_get(_model_in_llm_router.get("litellm_params"))
                _litellm_model_name: Final = _litellm_params.get("model")
                input_cost_per_token: Final = _litellm_params.get("input_cost_per_token")
                output_cost_per_token: Final = _litellm_params.get("output_cost_per_token")
                cost_per_token: Final = (
                    None
                    if input_cost_per_token is None and output_cost_per_token is None
                    else {"input_cost_per_token": input_cost_per_token, "output_cost_per_token": output_cost_per_token}
                )

                _cost = completion_cost(
                    model=_litellm_model_name,
                    messages=request.messages,
                    custom_cost_per_token=cost_per_token,
                )
            else:
                _cost = completion_cost(model=request.model, messages=request.messages)
        elif request.completion_response is not None:
            _completion_response: Final = litellm.ModelResponse(**request.completion_response)
            _cost = completion_cost(completion_response=_completion_response)
        else:
            raise HTTPException(
                status_code=400,
                detail="Bad Request - Either 'model' or 'completion_response' must be provided",
            )
        return {"cost": _cost}
    except Exception as e:
        if isinstance(e, HTTPException):
            raise ProxyException(
                message=getattr(e, "detail", str(e)),
                type=openai_error_type(e, error_status_code(e, status.HTTP_400_BAD_REQUEST)),
                param=openai_error_param(e),
                code=error_status_code(e, status.HTTP_400_BAD_REQUEST),
            )
        if isinstance(e, litellm.exceptions.ModelNotMappedError):
            raise ProxyException(
                message=str(e),
                type="invalid_request_error",
                param="model",
                code=status.HTTP_400_BAD_REQUEST,
            )
        error_msg: Final = f"{e}"
        raise ProxyException(
            message=getattr(e, "message", error_msg),
            type=openai_error_type(e, error_status_code(e, 500)),
            param=openai_error_param(e),
            code=error_status_code(e, 500),
        )


class _SpendLogSearchCondition(NamedTuple):
    sql: str
    params: tuple[object, ...]


def _build_spend_log_search_condition(
    search: str,
    start_date: datetime,
    end_date: datetime,
    next_param_index: int,
    include_replicas: bool = False,
) -> _SpendLogSearchCondition:
    """request_id (indexed) matches across all time; the unindexed id columns only inside the window."""
    raw: Final = f"${next_param_index}"
    window_start: Final = f"${next_param_index + 1}"
    window_end: Final = f"${next_param_index + 2}"
    encoded: Final = replicated_budget_entity_id(search) if include_replicas else search
    entity_columns: Final = ("team_id", '"user"', "end_user")
    entities: Final = " OR ".join(f"{column} = {raw}" for column in entity_columns)
    replica_entities: Final = " OR ".join(f"{column} = ${next_param_index + 3}" for column in entity_columns)
    entity_match: Final = (
        f"((source_region IS NULL AND ({entities})) OR (source_region IS NOT NULL AND ({replica_entities})))"
        if encoded != search
        else entities
    )
    sql: Final = (
        f"(request_id = {raw} OR ("
        f"\"startTime\" >= ({window_start}::timestamptz AT TIME ZONE 'UTC') "
        f"AND \"startTime\" <= ({window_end}::timestamptz AT TIME ZONE 'UTC') "
        f"AND (litellm_call_id = {raw} OR api_key = {raw} OR {entity_match} "
        f"OR session_id = {raw} OR model_id = {raw})))"
    )
    params: Final = (search, start_date, end_date)
    return _SpendLogSearchCondition(sql=sql, params=(*params, encoded) if encoded != search else params)


def _build_spend_log_equality_condition(
    column: str, value: str, param_index: int, encode_replica: bool
) -> _SpendLogSearchCondition:
    encoded: Final = replicated_budget_entity_id(value) if encode_replica else value
    if encoded != value:
        return _SpendLogSearchCondition(
            sql=(
                f"((source_region IS NULL AND {column} = ${param_index}) "
                f"OR (source_region IS NOT NULL AND {column} = ${param_index + 1}))"
            ),
            params=(value, encoded),
        )
    return _SpendLogSearchCondition(sql=f"{column} = ${param_index}", params=(value,))


@router.get(
    "/spend/logs/v2",
    tags=["Budget & Spend Tracking"],
    dependencies=[Depends(user_api_key_auth)],
    responses={
        200: {"model": dict[str, object]},
    },
)
@router.get(
    "/spend/logs/ui",
    tags=["Budget & Spend Tracking"],
    dependencies=[Depends(user_api_key_auth)],
    include_in_schema=False,
    responses={
        200: {"model": list[LiteLLM_SpendLogs]},
    },
)
@stops_when_client_disconnects
async def ui_view_spend_logs(
    request: Request,
    log_team_lookup: LogTeamLookupDependency,
    api_key: str | None = fastapi.Query(
        default=None,
        description="Get spend logs based on api key",
    ),
    user_id: str | None = fastapi.Query(
        default=None,
        description="Get spend logs based on user_id",
    ),
    request_id: str | None = fastapi.Query(
        default=None,
        description="request_id to get spend logs for specific request_id",
    ),
    session_id: str | None = fastapi.Query(
        default=None,
        description="Filter spend logs by session_id (partial string match)",
    ),
    team_id: str | None = fastapi.Query(
        default=None,
        description="Filter spend logs by team_id",
    ),
    min_spend: float | None = fastapi.Query(
        default=None,
        description="Filter logs with spend greater than or equal to this value",
    ),
    max_spend: float | None = fastapi.Query(
        default=None,
        description="Filter logs with spend less than or equal to this value",
    ),
    start_date: str | None = fastapi.Query(
        default=None,
        description="Time from which to start viewing key spend",
    ),
    end_date: str | None = fastapi.Query(
        default=None,
        description="Time till which to view key spend",
    ),
    page: int = fastapi.Query(default=1, description="Page number for pagination", ge=1),
    page_size: int = fastapi.Query(default=50, description="Number of items per page", ge=1, le=1000),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    status_filter: str | None = fastapi.Query(
        default=None, description="Filter logs by status (e.g., success, failure)"
    ),
    cache_hit_filter: str | None = fastapi.Query(
        default=None,
        description="Filter logs by cache state: 'hit' or 'miss'. Miss includes legacy rows with a null/unknown cache state",
    ),
    used_client_oauth_token: Annotated[
        bool | None,
        fastapi.Query(
            description=(
                "Filter logs by the credential the upstream call used: true for a client-forwarded Anthropic OAuth "
                "token, false for the deployment's configured key. Rows written before this flag existed match neither"
            ),
        ),
    ] = None,
    span_type: str | None = fastapi.Query(
        default=None,
        description="Filter logs by span type: llm, agent, mcp, or batch",
    ),
    model: str | None = fastapi.Query(default=None, description="Filter logs by model"),
    model_id: str | None = fastapi.Query(
        default=None,
        description="Filter logs by model ID (litellm model deployment id)",
    ),
    model_group: str | None = fastapi.Query(default=None, description="Filter logs by model group"),
    key_alias: str | None = fastapi.Query(default=None, description="Filter logs by exact key alias match"),
    project_id: str | None = fastapi.Query(
        default=None,
        description="Filter logs by the project the request's key belongs to now, or belonged to when it was deleted",
    ),
    end_user: str | None = fastapi.Query(default=None, description="Filter logs by end user"),
    error_code: Annotated[
        str | None, fastapi.Query(description="Filter logs by error code (e.g., '404', '500')")
    ] = None,
    error_message: str | None = fastapi.Query(
        default=None, description="Filter logs by error message (partial string match)"
    ),
    sort_by: str = fastapi.Query(
        default="startTime",
        description="Sort logs by field: spend, total_tokens, startTime, endTime, request_duration_ms, model, or ttft_ms",
    ),
    sort_order: str | None = fastapi.Query(
        default="desc",
        description="Sort order: asc or desc",
    ),
    exclude_internal_health_checks: bool = fastapi.Query(
        default=False,
        description="Exclude LiteLLM internal health check requests from results",
    ),
    group_by_session: bool = fastapi.Query(
        default=False,
        description="Paginate over sessions instead of raw logs: one representative row per session, total counts sessions",
    ),
    session_cursor: str | None = fastapi.Query(
        default=None,
        description=(
            "Keyset cursor '<last_activity>|<api_key>|<session_key>' from a previous group_by_session page. "
            "UI route only, honored when sorting by startTime"
        ),
    ),
    search: str | None = fastapi.Query(
        default=None,
        description=(
            "Match a log whose request_id, litellm_call_id, api_key (hash), team_id, user, end_user, "
            "session_id, or model_id equals this value. request_id matches across all time; the other columns "
            "match inside start_date/end_date, which stay required"
        ),
    ),
    log_source_region: str | None = None,
    log_start_time: datetime | None = None,
):
    """
    View spend logs with pagination support.
    Available at both `/spend/logs/v2` (public API) and `/spend/logs/ui` (internal UI).

    Returns paginated response with data, total, page, page_size, and total_pages.

    Example:
    ```
    curl -X GET "http://0.0.0.0:8000/spend/logs/v2?start_date=2025-11-25%2000:00:00&end_date=2025-11-26%2023:59:59&page=1&page_size=50" \
-H "Authorization: Bearer $LITELLM_MASTER_KEY"
    ```
    """
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise ProxyException(
            message="Prisma Client is not initialized",
            type="internal_error",
            param=None,
            code=status.HTTP_401_UNAUTHORIZED,
        )

    # Inline import — auth_utils participates in a proxy import cycle.
    from litellm.proxy.auth.auth_utils import get_request_route  # noqa: PLC0415

    is_v2: Final = "/spend/logs/v2" in get_request_route(request)

    # Validate sort_by and sort_order
    valid_sort_fields: Final = {
        "spend",
        "total_tokens",
        "startTime",
        "endTime",
        "request_duration_ms",
        "model",
        "ttft_ms",
    }
    if sort_by not in valid_sort_fields:
        raise ProxyException(
            message=f"Invalid sort_by: {sort_by}. Must be one of: {', '.join(sorted(valid_sort_fields))}",
            type="bad_request",
            param="sort_by",
            code=status.HTTP_400_BAD_REQUEST,
        )
    if sort_order is not None and sort_order.lower() not in {"asc", "desc"}:
        raise ProxyException(
            message=f"Invalid sort_order: {sort_order}. Must be one of: asc, desc",
            type="bad_request",
            param="sort_order",
            code=status.HTTP_400_BAD_REQUEST,
        )
    if isinstance(cache_hit_filter, str) and cache_hit_filter not in {"hit", "miss"}:
        raise ProxyException(
            message=f"Invalid cache_hit_filter: {cache_hit_filter}. Must be one of: hit, miss",
            type="bad_request",
            param="cache_hit_filter",
            code=status.HTTP_400_BAD_REQUEST,
        )
    if isinstance(span_type, str) and span_type not in _SPAN_TYPE_SQL_CONDITIONS:
        raise ProxyException(
            message=f"Invalid span_type: {span_type}. Must be one of: llm, agent, mcp, batch",
            type="bad_request",
            param="span_type",
            code=status.HTTP_400_BAD_REQUEST,
        )

    try:
        is_admin_view: Final = is_admin_view_safe(user_api_key_dict=user_api_key_dict)
        relation: Final[_SpendLogReadRelation] = (
            '"LiteLLM_SpendLogReporting"'
            if is_admin_view and await _has_spend_log_reporting(prisma_client)
            else '"LiteLLM_SpendLogs"'
        )
        include_replicas: Final = relation == '"LiteLLM_SpendLogReporting"'
        session_key_expr: Final = REPORTING_SESSION_KEY_EXPR if include_replicas else SESSION_KEY_EXPR
        group_key: Final = f"{session_key_expr}, api_key"
        organization_ids: Final = await _org_admin_organization_ids(
            prisma_client, user_api_key_dict, route=get_request_route(request)
        )
        is_request_id_lookup: Final = request_id is not None and not is_v2
        enforce_request_id_ownership: Final = is_request_id_lookup and not is_admin_view and organization_ids is None
        is_search_lookup: Final = search is not None
        search_owns_window: Final = is_search_lookup and not is_v2

        if is_request_id_lookup and not is_search_lookup:
            # request_id is the @id primary key: it identifies a single row, so a
            # time window is meaningless. The dashboard always sends a default 24h
            # window, which hid ids copied from an older page (LIT-3981). Drop the
            # window for the id lookup so it resolves across all time; every other
            # query, including the public v2 route, still requires one (below).
            start_date_obj: datetime | None = None
            end_date_obj: datetime | None = None
        else:
            if start_date is None or end_date is None:
                raise ProxyException(
                    message="Start date and end date are required",
                    type="bad_request",
                    param=None,
                    code=status.HTTP_400_BAD_REQUEST,
                )
            formats: Final = ["%Y-%m-%d %H:%M:%S", "%Y-%m-%d"] if is_v2 else ["%Y-%m-%d %H:%M:%S"]

            def parse_date(date_str: str) -> datetime:
                date_str = date_str.strip()
                for fmt in formats:
                    try:
                        return datetime.strptime(date_str, fmt).replace(tzinfo=timezone.utc)
                    except ValueError:
                        continue
                expected: Final = "'YYYY-MM-DD' or 'YYYY-MM-DD HH:MM:SS'" if is_v2 else "'YYYY-MM-DD HH:MM:SS'"
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid date format: {date_str}. Expected: {expected}",
                )

            start_date_obj = parse_date(start_date)
            end_date_obj = parse_date(end_date)

        # Build where conditions
        where_conditions: Final[dict[str, object]] = {}
        if start_date_obj is not None and end_date_obj is not None:
            where_conditions["startTime"] = {
                "gte": start_date_obj.isoformat(),  # Already in UTC, no need to add Z
                "lte": end_date_obj.isoformat(),
            }

        if team_id is not None:
            where_conditions["team_id"] = team_id

        status_condition: Final = _build_status_filter_condition(status_filter)
        if status_condition:
            where_conditions.update(status_condition)

        if api_key is not None:
            where_conditions["api_key"] = api_key

        if user_id is not None:
            where_conditions["user"] = user_id

        if request_id is not None:
            where_conditions["request_id"] = request_id

        if model is not None:
            where_conditions["model"] = model

        if model_id is not None:
            where_conditions["model_id"] = model_id

        if model_group is not None:
            where_conditions["model_group"] = model_group

        # Build metadata filters
        metadata_filters: Final = []
        if error_code is not None:
            metadata_filters.append(
                {
                    "path": ["error_information", "error_code"],
                    "equals": f'"{error_code}"',
                }
            )

        if error_message is not None:
            metadata_filters.append(
                {
                    "path": ["error_information", "error_message"],
                    "string_contains": error_message,
                }
            )

        if metadata_filters:
            if len(metadata_filters) == 1:
                where_conditions["metadata"] = metadata_filters[0]
            else:
                where_conditions["AND"] = [{"metadata": filter_cond} for filter_cond in metadata_filters]
        if end_user is not None:
            where_conditions["end_user"] = end_user

        if min_spend is not None or max_spend is not None:
            where_conditions["spend"] = {
                key: value for key, value in (("gte", min_spend), ("lte", max_spend)) if value is not None
            }
        # A request_id lookup drops the date window, so a non-admin could otherwise
        # reach any single row by id; require they own one of the matches, mirroring
        # the detail endpoint, and keep the general scoping below so a colliding
        # foreign row is filtered out rather than served or allowed to deny the
        # caller their own row. Scoped to the UI route so the public v2 contract is
        # unchanged.
        if request_id is not None and enforce_request_id_ownership:
            await _assert_user_can_view_request_id(
                prisma_client=prisma_client,
                user_api_key_dict=user_api_key_dict,
                request_id=request_id,
            )
        user_scope_applies: Final = (
            not is_admin_view
            and team_id is None
            and organization_ids is None
            and (is_request_id_lookup or _can_user_view_spend_log(user_api_key_dict=user_api_key_dict))
        )
        read_scope: Final = (
            await _spend_log_read_scope(user_api_key_dict, log_team_lookup) if user_scope_applies else AllRows()
        )
        if _reads_spend_logs_as_key(user_api_key_dict, route=get_request_route(request)):
            own_key_result: Final = _own_spend_log_api_key(user_api_key_dict, api_key=api_key, user_id=user_id)
            match own_key_result:
                case str() as own_api_key:
                    where_conditions["api_key"] = own_api_key
                case _SpendLogFilterDenied() as denial:
                    raise _spend_log_filter_forbidden(denial)
                case _:
                    assert_never(own_key_result)
        elif user_scope_applies and isinstance(read_scope, OwnedRows):
            filter_denial: Final = await _internal_user_spend_log_filter_denial(
                prisma_client,
                user_api_key_dict,
                api_key=api_key,
                user_id=user_id,
                readable_team_ids=read_scope.team_ids,
            )
            if filter_denial is not None:
                raise _spend_log_filter_forbidden(filter_denial)
        if not is_admin_view and organization_ids is None:
            if team_id is not None:
                can_view_team: Final = await _can_team_member_view_log(
                    prisma_client=prisma_client,
                    user_api_key_dict=user_api_key_dict,
                    team_id=team_id,
                )
                if not can_view_team:
                    raise HTTPException(
                        status_code=status.HTTP_403_FORBIDDEN,
                        detail={"error": f"Not authorized to view team spend for team_id={team_id}"},
                    )
                where_conditions["team_id"] = team_id
        # Calculate skip value for pagination
        skip: Final = (page - 1) * page_size

        # Build order clause from sort_by and sort_order
        order_column: Final = sort_by
        order_direction: Final = (sort_order or "desc").lower()

        # Build raw SQL to fetch paginated data WITHOUT heavy columns
        # (messages, response, proxy_server_request can be hundreds of KB per row).
        # These are only needed in the detail endpoint /spend/logs/ui/{request_id}.
        sql_conditions: Final[list[str]] = ["organization_id = ANY($1::text[])"] if organization_ids is not None else []
        sql_params: Final[list[object]] = [organization_ids] if organization_ids is not None else []
        p = len(sql_params) + 1

        # Date range. Wrap the param side with `AT TIME ZONE 'UTC'` so comparison
        # against the plain `timestamp` column does not depend on the DB session
        # timezone (see #22529). Absent for a request_id-only lookup (see above).
        if start_date_obj is not None and end_date_obj is not None and not search_owns_window:
            sql_conditions.append(f"\"startTime\" >= (${p}::timestamptz AT TIME ZONE 'UTC')")
            sql_params.append(start_date_obj)
            p += 1
            sql_conditions.append(f"\"startTime\" <= (${p}::timestamptz AT TIME ZONE 'UTC')")
            sql_params.append(end_date_obj)
            p += 1

        if search is not None and start_date_obj is not None and end_date_obj is not None:
            search_condition: Final = _build_spend_log_search_condition(
                search=search,
                start_date=start_date_obj,
                end_date=end_date_obj,
                next_param_index=p,
                include_replicas=include_replicas,
            )
            sql_conditions.append(search_condition.sql)
            sql_params.extend(search_condition.params)
            p += len(search_condition.params)  # rebind-ok: advances the file's shared $N placeholder counter

        # Equality filters - read effective values from where_conditions (post-authorization)
        for sql_col, wc_key in [
            ("team_id", "team_id"),
            ('"user"', "user"),
            ("api_key", "api_key"),
            ("model", "model"),
            ("model_id", "model_id"),
            ("model_group", "model_group"),
            ("end_user", "end_user"),
        ]:
            val = where_conditions.get(wc_key)
            if isinstance(val, str):
                condition_sql, condition_params = _build_spend_log_equality_condition(
                    sql_col, val, p, include_replicas and wc_key in {"team_id", "user", "end_user"}
                )
                sql_conditions.append(condition_sql)
                sql_params.extend(condition_params)
                p += len(condition_params)

        request_id_filter: Final = where_conditions.get("request_id")
        is_replica_lookup: Final = include_replicas and is_request_id_lookup
        local_first: Final = "(source_region IS NULL) DESC, " if include_replicas else ""
        exact_request_id_first: Final = (
            f"(request_id = ${p}) DESC, {local_first}" if isinstance(request_id_filter, str) else ""
        )
        if isinstance(request_id_filter, str):
            sql_conditions.append(f"(request_id = ${p} OR litellm_call_id = ${p})")
            sql_params.append(request_id_filter)
            p += 1
            if is_replica_lookup and log_source_region is not None and log_start_time is not None:
                exact_start: Final = log_start_time.replace(tzinfo=log_start_time.tzinfo or timezone.utc)
                sql_conditions.append(
                    f"""source_region = ${p} AND "startTime" = (${p + 1}::timestamptz AT TIME ZONE 'UTC')"""
                )
                sql_params.extend([log_source_region, exact_start.isoformat()])
                p += 2  # rebind-ok: advances the file's shared $N placeholder counter

        scope_clause, scope_params = read_scope_sql(read_scope, p)
        if scope_clause:
            sql_conditions.append(scope_clause)
            sql_params.extend(scope_params)
            p += len(scope_params)

        if session_id is not None and isinstance(session_id, str):
            like_escaped_session_id: Final = session_id.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            sql_conditions.append(f"session_id LIKE ${p}")
            sql_params.append(f"%{like_escaped_session_id}%")
            p += 1

        scope_api_keys: Final = (
            await _scope_api_keys(
                prisma_client, where_conditions=where_conditions, start=start_date_obj, end=end_date_obj
            )
            if not search_owns_window
            else None
        )
        if scope_api_keys is not None:
            scoped_keys: Final = f"api_key = ANY(${p}::text[])"
            sql_conditions.append(
                f"({scoped_keys} OR source_region IS NOT NULL)"
                if relation == '"LiteLLM_SpendLogReporting"'
                else scoped_keys
            )
            sql_params.append(list(scope_api_keys))
            p += 1  # rebind-ok: advances the file's shared $N placeholder counter

        # Status filter
        if status_filter is not None and not (group_by_session is True and not is_search_lookup):
            if status_filter == "success":
                sql_conditions.append("(status = 'success' OR status IS NULL)")
            else:
                sql_conditions.append(f"status = ${p}")
                sql_params.append(status_filter)
                p += 1

        if cache_hit_filter == "hit":
            sql_conditions.append("LOWER(cache_hit) = 'true'")
        elif cache_hit_filter == "miss":
            sql_conditions.append("(cache_hit IS NULL OR LOWER(cache_hit) != 'true')")

        span_type_condition: Final = _span_type_sql_condition(span_type)
        if span_type_condition is not None:
            sql_conditions.append(span_type_condition)

        if exclude_internal_health_checks:
            sql_conditions.append(f"api_key NOT IN (${p}, ${p + 1})")
            sql_params.extend(_INTERNAL_HEALTH_CHECK_API_KEYS)
            p += 2  # rebind-ok: advances the file's shared $N placeholder counter

        # Spend range
        if min_spend is not None:
            sql_conditions.append(f"spend >= ${p}")
            sql_params.append(min_spend)
            p += 1
        if max_spend is not None:
            sql_conditions.append(f"spend <= ${p}")
            sql_params.append(max_spend)
            p += 1

        # Metadata JSON filters (PostgreSQL JSONB operators)
        if key_alias is not None:
            sql_conditions.append(
                f'api_key IN (SELECT token FROM "LiteLLM_VerificationToken" WHERE key_alias = ${p} '
                f'UNION SELECT token FROM "LiteLLM_DeletedVerificationToken" WHERE key_alias = ${p} '
                f"UNION SELECT ${p}::text)"
            )
            sql_params.append(key_alias)
            p += 1
        if project_id is not None:
            sql_conditions.append(
                f'api_key IN (SELECT token FROM "LiteLLM_VerificationToken" WHERE project_id = ${p} '
                f'UNION SELECT token FROM "LiteLLM_DeletedVerificationToken" WHERE project_id = ${p})'
            )
            sql_params.append(project_id)
            p += 1  # rebind-ok: advances the file's shared $N placeholder counter
        if error_code is not None:
            sql_conditions.append(
                _error_code_condition(f"${p}", error_code, await _error_code_index_is_ready(prisma_client))
            )
            sql_params.append(error_code)
            p += 1
        if error_message is not None:
            sql_conditions.append(f"metadata->'error_information'->>'error_message' LIKE ${p}")
            sql_params.append(f"%{error_message}%")
            p += 1
        if used_client_oauth_token is not None:
            sql_conditions.append(f"metadata->>'used_client_oauth_token' = ${p}")
            sql_params.append(json.dumps(used_client_oauth_token))
            p += 1

        if (
            group_by_session is True
            and not is_v2
            and not is_request_id_lookup
            and not is_search_lookup
            and sort_by == "startTime"
        ):
            return await _ui_session_grouped_spend_logs(
                prisma_client=prisma_client,
                sql_conditions=sql_conditions,
                sql_params=sql_params,
                next_param_index=p,
                status_filter=status_filter,
                page=page,
                page_size=page_size,
                sort_desc=order_direction != "asc",
                session_cursor=session_cursor,
                organization_ids=organization_ids,
                relation=relation,
            )

        if status_filter is not None and group_by_session is True and not is_search_lookup:
            session_filter_conditions: Final = " AND ".join(sql_conditions) or "TRUE"
            sql_conditions.append(
                f"""({group_key}) IN (
                    SELECT session_key, api_key FROM (
                        SELECT DISTINCT ON ({group_key})
                            {session_key_expr} AS session_key, api_key, status
                        FROM {relation}
                        WHERE {session_filter_conditions}
                        ORDER BY {group_key}, {SESSION_REPRESENTATIVE_ORDER_SQL}
                    ) AS session_outcomes
                    WHERE COALESCE(status, 'success') = ${p}
                )"""
            )
            sql_params.append(status_filter)
            p += 1

        # Build the ORDER BY expression. ttft_ms is computed from
        # completionStartTime - startTime; non-streaming rows (where
        # completionStartTime is null or equals endTime) yield NULL, so we
        # append NULLS LAST in that case to keep them at the bottom regardless
        # of direction. The other sort columns are non-null in the result set,
        # so we leave the NULLS clause off and preserve their existing DESC
        # semantics.
        _sql_dir: Final = "ASC" if order_direction == "asc" else "DESC"
        _nulls_clause = ""
        if order_column == "ttft_ms":
            _order_expr = (
                'CASE WHEN "completionStartTime" IS NULL '
                'OR "completionStartTime" = "endTime" THEN NULL '
                'ELSE (EXTRACT(EPOCH FROM ("completionStartTime" - "startTime")) * 1000) END'
            )
            _nulls_clause = " NULLS LAST"
        elif order_column in ("startTime", "endTime"):
            _order_expr = f'"{order_column}"'
        else:
            _order_expr = order_column

        joined_conditions: Final = " AND ".join(sql_conditions)
        _flat_tie_break: Final = "" if order_column == "startTime" else f", request_id {_sql_dir}"
        session_grouping: Final = group_by_session is True and not is_search_lookup
        count_group_clause: Final = f"GROUP BY {group_key}" if session_grouping else ""
        count_query: Final = f"""
            SELECT COUNT(*) AS total_count
            FROM (
                SELECT 1
                FROM {relation}
                WHERE {joined_conditions}
                {count_group_clause}
                LIMIT ${p}
            ) AS bounded_matches
        """
        count_rows: Final[Sequence[_SpendLogsCountRow]] = await _query_spend_logs(
            prisma_client, count_query, *sql_params, SPEND_LOGS_PAGINATION_COUNT_CAP + 1
        )
        raw_total: Final = int(count_rows[0]["total_count"]) if count_rows else 0
        total_is_capped: Final = raw_total > SPEND_LOGS_PAGINATION_COUNT_CAP
        total_records: Final = SPEND_LOGS_PAGINATION_COUNT_CAP if total_is_capped else raw_total

        session_total_join: Final = (
            f"""
                LEFT JOIN LATERAL (
                    SELECT SUM(spend) AS session_sort_spend
                    FROM "LiteLLM_SpendLogs" AS session_calls
                    WHERE session_calls.session_id = session_representatives.session_id
                      AND session_calls.api_key = session_representatives.api_key
                      {"AND session_calls.organization_id = ANY($1::text[])" if organization_ids is not None else ""}
                ) AS session_totals ON session_representatives.session_id <> ''
            """
            if order_column == "spend"
            else ""
        )
        session_order_expr: Final = (
            "COALESCE(session_sort_spend, session_representatives.spend)" if session_total_join else _order_expr
        )
        source_region_column: Final = ", source_region" if include_replicas else ""
        grouped_sort_tiebreak: Final = f", {group_key}" if include_replicas else ""
        row_sort_tiebreak: Final = ', request_id, "startTime", source_region' if include_replicas else _flat_tie_break
        sql_query: Final = (
            f"""
                SELECT session_representatives.* FROM (
                    SELECT DISTINCT ON ({group_key})
                        {_SPEND_LOG_LIST_COLUMNS}{source_region_column}
                    FROM {relation}
                    WHERE {joined_conditions}
                    ORDER BY {group_key}, {SESSION_REPRESENTATIVE_ORDER_SQL}
                ) AS session_representatives{session_total_join}
                ORDER BY {exact_request_id_first}{session_order_expr} {_sql_dir}{_nulls_clause},
                         request_id{grouped_sort_tiebreak}
                LIMIT ${p} OFFSET ${p + 1}
            """
            if session_grouping
            else f"""
            SELECT
                {_SPEND_LOG_LIST_COLUMNS}{source_region_column}
            FROM {relation}
            WHERE {joined_conditions}
            ORDER BY {exact_request_id_first}{_order_expr} {_sql_dir}{_nulls_clause}{row_sort_tiebreak}
            LIMIT ${p} OFFSET ${p + 1}
        """
        )
        sql_params.extend([page_size, skip])

        data: Final[Sequence[Mapping[str, object]]] = await _query_spend_logs(prisma_client, sql_query, *sql_params)

        if request_id is not None and enforce_request_id_ownership:
            await _assert_user_owns_fetched_spend_rows(
                prisma_client=prisma_client,
                user_api_key_dict=user_api_key_dict,
                rows=data,
                request_id=request_id,
            )

        _hydrate_spend_log_metadata(data)

        # Calculate total pages
        total_pages: Final = (total_records + page_size - 1) // page_size

        verbose_proxy_logger.debug("data= %s", json.dumps(data, indent=4, default=str))

        return await _build_ui_spend_logs_response(
            prisma_client,
            list(data),
            total_records,
            page,
            page_size,
            total_pages,
            enrich_session_counts=not is_v2,
            total_is_capped=total_is_capped,
            organization_ids=organization_ids,
        )
    except Exception as e:
        verbose_proxy_logger.exception("Error in ui_view_spend_logs: %s", e)
        raise handle_exception_on_proxy(e)


async def _fetch_session_representatives(
    prisma_client: "PrismaClient",
    where_clause: str,
    sql_params: Sequence[object],
    next_param_index: int,
    session_keys: Sequence[tuple[str, str]],
    relation: _SpendLogReadRelation = '"LiteLLM_SpendLogs"',
) -> list[dict[str, object]]:  # mutable-ok: _build_ui_spend_logs_response writes session counts onto each row
    """Fetch the final agent outcome, or newest non-MCP row, of each ``(session_key, api_key)`` session, in ``session_keys`` order."""
    include_replicas: Final = relation == '"LiteLLM_SpendLogReporting"'
    session_key_expr: Final = REPORTING_SESSION_KEY_EXPR if include_replicas else SESSION_KEY_EXPR
    group_key: Final = f"{session_key_expr}, api_key"
    reporting_columns: Final = (
        f", source_region, {session_key_expr} AS reporting_session_key" if include_replicas else ""
    )
    lookup_ids: Final = (
        f"SELECT value::jsonb ->> 0 FROM unnest(${next_param_index}::text[]) AS keys(value)"
        if include_replicas
        else f"${next_param_index}::text[]"
    )
    # Lets Postgres use the session_id and request_id indexes.
    rep_query: Final = f"""
        SELECT * FROM (
            SELECT DISTINCT ON ({group_key})
                {_SPEND_LOG_LIST_COLUMNS}{reporting_columns}
            FROM {relation}
            WHERE {where_clause}
              AND (session_id = ANY({lookup_ids}) OR request_id = ANY({lookup_ids}))
              AND ({group_key}) IN (
                  SELECT * FROM unnest(${next_param_index}::text[], ${next_param_index + 1}::text[])
              )
            ORDER BY {group_key}, {SESSION_REPRESENTATIVE_ORDER_SQL}
        ) AS session_representatives
    """
    rep_rows: Final[Sequence[dict[str, object]]] = await _query_spend_logs(  # mutable-ok: rows are enriched in place
        prisma_client,
        rep_query,
        *sql_params,
        [session_key for session_key, _ in session_keys],
        [api_key for _, api_key in session_keys],
    )
    rep_by_key: Final[Mapping[tuple[str, str], dict[str, object]]] = MappingProxyType(  # mutable-ok: same rows
        {
            (
                str(row.pop("reporting_session_key") if include_replicas else row["session_id"] or row["request_id"]),
                str(row["api_key"]),
            ): row
            for row in rep_rows
        }
    )
    return [rep_by_key[key] for key in session_keys if key in rep_by_key]


async def _ui_session_grouped_spend_logs(
    prisma_client: "PrismaClient",
    sql_conditions: Sequence[str],
    sql_params: Sequence[object],
    next_param_index: int,
    status_filter: str | None,
    page: int,
    page_size: int,
    sort_desc: bool,
    session_cursor: str | None,
    organization_ids: tuple[str, ...] | None = None,
    relation: _SpendLogReadRelation = '"LiteLLM_SpendLogs"',
) -> Mapping[str, object]:
    """One row per session, keyset-paginated by last activity. ``read_session_page`` picks and counts the sessions,
    and each is shown by its final agent outcome or newest non-MCP row."""
    where_clause: Final = " AND ".join(sql_conditions) if sql_conditions else "TRUE"
    session_page: Final = await read_session_page(
        _SpendLogsReader(prisma_client, relation),  # pyright: ignore[reportArgumentType]  # Session row shape.
        where_clause=where_clause,
        params=sql_params,
        status=status_filter,
        page=page,
        page_size=page_size,
        sort_desc=sort_desc,
        session_cursor=session_cursor,
        cap=SPEND_LOGS_PAGINATION_COUNT_CAP,
        include_replicas=relation == '"LiteLLM_SpendLogReporting"',
    )
    session_keys: Final = tuple((session.key, session.api_key) for session in session_page.sessions)
    data: Final[list[dict[str, object]]] = (  # mutable-ok: _build_ui_spend_logs_response writes onto each row
        await _fetch_session_representatives(
            prisma_client=prisma_client,
            where_clause=where_clause,
            sql_params=sql_params,
            next_param_index=next_param_index,
            session_keys=session_keys,
            relation=relation,
        )
        if session_keys
        else []
    )
    _hydrate_spend_log_metadata(data)

    response: Final[Mapping[str, object]] = await _build_ui_spend_logs_response(
        prisma_client,
        data,
        session_page.total,
        page,
        page_size,
        (session_page.total + page_size - 1) // page_size,
        enrich_session_counts=True,
        total_is_capped=session_page.total_is_capped,
        organization_ids=organization_ids,
    )
    return {**response, "next_session_cursor": session_page.next_cursor, "has_more": session_page.has_more}


class RequestResponsePayload(NamedTuple):
    messages: object
    response: object
    proxy_server_request: object


_EMPTY_SPEND_LOG_VALUES: Final = frozenset({"", "{}", "[]", "null"})


def _spend_log_field_has_content(value: object) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip() not in _EMPTY_SPEND_LOG_VALUES
    if isinstance(value, (list, dict)):
        return len(value) > 0
    return True


def _hydrate_spend_log_metadata(rows: Sequence[Mapping[str, object]]) -> None:
    """Re-hydrate the JSONB ``metadata`` column returned by ``query_raw`` as a string.

    The Prisma serialiser bypasses the model-layer JSON hydration we get on the ORM
    path, while the UI reads ``metadata.status`` / ``metadata.error_information`` /
    ``metadata.internal_call_origin`` as object fields. Property access on a string
    is silently undefined, so failure rows looked like successes (#29674). Every
    ``query_raw`` reader of this column goes through here so a new one cannot
    reintroduce that.
    """
    for row in rows:
        if not isinstance(row, dict):
            continue
        md = row.get("metadata")
        if isinstance(md, str):
            try:
                row["metadata"] = json.loads(md)
            except (ValueError, TypeError):
                row["metadata"] = {}


def _cold_storage_object_key_from_metadata(
    metadata: object,
) -> str | None:
    if not isinstance(metadata, str):
        mapping: Final = as_str_mapping(metadata)
        return _cold_storage_object_key(mapping if isinstance(mapping, dict) else None)
    try:
        decoded: Final = as_str_mapping(_DECODED_JSON.validate_python(json.loads(metadata)))
    except (json.JSONDecodeError, TypeError):
        return None
    return _cold_storage_object_key(decoded)


def _cold_storage_object_key(metadata: Mapping[str, object] | None) -> str | None:
    object_key: Final = metadata.get("cold_storage_object_key") if metadata is not None else None
    return object_key if isinstance(object_key, str) and object_key else None


async def _resolve_request_response_payload(
    row: Mapping[str, object],
    cold_storage_handler: "ColdStorageHandler",
) -> RequestResponsePayload:
    """
    Decide where the prompt/response come from for a single spend-log row.

    PG holds the content when ``store_prompts_in_spend_logs`` is on; otherwise it
    holds ``"{}"`` placeholders and the real payload lives in cold storage keyed
    by ``metadata.cold_storage_object_key``. The choice is made on actual row
    content, not config flags, so historical and mixed-storage rows both resolve
    correctly.
    """
    messages: Final = row.get("messages")
    response: Final = row.get("response")
    proxy_server_request: Final = row.get("proxy_server_request")

    pg_payload: Final = RequestResponsePayload(messages, response, proxy_server_request)
    stored_request: Final = classifier_input_snapshot(proxy_server_request)
    truncated_audit: Final = bool(stored_request and classifier_audit_fields(stored_request)) and (
        LITELLM_TRUNCATED_PAYLOAD_FIELD in str(proxy_server_request)
    )
    if not truncated_audit and (
        _spend_log_field_has_content(messages)
        or _spend_log_field_has_content(response)
        or _spend_log_field_has_content(proxy_server_request)
    ):
        return pg_payload

    object_key: Final = _cold_storage_object_key_from_metadata(row.get("metadata"))
    if object_key is None:
        return pg_payload

    try:
        payload: Final = await cold_storage_handler.get_proxy_server_request_from_cold_storage_with_object_key(
            object_key=object_key
        )
    except Exception:
        verbose_proxy_logger.warning(
            "Failed to fetch cold storage payload for key %s; falling back to DB values",
            object_key,
            exc_info=True,
        )
        return pg_payload
    if payload is None:
        return pg_payload

    cold_audit: Final = classifier_audit_fields(payload)
    resolved_request: Final = (
        {
            **(classifier_input_snapshot(payload.get("proxy_server_request")) or stored_request or EMPTY_MAPPING),
            **cold_audit,
        }
        if cold_audit
        else payload.get("proxy_server_request")
    )
    if truncated_audit:
        return RequestResponsePayload(messages, response, resolved_request if cold_audit else proxy_server_request)

    return RequestResponsePayload(
        messages=payload.get("messages"),
        response=payload.get("response"),
        proxy_server_request=resolved_request,
    )


def _parse_spend_log_ui_date(value: str | None) -> datetime | None:
    if value is None:
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": f"Invalid date {value!r}, expected YYYY-MM-DD HH:MM:SS in UTC"},
        ) from error


class _SlashRequestIdRoute(APIRoute):
    """Leaves unmatched the URLs the router has always redirected, the bare list URL and a single segment plus slash."""

    def matches(self, scope: Scope) -> tuple[Match, Scope]:
        match, child_scope = super().matches(scope)
        if match is Match.NONE:
            return match, child_scope
        request_id: Final = str(child_scope["path_params"]["request_id"])
        if (not request_id or request_id.endswith("/")) and "/" not in request_id[:-1]:
            return Match.NONE, {}
        return match, child_scope


@router.get(
    "/spend/logs/ui/{request_id}",
    tags=["Budget & Spend Tracking"],
    dependencies=[Depends(user_api_key_auth)],
    include_in_schema=False,
)
async def ui_view_request_response_for_request_id(
    request_id: str,
    log_team_lookup: LogTeamLookupDependency,
    start_date: str | None = fastapi.Query(
        default=None,
        description="Time from which to start viewing key spend",
    ),
    end_date: str | None = fastapi.Query(
        default=None,
        description="Time till which to view key spend",
    ),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    View request / response for a specific request_id

    - goes through all callbacks, checks if any of them have a @property -> has_request_response_payload
    - if so, it will return the request and response payload
    """
    from litellm.proxy.proxy_server import prisma_client

    window: Final = _SpendLogWindow(start=_parse_spend_log_ui_date(start_date), end=_parse_spend_log_ui_date(end_date))
    caller_is_admin: Final = is_admin_view_safe(user_api_key_dict=user_api_key_dict)
    if not caller_is_admin:
        if prisma_client is None:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={
                    "error": (
                        "Cannot authorize spend log access without a database "
                        "connection. Connect a database or use a proxy admin key."
                    )
                },
            )
        await _assert_user_can_view_request_id(
            prisma_client=prisma_client,
            user_api_key_dict=user_api_key_dict,
            request_id=request_id,
            window=window,
        )

    custom_loggers: Final = litellm.logging_callback_manager.get_active_additional_logging_utils_from_custom_logger()
    spend_log_row: Final = (
        None
        if prisma_client is None
        else await _resolve_spend_log_payload_row(
            prisma_client=prisma_client,
            user_api_key_dict=user_api_key_dict,
            request_id=request_id,
            caller_is_admin=caller_is_admin,
            log_team_lookup=log_team_lookup,
            window=window,
        )
    )
    stored_request_id: Final = _stored_request_id(spend_log_row, request_id)

    for custom_logger in custom_loggers:
        payload = await custom_logger.get_request_response_payload(
            request_id=stored_request_id,
            start_time_utc=window.start,
            end_time_utc=window.end,
        )
        if payload is not None:
            if not caller_is_admin and prisma_client is not None:
                await _assert_user_owns_cold_storage_payload(
                    prisma_client=prisma_client,
                    user_api_key_dict=user_api_key_dict,
                    payload=cast(Mapping[str, object], payload),  # cast-ok: custom-logger payload is untyped
                    request_id=request_id,
                )
            return payload

    if spend_log_row is None:
        return None

    # Fallback: the list endpoint omits the heavy columns for performance, so
    # serve them here. When prompts were offloaded to cold storage the DB holds
    # only placeholders, so _resolve_request_response_payload fetches the real
    # payload from the configured cold storage backend by object key.
    from litellm.proxy.spend_tracking.cold_storage_handler import ColdStorageHandler

    resolved: Final = await _resolve_request_response_payload(spend_log_row, cold_storage_handler=ColdStorageHandler())
    return resolved._asdict()


router.add_api_route(
    "/spend/logs/ui/{request_id:path}",
    ui_view_request_response_for_request_id,
    methods=["GET"],
    tags=["Budget & Spend Tracking"],
    dependencies=[Depends(user_api_key_auth)],
    include_in_schema=False,
    route_class_override=_SlashRequestIdRoute,
)


@router.get(
    "/spend/logs",
    tags=["Budget & Spend Tracking"],
    dependencies=[Depends(user_api_key_auth)],
    responses={
        200: {"model": list[LiteLLM_SpendLogs]},
    },
)
async def view_spend_logs(
    fastapi_response: Response,
    api_key: str | None = fastapi.Query(
        default=None,
        description="Get spend logs based on api key",
    ),
    user_id: str | None = fastapi.Query(
        default=None,
        description="Get spend logs based on user_id",
    ),
    request_id: str | None = fastapi.Query(
        default=None,
        description="request_id to get spend logs for specific request_id. If none passed then pass spend logs for all requests",
    ),
    start_date: str | None = fastapi.Query(
        default=None,
        description="Time from which to start viewing key spend",
    ),
    end_date: str | None = fastapi.Query(
        default=None,
        description="Last UTC day, in YYYY-MM-DD, to view key spend for. The whole day is included",
    ),
    summarize: bool = fastapi.Query(
        default=True,
        description="When start_date and end_date are provided, summarize=true returns aggregated data by date (legacy behavior), summarize=false returns filtered individual logs",
    ),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    [DEPRECATED] This endpoint is not paginated and can cause performance issues.
    Please use `/spend/logs/v2` instead for paginated access to spend logs.

    Row results are capped at 10,000 most recent entries per response.

    View all spend logs, if request_id is provided, only logs for that request_id will be returned

    When start_date and end_date are provided:
    - summarize=true (default): Returns aggregated spend data grouped by date (maintains backward compatibility)
    - summarize=false: Returns filtered individual log entries within the date range

    Example Request for all logs
    ```
    curl -X GET "http://0.0.0.0:8000/spend/logs" \
-H "Authorization: Bearer $LITELLM_MASTER_KEY"
    ```

    Example Request for specific request_id
    ```
    curl -X GET "http://0.0.0.0:8000/spend/logs?request_id=chatcmpl-6dcb2540-d3d7-4e49-bb27-291f863f112e" \
-H "Authorization: Bearer $LITELLM_MASTER_KEY"
    ```

    Example Request for specific api_key
    ```
    curl -X GET "http://0.0.0.0:8000/spend/logs?api_key=d5345c0ecc68ae6295c69f91926b2bd379e25481a40c34b5884d157a9f65d8fa" \
-H "Authorization: Bearer $LITELLM_MASTER_KEY"
    ```

    Example Request for specific user_id
    ```
    curl -X GET "http://0.0.0.0:8000/spend/logs?user_id=bob@example.com" \
-H "Authorization: Bearer $LITELLM_MASTER_KEY"
    ```

    Example Request for date range with individual logs (unsummarized)
    ```
    curl -X GET "http://0.0.0.0:8000/spend/logs?start_date=2024-01-01&end_date=2024-01-02&summarize=false" \
-H "Authorization: Bearer $LITELLM_MASTER_KEY"
    ```
    """
    from litellm.proxy.proxy_server import prisma_client

    try:
        verbose_proxy_logger.debug("inside view_spend_logs")
        if prisma_client is None:
            raise Exception(
                "Database not connected. Connect a database to your proxy - https://docs.litellm.ai/docs/simple_proxy#managing-auth---virtual-keys"
            )
        owner_filters: Final = await _legacy_spend_log_owner_filters(
            prisma_client, user_api_key_dict, api_key=api_key, user_id=user_id
        )
        if isinstance(owner_filters, _SpendLogFilterDenied):
            raise _spend_log_filter_forbidden(owner_filters)
        api_key, user_id = owner_filters  # rebind-ok: the handler's filters read these names
        organization_ids: Final = await _org_admin_organization_ids(
            prisma_client, user_api_key_dict, route="/spend/logs"
        )
        organization_filter: Final[Mapping[str, object]] = MappingProxyType(
            # bounded-ok: the organizations one caller administers, one membership row per organization
            {"organization_id": {"in": list(organization_ids)}} if organization_ids is not None else {}
        )
        if (
            start_date is not None
            and isinstance(start_date, str)
            and end_date is not None
            and isinstance(end_date, str)
        ):
            # Convert the date strings to datetime objects
            start_date_obj: Final = datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            end_date_obj: Final = datetime.strptime(end_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)

            start_date_iso: Final = start_date_obj.isoformat()
            last_instant_of_end_date_iso: Final = datetime.combine(
                end_date_obj, time.max, tzinfo=timezone.utc
            ).isoformat()

            filter_query: Final[dict[str, object]] = {
                **organization_filter,
                "startTime": {
                    "gte": start_date_iso,
                    "lte": last_instant_of_end_date_iso,
                },
            }

            summary_api_key: Final[str | None] = (
                prisma_client.hash_token(token=api_key)
                if api_key is not None and api_key.startswith("sk-")
                else api_key
            )
            if api_key is not None and isinstance(api_key, str):
                filter_query["api_key"] = summary_api_key
            if request_id is not None and isinstance(request_id, str):
                filter_query["OR"] = _request_id_or_call_id_clause(request_id)
            if user_id is not None and isinstance(user_id, str):
                filter_query["user"] = user_id

            # Check if user wants unsummarized data
            if not summarize:
                # Return filtered individual log entries (similar to UI endpoint)
                data = await _find_spend_logs(
                    prisma_client,
                    where=filter_query,
                    order={"startTime": "desc"},
                    take=SPEND_LOGS_PAGINATION_COUNT_CAP,
                    http_response=fastapi_response,
                )
                return data

            # Legacy behavior: return summarized data (when summarize=true)
            summary_sql_and_params: Final = _spend_logs_daily_summary_sql(
                start_date_iso=start_date_iso,
                last_instant_of_end_date_iso=last_instant_of_end_date_iso,
                api_key=summary_api_key,
                request_id=request_id,
                user_id=user_id,
                organization_ids=organization_ids,
            )
            sql_query, params = summary_sql_and_params
            rows: Final = await _query_raw(prisma_client, sql_query, *params)
            summary_items: Final = tuple(
                _daily_summary_item(date.fromisoformat(_iso_text(day)), tuple(day_rows))
                for day, day_rows in groupby(rows, key=lambda row: row["day"])
            )
            final_date: Final = date.fromisoformat(_iso_text(rows[-1]["day"])) if len(rows) > 0 else None
            end_date_date: Final = end_date_obj.date()
            padding: Final[tuple[Mapping[str, object], ...]] = (
                ()
                if final_date is None
                else tuple(
                    {
                        "startTime": final_date + timedelta(days=offset),
                        "spend": 0,
                        "users": {},
                        "models": {},
                    }
                    for offset in range(1, (end_date_date - final_date).days + 1)
                )
            )
            return [*summary_items, *padding]

        else:
            scoped_filter: Final[dict[str, object]] = {**organization_filter}
            if api_key is not None and isinstance(api_key, str):
                if api_key.startswith("sk-"):
                    hashed_token = prisma_client.hash_token(token=api_key)
                else:
                    hashed_token = api_key
                scoped_filter["api_key"] = hashed_token
            if request_id is not None and isinstance(request_id, str):
                scoped_filter["OR"] = _request_id_or_call_id_clause(request_id)
            if user_id is not None and isinstance(user_id, str):
                scoped_filter["user"] = user_id

            data = await _find_spend_logs(
                prisma_client,
                where=scoped_filter,
                order={"startTime": "desc"},
                take=SPEND_LOGS_PAGINATION_COUNT_CAP,
                http_response=fastapi_response,
            )
            return data

        return None

    except Exception as e:
        if isinstance(e, HTTPException):
            raise ProxyException(
                message=getattr(e, "detail", f"/spend/logs Error({e})"),
                type="internal_error",
                param=openai_error_param(e),
                code=getattr(e, "status_code", status.HTTP_500_INTERNAL_SERVER_ERROR),
            )
        elif isinstance(e, ProxyException):
            raise e
        raise ProxyException(
            message="/spend/logs Error" + str(e),
            type="internal_error",
            param=openai_error_param(e),
            code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )


def _entity_id(row: Mapping[str, object]) -> str:
    entity_id: Final = row["id"]
    if isinstance(entity_id, str):
        return entity_id
    raise TypeError(f"expected a text id, got {type(entity_id).__name__}")


_RESET_COUNTER_PAGE_SIZE: Final = 1000
_ResetCounterEntity: TypeAlias = Literal["key", "team"]
_RESET_COUNTER_PAGE_QUERIES: Final[Mapping[_ResetCounterEntity, str]] = MappingProxyType(
    {
        "key": 'SELECT token AS id FROM "LiteLLM_VerificationToken" WHERE token > $1 ORDER BY token LIMIT $2',
        "team": 'SELECT team_id AS id FROM "LiteLLM_TeamTable" WHERE team_id > $1 ORDER BY team_id LIMIT $2',
    }
)
_RESET_COUNTERS: Final[Mapping[_ResetCounterEntity, Callable[[str], str]]] = MappingProxyType(
    {"key": key_counter, "team": team_counter}
)


async def _zero_spend_counter(counter: str) -> None:
    from litellm.proxy.proxy_server import spend_counter_store

    try:
        await spend_counter_store.set(counter, 0.0, ttl=60)
    except Exception as e:  # noqa: BLE001  # one counter Redis refused must not keep the rest of the page exhausted
        verbose_proxy_logger.warning("spend counter %s kept its spend after a global reset: %s", counter, e)


async def _reset_spend_counter_page(
    prisma_client: PrismaClient, entity: _ResetCounterEntity, after_id: str
) -> str | None:
    """Drops each stale floor on every worker before zeroing its counter, so no worker can raise the
    counter back to the spend it cached before the reset. The counter is set to zero, not deleted,
    so a reseed that read the row before the reset committed loses its SET NX."""
    from litellm.proxy.proxy_server import spend_counter_cache, spend_counter_store

    rows: Final = await _query_raw(
        prisma_client, _RESET_COUNTER_PAGE_QUERIES[entity], after_id, _RESET_COUNTER_PAGE_SIZE
    )
    entity_ids: Final = tuple(_entity_id(row) for row in rows)
    counters: Final = tuple(_RESET_COUNTERS[entity](entity_id) for entity_id in entity_ids)
    floors: Final = tuple(f"spend_db_floor:{counter}" for counter in counters)
    for floor in floors:
        spend_counter_cache.in_memory_cache.delete_cache(floor)
    await broadcast_evictions(floors)
    _ = await asyncio.gather(*(_zero_spend_counter(counter) for counter in counters))
    await drop_committed_spend(spend_counter_store, counters)
    await broadcast_evictions(counters)
    return entity_ids[-1] if len(rows) == _RESET_COUNTER_PAGE_SIZE else None


async def _reset_spend_counter_pages(prisma_client: PrismaClient, entity: _ResetCounterEntity) -> None:
    after_id: str | None = ""  # rebind-ok: the keyset cursor moves one page at a time
    while after_id is not None:
        after_id = await _reset_spend_counter_page(prisma_client, entity, after_id)


@with_service_target(SPEND_COUNTERS_TARGET)
async def _reset_all_key_and_team_spend_counters(prisma_client: PrismaClient) -> None:
    try:
        await _reset_spend_counter_pages(prisma_client, "key")
        await _reset_spend_counter_pages(prisma_client, "team")
    except Exception as e:  # noqa: BLE001  # the reset already committed; a kept counter enforces the old spend until its TTL
        verbose_proxy_logger.warning("spend counter reset after a global reset failed: %s", e)


@router.post(
    "/global/spend/reset",
    tags=["Budget & Spend Tracking"],
    dependencies=[Depends(user_api_key_auth)],
)
async def global_spend_reset():
    """
    ADMIN ONLY / MASTER KEY Only Endpoint

    Globally reset spend for All API Keys and Teams, maintain LiteLLM_SpendLogs

    1. LiteLLM_SpendLogs will maintain the logs on spend, no data gets deleted from there
    2. LiteLLM_VerificationTokens spend will be set = 0
    3. LiteLLM_TeamTable spend will be set = 0

    """
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise ProxyException(
            message="Prisma Client is not initialized",
            type="internal_error",
            param=None,
            code=status.HTTP_401_UNAUTHORIZED,
        )

    async with prisma_client.tx() as transaction:
        _ = await transaction.query_raw(_LOCK_ALL_TEAMS_SQL)
        _ = await transaction.litellm_teamtable.update_many(data={"spend": 0.0}, where={})
        _ = await transaction.query_raw(_LOCK_ALL_KEYS_SQL)
        _ = await transaction.litellm_verificationtoken.update_many(data={"spend": 0.0}, where={})
    await _reset_all_key_and_team_spend_counters(prisma_client)

    return {
        "message": "Spend for all API Keys and Teams reset successfully",
        "status": "success",
    }


@router.post(
    "/global/spend/refresh",
    tags=["Budget & Spend Tracking"],
    dependencies=[Depends(user_api_key_auth)],
    include_in_schema=False,
)
async def global_spend_refresh():
    """
    ADMIN ONLY / MASTER KEY Only Endpoint

    Globally refresh spend MonthlyGlobalSpend view
    """
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise ProxyException(
            message="Prisma Client is not initialized",
            type="internal_error",
            param=None,
            code=status.HTTP_401_UNAUTHORIZED,
        )

    ## RESET GLOBAL SPEND VIEW ###
    async def is_materialized_global_spend_view() -> bool:
        """
        Return True if materialized view exists

        Else False
        """
        sql_query: Final = """
        SELECT relname, relkind
        FROM pg_class
        WHERE relname = 'MonthlyGlobalSpend';            
        """
        try:
            resp: Final = await _query_raw(prisma_client, sql_query)

            return resp[0]["relkind"] == "m"
        except Exception:
            return False

    view_exists: Final = await is_materialized_global_spend_view()

    if view_exists:
        # refresh materialized view
        sql_query: Final = """
        REFRESH MATERIALIZED VIEW "MonthlyGlobalSpend";    
        """
        try:
            from litellm.proxy._types import CommonProxyErrors
            from litellm.proxy.proxy_server import proxy_logging_obj
            from litellm.proxy.utils import PrismaClient

            db_url: Final = os.getenv("DATABASE_URL")
            if db_url is None:
                raise Exception(CommonProxyErrors.db_not_connected_error.value)
            new_client: Final = PrismaClient(
                database_url=db_url,
                proxy_logging_obj=proxy_logging_obj,
                http_client={
                    "timeout": 6000,
                },
            )
            await new_client.db.connect()
            await new_client.db.execute_raw(sql_query)
            verbose_proxy_logger.info("MonthlyGlobalSpend view refreshed")
            return {
                "message": "MonthlyGlobalSpend view refreshed",
                "status": "success",
            }

        except Exception as e:
            verbose_proxy_logger.exception("Failed to refresh materialized view - %s", e)
            return {
                "message": "Failed to refresh materialized view",
                "status": "failure",
            }


async def global_spend_for_internal_user(
    api_key: str | None = None,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise ProxyException(
            message="Prisma Client is not initialized",
            type="internal_error",
            param=None,
            code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )
    try:
        user_id: Final = user_api_key_dict.user_id
        if user_id is None:
            raise ValueError("/global/spend/logs Error: User ID is None")
        if api_key is not None:
            sql_query = """
                SELECT * FROM "MonthlyGlobalSpendPerUserPerKey"
                WHERE "api_key" = $1 AND "user" = $2
                ORDER BY "date";
                """

            response: Sequence[Mapping[str, object]] = await _query_raw(prisma_client, sql_query, api_key, user_id)

            return response

        sql_query = """SELECT * FROM "MonthlyGlobalSpendPerUserPerKey"  WHERE "user" = $1 ORDER BY "date";"""

        response = await _query_raw(prisma_client, sql_query, user_id)

        return response
    except Exception as e:
        verbose_proxy_logger.error("/global/spend/logs Error: %s", e)
        raise e


@router.get(
    "/global/spend/logs",
    tags=["Budget & Spend Tracking"],
    dependencies=[Depends(user_api_key_auth)],
    include_in_schema=False,
)
async def global_spend_logs(
    api_key: str | None = fastapi.Query(
        default=None,
        description="API Key to get global spend (spend per day for last 30d). Admin-only endpoint",
    ),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    [BETA] This is a beta endpoint. It will change.

    Use this to get global spend (spend per day for last 30d). Admin-only endpoint

    More efficient implementation of /spend/logs, by creating a view over the spend logs table.
    """
    import traceback

    from litellm.integrations.prometheus_helpers.prometheus_api import (
        get_daily_spend_from_prometheus,
        is_prometheus_connected,
    )
    from litellm.proxy.proxy_server import prisma_client

    try:
        if prisma_client is None:
            raise ProxyException(
                message="Prisma Client is not initialized",
                type="internal_error",
                param=None,
                code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )

        response: Sequence[Mapping[str, object]]
        if (
            user_api_key_dict.user_role == LitellmUserRoles.INTERNAL_USER
            or user_api_key_dict.user_role == LitellmUserRoles.INTERNAL_USER_VIEW_ONLY
        ):
            response = await global_spend_for_internal_user(api_key=api_key, user_api_key_dict=user_api_key_dict)

            return response

        prometheus_api_enabled: Final = is_prometheus_connected()

        if prometheus_api_enabled:
            response = await get_daily_spend_from_prometheus(api_key=api_key)
            return response
        else:
            if api_key is None:
                sql_query = """SELECT * FROM "MonthlyGlobalSpend" ORDER BY "date";"""

                response = await _query_raw(prisma_client, sql_query)

                return response
            else:
                sql_query = """
                    SELECT * FROM "MonthlyGlobalSpendPerKey"
                    WHERE "api_key" = $1
                    ORDER BY "date";
                    """

                response = await _query_raw(prisma_client, sql_query, api_key)

                return response

    except Exception as e:
        error_trace: Final = traceback.format_exc()
        error_str: Final = str(e) + "\n" + error_trace
        verbose_proxy_logger.error("/global/spend/logs Error: %s", error_str)
        if isinstance(e, HTTPException):
            raise ProxyException(
                message=getattr(e, "detail", f"/global/spend/logs Error({error_str})"),
                type="internal_error",
                param=openai_error_param(e),
                code=getattr(e, "status_code", status.HTTP_500_INTERNAL_SERVER_ERROR),
            )
        elif isinstance(e, ProxyException):
            raise e
        raise ProxyException(
            message="/global/spend/logs Error" + error_str,
            type="internal_error",
            param=openai_error_param(e),
            code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )


@router.get(
    "/global/spend",
    tags=["Budget & Spend Tracking"],
    dependencies=[Depends(user_api_key_auth)],
    include_in_schema=False,
)
async def global_spend():
    """
    [BETA] This is a beta endpoint. It will change.

    View total spend across all proxy keys
    """
    import traceback

    from litellm.proxy.proxy_server import prisma_client

    try:
        total_spend = 0.0

        if prisma_client is None:
            raise HTTPException(status_code=500, detail={"error": "No db connected"})
        sql_query: Final = """SELECT SUM(spend) as total_spend FROM "MonthlyGlobalSpend";"""
        response: Final = await _query_raw_or_none(prisma_client, sql_query)
        if response is not None:
            if isinstance(response, list) and len(response) > 0:
                total_spend = response[0].get("total_spend", 0.0)

        return {"spend": total_spend, "max_budget": litellm.max_budget}
    except Exception as e:
        error_trace: Final = traceback.format_exc()
        error_str: Final = str(e) + "\n" + error_trace
        if isinstance(e, HTTPException):
            raise ProxyException(
                message=getattr(e, "detail", f"/global/spend Error({error_str})"),
                type="internal_error",
                param=openai_error_param(e),
                code=getattr(e, "status_code", status.HTTP_500_INTERNAL_SERVER_ERROR),
            )
        elif isinstance(e, ProxyException):
            raise e
        raise ProxyException(
            message="/global/spend Error" + error_str,
            type="internal_error",
            param=openai_error_param(e),
            code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )


async def global_spend_key_internal_user(user_api_key_dict: UserAPIKeyAuth, limit: int = 10):
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=500, detail={"error": "No db connected"})

    user_id: Final = user_api_key_dict.user_id
    if user_id is None:
        raise HTTPException(status_code=500, detail={"error": "No user_id found"})

    sql_query: Final = """
            WITH top_api_keys AS (
            SELECT 
                api_key,
                SUM(spend) as total_spend
            FROM 
                "LiteLLM_SpendLogs"
            WHERE 
                "user" = $1
            GROUP BY 
                api_key
            ORDER BY 
                total_spend DESC
            LIMIT $2  -- Adjust this number to get more or fewer top keys
        )
        SELECT 
            t.api_key,
            t.total_spend,
            v.key_alias,
            v.key_name
        FROM 
            top_api_keys t
        LEFT JOIN 
            "LiteLLM_VerificationToken" v ON t.api_key = v.token
        ORDER BY 
            t.total_spend DESC;
    
    """

    response: Final[Sequence[Mapping[str, object]]] = await _query_raw(prisma_client, sql_query, user_id, limit)

    return response


@router.get(
    "/global/spend/keys",
    tags=["Budget & Spend Tracking"],
    dependencies=[Depends(user_api_key_auth)],
    include_in_schema=False,
)
async def global_spend_keys(
    limit: int | None = fastapi.Query(
        default=None,
        description="Number of keys to get. Will return Top 'n' keys.",
    ),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    [BETA] This is a beta endpoint. It will change.

    Use this to get the top 'n' keys with the highest spend, ordered by spend.
    """
    from litellm.proxy.proxy_server import prisma_client

    if limit is not None and not 0 < limit <= _MAX_SQL_LIMIT:
        bound: Final = "greater than 0" if limit < 1 else f"at most {_MAX_SQL_LIMIT}"
        raise HTTPException(
            status_code=422,
            detail={"error": f"Invalid limit: {limit}, error: Limit must be {bound}"},
        )

    response: Sequence[Mapping[str, object]]
    if (
        user_api_key_dict.user_role == LitellmUserRoles.INTERNAL_USER
        or user_api_key_dict.user_role == LitellmUserRoles.INTERNAL_USER_VIEW_ONLY
    ):
        response = await global_spend_key_internal_user(
            user_api_key_dict=user_api_key_dict, limit=10 if limit is None else limit
        )

        return response
    if prisma_client is None:
        raise HTTPException(status_code=500, detail={"error": "No db connected"})
    sql_query = """SELECT * FROM "Last30dKeysBySpend";"""

    if limit is None:
        response = await _query_raw(prisma_client, sql_query)
        return response
    sql_query = """SELECT * FROM "Last30dKeysBySpend" LIMIT $1 ;"""
    response = await _query_raw(prisma_client, sql_query, limit)

    return response


@router.get(
    "/global/spend/teams",
    tags=["Budget & Spend Tracking"],
    dependencies=[Depends(user_api_key_auth)],
    include_in_schema=False,
)
async def global_spend_per_team():
    """
    [BETA] This is a beta endpoint. It will change.

    Use this to get daily spend, grouped by `team_id` and `date`
    """
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=500, detail={"error": "No db connected"})
    sql_query: Final = """
        SELECT
            t.team_alias as team_alias,
            DATE(s."startTime") AS spend_date,
            SUM(s.spend) AS total_spend
        FROM
            "LiteLLM_SpendLogs" s
        LEFT JOIN
            "LiteLLM_TeamTable" t ON s.team_id = t.team_id
        WHERE
            s."startTime" >= CURRENT_DATE - INTERVAL '30 days'
        GROUP BY
            t.team_alias,
            DATE(s."startTime")
        ORDER BY
            spend_date;
        """
    response: Final = await _query_raw(prisma_client, sql_query)

    # transform the response for the Admin UI
    spend_by_date: Final = {}
    team_aliases: Final = set()
    total_spend_per_team = {}
    for row in response:
        row_date = row["spend_date"]
        if row_date is None:
            continue
        team_alias = row["team_alias"]
        if team_alias is None:
            team_alias = "Unassigned"
        team_aliases.add(team_alias)
        if row_date in spend_by_date:
            # get the team_id for this entry
            # get the spend for this entry
            spend = _rounded_spend(row["total_spend"])
            current_date_entries = spend_by_date[row_date]
            current_date_entries[team_alias] = spend
        else:
            spend = _rounded_spend(row["total_spend"])
            spend_by_date[row_date] = {team_alias: spend}

        if team_alias in total_spend_per_team:
            total_spend_per_team[team_alias] += spend
        else:
            total_spend_per_team[team_alias] = spend

    total_spend_per_team_ui: Final = []
    # order the elements in total_spend_per_team by spend
    total_spend_per_team = dict(sorted(total_spend_per_team.items(), key=lambda item: item[1], reverse=True))
    for team_id in total_spend_per_team:
        # only add first 10 elements to total_spend_per_team_ui
        if len(total_spend_per_team_ui) >= 10:
            break
        if team_id is None:
            team_id = "Unassigned"
        total_spend_per_team_ui.append({"team_id": team_id, "total_spend": total_spend_per_team[team_id]})

    # sort spend_by_date by it's key (which is a date)

    response_data: Final = []
    for key in spend_by_date:
        value = spend_by_date[key]
        response_data.append({"date": key, **value})

    return {
        "daily_spend": response_data,
        "teams": list(team_aliases),
        "total_spend_per_team": total_spend_per_team_ui,
    }


@router.get(
    "/global/all_end_users",
    tags=["Budget & Spend Tracking"],
    dependencies=[Depends(user_api_key_auth)],
    include_in_schema=False,
)
async def global_view_all_end_users():
    """
    [BETA] This is a beta endpoint. It will change.

    Use this to just get all the unique `end_users`
    """
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=500, detail={"error": "No db connected"})

    sql_query: Final = """
    SELECT DISTINCT end_user FROM "LiteLLM_SpendLogs"
    """

    db_response: Final = await _query_raw_or_none(prisma_client, sql_query)
    if db_response is None:
        return []

    _end_users: Final = []
    for row in db_response:
        _end_users.append(row["end_user"])

    return {"end_users": _end_users}


@router.post(
    "/global/spend/end_users",
    tags=["Budget & Spend Tracking"],
    dependencies=[Depends(user_api_key_auth)],
    include_in_schema=False,
)
async def global_spend_end_users(data: GlobalEndUsersSpend | None = None):
    """
    [BETA] This is a beta endpoint. It will change.

    Use this to get the top 'n' keys with the highest spend, ordered by spend.
    """
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=500, detail={"error": "No db connected"})

    """
    Gets the top 100 end-users for a given api key
    """
    startTime = None
    endTime = None
    selected_api_key = None
    if data is not None:
        startTime = data.startTime
        endTime = data.endTime
        selected_api_key = data.api_key

    startTime = startTime or datetime.now() - timedelta(days=30)
    endTime = endTime or datetime.now()

    sql_query: Final = """
SELECT end_user, COUNT(*) AS total_count, SUM(spend) AS total_spend
FROM "LiteLLM_SpendLogs"
WHERE "startTime" >= ($1::timestamptz AT TIME ZONE 'UTC')
  AND "startTime" <  ($2::timestamptz AT TIME ZONE 'UTC')
  AND (
    CASE
      WHEN $3::TEXT IS NULL THEN TRUE
      ELSE api_key = $3
    END
  )
GROUP BY end_user
ORDER BY total_spend DESC
LIMIT 100
    """
    response: Final[Sequence[Mapping[str, object]]] = await _query_raw(
        prisma_client, sql_query, startTime, endTime, selected_api_key
    )

    return response


async def global_spend_models_internal_user(user_api_key_dict: UserAPIKeyAuth, limit: int = 10):
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=500, detail={"error": "No db connected"})

    user_id: Final = user_api_key_dict.user_id
    if user_id is None:
        raise HTTPException(status_code=500, detail={"error": "No user_id found"})

    sql_query: Final = """
        SELECT 
            model,
            SUM(spend) as total_spend,
            SUM(total_tokens) as total_tokens
        FROM 
            "LiteLLM_SpendLogs"
        WHERE 
            "user" = $1
        GROUP BY 
            model
        ORDER BY 
            total_spend DESC
        LIMIT $2;
    """

    response: Final[Sequence[Mapping[str, object]]] = await _query_raw(prisma_client, sql_query, user_id, limit)

    return response


@router.get(
    "/global/spend/models",
    tags=["Budget & Spend Tracking"],
    dependencies=[Depends(user_api_key_auth)],
    include_in_schema=False,
)
async def global_spend_models(
    limit: int = fastapi.Query(
        default=10,
        description="Number of models to get. Will return Top 'n' models.",
    ),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    [BETA] This is a beta endpoint. It will change.

    Use this to get the top 'n' models with the highest spend, ordered by spend.
    """
    from litellm.proxy.proxy_server import prisma_client

    if (
        user_api_key_dict.user_role == LitellmUserRoles.INTERNAL_USER
        or user_api_key_dict.user_role == LitellmUserRoles.INTERNAL_USER_VIEW_ONLY
    ):
        response = await global_spend_models_internal_user(user_api_key_dict=user_api_key_dict, limit=limit)
        return response

    if prisma_client is None:
        raise HTTPException(status_code=500, detail={"error": "No db connected"})

    sql_query: Final = """SELECT * FROM "Last30dModelsBySpend" LIMIT $1 ;"""

    response: Sequence[Mapping[str, object]] = await _query_raw(prisma_client, sql_query, int(limit))

    return response


@router.get(
    "/provider/budgets",
    dependencies=[Depends(user_api_key_auth)],
    response_model=ProviderBudgetResponse,
)
async def provider_budgets() -> ProviderBudgetResponse:
    """
    Provider Budget Routing - Get Budget, Spend Details https://docs.litellm.ai/docs/proxy/provider_budget_routing

    Use this endpoint to check current budget, spend and budget reset time for a provider

    Example Request

    ```bash
    curl -X GET http://localhost:4000/provider/budgets \
    -H "Content-Type: application/json" \
    -H "Authorization: Bearer $LITELLM_MASTER_KEY"
    ```

    Example Response

    ```json
    {
        "providers": {
            "openai": {
                "budget_limit": 1e-12,
                "time_period": "1d",
                "spend": 0.0,
                "budget_reset_at": null
            },
            "azure": {
                "budget_limit": 100.0,
                "time_period": "1d",
                "spend": 0.0,
                "budget_reset_at": null
            },
            "anthropic": {
                "budget_limit": 100.0,
                "time_period": "10d",
                "spend": 0.0,
                "budget_reset_at": null
            },
            "vertex_ai": {
                "budget_limit": 100.0,
                "time_period": "12d",
                "spend": 0.0,
                "budget_reset_at": null
            }
        }
    }
    ```

    """
    from litellm.proxy.proxy_server import llm_router

    try:
        if llm_router is None:
            raise HTTPException(status_code=500, detail={"error": "No llm_router found"})

        provider_budget_config: Final = llm_router.settings().provider_budget_config
        if provider_budget_config is None:
            raise ValueError(
                "No provider budget config found. Please set a provider budget config in the router settings. https://docs.litellm.ai/docs/proxy/provider_budget_routing"
            )

        router_budget_logger: Final = llm_router.registry().plugins("budget_limiter")
        if router_budget_logger is None:
            raise ValueError("No router budget logger found")

        provider_budget_response_dict: Final[dict[str, ProviderBudgetResponseObject]] = {}
        for _provider, _budget_info in provider_budget_config.items():
            _provider_spend = await router_budget_logger._get_current_provider_spend(_provider) or 0.0
            _provider_budget_ttl = await router_budget_logger._get_current_provider_budget_reset_at(_provider)
            provider_budget_response_object = ProviderBudgetResponseObject(
                budget_limit=_budget_info.max_budget,
                time_period=_budget_info.budget_duration,
                spend=_provider_spend,
                budget_reset_at=_provider_budget_ttl,
            )
            provider_budget_response_dict[_provider] = provider_budget_response_object
        return ProviderBudgetResponse(providers=provider_budget_response_dict)
    except Exception as e:
        verbose_proxy_logger.exception("/provider/budgets: Exception occured - %s", e)
        raise handle_exception_on_proxy(e)


async def get_spend_by_tags(
    prisma_client: PrismaClient,
    read_scope: ReadScope,
    start_date: datetime | None = None,
    end_date: datetime | None = None,
):
    scope_clause, scope_params = read_scope_sql(read_scope, 1)
    start_clause: Final = (
        (f"\"startTime\" >= (${len(scope_params) + 1}::timestamptz AT TIME ZONE 'UTC')",) if start_date else ()
    )
    end_clause: Final = (
        (
            f"\"startTime\" < ((${len(scope_params) + len(start_clause) + 1}::timestamptz + INTERVAL '1 day') AT TIME ZONE 'UTC')",
        )
        if end_date
        else ()
    )
    clauses: Final = tuple(clause for clause in (scope_clause, *start_clause, *end_clause) if clause)
    where_sql: Final = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    params: Final = (
        *scope_params,
        *((start_date,) if start_date else ()),
        *((end_date,) if end_date else ()),
    )
    response: Final[Sequence[Mapping[str, object]]] = await _query_raw(
        prisma_client,
        f"""
        SELECT
        jsonb_array_elements_text(request_tags) AS individual_request_tag,
        COUNT(*) AS log_count,
        SUM(spend) AS total_spend
        FROM "LiteLLM_SpendLogs"{where_sql}
        GROUP BY individual_request_tag;
        """,
        *params,
    )

    return response


async def ui_get_spend_by_tags(
    start_date: str,
    end_date: str,
    prisma_client: PrismaClient | None = None,
    tags_str: str | None = None,
) -> Mapping[str, object]:
    """
    Should cover 2 cases:
    1. When user is getting spend for all_tags. "all_tags" in tags_list
    2. When user is getting spend for specific tags.
    """

    # tags_str is a list of strings csv of tags
    # tags_str = tag1,tag2,tag3
    # convert to list if it's not None
    tags_list: Sequence[str] | None = None
    if tags_str is not None and len(tags_str) > 0:
        tags_list = tags_str.split(",")

    if prisma_client is None:
        raise HTTPException(status_code=500, detail={"error": "No db connected"})

    response: Sequence[Mapping[str, object]] | None = None
    if tags_list is None or (isinstance(tags_list, list) and "all-tags" in tags_list):
        # Get spend for all tags
        sql_query = """
        SELECT
            individual_request_tag,
            spend_date,
            log_count,
            total_spend
        FROM "DailyTagSpend"
        WHERE spend_date >= $1::date AND spend_date <= $2::date
        ORDER BY total_spend DESC;
        """
        response = await _query_raw(
            prisma_client,
            sql_query,
            start_date,
            end_date,
        )
    else:
        # filter by tags list
        sql_query = """
        SELECT
            individual_request_tag,
            SUM(log_count) AS log_count,
            SUM(total_spend) AS total_spend
        FROM "DailyTagSpend"
        WHERE spend_date >= $1::date AND spend_date <= $2::date
          AND individual_request_tag = ANY($3::text[])
        GROUP BY individual_request_tag
        ORDER BY total_spend DESC;
        """
        response = await _query_raw(
            prisma_client,
            sql_query,
            start_date,
            end_date,
            tags_list,
        )

    # print("tags - spend")
    # print(response)
    # Bar Chart 1 - Spend per tag - Top 10 tags by spend
    total_spend_per_tag: Final[collections.defaultdict] = collections.defaultdict(float)
    total_requests_per_tag: Final[collections.defaultdict[object, object]] = collections.defaultdict(int)
    for row in response:
        tag_name = row["individual_request_tag"]
        tag_spend = row["total_spend"]

        total_spend_per_tag[tag_name] += tag_spend
        total_requests_per_tag[tag_name] = sum_of(total_requests_per_tag[tag_name], row["log_count"])

    sorted_tags: Final = sorted(total_spend_per_tag.items(), key=lambda x: x[1], reverse=True)
    # convert to ui format
    ui_tags: Final = []
    for tag in sorted_tags:
        current_spend = tag[1]
        if current_spend is not None and isinstance(current_spend, float):
            current_spend = round(current_spend, 4)
        ui_tags.append(
            {
                "name": tag[0],
                "spend": current_spend,
                "log_count": total_requests_per_tag[tag[0]],
            }
        )

    return {"spend_per_tag": ui_tags}


@router.get(
    "/spend/logs/session/ui",
    tags=["Budget & Spend Tracking"],
    dependencies=[Depends(user_api_key_auth)],
    include_in_schema=False,
    responses={
        200: {"model": list[LiteLLM_SpendLogs]},
    },
)
async def ui_view_session_spend_logs(
    log_team_lookup: LogTeamLookupDependency,
    session_id: str = fastapi.Query(
        description="Get all spend logs for a particular session",
    ),
    page: int = fastapi.Query(
        default=1,
        ge=1,
        description="Page number for pagination",
    ),
    page_size: int = fastapi.Query(
        default=50,
        ge=1,
        le=100,
        description="Number of items per page",
    ),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Get paginated spend logs for a particular session.

    Returns:
        {
            "data": List[LiteLLM_SpendLogs],
            "total": int,
            "page": int,
            "page_size": int,
            "total_pages": int,
        }
    """
    from litellm.proxy.proxy_server import prisma_client

    try:
        if prisma_client is None:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Database not connected",
            )

        read_scope: Final = (
            AllRows()
            if is_admin_view_safe(user_api_key_dict=user_api_key_dict)
            else await _spend_log_read_scope(user_api_key_dict, log_team_lookup)
            if _can_user_view_spend_log(user_api_key_dict=user_api_key_dict)
            else OwnedRows(user_api_key_dict.user_id)
        )
        scope_clause, scope_params = read_scope_sql(read_scope, 4)
        scope_sql: Final = f" AND {scope_clause}" if scope_clause else ""
        where_conditions: Final = {"session_id": session_id, **_read_scope_where(read_scope)}

        # Calculate pagination offsets
        skip: Final = (page - 1) * page_size

        # Get total count for pagination metadata
        total_records: Final = await _count_spend_logs(prisma_client, where_conditions)

        # Query with raw SQL to exclude heavy columns (messages, response, proxy_server_request)
        sql_query: Final = f"""
            SELECT
                request_id, call_type, api_key, spend, total_tokens,
                prompt_tokens, completion_tokens, "startTime", "endTime",
                "completionStartTime", model, model_id, model_group,
                custom_llm_provider, api_base, "user", metadata,
                cache_hit, cache_key, request_tags, team_id,
                organization_id, end_user, requester_ip_address,
                session_id, status, mcp_namespaced_tool_name, agent_id
            FROM "LiteLLM_SpendLogs"
            WHERE session_id = $1{scope_sql}
            ORDER BY "startTime" DESC
            LIMIT $2 OFFSET $3
        """
        result: Final[Sequence[Mapping[str, object]]] = await _query_raw(
            prisma_client, sql_query, session_id, page_size, skip, *scope_params
        )
        _hydrate_spend_log_metadata(result)

        total_pages: Final = (total_records + page_size - 1) // page_size

        return {
            "data": result,
            "total": total_records,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
        }
    except Exception as e:
        if isinstance(e, HTTPException):
            raise e
        else:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(e),
            )


async def _build_ui_spend_logs_response(
    prisma_client: "PrismaClient",
    data: list,
    total_records: int,
    page: int,
    page_size: int,
    total_pages: int,
    enrich_session_counts: bool = True,
    total_is_capped: bool = False,
    organization_ids: tuple[str, ...] | None = None,
) -> dict[str, object]:
    """
    Build the paginated response for the UI spend-logs endpoint.

    When ``enrich_session_counts`` is ``True`` (the default for the v1/UI
    endpoint), each row is enriched with ``session_total_count`` plus spend,
    token and call-type aggregates so the frontend knows which sessions are
    expandable (multi-call sessions).  One ``GROUP BY (session_id, api_key)``
    query serves every referenced session, keyed per api key so two callers
    reusing a session id never see each other's totals.  Rows without a
    ``session_id`` default to ``1``.

    When ``enrich_session_counts`` is ``False`` (v2 endpoint), rows are
    serialised without the extra query.

    Args:
        prisma_client: The connected Prisma client instance.
        data: A list of Prisma model instances (must support ``.model_dump()``
              and have a ``session_id`` attribute).
        total_records: Total number of matching records (for pagination).
        page: Current page number.
        page_size: Number of items per page.
        total_pages: Total number of pages.
        enrich_session_counts: Whether to add ``session_total_count`` to each
            row.  Defaults to ``True``.
        total_is_capped: Whether ``total_records`` was clamped to the
            pagination count cap (there are more matching rows than the cap).
        organization_ids: Stored organizations to include in session aggregates,
            or ``None`` to retain the existing ownership scope.

    Returns:
        A dict with ``data`` (enriched rows), ``total``, ``page``,
        ``page_size``, ``total_pages``, and ``total_is_capped``.
    """
    if enrich_session_counts:
        session_ids: Final[Sequence[str | None]] = list(
            {
                (row.get("session_id") if isinstance(row, dict) else getattr(row, "session_id", None))
                for row in data
                if (row.get("session_id") if isinstance(row, dict) else getattr(row, "session_id", None))
            }
        )

    session_spend_map: _SessionSpendMap = {}
    if enrich_session_counts and session_ids:
        from prisma.errors import PrismaError

        try:
            # Collect api_keys already present in the authorized page rows so the
            # aggregate is scoped to the same ownership as the main query — prevents
            # cross-tenant disclosure via a colliding session_id.
            authorized_api_keys: Final[Sequence[str | None]] = list(
                {
                    (row.get("api_key") if isinstance(row, dict) else getattr(row, "api_key", None))
                    for row in data
                    if (row.get("api_key") if isinstance(row, dict) else getattr(row, "api_key", None)) is not None
                }
            )
            rows: Final[Sequence[_SessionSpendRow]] = await _query_spend_logs(
                prisma_client,
                f"""
                SELECT s.*, COALESCE(m.session_models, ARRAY[]::text[]) AS session_models
                FROM (
                    SELECT session_id, api_key,
                           COUNT(*)::int AS session_total_count,
                           COALESCE(SUM(spend), 0)::double precision AS session_total_spend,
                           COALESCE(SUM(
                               COALESCE(
                                   request_duration_ms,
                                   (EXTRACT(EPOCH FROM ("endTime" - "startTime")) * 1000)::INTEGER
                               )
                           ), 0)::bigint AS session_total_duration_ms,
                           COUNT(*) FILTER (
                               WHERE call_type IN {MCP_CALL_TYPES_SQL}
                           )::int AS mcp_tool_call_count,
                           COALESCE(SUM(spend) FILTER (
                               WHERE call_type IN {MCP_CALL_TYPES_SQL}
                           ), 0)::double precision AS mcp_tool_call_spend,
                           COUNT(*) FILTER (WHERE LOWER(cache_hit) = 'true')::int AS session_cache_hit_count,
                           COUNT(*) FILTER (
                               WHERE call_type NOT IN {MCP_CALL_TYPES_SQL} AND call_type != {AGENT_CALL_TYPE_SQL}
                           )::int AS session_llm_count,
                           COUNT(*) FILTER (WHERE call_type = {AGENT_CALL_TYPE_SQL})::int AS session_agent_count,
                           COALESCE(SUM(prompt_tokens), 0)::bigint AS session_total_prompt_tokens,
                           COALESCE(SUM(completion_tokens), 0)::bigint AS session_total_completion_tokens,
                           COALESCE(SUM(total_tokens), 0)::bigint AS session_total_tokens
                    FROM "LiteLLM_SpendLogs"
                    WHERE session_id = ANY($1::text[])
                      AND api_key = ANY($2::text[])
                      {"AND organization_id = ANY($5::text[])" if organization_ids is not None else ""}
                    GROUP BY session_id, api_key
                ) s
                LEFT JOIN LATERAL (
                    SELECT ARRAY_AGG(d.model ORDER BY d.model) AS session_models
                    FROM (
                        SELECT DISTINCT LEFT(model, $3::int) AS model
                        FROM "LiteLLM_SpendLogs"
                        WHERE session_id = s.session_id
                          AND api_key = s.api_key
                          {"AND organization_id = ANY($5::text[])" if organization_ids is not None else ""}
                          AND model IS NOT NULL AND model <> ''
                        ORDER BY 1
                        LIMIT $4::int
                    ) d
                ) m ON TRUE
                """,
                session_ids,
                authorized_api_keys,
                _SESSION_MODEL_NAME_MAX_LEN,
                _SESSION_MODELS_LIMIT + 1,
                *((organization_ids,) if organization_ids is not None else ()),
            )
            session_spend_map = {
                (row["session_id"], row["api_key"]): _SessionSpendStats(
                    session_total_count=int(row.get("session_total_count") or 0),
                    session_total_spend=float(row.get("session_total_spend") or 0.0),
                    session_total_duration_ms=int(row.get("session_total_duration_ms") or 0),
                    mcp_tool_call_count=int(row.get("mcp_tool_call_count") or 0),
                    mcp_tool_call_spend=float(row.get("mcp_tool_call_spend") or 0.0),
                    session_cache_hit_count=int(row.get("session_cache_hit_count") or 0),
                    session_llm_count=int(row.get("session_llm_count") or 0),
                    session_agent_count=int(row.get("session_agent_count") or 0),
                    session_total_prompt_tokens=int(row.get("session_total_prompt_tokens") or 0),
                    session_total_completion_tokens=int(row.get("session_total_completion_tokens") or 0),
                    session_total_tokens=int(row.get("session_total_tokens") or 0),
                    session_models=models[:_SESSION_MODELS_LIMIT],
                    session_models_truncated=len(models) > _SESSION_MODELS_LIMIT,
                )
                for row in rows
                if row.get("session_id") and row.get("api_key") is not None
                for models in (TypeAdapter(list[str]).validate_python(row.get("session_models") or ()),)
            }
        except (PrismaError, HTTPException):
            verbose_proxy_logger.debug(
                "Failed to enrich session spend aggregates for spend logs UI",
                exc_info=True,
            )

    if enrich_session_counts:
        enriched: Final[list[dict[str, object]]] = []
        for row in data:
            row_dict = dict(row) if isinstance(row, dict) else row.model_dump()
            sid = row_dict.get("session_id")
            row_api_key = row_dict.get("api_key")
            session_stats = session_spend_map.get((sid, row_api_key)) if sid and row_api_key is not None else None
            row_dict["session_total_count"] = session_stats.session_total_count if session_stats else 1
            if session_stats:
                row_dict["session_total_spend"] = session_stats.session_total_spend
                row_dict["session_total_duration_ms"] = session_stats.session_total_duration_ms
                if session_stats.mcp_tool_call_count:
                    row_dict["mcp_tool_call_count"] = session_stats.mcp_tool_call_count
                    row_dict["mcp_tool_call_spend"] = session_stats.mcp_tool_call_spend
                row_dict["session_cache_hit_count"] = session_stats.session_cache_hit_count
                row_dict["session_llm_count"] = session_stats.session_llm_count
                row_dict["session_agent_count"] = session_stats.session_agent_count
                row_dict["session_total_prompt_tokens"] = session_stats.session_total_prompt_tokens
                row_dict["session_total_completion_tokens"] = session_stats.session_total_completion_tokens
                row_dict["session_total_tokens"] = session_stats.session_total_tokens
                row_dict["session_models"] = session_stats.session_models
                row_dict["session_models_truncated"] = session_stats.session_models_truncated
            enriched.append(row_dict)
        response_data: list = enriched
    else:
        # v2 path: return raw Prisma model instances so FastAPI applies its
        # own Pydantic-aware serialisation (preserves alias handling, custom
        # serializers, etc.).
        response_data = data

    return {
        "data": response_data,
        "total": total_records,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
        "total_is_capped": total_is_capped,
    }


def _build_status_filter_condition(status_filter: str | None) -> Mapping[str, object]:
    """
    Helper function to build the status filter condition for database queries.

    Args:
        status_filter (Optional[str]): The status to filter by. Can be "success" or "failure".

    Returns:
        Mapping[str, object]: A mapping containing the status filter condition.
    """
    if status_filter is None:
        return {}

    if status_filter == "success":
        return {"OR": [{"status": {"equals": "success"}}, {"status": None}]}
    else:
        return {"status": {"equals": status_filter}}


def _span_type_sql_condition(span_type: str | None) -> str | None:
    if span_type is None:
        return None
    return _SPAN_TYPE_SQL_CONDITIONS.get(span_type)


def is_admin_view_safe(user_api_key_dict: UserAPIKeyAuth) -> bool:
    """
    Safely determine if the current user has admin view permissions.
    Defaults to False on any exception.
    """
    try:
        user_role: Final = getattr(user_api_key_dict, "user_role", None)
        if user_role is None:
            return False
        return user_role in (
            LitellmUserRoles.PROXY_ADMIN,
            LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
        )
    except Exception:
        return False


_is_admin_view_safe: Final = is_admin_view_safe


async def _can_team_member_view_log(
    prisma_client: PrismaClient,
    user_api_key_dict: UserAPIKeyAuth,
    team_id: str | None,
) -> bool:
    """
    Check if the requesting user can view spend logs for the given team.
    Returns True if the team exists and the user is either a team admin or
    a team member with the ``/spend/logs`` permission.
    """
    if team_id is None:
        return False
    team_row: Final = await _find_team_row(prisma_client, team_id)
    if team_row is None:
        return False
    return can_read_team_logs(user_api_key_dict, LiteLLM_TeamTable.model_validate(team_row.model_dump()))


def _can_user_view_spend_log(user_api_key_dict: UserAPIKeyAuth) -> bool:
    """
    Check if the requesting user can view their own spend logs.
    """
    user_role: Final = user_api_key_dict.user_role
    user_id: Final = user_api_key_dict.user_id
    return (
        user_role
        in (
            LitellmUserRoles.INTERNAL_USER,
            LitellmUserRoles.INTERNAL_USER_VIEW_ONLY,
        )
        and user_id is not None
    )


def _reads_spend_logs_as_key(user_api_key_dict: UserAPIKeyAuth, *, route: str) -> bool:
    from litellm.proxy.auth.route_checks import RouteChecks
    from litellm.proxy.auth.user_api_key_auth import is_no_auth_dev_mode
    from litellm.proxy.proxy_server import general_settings_view, master_key

    return not RouteChecks.key_allowed_routes_grant(route=route, valid_token=user_api_key_dict) or not (
        is_admin_view_safe(user_api_key_dict=user_api_key_dict)
        or user_api_key_dict.user_role == LitellmUserRoles.ORG_ADMIN
        or _can_user_view_spend_log(user_api_key_dict=user_api_key_dict)
        or is_no_auth_dev_mode(master_key, general_settings_view())
    )


@dataclass(frozen=True, slots=True)
class _SpendLogFilterDenied:
    pass


def _own_spend_log_api_key(
    user_api_key_dict: UserAPIKeyAuth, *, api_key: str | None, user_id: str | None
) -> str | _SpendLogFilterDenied:
    """The caller's own hashed key, the only spend-log owner a key without an admin or internal-user role may read."""
    own_api_key: Final = user_api_key_dict.token or user_api_key_dict.api_key
    requested_api_key: Final = hash_token_if_needed(api_key) if api_key is not None else None
    if own_api_key is None:
        return _SpendLogFilterDenied()
    own_hash: Final = hash_token_if_needed(own_api_key)
    if requested_api_key is not None and requested_api_key != own_hash:
        return _SpendLogFilterDenied()
    if user_id is not None and user_id != user_api_key_dict.user_id:
        return _SpendLogFilterDenied()
    return own_hash


async def _legacy_spend_log_owner_filters(
    prisma_client: PrismaClient,
    user_api_key_dict: UserAPIKeyAuth,
    *,
    api_key: str | None,
    user_id: str | None,
) -> tuple[str | None, str | None] | _SpendLogFilterDenied:
    if _reads_spend_logs_as_key(user_api_key_dict, route="/spend/logs"):
        own_key_result: Final = _own_spend_log_api_key(user_api_key_dict, api_key=api_key, user_id=user_id)
        match own_key_result:
            case str() as own_api_key:
                return own_api_key, user_id
            case _SpendLogFilterDenied() as denial:
                return denial
            case _:
                assert_never(own_key_result)
    if not _can_user_view_spend_log(user_api_key_dict=user_api_key_dict):
        return api_key, user_id
    filter_denial: Final = await _internal_user_spend_log_filter_denial(
        prisma_client, user_api_key_dict, api_key=api_key, user_id=user_id, readable_team_ids=()
    )
    if filter_denial is not None:
        return filter_denial
    return api_key, user_api_key_dict.user_id


def _spend_log_filter_forbidden(denial: _SpendLogFilterDenied) -> HTTPException:
    match denial:
        case _SpendLogFilterDenied():
            return HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Not authorized to view spend logs for a key or user other than your own",
            )
        case _:
            assert_never(denial)


async def _internal_user_spend_log_filter_denial(
    prisma_client: PrismaClient,
    user_api_key_dict: UserAPIKeyAuth,
    *,
    api_key: str | None,
    user_id: str | None,
    readable_team_ids: tuple[str, ...],
) -> _SpendLogFilterDenied | None:
    from litellm.proxy.proxy_server import user_api_key_cache

    if user_id is not None and user_id != user_api_key_dict.user_id and not readable_team_ids:
        return _SpendLogFilterDenied()
    if api_key is None:
        return None
    try:
        key_owner: Final = await get_key_object(
            hashed_token=hash_token_if_needed(api_key),
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
        )
    except ProxyException:
        return None
    owns_key: Final = key_owner.user_id is not None and key_owner.user_id == user_api_key_dict.user_id
    if not owns_key and key_owner.team_id not in readable_team_ids:
        return _SpendLogFilterDenied()
    return None


async def _user_can_view_spend_log_owner(
    prisma_client: PrismaClient,
    user_api_key_dict: UserAPIKeyAuth,
    owner_user: str | None,
    owner_team_id: str | None,
) -> bool:
    return await can_read_log_owner(
        user_api_key_dict.user_id,
        owner_user,
        owner_team_id,
        partial(_can_team_member_view_log, prisma_client, user_api_key_dict),
    )


def _spend_log_forbidden(request_id: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail={"error": f"Not authorized to view spend log for request_id={request_id}"},
    )


async def _assert_user_can_view_request_id(
    prisma_client: PrismaClient,
    user_api_key_dict: UserAPIKeyAuth,
    request_id: str,
    window: _SpendLogWindow = _UNBOUNDED_SPEND_LOG_WINDOW,
) -> None:
    """
    Verify the requesting non-admin user is allowed to view at least one spend-log
    row identified by ``request_id`` or ``litellm_call_id``. The latter is
    client-settable, so an id lookup can match rows across different tenants; the
    data queries scope a non-admin's results to rows they own directly or via a
    permitted team, so a colliding foreign row can neither be served nor deny the
    caller their own. Raises HTTP 403 when none of the matching rows is theirs to
    view, including when no row exists at all (e.g. it was pruned by retention),
    so a missing row can't be used to read a payload out of cold storage via the
    detail endpoint.
    """
    if not (
        await _user_can_view_spend_log_by_id(prisma_client, user_api_key_dict, "request_id", request_id, window)
        or await _user_can_view_spend_log_by_id(prisma_client, user_api_key_dict, "litellm_call_id", request_id, window)
    ):
        raise _spend_log_forbidden(request_id)


async def _user_can_view_spend_log_by_id(
    prisma_client: PrismaClient,
    user_api_key_dict: UserAPIKeyAuth,
    id_column: _SpendLogIdColumn,
    lookup_id: str,
    window: _SpendLogWindow,
) -> bool:
    for user, team_id in await _find_spend_log_owners(prisma_client, id_column, lookup_id, window):
        if await _user_can_view_spend_log_owner(prisma_client, user_api_key_dict, user, team_id):
            return True
    return False


async def _spend_log_read_scope(user_api_key_dict: UserAPIKeyAuth, log_team_lookup: LogTeamLookup) -> OwnedRows:
    return await resolve_owned_read_scope(
        user_api_key_dict.user_id,
        partial(log_team_lookup, user_api_key_dict),
    )


def read_scope_sql(scope: ReadScope, next_param: int) -> tuple[str, tuple[object, ...]]:
    if isinstance(scope, AllRows):
        return "", ()
    if scope.user_id is not None and scope.team_ids:
        return (
            f'("user" = ${next_param} OR team_id = ANY(${next_param + 1}::text[]))',
            (scope.user_id, scope.team_ids),
        )
    if scope.user_id is not None:
        return f'"user" = ${next_param}', (scope.user_id,)
    if scope.team_ids:
        return f"team_id = ANY(${next_param}::text[])", (scope.team_ids,)
    return "FALSE", ()


def _read_scope_where(scope: ReadScope) -> Mapping[str, object]:
    if isinstance(scope, AllRows):
        return {}
    user_grant: Final = ({"user": scope.user_id},) if scope.user_id is not None else ()
    team_grant: Final = ({"team_id": {"in": list(scope.team_ids)}},) if scope.team_ids else ()
    grants: Final = user_grant + team_grant
    return grants[0] if len(grants) == 1 else {"OR": list(grants)}


def _spend_log_payload_query(
    id_column: _SpendLogIdColumn, lookup_id: str, scope: ReadScope, window: _SpendLogWindow
) -> tuple[str, tuple[object, ...]]:
    """
    Fetch one row whose ``id_column`` is ``lookup_id``. A non-admin viewer only ever
    gets rows they own or rows of a team they may view.
    """
    id_filter, id_params = _spend_log_id_filter(id_column, lookup_id, window)
    scope_clause, scope_params = read_scope_sql(scope, len(id_params) + 1)
    scope_sql: Final = f" AND {scope_clause}" if scope_clause else ""
    return (
        f"""
            SELECT request_id, messages, response, proxy_server_request, metadata, "user", team_id
            FROM "LiteLLM_SpendLogs"
            WHERE {id_filter}{scope_sql}
            LIMIT 1
        """,
        (*id_params, *scope_params),
    )


async def _query_spend_log_payload(
    prisma_client: PrismaClient,
    id_column: _SpendLogIdColumn,
    lookup_id: str,
    scope: ReadScope,
    window: _SpendLogWindow,
) -> Sequence[Mapping[str, object]]:
    sql_query, sql_params = _spend_log_payload_query(id_column, lookup_id, scope, window)
    return await _query_spend_logs_by_id(prisma_client, id_column, sql_query, *sql_params)


async def _fetch_spend_log_payload_rows(
    prisma_client: PrismaClient, lookup_id: str, scope: ReadScope, window: _SpendLogWindow
) -> Sequence[Mapping[str, object]]:
    by_request_id: Final = await _query_spend_log_payload(prisma_client, "request_id", lookup_id, scope, window)
    if by_request_id:
        return by_request_id
    return await _query_spend_log_payload(prisma_client, "litellm_call_id", lookup_id, scope, window)


async def _resolve_spend_log_payload_row(
    prisma_client: PrismaClient,
    user_api_key_dict: UserAPIKeyAuth,
    request_id: str,
    caller_is_admin: bool,
    log_team_lookup: LogTeamLookup,
    window: _SpendLogWindow,
) -> Mapping[str, object] | None:
    """
    Resolve an id lookup to the caller's own spend-log row before any payload
    store is consulted. Cold storage is keyed by the provider ``request_id``, so
    asking it for the raw lookup id could hand back another tenant's payload when
    that id is only the caller's ``litellm_call_id``; the row's stored
    ``request_id`` is the key that names the caller's own request.
    """
    scope: Final = AllRows() if caller_is_admin else await _spend_log_read_scope(user_api_key_dict, log_team_lookup)
    rows: Final = await _fetch_spend_log_payload_rows(prisma_client, request_id, scope, window)
    if not rows:
        return None
    if not caller_is_admin:
        await _assert_user_owns_fetched_spend_rows(
            prisma_client=prisma_client,
            user_api_key_dict=user_api_key_dict,
            rows=rows,
            request_id=request_id,
        )
    return rows[0]


def _stored_request_id(row: Mapping[str, object] | None, lookup_id: str) -> str:
    stored: Final = None if row is None else row.get("request_id")
    return stored if isinstance(stored, str) else lookup_id


def _fetched_row_owner(row: Mapping[str, object]) -> tuple[str | None, str | None]:
    user: Final = row.get("user")
    team_id: Final = row.get("team_id")
    return (
        user if isinstance(user, str) else None,
        team_id if isinstance(team_id, str) else None,
    )


async def _assert_user_owns_fetched_spend_rows(
    prisma_client: PrismaClient,
    user_api_key_dict: UserAPIKeyAuth,
    rows: Sequence[Mapping[str, object]],
    request_id: str,
) -> None:
    """
    Re-verify ownership on the rows an id lookup actually fetched.
    ``_assert_user_can_view_request_id`` and the data query read the table at
    different moments, so a foreign row inserted between them could otherwise be
    returned even though the pre-check passed. Checking the fetched rows
    themselves means no interleaving can return another tenant's row.
    """
    for user, team_id in frozenset(_fetched_row_owner(row) for row in rows):
        if not await _user_can_view_spend_log_owner(prisma_client, user_api_key_dict, user, team_id):
            raise _spend_log_forbidden(request_id)


def _cold_storage_payload_owner(payload: Mapping[str, object]) -> tuple[str | None, str | None]:
    metadata: Final = payload.get("metadata")
    if not isinstance(metadata, Mapping):
        return (None, None)
    owner: Final = cast(Mapping[str, object], metadata)  # cast-ok: cold-storage JSON is untyped
    user: Final = owner.get("user_api_key_user_id")
    team_id: Final = owner.get("user_api_key_team_id")
    return (
        user if isinstance(user, str) else None,
        team_id if isinstance(team_id, str) else None,
    )


async def _assert_user_owns_cold_storage_payload(
    prisma_client: PrismaClient,
    user_api_key_dict: UserAPIKeyAuth,
    payload: Mapping[str, object],
    request_id: str,
) -> None:
    """
    Authorize a cold-storage payload against the owner recorded inside it.
    The custom logger reads the payload straight from cold storage, written
    independently of the spend-log table and able to outlive its row, so a
    request_id lookup could otherwise hand back another tenant's stored payload
    when no row exists for the pre-check to catch. Verifying the payload's own
    owner closes that gap, and a payload that records no owner fails closed.
    """
    owner_user, owner_team_id = _cold_storage_payload_owner(payload)
    if not await _user_can_view_spend_log_owner(prisma_client, user_api_key_dict, owner_user, owner_team_id):
        raise _spend_log_forbidden(request_id)
