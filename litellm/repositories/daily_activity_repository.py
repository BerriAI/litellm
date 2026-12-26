import asyncio
import re
import zlib
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from itertools import chain, groupby
from types import MappingProxyType
from typing import Final, Generic, Protocol, TypeVar

from pydantic import BaseModel, ConfigDict, StrictStr, TypeAdapter, ValidationError
from typing_extensions import assert_never

from litellm import constants
from litellm._logging import verbose_proxy_logger
from litellm.constants import UNKNOWN_MODEL_SPEND_LOG_MODEL
from litellm.litellm_core_utils.sensitive_data_masker import SensitiveDataMasker, redact_credentials_in_payload
from litellm.repositories.chunked_in import find_many_in
from litellm.repositories.daily_activity_sql import (
    EXPORT_METADATA_DROPPED_KEYS,
    ExportCursor,
    SqlQuery,
    _REPORT_ENTITIES_KIND,
    _REPORT_GROUPS_KIND,
    adjust_dates_for_timezone,
    build_aggregated_sql,
    build_cache_leakage_keys_sql,
    build_customer_daily_rows_sql,
    build_customer_team_rollup_sql,
    build_entity_rollup_sql,
    build_export_sql,
    build_guardrail_spend_sql,
    build_key_page_sql,
    build_key_search_sql,
    build_model_top_keys_sql,
    build_report_rollups_sql,
    build_user_page_sql,
)
from litellm.repositories.prisma_protocols import TableActions
from litellm.types.repositories.daily_activity import (
    AggregatedRows,
    CustomerTeamRollupRow,
    DailyActivityProxyReads,
    DailyActivityRow,
    DailyActivityScope,
    DailyActivityTable,
    DailyRowsPage,
    EntityRollupRow,
    ExportRow,
    ExportType,
    GroupingSetsRow,
    GuardrailSpendRow,
    KeyMetadataRow,
    KeyPage,
    KeySpendRow,
    SpendLogsWindow,
    UserMetadataRow,
    UserPage,
    UserSpendRow,
)


class _UserTableRow(Protocol):
    user_id: str
    user_email: str | None
    user_alias: str | None


class _VerificationTokenRow(Protocol):
    token: str
    key_alias: str | None
    team_id: str | None
    user_id: str | None
    metadata: Mapping[str, object] | None


class _DeletedVerificationTokenRow(_VerificationTokenRow, Protocol):
    deleted_at: datetime


class _QueryRaw(Protocol):
    async def __call__(self, query: str, *values: object) -> Sequence[Mapping[str, object]] | None: ...


class _DailyActivityDatabase(Protocol):
    query_raw: _QueryRaw
    litellm_usertable: TableActions[_UserTableRow]
    litellm_verificationtoken: TableActions[_VerificationTokenRow]
    litellm_deletedverificationtoken: TableActions[_DeletedVerificationTokenRow]

    @property
    def litellm_dailyuserspend(self) -> TableActions[DailyActivityRow]: ...

    @property
    def litellm_dailyteamspend(self) -> TableActions[DailyActivityRow]: ...

    @property
    def litellm_dailytagspend(self) -> TableActions[DailyActivityRow]: ...

    @property
    def litellm_dailyorganizationspend(self) -> TableActions[DailyActivityRow]: ...

    @property
    def litellm_dailyenduserspend(self) -> TableActions[DailyActivityRow]: ...

    @property
    def litellm_dailycustomermemberspend(self) -> TableActions[DailyActivityRow]: ...

    @property
    def litellm_dailyagentspend(self) -> TableActions[DailyActivityRow]: ...


class DailyActivityDatabase(Protocol):
    @property
    def read_db(self) -> "_ReadConnection": ...

    @property
    def db(self) -> _DailyActivityDatabase: ...


_GROUPING_ADAPTER: Final = TypeAdapter(tuple[GroupingSetsRow, ...])
_CUSTOMER_TEAM_ADAPTER: Final = TypeAdapter(tuple[CustomerTeamRollupRow, ...])
_ENTITY_ADAPTER: Final = TypeAdapter(tuple[EntityRollupRow, ...])
_GUARDRAIL_SPEND_ADAPTER: Final = TypeAdapter(tuple[GuardrailSpendRow, ...])
_KEY_SPEND_ADAPTER: Final = TypeAdapter(tuple[KeySpendRow, ...])
_KEY_PAGE_TOTAL_ADAPTER: Final[TypeAdapter[int]] = TypeAdapter(int)
_USER_SPEND_ADAPTER: Final = TypeAdapter(tuple[UserSpendRow, ...])
_EXPORT_ADAPTER: Final = TypeAdapter(tuple[ExportRow, ...])
_METADATA_TAGS_ADAPTER: Final = TypeAdapter(list[StrictStr])


class _CustomerDailyRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    date: str
    api_key: str
    end_user_id: str | None
    prompt_tokens: int
    completion_tokens: int
    cache_read_input_tokens: int
    cache_creation_input_tokens: int
    compression_saved_tokens: int
    compression_savings_spend: float
    prompt_caching_savings_spend: float
    gateway_injected_caching_savings_spend: float
    autorouter_savings_spend: float
    guardrail_spend: float
    customer_margin_spend: float
    spend: float
    api_requests: int
    successful_requests: int
    failed_requests: int
    total_response_time_ms: int
    timed_requests: int
    model: str | None = None
    model_group: str | None = None
    custom_llm_provider: str | None = None
    mcp_namespaced_tool_name: str | None = None
    endpoint: str | None = None


@dataclass(frozen=True, slots=True)
class _CustomerDailyRowsResult:
    total_count: int
    rows: tuple[_CustomerDailyRow, ...]


_CUSTOMER_DAILY_ROWS_ADAPTER: Final = TypeAdapter(tuple[_CustomerDailyRowsResult])


def _metadata_tags(value: object) -> tuple[str, ...]:
    stable_value: Final = value
    if not isinstance(value, list):
        return ()
    try:
        return tuple(_METADATA_TAGS_ADAPTER.validate_python(stable_value))
    except ValidationError:
        return ()


def _daily_rows_table(
    prisma_client: DailyActivityDatabase, table: DailyActivityTable
) -> TableActions[DailyActivityRow]:
    if table is DailyActivityTable.USER:
        return prisma_client.db.litellm_dailyuserspend
    if table is DailyActivityTable.TEAM:
        return prisma_client.db.litellm_dailyteamspend
    if table is DailyActivityTable.TAG:
        return prisma_client.db.litellm_dailytagspend
    if table is DailyActivityTable.ORGANIZATION:
        return prisma_client.db.litellm_dailyorganizationspend
    if table is DailyActivityTable.CUSTOMER:
        return prisma_client.db.litellm_dailyenduserspend
    if table is DailyActivityTable.CUSTOMER_MEMBER:
        return prisma_client.db.litellm_dailycustomermemberspend
    if table is DailyActivityTable.AGENT:
        return prisma_client.db.litellm_dailyagentspend
    assert_never(table)
    raise AssertionError("unreachable")


_EXPORT_UNSEPARATED_CREDENTIAL_NAMES: Final[frozenset[str]] = frozenset(
    {
        "apikey",
        "apitoken",
        "accesskey",
        "accesstoken",
        "authkey",
        "authtoken",
        "bearertoken",
        "clientsecret",
        "passwd",
        "privatekey",
        "pwd",
        "refreshtoken",
        "secretkey",
        "sessiontoken",
        "signingkey",
        "webhooksecret",
    }
)
_EXPORT_METADATA_MASKER: Final = SensitiveDataMasker(
    non_sensitive_overrides=frozenset(),
    extra_sensitive_patterns=_EXPORT_UNSEPARATED_CREDENTIAL_NAMES,
    split_camel_case=True,
)


_EXPORT_CREDENTIAL_KEYS: Final[frozenset[str]] = frozenset(
    {"apikeys", "bearer", "credentials", "jwt", "passphrase", "secrets", "tokens"}
)
_EXPORT_CREDENTIAL_KEY_SUFFIXES: Final = ("connectionstring", "databaseurl", "dsn", "passphrase", "webhookurl")
_CREDENTIAL_VALUE: Final = re.compile(
    r"^\s*(?i:bearer|basic)\s+[A-Za-z0-9._~+/=-]{8,}\s*$"
    r"|(?<![A-Za-z0-9])[sr]k_(?:live|test)_[A-Za-z0-9]{10,}"
    r"|(?<![A-Za-z0-9])(?:AKIA|ASIA)[A-Z0-9]{16}\b"
    r"|(?<![A-Za-z0-9])(?:gh[pousr]|github_pat)_[A-Za-z0-9_]{20,}"
    r"|(?<![A-Za-z0-9])xox[abposr]-[A-Za-z0-9-]{10,}"
    r"|(?<![A-Za-z0-9])eyJ[A-Za-z0-9_-]{10,}"
    r"|\b(?i:[a-z][a-z0-9+.-]{0,31})://[^\s/:@]*:[^\s/@]+@"
    r"|(?i:authorization)\\?[\"']?\s*[:=]\s*\S"
    r"|(?i:https?://hooks\.slack\.com/)"
    r"|(?i:https?://(?:[a-z0-9-]+\.)?(?:discord|discordapp)\.com/api/(?:v\d+/)?webhooks/)"
)
_SK_KEY_RUN: Final = re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{10,}")


def _has_sk_key(value: str) -> bool:
    return any(any(char.isdigit() for char in run.group()) for run in _SK_KEY_RUN.finditer(value))


def _is_export_credential(key: str, value: object) -> bool:
    normalized_key: Final = key.lower().replace("_", "").replace("-", "")
    if normalized_key in _EXPORT_CREDENTIAL_KEYS or normalized_key.endswith(_EXPORT_CREDENTIAL_KEY_SUFFIXES):
        return True
    return isinstance(value, str) and (_CREDENTIAL_VALUE.search(value) is not None or _has_sk_key(value))


def _redacted_metadata(metadata: Mapping[str, object]) -> Mapping[str, object]:
    return redact_credentials_in_payload(
        metadata,
        _EXPORT_METADATA_MASKER,
        dropped_keys=EXPORT_METADATA_DROPPED_KEYS,
        is_credential=_is_export_credential,
    )


def _with_redacted_metadata(row: ExportRow) -> ExportRow:
    if not row.key_metadata and not row.user_metadata:
        return row
    return replace(
        row, key_metadata=_redacted_metadata(row.key_metadata), user_metadata=_redacted_metadata(row.user_metadata)
    )


def _next_export_cursor(batch: tuple[ExportRow, ...], export_type: ExportType) -> ExportCursor:
    last: Final = batch[-1]
    cursor_key: Final = (
        last.api_key
        if export_type is ExportType.DAILY_WITH_KEYS
        else last.model
        if export_type is ExportType.DAILY_WITH_MODELS
        else last.user_id
        if export_type is ExportType.DAILY_WITH_USERS
        else ""
    )
    return ExportCursor(date=last.date, entity_id=last.entity_id, group_key=cursor_key or "")


@dataclass(frozen=True, slots=True)
class _CursorRow:
    date: str | None
    api_key: str | None
    entity_id: str | None
    payload: str


@dataclass(frozen=True, slots=True)
class _TaggedCursorRow(_CursorRow):
    kind: str


_CURSOR_ROWS: Final = TypeAdapter(tuple[_CursorRow, ...])
_TAGGED_CURSOR_ROWS: Final = TypeAdapter(tuple[_TaggedCursorRow, ...])
_REPORT_PAGE_SIZE: Final = 256
_REPORT_TRANSACTION_SNAPSHOT: Final = "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY"
_REPORT_TRANSACTION_READ_ONLY: Final = "SET TRANSACTION READ ONLY"


def _report_uses_pooled_connection() -> bool:
    from litellm.proxy.db.pgbouncer import prisma_database_uses_pgbouncer

    return prisma_database_uses_pgbouncer("DATABASE_URL", "DATABASE_URL_READ_REPLICA")


def _report_transaction_statement(pooled: bool) -> str:
    return _REPORT_TRANSACTION_READ_ONLY if pooled else _REPORT_TRANSACTION_SNAPSHOT


_ReportRow = TypeVar("_ReportRow")


@dataclass(frozen=True, slots=True)
class PackedDailyRollups(Generic[_ReportRow]):
    """Keep dated pages compressed until metadata recovery can run with the snapshot connection released."""

    pages: Mapping[str | None, tuple[bytes, ...]]
    api_keys: frozenset[str]
    entity_ids: frozenset[str]
    adapter: TypeAdapter[tuple[_ReportRow, ...]]

    def rows(self, day: str | None) -> tuple[_ReportRow, ...]:
        chunks: Final = (self.adapter.validate_json(zlib.decompress(page)) for page in self.pages.get(day, ()))
        return tuple(chain.from_iterable(chunks))


class _ReadTransaction(Protocol):
    async def query_raw(self, query: str, /, *args: object) -> Sequence[Mapping[str, object]] | None: ...

    async def execute_raw(self, query: str, /, *args: object) -> int: ...


class _ReadConnection(Protocol):
    def tx(self, *, max_wait: timedelta, timeout: timedelta) -> AbstractAsyncContextManager[_ReadTransaction]: ...


@dataclass(frozen=True, slots=True)
class _PackedPage:
    day: str | None
    payload: bytes
    api_keys: frozenset[str]
    entity_ids: frozenset[str]


def _pack_page(day: str | None, rows: tuple[_CursorRow, ...]) -> _PackedPage:
    return _PackedPage(
        day,
        zlib.compress(("[" + ",".join(row.payload for row in rows) + "]").encode(), level=1),
        frozenset(row.api_key for row in rows if row.api_key),
        frozenset(row.entity_id for row in rows if row.entity_id),
    )


async def _read_rollup_pages(
    transaction: _ReadTransaction, query: SqlQuery, with_entity_ids: bool
) -> AsyncIterator[_PackedPage]:
    from litellm.proxy.db.db_span import db_span
    from litellm.proxy.db.prisma_query_span import sql_relation

    async with db_span("daily_activity_query", sql_relation(query.sql)):
        entity: Final = "r.entity_id" if with_entity_ids else "NULL::text"
        await transaction.execute_raw(
            f"DECLARE daily_activity NO SCROLL CURSOR FOR "
            f"SELECT r.date, r.api_key, {entity} AS entity_id, row_to_json(r)::text AS payload FROM ({query.sql}) r "
            "ORDER BY r.date DESC NULLS FIRST",
            *query.params,
        )
        while batch := _CURSOR_ROWS.validate_python(
            await transaction.query_raw(f"FETCH FORWARD {_REPORT_PAGE_SIZE} FROM daily_activity") or ()
        ):
            for day, day_rows in groupby(batch, key=lambda row: row.date):
                yield _pack_page(day, tuple(day_rows))
            if len(batch) < _REPORT_PAGE_SIZE:
                break
        await transaction.execute_raw("CLOSE daily_activity")


async def _pack_rollups(
    transaction: _ReadTransaction,
    query: SqlQuery,
    adapter: TypeAdapter[tuple[_ReportRow, ...]],
    *,
    with_entity_ids: bool = False,
) -> PackedDailyRollups[_ReportRow]:
    pages: Final = tuple([page async for page in _read_rollup_pages(transaction, query, with_entity_ids)])
    return PackedDailyRollups(
        MappingProxyType({day: tuple(p.payload for p in group) for day, group in groupby(pages, key=lambda p: p.day)}),
        frozenset(chain.from_iterable(p.api_keys for p in pages)),
        frozenset(chain.from_iterable(p.entity_ids for p in pages)),
        adapter,
    )


async def _pack_tagged_rollups(
    transaction: _ReadTransaction, query: SqlQuery
) -> tuple[PackedDailyRollups[GroupingSetsRow], PackedDailyRollups[EntityRollupRow]]:
    from litellm.proxy.db.db_span import db_span
    from litellm.proxy.db.prisma_query_span import sql_relation

    pages: Final[dict[str, dict[str | None, list[bytes]]]] = {_REPORT_GROUPS_KIND: {}, _REPORT_ENTITIES_KIND: {}}
    api_keys: Final[dict[str, set[str]]] = {_REPORT_GROUPS_KIND: set(), _REPORT_ENTITIES_KIND: set()}
    entity_ids: Final[dict[str, set[str]]] = {_REPORT_GROUPS_KIND: set(), _REPORT_ENTITIES_KIND: set()}
    async with db_span("daily_activity_query", sql_relation(query.sql)):
        await transaction.execute_raw(f"DECLARE daily_activity NO SCROLL CURSOR FOR {query.sql}", *query.params)
        while batch := _TAGGED_CURSOR_ROWS.validate_python(
            await transaction.query_raw(f"FETCH FORWARD {_REPORT_PAGE_SIZE} FROM daily_activity") or ()
        ):
            for day, day_group in groupby(batch, key=lambda row: row.date):
                day_rows: Final = tuple(day_group)
                for kind in (_REPORT_GROUPS_KIND, _REPORT_ENTITIES_KIND):
                    rows: Final = tuple(row for row in day_rows if row.kind == kind)
                    if not rows:
                        continue
                    page: Final = _pack_page(day, rows)
                    pages[kind].setdefault(day, []).append(page.payload)
                    api_keys[kind].update(page.api_keys)
                    entity_ids[kind].update(page.entity_ids)
            if len(batch) < _REPORT_PAGE_SIZE:
                break
        await transaction.execute_raw("CLOSE daily_activity")
    return (
        PackedDailyRollups(
            MappingProxyType({day: tuple(day_pages) for day, day_pages in pages[_REPORT_GROUPS_KIND].items()}),
            frozenset(api_keys[_REPORT_GROUPS_KIND]),
            frozenset(entity_ids[_REPORT_GROUPS_KIND]),
            _GROUPING_ADAPTER,
        ),
        PackedDailyRollups(
            MappingProxyType({day: tuple(day_pages) for day, day_pages in pages[_REPORT_ENTITIES_KIND].items()}),
            frozenset(api_keys[_REPORT_ENTITIES_KIND]),
            frozenset(entity_ids[_REPORT_ENTITIES_KIND]),
            _ENTITY_ADAPTER,
        ),
    )


@dataclass(frozen=True, slots=True)
class DailyReportSnapshot:
    groups: PackedDailyRollups[GroupingSetsRow]
    entities: PackedDailyRollups[EntityRollupRow] | None
    guardrails: PackedDailyRollups[GuardrailSpendRow] | None


class DailyActivityRepository:
    def __init__(self, prisma_client: DailyActivityDatabase, *, proxy_reads: DailyActivityProxyReads) -> None:
        self._prisma_client = prisma_client
        self._proxy_reads = proxy_reads

    async def _query(self, query: SqlQuery) -> tuple[Mapping[str, object], ...]:
        from litellm.proxy.db.db_span import db_span
        from litellm.proxy.db.prisma_query_span import sql_relation

        first_line: Final = query.sql.lstrip().splitlines()[0].lstrip("(").strip()
        verbose_proxy_logger.debug("DailyActivityRepository query: %s", first_line)
        async with db_span("daily_activity_query", sql_relation(query.sql)):
            result: Sequence[Mapping[str, object]] | None = await self._prisma_client.db.query_raw(
                query.sql, *query.params
            )
        if result is None:
            return ()
        return tuple(result)

    async def report_snapshot(
        self, scope: DailyActivityScope, *, api_key_limit: int, include_entity_breakdown: bool, include_guardrails: bool
    ) -> DailyReportSnapshot:
        from prisma.errors import PrismaError

        from litellm.proxy.db.db_span import db_span
        from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler

        async with self._prisma_client.read_db.tx(
            max_wait=timedelta(seconds=constants.SPEND_LOG_READ_STATEMENT_TIMEOUT_SECONDS),
            timeout=timedelta(minutes=5),
        ) as transaction:
            pooled: Final = _report_uses_pooled_connection()
            async with db_span("daily_activity_transaction", None):
                await transaction.execute_raw(_report_transaction_statement(pooled))
            if pooled and include_entity_breakdown:
                groups, entities = await _pack_tagged_rollups(
                    transaction,
                    build_report_rollups_sql(scope, api_key_limit=api_key_limit, include_entity_breakdown=True),
                )
            else:
                groups = await _pack_rollups(
                    transaction, build_aggregated_sql(scope, api_key_limit=api_key_limit), _GROUPING_ADAPTER
                )
                entities = (
                    await _pack_rollups(
                        transaction,
                        build_entity_rollup_sql(scope, api_key_limit=api_key_limit),
                        _ENTITY_ADAPTER,
                        with_entity_ids=True,
                    )
                    if include_entity_breakdown
                    else None
                )
            if not include_guardrails or scope.model:
                return DailyReportSnapshot(groups, entities, None)
            async with db_span("daily_activity_transaction", None):
                await transaction.execute_raw("SAVEPOINT optional_guardrails")
            try:
                guardrails: Final = await _pack_rollups(
                    transaction, build_guardrail_spend_sql(scope), _GUARDRAIL_SPEND_ADAPTER
                )
                return DailyReportSnapshot(groups, entities, guardrails)
            except Exception as exc:
                if not isinstance(
                    exc, PrismaError
                ) and not PrismaDBExceptionHandler.is_database_service_unavailable_error(exc):
                    raise
                async with db_span("daily_activity_transaction", None):
                    await transaction.execute_raw("ROLLBACK TO SAVEPOINT optional_guardrails")
                verbose_proxy_logger.warning("Returning daily activity without its guardrail breakdown: %s", exc)
                return DailyReportSnapshot(groups, entities, None)

    async def aggregated(
        self,
        scope: DailyActivityScope,
        *,
        include_entity_breakdown: bool,
        api_key_limit: int,
        page_dates: tuple[str, str] | None = None,
    ) -> AggregatedRows:
        grouping_query: Final = build_aggregated_sql(scope, api_key_limit=api_key_limit, page_dates=page_dates)
        entity_query: Final = (
            build_entity_rollup_sql(scope, api_key_limit=api_key_limit, page_dates=page_dates)
            if include_entity_breakdown
            else None
        )
        grouping_result, entity_result = await asyncio.gather(
            self._query(grouping_query),
            self._query(entity_query) if entity_query is not None else asyncio.sleep(0, result=None),
        )
        grouping_rows: Final = _GROUPING_ADAPTER.validate_python(grouping_result)
        entity_rows: Final = None if entity_result is None else _ENTITY_ADAPTER.validate_python(entity_result)
        distinct_api_keys: Final = next(
            (row.distinct_api_keys for row in grouping_rows if row.distinct_api_keys is not None), 0
        )
        return AggregatedRows(
            grouping_rows=grouping_rows,
            entity_rows=entity_rows,
            distinct_api_keys=distinct_api_keys,
        )

    async def guardrail_spend(self, scope: DailyActivityScope) -> tuple[GuardrailSpendRow, ...]:
        return _GUARDRAIL_SPEND_ADAPTER.validate_python(await self._query(build_guardrail_spend_sql(scope)))

    async def search_keys(self, scope: DailyActivityScope, *, search: str, limit: int) -> tuple[str, ...]:
        if not 1 <= limit <= constants.USAGE_KEY_SEARCH_MAX:
            raise ValueError(f"limit must be between 1 and {constants.USAGE_KEY_SEARCH_MAX}")
        query: Final = build_key_search_sql(scope, search=search, limit=limit)
        rows: Final = _KEY_SPEND_ADAPTER.validate_python(await self._query(query))
        return tuple(row.api_key for row in rows)

    async def key_page(self, scope: DailyActivityScope, *, offset: int, limit: int) -> KeyPage:
        query: Final = build_key_page_sql(scope, offset=offset, limit=limit)
        result: Final = await self._query(query)
        total_api_keys_value: Final = result[0].get("total_api_keys") if result else 0
        total_api_keys: Final = (
            _KEY_PAGE_TOTAL_ADAPTER.validate_python(total_api_keys_value) if total_api_keys_value is not None else 0
        )
        rows: Final = _KEY_SPEND_ADAPTER.validate_python(tuple(row for row in result if row.get("api_key") is not None))
        return KeyPage(rows=rows, total_api_keys=total_api_keys)

    async def user_page(self, scope: DailyActivityScope, *, offset: int, limit: int) -> UserPage:
        query: Final = build_user_page_sql(scope, offset=offset, limit=limit)
        result: Final = await self._query(query)
        total_users_value: Final = result[0].get("total_users") if result else 0
        total_users: Final = (
            _KEY_PAGE_TOTAL_ADAPTER.validate_python(total_users_value) if total_users_value is not None else 0
        )
        rows: Final = _USER_SPEND_ADAPTER.validate_python(
            tuple(
                {**row, "user_id": None} if row.get("user_id") in (None, "") else row
                for row in result
                if row.get("spend") is not None
            )
        )
        return UserPage(rows=rows, total_users=total_users)

    async def user_metadata(self, user_ids: frozenset[str]) -> Mapping[str, UserMetadataRow]:
        if not user_ids:
            return {}
        rows: Final = await find_many_in(self._prisma_client.db.litellm_usertable, "user_id", tuple(user_ids))
        return MappingProxyType(
            {row.user_id: UserMetadataRow(user_email=row.user_email, user_alias=row.user_alias) for row in rows}
        )

    async def model_top_keys(
        self, scope: DailyActivityScope, *, model_group: str, by_model_group: bool, limit: int
    ) -> tuple[KeySpendRow, ...]:
        if not 1 <= limit <= constants.USAGE_MODEL_TOP_KEYS_MAX:
            raise ValueError(f"limit must be between 1 and {constants.USAGE_MODEL_TOP_KEYS_MAX}")
        query: Final = build_model_top_keys_sql(
            scope,
            model_group=model_group,
            by_model_group=by_model_group,
            limit=limit,
        )
        return _KEY_SPEND_ADAPTER.validate_python(await self._query(query))

    async def cache_leakage_keys(self, scope: DailyActivityScope, *, limit: int) -> tuple[KeySpendRow, ...]:
        if not 1 <= limit <= constants.USAGE_CACHE_LEAKAGE_KEYS_MAX:
            raise ValueError(f"limit must be between 1 and {constants.USAGE_CACHE_LEAKAGE_KEYS_MAX}")
        query: Final = build_cache_leakage_keys_sql(scope, limit=limit)
        return _KEY_SPEND_ADAPTER.validate_python(await self._query(query))

    async def export_rows(
        self, scope: DailyActivityScope, *, export_type: ExportType, include_metadata: bool = False
    ) -> AsyncIterator[ExportRow]:
        batch_size: Final = constants.USAGE_EXPORT_BATCH_SIZE
        cursor: ExportCursor | None = None  # rebind-ok: each page advances the export keyset cursor
        while True:
            batch: tuple[ExportRow, ...] = _EXPORT_ADAPTER.validate_python(
                await self._query(
                    build_export_sql(
                        scope,
                        export_type=export_type,
                        after=cursor,
                        batch_size=batch_size,
                        include_metadata=include_metadata,
                    )
                )
            )
            for row in batch:
                yield _with_redacted_metadata(row)
            if len(batch) < batch_size:
                return
            cursor = _next_export_cursor(batch, export_type)

    async def _active_token_rows(self, values: tuple[str, ...]) -> tuple[_VerificationTokenRow, ...]:
        return await find_many_in(self._prisma_client.db.litellm_verificationtoken, "token", values)

    async def _deleted_token_rows(self, values: tuple[str, ...]) -> tuple[_DeletedVerificationTokenRow, ...]:
        try:
            return await find_many_in(self._prisma_client.db.litellm_deletedverificationtoken, "token", values)
        except Exception as exc:
            verbose_proxy_logger.warning("Could not read deleted verification token metadata: %s", exc)
            return ()

    async def key_metadata(
        self, api_keys: frozenset[str], window: SpendLogsWindow | None
    ) -> Mapping[str, KeyMetadataRow]:
        if not api_keys:
            return {}
        values: Final = tuple(api_keys)
        active_rows: Final = await self._active_token_rows(values)
        active: Final = MappingProxyType({row.token: self._metadata_row(row, key_exists=True) for row in active_rows})
        missing: Final = tuple(key for key in values if key not in active)
        deleted_rows: Final = await self._deleted_token_rows(missing)
        deleted_by_token: Final = MappingProxyType(
            {
                token: max(rows, key=lambda row: row.deleted_at)
                for token, rows in groupby(
                    sorted(deleted_rows, key=lambda row: row.token),
                    key=lambda row: row.token,
                )
            }
        )
        deleted: Final = MappingProxyType(
            {
                key: self._metadata_row(deleted_by_token[key], key_exists=False)
                for key in missing
                if key in deleted_by_token
            }
        )
        resolved: Final = MappingProxyType({**deleted, **active})
        return await self._proxy_reads.recover_key_metadata(resolved, api_keys, window)

    @staticmethod
    def _metadata_row(row: _VerificationTokenRow, *, key_exists: bool) -> KeyMetadataRow:
        tags: Final = _metadata_tags(row.metadata.get("tags") if row.metadata is not None else None)
        return KeyMetadataRow(
            api_key=row.token,
            key_alias=row.key_alias,
            team_id=row.team_id,
            user_id=row.user_id,
            user_email=None,
            key_exists=key_exists,
            tags=tags,
        )

    async def daily_rows(self, scope: DailyActivityScope, *, page: int, page_size: int) -> DailyRowsPage:
        if scope.table is DailyActivityTable.CUSTOMER and scope.team_ids is not None:
            result: Final = _CUSTOMER_DAILY_ROWS_ADAPTER.validate_python(
                await self._query(build_customer_daily_rows_sql(scope, page=page, page_size=page_size))
            )[0]
            return DailyRowsPage(total_count=result.total_count, rows=result.rows)
        table: Final = _daily_rows_table(self._prisma_client, scope.table)
        adjusted_start, adjusted_end = adjust_dates_for_timezone(
            scope.start_date,
            scope.end_date,
            scope.timezone_offset_minutes,
            include_current_utc_day=scope.include_current_utc_day,
        )
        exclusion_filter: Final = (
            {
                "OR": [
                    {scope.entity_id_field: None},
                    {scope.entity_id_field: {"not": {"in": list(scope.exclude_entity_ids)}}},
                ]
            }
            if scope.exclude_entity_ids
            else {}
        )
        conditions: Final = {
            "date": {"gte": adjusted_start, "lte": adjusted_end},
            **({"app_id": scope.app_id} if scope.app_id is not None else {}),
            **({"app_group_id": scope.app_group_id} if scope.app_group_id is not None else {}),
            **({scope.entity_id_field: {"in": list(scope.entity_ids)}} if scope.entity_ids is not None else {}),
            **exclusion_filter,
            **(
                {"AND": [{"OR": [{"model": None}, {"model": ""}, {"model": scope.model}]}]}
                if scope.model == UNKNOWN_MODEL_SPEND_LOG_MODEL
                else {"model": scope.model}
                if scope.model
                else {}
            ),
            **({"api_key": {"in": list(scope.api_keys)}} if scope.api_keys is not None else {}),
        }
        count, rows = await asyncio.gather(
            table.count(where=conditions),
            table.find_many(
                where=conditions,
                skip=(page - 1) * page_size,
                take=page_size,
                order=({"date": "desc"}, {"id": "asc"}),
            ),
        )
        return DailyRowsPage(total_count=count, rows=tuple(rows))

    async def customer_team_spend(
        self, scope: DailyActivityScope, *, row_ids: tuple[str, ...] | None = None
    ) -> tuple[CustomerTeamRollupRow, ...]:
        return _CUSTOMER_TEAM_ADAPTER.validate_python(
            await self._query(build_customer_team_rollup_sql(scope, row_ids=row_ids))
        )
