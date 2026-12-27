import asyncio
import re
import zlib
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from itertools import chain, groupby
from types import MappingProxyType
from typing import Final, Generic, Protocol, TypeVar

from pydantic import BaseModel, ConfigDict, StrictStr, TypeAdapter, ValidationError

from litellm import constants
from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.sensitive_data_masker import SensitiveDataMasker, redact_credentials_in_payload
from litellm.repositories import rows as database_rows
from litellm.repositories import transactions as database_transactions
from litellm.repositories.chunked_in import fetch_in_chunks
from litellm.repositories.daily_activity_sql import (
    EXPORT_METADATA_DROPPED_KEYS,
    ActivityFilters,
    ExportCursor,
)
from litellm.types.repositories.daily_activity import (
    AggregatedRows,
    CustomerTeamRollupRow,
    DailyActivityProxyReads,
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


class _VerificationTokenRow(BaseModel, frozen=True, from_attributes=True):
    token: str
    key_alias: str | None
    team_id: str | None
    user_id: str | None
    metadata: Mapping[str, object] | None


class _DeletedVerificationTokenRow(_VerificationTokenRow, frozen=True):
    deleted_at: datetime


_ACTIVE_TOKENS: Final = TypeAdapter(tuple[_VerificationTokenRow, ...])
_DELETED_TOKENS: Final = TypeAdapter(tuple[_DeletedVerificationTokenRow, ...])


class DailyActivityDatabase(Protocol):
    @property
    def db(self) -> object: ...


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


def _validate_report_limit(api_key_limit: int) -> None:
    if not 1 <= api_key_limit <= constants.USAGE_TOP_API_KEYS_MAX:
        raise ValueError(f"api_key_limit must be between 1 and {constants.USAGE_TOP_API_KEYS_MAX}")


def _validate_page(offset: int, limit: int, maximum: int) -> None:
    if not 1 <= limit <= maximum:
        raise ValueError(f"limit must be between 1 and {maximum}")
    if offset < 0:
        raise ValueError("offset must be non-negative")


async def _read_rollup_pages(
    transaction: database_transactions.QueryTransaction,
    scope: DailyActivityScope,
    kind: str,
    limit: int,
    adapter: TypeAdapter[tuple[_ReportRow, ...]],
) -> PackedDailyRollups[_ReportRow]:
    pages, keys, entities = await database_rows.DailyActivityRowsRepository(transaction).report_pages(
        ActivityFilters(scope), kind, limit
    )
    return PackedDailyRollups(
        MappingProxyType(
            {day: tuple(data for _, data in group) for day, group in groupby(pages, key=lambda page: page[0])}
        ),
        frozenset(keys),
        frozenset(entities),
        adapter,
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

    async def report_snapshot(
        self, scope: DailyActivityScope, *, api_key_limit: int, include_entity_breakdown: bool, include_guardrails: bool
    ) -> DailyReportSnapshot:
        from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler

        _validate_report_limit(api_key_limit)
        async with database_transactions.transaction(
            self._prisma_client,
            mode="snapshot",
            max_wait_ms=constants.SPEND_LOG_READ_STATEMENT_TIMEOUT_SECONDS * 1000,
            timeout_ms=300000,
        ) as transaction:
            groups: Final = await _read_rollup_pages(transaction, scope, "grouped", api_key_limit, _GROUPING_ADAPTER)
            entities: Final = (
                await _read_rollup_pages(transaction, scope, "entities", api_key_limit, _ENTITY_ADAPTER)
                if include_entity_breakdown
                else None
            )
            if not include_guardrails or scope.model:
                return DailyReportSnapshot(groups, entities, None)
            try:
                guardrails: Final = await _read_rollup_pages(
                    transaction, scope, "guardrails", api_key_limit, _GUARDRAIL_SPEND_ADAPTER
                )
                return DailyReportSnapshot(groups, entities, guardrails)
            except Exception as exc:
                if not isinstance(
                    exc, database_transactions.QueryFailure
                ) and not PrismaDBExceptionHandler.is_database_service_unavailable_error(exc):
                    raise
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
        _validate_report_limit(api_key_limit)
        repository: Final = database_rows.DailyActivityRowsRepository(self._prisma_client)
        filters: Final = ActivityFilters(scope)
        grouping_result, entity_result = await asyncio.gather(
            repository.report_rows(filters, "grouped", api_key_limit, page_dates),
            repository.report_rows(filters, "entities", api_key_limit, page_dates)
            if include_entity_breakdown
            else asyncio.sleep(0, result=None),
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
        return _GUARDRAIL_SPEND_ADAPTER.validate_python(
            await database_rows.DailyActivityRowsRepository(self._prisma_client).report_rows(
                ActivityFilters(scope), "guardrails", 0, None
            )
        )

    async def search_keys(self, scope: DailyActivityScope, *, search: str, limit: int) -> tuple[str, ...]:
        if not 1 <= limit <= constants.USAGE_KEY_SEARCH_MAX:
            raise ValueError(f"limit must be between 1 and {constants.USAGE_KEY_SEARCH_MAX}")
        escaped: Final = search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        rows: Final = _KEY_SPEND_ADAPTER.validate_python(
            await database_rows.DailyActivityRowsRepository(self._prisma_client).search_keys(
                ActivityFilters(scope), f"%{escaped}%", limit
            )
        )
        return tuple(row.api_key for row in rows)

    async def key_page(self, scope: DailyActivityScope, *, offset: int, limit: int) -> KeyPage:
        _validate_page(offset, limit, constants.USAGE_KEY_PAGE_MAX)
        result: Final = await database_rows.DailyActivityRowsRepository(self._prisma_client).key_page(
            ActivityFilters(scope), limit, offset
        )
        total_api_keys_value: Final = result[0].get("total_api_keys") if result else 0
        total_api_keys: Final = (
            _KEY_PAGE_TOTAL_ADAPTER.validate_python(total_api_keys_value) if total_api_keys_value is not None else 0
        )
        rows: Final = _KEY_SPEND_ADAPTER.validate_python(tuple(row for row in result if row.get("api_key") is not None))
        return KeyPage(rows=rows, total_api_keys=total_api_keys)

    async def user_page(self, scope: DailyActivityScope, *, offset: int, limit: int) -> UserPage:
        _validate_page(offset, limit, constants.USAGE_USER_PAGE_MAX)
        result: Final = await database_rows.DailyActivityRowsRepository(self._prisma_client).user_page(
            ActivityFilters(scope), limit, offset
        )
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
        rows: Final = await fetch_in_chunks(
            tuple(user_ids),
            lambda chunk: database_rows.UserRowsRepository(self._prisma_client).records_by_user_id_in(chunk),
        )
        return MappingProxyType(
            {row.user_id: UserMetadataRow(user_email=row.user_email, user_alias=row.user_alias) for row in rows}
        )

    async def model_top_keys(
        self, scope: DailyActivityScope, *, model_group: str, by_model_group: bool, limit: int
    ) -> tuple[KeySpendRow, ...]:
        if not 1 <= limit <= constants.USAGE_MODEL_TOP_KEYS_MAX:
            raise ValueError(f"limit must be between 1 and {constants.USAGE_MODEL_TOP_KEYS_MAX}")
        return _KEY_SPEND_ADAPTER.validate_python(
            await database_rows.DailyActivityRowsRepository(self._prisma_client).top_keys_for_model(
                ActivityFilters(scope), by_model_group, model_group, limit
            )
        )

    async def cache_leakage_keys(self, scope: DailyActivityScope, *, limit: int) -> tuple[KeySpendRow, ...]:
        if not 1 <= limit <= constants.USAGE_CACHE_LEAKAGE_KEYS_MAX:
            raise ValueError(f"limit must be between 1 and {constants.USAGE_CACHE_LEAKAGE_KEYS_MAX}")
        return _KEY_SPEND_ADAPTER.validate_python(
            await database_rows.DailyActivityRowsRepository(self._prisma_client).cache_leakage(
                ActivityFilters(scope), limit
            )
        )

    async def export_rows(
        self, scope: DailyActivityScope, *, export_type: ExportType, include_metadata: bool = False
    ) -> AsyncIterator[ExportRow]:
        batch_size: Final = constants.USAGE_EXPORT_BATCH_SIZE
        if batch_size < 1:
            raise ValueError("limit must be positive")
        repository: Final = database_rows.DailyActivityRowsRepository(self._prisma_client)
        filters: Final = ActivityFilters(scope)
        cursor: ExportCursor | None = None  # rebind-ok: each page advances the export keyset cursor
        while batch := _EXPORT_ADAPTER.validate_python(
            await repository.export_daily(filters, export_type, cursor, batch_size, include_metadata)
        ):
            for row in batch:
                yield _with_redacted_metadata(row)
            if len(batch) < batch_size:
                return
            cursor = _next_export_cursor(batch, export_type)

    async def _active_token_rows(self, values: tuple[str, ...]) -> tuple[_VerificationTokenRow, ...]:
        return _ACTIVE_TOKENS.validate_python(
            await fetch_in_chunks(
                values,
                lambda chunk: database_rows.KeyLookupRowsRepository(self._prisma_client).records_by_token_in(chunk),
            ),
        )

    async def _deleted_token_rows(self, values: tuple[str, ...]) -> tuple[_DeletedVerificationTokenRow, ...]:
        try:
            return _DELETED_TOKENS.validate_python(
                await fetch_in_chunks(
                    values,
                    lambda chunk: database_rows.DeletedVerificationTokenRowsRepository(
                        self._prisma_client
                    ).records_by_token_in(chunk),
                ),
            )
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
        offset: Final = (page - 1) * page_size
        repository: Final = database_rows.DailyActivityRowsRepository(self._prisma_client)
        filters: Final = ActivityFilters(scope)
        if scope.table is DailyActivityTable.CUSTOMER and scope.team_ids is not None:
            result: Final = _CUSTOMER_DAILY_ROWS_ADAPTER.validate_python(
                await repository.customer_rows(filters, offset, page_size)
            )[0]
            return DailyRowsPage(total_count=result.total_count, rows=result.rows)
        count, rows = await asyncio.gather(
            repository.daily_count(filters),
            repository.daily_page(filters, page_size, offset),
        )
        return DailyRowsPage(total_count=count, rows=rows)

    async def customer_team_spend(
        self, scope: DailyActivityScope, *, row_ids: tuple[str, ...] | None = None
    ) -> tuple[CustomerTeamRollupRow, ...]:
        return _CUSTOMER_TEAM_ADAPTER.validate_python(
            await database_rows.DailyActivityRowsRepository(self._prisma_client).customer_teams(
                ActivityFilters(scope), row_ids
            )
        )
