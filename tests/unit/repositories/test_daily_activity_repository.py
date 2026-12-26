import asyncio
from collections.abc import Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import ValidationError

from litellm import constants
from litellm.proxy.db.log_db_metrics import record_db_io
from litellm.repositories.daily_activity_repository import DailyActivityRepository
from litellm.repositories.daily_activity_sql import (
    ExportCursor,
    build_cache_leakage_keys_sql,
    build_entity_rollup_sql,
    build_export_sql,
    build_key_page_sql,
    build_key_search_sql,
    build_model_top_keys_sql,
    build_user_page_sql,
)
from litellm.types.repositories.daily_activity import (
    DailyActivityScope,
    DailyActivityTable,
    ExportType,
    KeyMetadataRow,
    KeyPage,
    KeySpendRow,
    SpendLogsWindow,
    UserMetadataRow,
    UserPage,
    UserSpendRow,
)


@dataclass(frozen=True, slots=True)
class _FakeVerificationToken:
    token: str
    key_alias: str | None
    team_id: str | None
    user_id: str | None
    metadata: object | None


@dataclass(frozen=True, slots=True)
class _FakeDeletedVerificationToken(_FakeVerificationToken):
    deleted_at: datetime


def _scope(
    *,
    table: DailyActivityTable = DailyActivityTable.USER,
    entity_ids: tuple[str, ...] | None = ("user-1",),
    api_keys: tuple[str, ...] | None = None,
    exclude_entity_ids: tuple[str, ...] = (),
    model: str | None = None,
) -> DailyActivityScope:
    entity_field: Final = {
        DailyActivityTable.USER: "user_id",
        DailyActivityTable.TEAM: "team_id",
        DailyActivityTable.TAG: "tag",
        DailyActivityTable.ORGANIZATION: "organization_id",
        DailyActivityTable.CUSTOMER: "end_user_id",
        DailyActivityTable.AGENT: "agent_id",
    }[table]
    return DailyActivityScope(
        table=table,
        entity_id_field=entity_field,
        entity_ids=entity_ids,
        exclude_entity_ids=exclude_entity_ids,
        api_keys=api_keys,
        start_date="2026-01-01",
        end_date="2026-01-31",
        model=model,
        timezone_offset_minutes=None,
    )


def _key_spend_row(api_key: str) -> dict[str, object]:
    return {
        "api_key": api_key,
        "spend": 1.0,
        "prompt_tokens": 10,
        "completion_tokens": 2,
        "total_tokens": 12,
        "api_requests": 1,
        "successful_requests": 1,
        "failed_requests": 0,
        "cache_read_input_tokens": 3,
        "cache_creation_input_tokens": 1,
    }


def _user_spend_row(user_id: str | None, **overrides: object) -> dict[str, object]:
    return {
        "user_id": user_id,
        "spend": 1.0,
        "prompt_tokens": 10,
        "completion_tokens": 2,
        "total_tokens": 12,
        "api_requests": 1,
        "successful_requests": 1,
        "failed_requests": 0,
        **overrides,
    }


def _export_row(api_key: str | None) -> dict[str, object]:
    return {
        "date": "2026-01-01",
        "entity_id": "user-1",
        "entity_alias": None,
        "api_key": api_key,
        "key_alias": None,
        "user_id": None,
        "user_email": None,
        "model": None,
        "spend": 1.0,
        "flat_cost": 0.0,
        "prompt_tokens": 10,
        "completion_tokens": 2,
        "api_requests": 1,
        "successful_requests": 1,
        "failed_requests": 0,
        "cache_read_input_tokens": 3,
        "cache_creation_input_tokens": 1,
        "key_metadata": {},
        "user_metadata": {},
    }


class _FakeTable:
    def __init__(self, rows: Sequence[object] = ()) -> None:
        self.rows: Final = tuple(rows)
        self.find_many_calls: list[Mapping[str, object]] = []
        self.count_calls: list[Mapping[str, object]] = []
        self.pagination_calls: list[tuple[int | None, int | None, tuple[Mapping[str, str], ...] | None]] = []

    async def find_many(
        self,
        *,
        where: Mapping[str, object],
        skip: int | None = None,
        take: int | None = None,
        order: tuple[Mapping[str, str], ...] | None = None,
    ) -> tuple[object, ...]:
        self.find_many_calls.append(where)
        self.pagination_calls.append((skip, take, order))
        if "token" not in where:
            return self.rows
        token_filter: Final = where["token"]
        if not isinstance(token_filter, Mapping):
            return ()
        token_values: Final = token_filter.get("in")
        if not isinstance(token_values, list):
            return ()
        return tuple(row for row in self.rows if isinstance(row, _FakeVerificationToken) and row.token in token_values)

    async def count(self, *, where: Mapping[str, object]) -> int:
        self.count_calls.append(where)
        return len(self.rows)


class _FailingTable(_FakeTable):
    def __init__(self, failure: str) -> None:
        super().__init__()
        self.failure: Final = failure

    async def find_many(
        self,
        *,
        where: Mapping[str, object],
        skip: int | None = None,
        take: int | None = None,
        order: tuple[Mapping[str, str], ...] | None = None,
    ) -> tuple[object, ...]:
        raise RuntimeError(f"{self.failure}: {where!r} {skip!r} {take!r} {order!r}")


class _FakeDatabase:
    def __init__(self, responses: Sequence[Sequence[Mapping[str, object]] | None] = ()) -> None:
        self.responses = tuple(responses)
        self.query_calls: list[tuple[str, tuple[object, ...]]] = []
        self.litellm_usertable = _FakeTable()
        self.litellm_verificationtoken = _FakeTable()
        self.litellm_deletedverificationtoken = _FakeTable()
        self.litellm_dailyuserspend = _FakeTable()
        self.litellm_dailyteamspend = _FakeTable()
        self.litellm_dailytagspend = _FakeTable()
        self.litellm_dailyorganizationspend = _FakeTable()
        self.litellm_dailyenduserspend = _FakeTable()
        self.litellm_dailyagentspend = _FakeTable()

    async def query_raw(self, query: str, *params: object) -> Sequence[Mapping[str, object]] | None:
        self.query_calls.append((query, params))
        response_index: Final = len(self.query_calls) - 1
        if response_index >= len(self.responses):
            return ()
        return self.responses[response_index]


class _FakePrismaClient:
    def __init__(self, database: _FakeDatabase) -> None:
        self.db: Final = database


class _ProxyReads:
    def __init__(self) -> None:
        self.recovery_calls: list[tuple[Mapping[str, KeyMetadataRow], frozenset[str], SpendLogsWindow | None]] = []

    async def recover_key_metadata(
        self,
        resolved: Mapping[str, KeyMetadataRow],
        api_keys: frozenset[str],
        window: SpendLogsWindow | None,
    ) -> Mapping[str, KeyMetadataRow]:
        self.recovery_calls.append((resolved, api_keys, window))
        return resolved


def _repository(
    database: _FakeDatabase, proxy_reads: _ProxyReads | None = None
) -> tuple[DailyActivityRepository, _ProxyReads]:
    reads: Final = proxy_reads if proxy_reads is not None else _ProxyReads()
    return DailyActivityRepository(_FakePrismaClient(database), proxy_reads=reads), reads


@pytest.mark.asyncio
async def test_key_methods_send_builder_queries_with_caller_limits() -> None:
    database = _FakeDatabase(((_key_spend_row("key-a"),), (_key_spend_row("key-b"),), (_key_spend_row("key-c"),)))
    repository, _ = _repository(database)
    scope = _scope()

    assert await repository.search_keys(scope, search="key", limit=2) == ("key-a",)
    model_keys: Final = await repository.model_top_keys(scope, model_group="model-a", by_model_group=True, limit=2)
    leakage_keys: Final = await repository.cache_leakage_keys(scope, limit=2)

    assert tuple(row.api_key for row in model_keys) == ("key-b",)
    assert tuple(row.api_key for row in leakage_keys) == ("key-c",)
    assert model_keys[0].spend == 1.0
    assert leakage_keys[0].prompt_tokens - leakage_keys[0].cache_read_input_tokens == 7
    assert database.query_calls == [
        (
            build_key_search_sql(scope, search="key", limit=2).sql,
            build_key_search_sql(scope, search="key", limit=2).params,
        ),
        (
            build_model_top_keys_sql(scope, model_group="model-a", by_model_group=True, limit=2).sql,
            build_model_top_keys_sql(scope, model_group="model-a", by_model_group=True, limit=2).params,
        ),
        (
            build_cache_leakage_keys_sql(scope, limit=2).sql,
            build_cache_leakage_keys_sql(scope, limit=2).params,
        ),
    ]


@pytest.mark.asyncio
async def test_key_page_maps_rows_and_keeps_total_for_an_empty_page() -> None:
    database = _FakeDatabase(
        (
            ({"total_api_keys": 2, **_key_spend_row("key-a")},),
            ({"total_api_keys": 2, "api_key": None},),
        )
    )
    repository, _ = _repository(database)
    scope = _scope()

    first_page: Final = await repository.key_page(scope, offset=0, limit=1)
    empty_page: Final = await repository.key_page(scope, offset=2, limit=1)

    assert first_page == KeyPage(
        rows=(
            KeySpendRow(
                api_key="key-a",
                spend=1.0,
                prompt_tokens=10,
                completion_tokens=2,
                total_tokens=12,
                api_requests=1,
                successful_requests=1,
                failed_requests=0,
                cache_read_input_tokens=3,
                cache_creation_input_tokens=1,
            ),
        ),
        total_api_keys=2,
    )
    assert empty_page == KeyPage(rows=(), total_api_keys=2)
    assert database.query_calls == [
        (
            build_key_page_sql(scope, offset=0, limit=1).sql,
            build_key_page_sql(scope, offset=0, limit=1).params,
        ),
        (
            build_key_page_sql(scope, offset=2, limit=1).sql,
            build_key_page_sql(scope, offset=2, limit=1).params,
        ),
    ]


@pytest.mark.asyncio
async def test_user_page_maps_rows_and_keeps_total_for_an_empty_page() -> None:
    database: Final = _FakeDatabase(
        (
            ({"total_users": 2, **_user_spend_row("user-a")},),
            ({"total_users": 2, "user_id": None},),
        )
    )
    repository, _ = _repository(database)
    scope: Final = _scope()

    first_page: Final = await repository.user_page(scope, offset=0, limit=1)
    empty_page: Final = await repository.user_page(scope, offset=2, limit=1)

    assert first_page == UserPage(
        rows=(
            UserSpendRow(
                user_id="user-a",
                spend=1.0,
                prompt_tokens=10,
                completion_tokens=2,
                total_tokens=12,
                api_requests=1,
                successful_requests=1,
                failed_requests=0,
            ),
        ),
        total_users=2,
    )
    assert empty_page == UserPage(rows=(), total_users=2)
    assert database.query_calls == [
        (
            build_user_page_sql(scope, offset=0, limit=1).sql,
            build_user_page_sql(scope, offset=0, limit=1).params,
        ),
        (
            build_user_page_sql(scope, offset=2, limit=1).sql,
            build_user_page_sql(scope, offset=2, limit=1).params,
        ),
    ]


@pytest.mark.asyncio
async def test_user_page_keeps_null_and_empty_user_id_rows() -> None:
    database: Final = _FakeDatabase(
        (
            (
                {"total_users": 1, **_user_spend_row(None, spend=0.0, prompt_tokens=0)},
                {"total_users": 1, **_user_spend_row("", api_requests=0)},
            ),
        )
    )
    repository, _ = _repository(database)

    page: Final = await repository.user_page(_scope(), offset=0, limit=50)

    assert page == UserPage(
        rows=(
            UserSpendRow(
                user_id=None,
                spend=0.0,
                prompt_tokens=0,
                completion_tokens=2,
                total_tokens=12,
                api_requests=1,
                successful_requests=1,
                failed_requests=0,
            ),
            UserSpendRow(
                user_id=None,
                spend=1.0,
                prompt_tokens=10,
                completion_tokens=2,
                total_tokens=12,
                api_requests=0,
                successful_requests=1,
                failed_requests=0,
            ),
        ),
        total_users=1,
    )


@pytest.mark.asyncio
async def test_user_page_rejects_limits_outside_bounds() -> None:
    database: Final = _FakeDatabase()
    repository, _ = _repository(database)

    with pytest.raises(ValueError, match="limit"):
        await repository.user_page(_scope(), offset=0, limit=0)
    with pytest.raises(ValueError, match="limit"):
        await repository.user_page(_scope(), offset=0, limit=constants.USAGE_USER_PAGE_MAX + 1)
    with pytest.raises(ValueError, match="offset"):
        await repository.user_page(_scope(), offset=-1, limit=1)
    assert database.query_calls == []


@dataclass(frozen=True, slots=True)
class _FakeUserRow:
    user_id: str
    user_email: str | None
    user_alias: str | None


@pytest.mark.asyncio
async def test_user_metadata_resolves_email_and_alias_in_one_lookup() -> None:
    database: Final = _FakeDatabase()
    database.litellm_usertable = _FakeTable(
        (
            _FakeUserRow(user_id="user-a", user_email="a@example.test", user_alias="alias-a"),
            _FakeUserRow(user_id="user-b", user_email=None, user_alias=None),
        )
    )
    repository, _ = _repository(database)

    metadata: Final = await repository.user_metadata(frozenset(("user-a", "user-b", "user-missing")))

    assert metadata == {
        "user-a": UserMetadataRow(user_email="a@example.test", user_alias="alias-a"),
        "user-b": UserMetadataRow(user_email=None, user_alias=None),
    }
    assert len(database.litellm_usertable.find_many_calls) == 1
    assert await repository.user_metadata(frozenset()) == {}
    assert len(database.litellm_usertable.find_many_calls) == 1


@pytest.mark.asyncio
async def test_key_methods_reject_limits_outside_bounds() -> None:
    database: Final = _FakeDatabase()
    repository, _ = _repository(database)

    with pytest.raises(ValueError, match="limit"):
        await repository.search_keys(_scope(), search="key", limit=0)
    with pytest.raises(ValueError, match="limit"):
        await repository.model_top_keys(_scope(), model_group="model-a", by_model_group=False, limit=0)
    with pytest.raises(ValueError, match="limit"):
        await repository.cache_leakage_keys(_scope(), limit=0)
    with pytest.raises(ValueError, match="limit"):
        await repository.search_keys(_scope(), search="key", limit=constants.USAGE_KEY_SEARCH_MAX + 1)
    with pytest.raises(ValueError, match="limit"):
        await repository.model_top_keys(
            _scope(), model_group="model-a", by_model_group=False, limit=constants.USAGE_MODEL_TOP_KEYS_MAX + 1
        )
    with pytest.raises(ValueError, match="limit"):
        await repository.cache_leakage_keys(_scope(), limit=constants.USAGE_CACHE_LEAKAGE_KEYS_MAX + 1)
    assert database.query_calls == []


@pytest.mark.asyncio
async def test_key_spend_validation_rejects_malformed_rows() -> None:
    repository, _ = _repository(_FakeDatabase((({"api_key": "missing-metrics"},),)))

    with pytest.raises(ValidationError):
        await repository.search_keys(_scope(), search="key", limit=1)


@pytest.mark.asyncio
async def test_key_metadata_prefers_active_rows_and_recovers_all_requested_keys() -> None:
    database: Final = _FakeDatabase()
    active: Final = _FakeVerificationToken(
        token="active",
        key_alias="current",
        team_id="team-active",
        user_id="user-active",
        metadata={"tags": ["production", "internal"]},
    )
    deleted_active_duplicate: Final = _FakeDeletedVerificationToken(
        token="active",
        key_alias="stale",
        team_id="team-stale",
        user_id="user-stale",
        metadata={"tags": []},
        deleted_at=datetime(2026, 1, 3, tzinfo=timezone.utc),
    )
    deleted_older: Final = _FakeDeletedVerificationToken(
        token="deleted",
        key_alias="older",
        team_id=None,
        user_id=None,
        metadata={"tags": "invalid"},
        deleted_at=datetime(2026, 1, 2, tzinfo=timezone.utc),
    )
    deleted_newer: Final = _FakeDeletedVerificationToken(
        token="deleted",
        key_alias="newer",
        team_id=None,
        user_id=None,
        metadata={"tags": ["archived"]},
        deleted_at=datetime(2026, 1, 4, tzinfo=timezone.utc),
    )
    malformed_non_list: Final = _FakeVerificationToken(
        token="malformed-non-list",
        key_alias=None,
        team_id=None,
        user_id=None,
        metadata={"tags": "invalid"},
    )
    malformed_list: Final = _FakeVerificationToken(
        token="malformed-list",
        key_alias=None,
        team_id=None,
        user_id=None,
        metadata={"tags": [1]},
    )
    database.litellm_verificationtoken = _FakeTable((active, malformed_non_list, malformed_list))
    database.litellm_deletedverificationtoken = _FakeTable((deleted_active_duplicate, deleted_older, deleted_newer))
    proxy_reads: Final = _ProxyReads()
    repository, _ = _repository(database, proxy_reads)
    window: Final = (datetime(2026, 1, 1), datetime(2026, 2, 1))
    requested: Final = frozenset(("active", "deleted", "malformed-non-list", "malformed-list", "unresolved"))

    result = await repository.key_metadata(requested, window)

    assert result["active"] == KeyMetadataRow(
        api_key="active",
        key_alias="current",
        team_id="team-active",
        user_id="user-active",
        user_email=None,
        key_exists=True,
        tags=("production", "internal"),
    )
    assert result["deleted"].key_alias == "newer"
    assert result["deleted"].key_exists is False
    assert result["deleted"].tags == ("archived",)
    assert result["malformed-non-list"].tags == ()
    assert result["malformed-list"].tags == ()
    assert len(database.litellm_deletedverificationtoken.find_many_calls) == 1
    assert set(database.litellm_deletedverificationtoken.find_many_calls[0]["token"]["in"]) == {
        "deleted",
        "unresolved",
    }
    assert proxy_reads.recovery_calls == [
        (
            result,
            requested,
            window,
        )
    ]


@pytest.mark.asyncio
async def test_key_metadata_continues_with_active_rows_when_deleted_lookup_fails() -> None:
    database = _FakeDatabase()
    active: Final = _FakeVerificationToken(
        token="active",
        key_alias="current",
        team_id=None,
        user_id=None,
        metadata={"tags": []},
    )
    database.litellm_verificationtoken = _FakeTable((active,))
    database.litellm_deletedverificationtoken = _FailingTable("deleted token query failed")
    repository, proxy_reads = _repository(database)

    result = await repository.key_metadata(frozenset(("active", "deleted")), None)

    assert result["active"].key_alias == "current"
    assert tuple(proxy_reads.recovery_calls[0][0]) == ("active",)
    assert proxy_reads.recovery_calls[0][1] == frozenset(("active", "deleted"))


@pytest.mark.asyncio
async def test_key_metadata_empty_set_does_not_query_tables() -> None:
    database = _FakeDatabase()
    repository, proxy_reads = _repository(database)

    assert await repository.key_metadata(frozenset(), None) == {}
    assert database.litellm_verificationtoken.find_many_calls == []
    assert proxy_reads.recovery_calls == []


@pytest.mark.asyncio
async def test_key_metadata_propagates_active_token_lookup_failures() -> None:
    database = _FakeDatabase()
    database.litellm_verificationtoken = _FailingTable("active token query failed")
    repository, _ = _repository(database)

    with pytest.raises(RuntimeError, match="active token query failed"):
        await repository.key_metadata(frozenset(("active",)), None)

    assert database.litellm_deletedverificationtoken.find_many_calls == []


@pytest.mark.asyncio
async def test_empty_report_keeps_independent_query_events_when_guardrail_read_fails() -> None:
    from prisma.errors import PrismaError

    transaction: Final = MagicMock()
    transaction.query_raw = AsyncMock(side_effect=(None, None, PrismaError("guardrail read failed")))
    transaction.execute_raw = AsyncMock(side_effect=lambda *_: record_db_io())
    client: Final = MagicMock()
    client.read_db.tx.return_value.__aenter__.return_value = transaction
    hooks: Final = MagicMock(async_service_success_hook=AsyncMock(), async_service_failure_hook=AsyncMock())
    repository: Final = DailyActivityRepository(client, proxy_reads=_ProxyReads())
    with patch("litellm.proxy.proxy_server.proxy_logging_obj", MagicMock(service_logging_obj=hooks)):
        snapshot: Final = await repository.report_snapshot(
            _scope(), api_key_limit=1, include_entity_breakdown=True, include_guardrails=True
        )
        await asyncio.sleep(0)

    assert not snapshot.groups.pages
    assert snapshot.entities is not None and not snapshot.entities.pages
    assert snapshot.guardrails is None
    events: Final = tuple(call.kwargs["event_metadata"] for call in hooks.async_service_success_hook.await_args_list)
    assert tuple(event for event in events if "table_name" in event) == (
        {"table_name": "LiteLLM_DailyUserSpend"},
        {"table_name": "LiteLLM_DailyUserSpend"},
    )
    hooks.async_service_failure_hook.assert_awaited_once()
    assert hooks.async_service_failure_hook.await_args.kwargs["event_metadata"] == {
        "table_name": "LiteLLM_DailyGuardrailUsageUnits"
    }


class _PgReportTransaction:
    """Postgres transaction behind Prisma, rejecting isolation changes after its pooled-mode preamble."""

    def __init__(self, *, pooled: bool) -> None:
        self.pooled: Final = pooled
        self.statements: list[str] = []
        self.isolation_level: str = "read committed"
        self.read_only: bool = False

    async def execute_raw(self, query: str, *args: object) -> int:
        has_prior_query: Final = self.pooled or bool(self.statements)
        normalized: Final = " ".join(query.upper().split())
        self.statements.append(query)
        if normalized.startswith("SET TRANSACTION ISOLATION LEVEL"):
            if has_prior_query:
                raise RuntimeError("SET TRANSACTION ISOLATION LEVEL must be called before any query")
            levels: Final = normalized.removeprefix("SET TRANSACTION ISOLATION LEVEL").strip()
            self.isolation_level = levels.split(",")[0].lower()
            self.read_only = normalized.endswith("READ ONLY")
        elif normalized == "SET TRANSACTION READ ONLY":
            self.read_only = True
        return 0

    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]:
        self.statements.append(query)
        return ()


class _PgReportTransactionContext(AbstractAsyncContextManager[_PgReportTransaction]):
    def __init__(self, transaction: _PgReportTransaction) -> None:
        self.transaction: Final = transaction

    async def __aenter__(self) -> _PgReportTransaction:
        return self.transaction

    async def __aexit__(self, *exc_info: object) -> None:
        return None


class _PgReportReadConnection:
    def __init__(self, transaction: _PgReportTransaction) -> None:
        self.transaction: Final = transaction

    def tx(self, *, max_wait: timedelta, timeout: timedelta) -> AbstractAsyncContextManager[_PgReportTransaction]:
        return _PgReportTransactionContext(self.transaction)


class _PgReportPrismaClient:
    def __init__(self, transaction: _PgReportTransaction) -> None:
        self.read_db: Final = _PgReportReadConnection(transaction)
        self.db: Final = _FakeDatabase()


@pytest.mark.asyncio
async def test_report_snapshot_succeeds_when_prisma_runs_in_pgbouncer_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://user@localhost:5432/litellm?pgbouncer=true")
    monkeypatch.delenv("DATABASE_URL_READ_REPLICA", raising=False)
    monkeypatch.delenv("LITELLM_PGBOUNCER_POOLED_DATABASE_URL", raising=False)
    transaction: Final = _PgReportTransaction(pooled=True)
    repository: Final = DailyActivityRepository(_PgReportPrismaClient(transaction), proxy_reads=_ProxyReads())
    hooks: Final = MagicMock(async_service_success_hook=AsyncMock(), async_service_failure_hook=AsyncMock())
    with patch("litellm.proxy.proxy_server.proxy_logging_obj", MagicMock(service_logging_obj=hooks)):
        snapshot: Final = await repository.report_snapshot(
            _scope(), api_key_limit=1, include_entity_breakdown=False, include_guardrails=False
        )
    assert not snapshot.groups.pages
    assert transaction.read_only


@pytest.mark.asyncio
async def test_report_snapshot_uses_pooled_statement_for_a_pgbouncer_read_replica(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://user@localhost:5432/litellm")
    monkeypatch.setenv("DATABASE_URL_READ_REPLICA", "postgresql://user@localhost:5432/litellm?pgbouncer=true")
    monkeypatch.delenv("LITELLM_PGBOUNCER_POOLED_DATABASE_URL", raising=False)
    transaction: Final = _PgReportTransaction(pooled=True)
    repository: Final = DailyActivityRepository(_PgReportPrismaClient(transaction), proxy_reads=_ProxyReads())
    hooks: Final = MagicMock(async_service_success_hook=AsyncMock(), async_service_failure_hook=AsyncMock())
    with patch("litellm.proxy.proxy_server.proxy_logging_obj", MagicMock(service_logging_obj=hooks)):
        snapshot: Final = await repository.report_snapshot(
            _scope(), api_key_limit=1, include_entity_breakdown=False, include_guardrails=False
        )
    assert not snapshot.groups.pages
    assert transaction.read_only


@pytest.mark.asyncio
async def test_report_snapshot_keeps_repeatable_read_without_pgbouncer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://user@localhost:5432/litellm")
    monkeypatch.delenv("DATABASE_URL_READ_REPLICA", raising=False)
    monkeypatch.delenv("LITELLM_PGBOUNCER_POOLED_DATABASE_URL", raising=False)
    transaction: Final = _PgReportTransaction(pooled=False)
    repository: Final = DailyActivityRepository(_PgReportPrismaClient(transaction), proxy_reads=_ProxyReads())
    hooks: Final = MagicMock(async_service_success_hook=AsyncMock(), async_service_failure_hook=AsyncMock())
    with patch("litellm.proxy.proxy_server.proxy_logging_obj", MagicMock(service_logging_obj=hooks)):
        snapshot: Final = await repository.report_snapshot(
            _scope(), api_key_limit=1, include_entity_breakdown=False, include_guardrails=False
        )
    assert not snapshot.groups.pages
    assert transaction.read_only
    assert transaction.isolation_level == "repeatable read"


@pytest.mark.asyncio
async def test_aggregated_normalizes_a_null_raw_query_result() -> None:
    database = _FakeDatabase((None,))
    repository, _ = _repository(database)

    result = await repository.aggregated(
        _scope(), include_entity_breakdown=False, api_key_limit=constants.USAGE_TOP_API_KEYS_DEFAULT
    )

    assert result.grouping_rows == ()
    assert result.entity_rows is None
    assert result.distinct_api_keys == 0
    assert len(database.query_calls) == 1


@pytest.mark.asyncio
async def test_aggregated_passes_api_key_limit_to_entity_rollup_query() -> None:
    database = _FakeDatabase(((), ()))
    repository, _ = _repository(database)
    scope = _scope(table=DailyActivityTable.TEAM)

    result = await repository.aggregated(scope, include_entity_breakdown=True, api_key_limit=3)

    assert result.entity_rows == ()
    assert database.query_calls[1] == (
        build_entity_rollup_sql(scope, api_key_limit=3).sql,
        build_entity_rollup_sql(scope, api_key_limit=3).params,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("table", "entity_field"),
    [
        (DailyActivityTable.USER, "user_id"),
        (DailyActivityTable.TEAM, "team_id"),
        (DailyActivityTable.TAG, "tag"),
        (DailyActivityTable.ORGANIZATION, "organization_id"),
        (DailyActivityTable.CUSTOMER, "end_user_id"),
        (DailyActivityTable.AGENT, "agent_id"),
    ],
)
async def test_daily_rows_selects_the_table_and_applies_filters_and_pagination(
    table: DailyActivityTable, entity_field: str
) -> None:
    database = _FakeDatabase()
    repository, _ = _repository(database)
    scope = _scope(
        table=table,
        entity_ids=("entity-1",),
        exclude_entity_ids=("excluded-1",),
        api_keys=("key-1",),
        model="model-1",
    )

    result = await repository.daily_rows(scope, page=3, page_size=2)

    expected_where: Final = {
        "date": {"gte": "2026-01-01", "lte": "2026-01-31"},
        entity_field: {"in": ["entity-1"]},
        "OR": [{entity_field: None}, {entity_field: {"not": {"in": ["excluded-1"]}}}],
        "model": "model-1",
        "api_key": {"in": ["key-1"]},
    }
    tables: Final = {
        DailyActivityTable.USER: database.litellm_dailyuserspend,
        DailyActivityTable.TEAM: database.litellm_dailyteamspend,
        DailyActivityTable.TAG: database.litellm_dailytagspend,
        DailyActivityTable.ORGANIZATION: database.litellm_dailyorganizationspend,
        DailyActivityTable.CUSTOMER: database.litellm_dailyenduserspend,
        DailyActivityTable.AGENT: database.litellm_dailyagentspend,
    }
    selected_table: Final = tables[table]

    assert result.total_count == 0
    assert result.rows == ()
    assert selected_table.count_calls == [expected_where]
    assert selected_table.find_many_calls == [expected_where]
    assert selected_table.pagination_calls == [(4, 2, ({"date": "desc"}, {"id": "asc"}))]
    assert sum(len(daily_table.find_many_calls) for daily_table in tables.values()) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("empty", (False, True))
async def test_customer_team_page_returns_loaded_metrics_and_retains_count_on_empty_pages(empty: bool) -> None:
    stored: Final = {
        **_key_spend_row("key-a"),
        "id": "row-a",
        "end_user_id": "customer-a",
        "date": "2026-01-01",
        "compression_saved_tokens": 2,
        "compression_savings_spend": 0.5,
        "prompt_caching_savings_spend": 0.25,
        "gateway_injected_caching_savings_spend": 0.125,
        "autorouter_savings_spend": 0.0,
        "guardrail_spend": 0.0,
        "customer_margin_spend": 0.0,
        "total_response_time_ms": 10,
        "timed_requests": 1,
        "created_at": "2026-01-01T00:00:00Z",
        "updated_at": "2026-01-01T00:00:00Z",
    }
    database: Final = _FakeDatabase((({"total_count": 33000, "rows": [] if empty else [stored]},),))
    repository, _ = _repository(database)
    scope: Final = replace(_scope(table=DailyActivityTable.CUSTOMER), team_ids=("team-a",))

    result: Final = await repository.daily_rows(scope, page=3301 if empty else 1, page_size=10)

    assert result.total_count == 33000
    assert tuple((row.id, row.api_key, row.spend, row.prompt_tokens) for row in result.rows) == (
        () if empty else (("row-a", "key-a", 1.0, 10),)
    )


@pytest.mark.asyncio
async def test_daily_rows_exclusion_without_entity_filter_keeps_null_entity_rows() -> None:
    database = _FakeDatabase()
    repository, _ = _repository(database)
    scope = _scope(table=DailyActivityTable.TEAM, entity_ids=None, exclude_entity_ids=("litellm-dashboard",))

    await repository.daily_rows(scope, page=1, page_size=10)

    expected_where: Final = {
        "date": {"gte": "2026-01-01", "lte": "2026-01-31"},
        "OR": [{"team_id": None}, {"team_id": {"not": {"in": ["litellm-dashboard"]}}}],
    }
    assert database.litellm_dailyteamspend.count_calls == [expected_where]
    assert database.litellm_dailyteamspend.find_many_calls == [expected_where]


@pytest.mark.asyncio
async def test_export_redacts_credential_named_values_inside_metadata_objects() -> None:
    database: Final = _FakeDatabase(
        (
            (
                {
                    **_export_row("key-1"),
                    "key_metadata": {
                        "cost_center": "cc-1",
                        "cost_center_api_key": "sk-cost-1234567890",
                        "api_key": "sk-live-1234567890",
                        "webhook": {"url": "https://hooks.example", "auth_token": "t0k3n", "clientSecret": "cs"},
                        "owners": [{"name": "ops", "password": "pw"}],
                        "scim_roles": ["admin"],
                        "langfuse": {"apiKey": "lf", "logging": [{"callback_vars": {"langfuse_secret_key": "s"}}]},
                        "OpenAIAPIKey": "sk-acronym",
                        "apikey": "sk-unseparated",
                        "APIKEY": "sk-upper",
                        "passwd": "pw-short",
                    },
                    "user_metadata": {
                        "department": "research",
                        "github_token": "ghp_secret",
                        "logging": [{"callback_name": "langfuse"}],
                        "profile": {"scim_enterprise": {"employeeNumber": "E-1"}, "team": "ops"},
                    },
                },
                {**_export_row("key-2"), "key_metadata": {}, "user_metadata": {}},
            ),
        )
    )
    repository, _ = _repository(database)

    rows: Final = [row async for row in repository.export_rows(_scope(), export_type=ExportType.DAILY_WITH_KEYS)]

    assert rows[0].key_metadata == {
        "cost_center": "cc-1",
        "cost_center_api_key": "REDACTED",
        "api_key": "REDACTED",
        "webhook": {"url": "https://hooks.example", "auth_token": "REDACTED", "clientSecret": "REDACTED"},
        "owners": [{"name": "ops", "password": "REDACTED"}],
        "langfuse": {"apiKey": "REDACTED"},
        "OpenAIAPIKey": "REDACTED",
        "apikey": "REDACTED",
        "APIKEY": "REDACTED",
        "passwd": "REDACTED",
    }
    assert rows[0].user_metadata == {
        "department": "research",
        "github_token": "REDACTED",
        "profile": {"team": "ops"},
    }
    assert (rows[1].key_metadata, rows[1].user_metadata) == ({}, {})


async def _exported_key_metadata(key_metadata: Mapping[str, object]) -> Mapping[str, object]:
    database: Final = _FakeDatabase((({**_export_row("key-1"), "key_metadata": key_metadata, "user_metadata": {}},),))
    repository, _ = _repository(database)
    rows: Final = [row async for row in repository.export_rows(_scope(), export_type=ExportType.DAILY_WITH_KEYS)]
    return rows[0].key_metadata


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key",
    [
        "apiKeys",
        "secrets",
        "tokens",
        "passphrase",
        "bearer",
        "jwt",
        "slackWebhookUrl",
        "connectionString",
        "database_url",
        "sentry_dsn",
    ],
)
async def test_export_redacts_credential_named_values_the_masker_names_miss(key: str) -> None:
    assert await _exported_key_metadata({key: "opaque-value", "team": "ops"}) == {key: "REDACTED", "team": "ops"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "value",
    [
        "sk-proj-1234567890abcdef",
        "rotate sk-abc123456789 next week",
        "sk_live_abcdef1234567890",
        "Bearer abc.def.ghi",
        "basic dXNlcjpwYXNz",
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.sig",
        "postgres://admin:pw@db.internal:5432/app",
        "redis://:pw@cache.internal:6379/1",
        "Postgresql://admin:hunter2secret@db.internal/app",
        "HTTPS://user:pw@internal.example.com",
        "curl -H 'Authorization: Bearer abcdefghijklmnop1234' https://api.example.com",
        "authorization=Basic dXNlcjpwYXNz",
        '{"Authorization": "Bearer opaque-token-value"}',
        "{'authorization': 'Basic dXNlcjpwYXNz'}",
        "Bearer opaque-token-value ",
        "id_AKIAIOSFODNN7EXAMPLE",
        "stripe_sk_live_abcdef1234567890",
        "my_sk-abc123def456ghi",
        "my_ghp_abcdefghijklmnopqrstuvwxyz0123",
        "x_eyJhbGciOiJIUzI1NiJ9abc",
        "HTTPS://hooks.slack.com/services/T000/B000/XXXX",
        "http://hooks.slack.com/services/T000/B000/XXXX",
        "https://canary.discord.com/api/webhooks/1/abc",
        "https://discord.com/api/v10/webhooks/1/abc",
        "x_authorization: Bearer opaque-token-value",
        '{"h": "{\\"Authorization\\": \\"Bearer opaque-token-value\\"}"}',
        "postgres://app:" + "p" * 300 + "@db.internal/app",
        "postgres://" + "u" * 300 + ":pw@db.internal/app",
        "https://hooks.slack.com/services/T000/B000/XXXX",
        "https://discord.com/api/webhooks/1/abc",
        "AKIAIOSFODNN7EXAMPLE",
        "ghp_abcdefghijklmnopqrstuvwxyz0123",
        "xoxb-1234567890-abcdef",
    ],
)
async def test_export_redacts_credential_shaped_values_under_any_key_and_in_lists(value: str) -> None:
    exported: Final = await _exported_key_metadata({"note": value, "owners": [value, "ops"]})

    assert exported == {"note": "REDACTED", "owners": ["REDACTED", "ops"]}


@pytest.mark.asyncio
@pytest.mark.timeout(5)
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("sk-" * 50_000, "sk-" * 50_000),
        ("eyJ-" * 30_000, "REDACTED"),
        ("a." * 60_000, "a." * 60_000),
        ("x://:" * 24_000, "x://:" * 24_000),
        ("a://:" + "p" * 200_000, "a://:" + "p" * 200_000),
    ],
    ids=["sk-run", "jwt-run", "url-scheme-run", "url-userinfo-run", "url-password-run"],
)
async def test_export_scans_long_adversarial_metadata_in_linear_time(value: str, expected: str) -> None:
    assert await _exported_key_metadata({"note": value}) == {"note": expected}


@pytest.mark.asyncio
async def test_export_keeps_ordinary_metadata_that_only_resembles_credentials() -> None:
    metadata: Final = {
        "team": "sk-team",
        "tags": ["skunkworks", "task-runner-2024", "basic plan", "bearer of news"],
        "max_tokens": 4096,
        "token_budget": None,
        "docs": "https://user@docs.example.com/guide",
        "dashboard": "https://grafana.example.com:3000/d/abc",
        "webhook": {"url": "https://hooks.example", "enabled": True},
        "cost_center": "cc-1234567890",
        "review": "risk-assessment-2024",
        "quota": "disk-quota-1234567890",
    }

    assert await _exported_key_metadata(metadata) == metadata


@pytest.mark.asyncio
async def test_export_is_lazy_and_uses_the_last_row_as_the_next_cursor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(constants, "USAGE_EXPORT_BATCH_SIZE", 2)
    database = _FakeDatabase(
        (
            (_export_row("key-1"), _export_row("key-2")),
            (_export_row("key-3"), _export_row("key-4")),
            (_export_row("key-5"),),
        )
    )
    repository, _ = _repository(database)
    rows = repository.export_rows(_scope(), export_type=ExportType.DAILY_WITH_KEYS)

    assert database.query_calls == []
    assert (await rows.__anext__()).api_key == "key-1"
    assert len(database.query_calls) == 1
    results = [row async for row in rows]

    assert [row.api_key for row in results] == ["key-2", "key-3", "key-4", "key-5"]
    assert len(database.query_calls) == 3
    assert database.query_calls[1][1][-4:] == ("2026-01-01", "user-1", "key-2", 2)
    assert database.query_calls[2][1][-4:] == ("2026-01-01", "user-1", "key-4", 2)
    assert (
        build_export_sql(
            _scope(),
            export_type=ExportType.DAILY_WITH_KEYS,
            after=ExportCursor("2026-01-01", "user-1", "key-2"),
            batch_size=2,
        ).params
        == database.query_calls[1][1]
    )
