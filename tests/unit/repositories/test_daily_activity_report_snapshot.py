import json
from collections.abc import Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from datetime import timedelta
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from litellm.repositories.daily_activity_repository import DailyActivityRepository
from litellm.repositories.daily_activity_sql import (
    build_aggregated_sql,
    build_entity_rollup_sql,
    build_report_rollups_sql,
)
from litellm.types.repositories.daily_activity import DailyActivityScope, DailyActivityTable


def _scope() -> DailyActivityScope:
    return DailyActivityScope(
        table=DailyActivityTable.USER,
        entity_id_field="user_id",
        entity_ids=("user-1",),
        exclude_entity_ids=(),
        api_keys=None,
        start_date="2026-01-01",
        end_date="2026-01-31",
        model=None,
        timezone_offset_minutes=None,
    )


def _rollup_metrics(**overrides: object) -> dict[str, object]:
    return {
        "date": "2026-01-05",
        "api_key": None,
        "spend": 3.0,
        "prompt_tokens": 300,
        "completion_tokens": 30,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
        "compression_saved_tokens": 0,
        "compression_savings_spend": 0.0,
        "prompt_caching_savings_spend": 0.0,
        "gateway_injected_caching_savings_spend": 0.0,
        "autorouter_savings_spend": 0.0,
        "api_requests": 3,
        "successful_requests": 3,
        "failed_requests": 0,
        "total_response_time_ms": 0,
        "timed_requests": 0,
        **overrides,
    }


def _tagged_row(kind: str, payload: Mapping[str, object], **overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "kind": kind,
        "date": payload["date"],
        "api_key": payload["api_key"],
        "entity_id": None,
        "payload": json.dumps(payload),
    }
    row.update(overrides)
    return row


class _PooledTransaction:
    """PgBouncer-mode transaction: rejects isolation changes, serves the tagged cursor rows."""

    def __init__(self, batches: Sequence[Sequence[Mapping[str, object]]]) -> None:
        self.batches: list[Sequence[Mapping[str, object]]] = [*batches]
        self.statements: list[str] = []
        self.read_only: bool = False

    async def execute_raw(self, query: str, *args: object) -> int:
        self.statements.append(query)
        normalized: Final = " ".join(query.upper().split())
        if normalized.startswith("SET TRANSACTION ISOLATION LEVEL"):
            raise RuntimeError("SET TRANSACTION ISOLATION LEVEL must be called before any query")
        if normalized == "SET TRANSACTION READ ONLY":
            self.read_only = True
        return 0

    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]:
        self.statements.append(query)
        return self.batches.pop(0) if self.batches else ()


class _TransactionContext(AbstractAsyncContextManager[_PooledTransaction]):
    def __init__(self, transaction: _PooledTransaction) -> None:
        self.transaction: Final = transaction

    async def __aenter__(self) -> _PooledTransaction:
        return self.transaction

    async def __aexit__(self, *exc_info: object) -> None:
        return None


class _ReadConnection:
    def __init__(self, transaction: _PooledTransaction) -> None:
        self.transaction: Final = transaction

    def tx(self, *, max_wait: timedelta, timeout: timedelta) -> AbstractAsyncContextManager[_PooledTransaction]:
        return _TransactionContext(self.transaction)


class _PrismaClient:
    def __init__(self, transaction: _PooledTransaction) -> None:
        self.read_db: Final = _ReadConnection(transaction)
        self.db: Final = MagicMock()


def test_report_rollups_combine_totals_and_entity_breakdown_in_one_statement() -> None:
    scope: Final = _scope()
    totals: Final = build_aggregated_sql(scope, api_key_limit=3)
    entities: Final = build_entity_rollup_sql(scope, api_key_limit=3)

    query: Final = build_report_rollups_sql(scope, api_key_limit=3, include_entity_breakdown=True)

    assert query.params == totals.params == entities.params
    assert "'groups' AS kind" in query.sql
    assert "'entities' AS kind" in query.sql
    assert totals.sql in query.sql
    assert entities.sql in query.sql
    assert query.sql.rstrip().endswith("ORDER BY date DESC NULLS FIRST")


def test_report_rollups_without_entity_breakdown_keep_the_totals_query() -> None:
    scope: Final = _scope()

    assert build_report_rollups_sql(scope, api_key_limit=3, include_entity_breakdown=False) == build_aggregated_sql(
        scope, api_key_limit=3
    )


@pytest.mark.asyncio
async def test_report_snapshot_pooled_reads_totals_and_entity_breakdown_in_one_statement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://user@localhost:5432/litellm?pgbouncer=true")
    monkeypatch.delenv("DATABASE_URL_READ_REPLICA", raising=False)
    monkeypatch.delenv("LITELLM_PGBOUNCER_POOLED_DATABASE_URL", raising=False)
    grouping_totals: Final = {
        "model": None,
        "model_group": None,
        "custom_llm_provider": None,
        "mcp_namespaced_tool_name": None,
        "endpoint": None,
        "group_level": 127,
        "distinct_api_keys": None,
        **_rollup_metrics(date=None),
    }
    grouping_day: Final = {
        "model": None,
        "model_group": None,
        "custom_llm_provider": None,
        "mcp_namespaced_tool_name": None,
        "endpoint": None,
        "group_level": 63,
        "distinct_api_keys": 1,
        **_rollup_metrics(api_key="key-a"),
    }
    entity_rolled: Final = {
        "entity_id": "user-1",
        "api_key_rolled": 1,
        "distinct_api_keys": 1,
        **_rollup_metrics(),
    }
    entity_key: Final = {
        "entity_id": "user-1",
        "api_key_rolled": 0,
        "distinct_api_keys": None,
        **_rollup_metrics(api_key="key-a"),
    }
    rows: Final = (
        _tagged_row("groups", grouping_totals),
        _tagged_row("groups", grouping_day),
        _tagged_row("entities", entity_rolled, entity_id="user-1"),
        _tagged_row("entities", entity_key, api_key="key-a", entity_id="user-1"),
    )
    transaction: Final = _PooledTransaction((rows,))
    repository: Final = DailyActivityRepository(_PrismaClient(transaction), proxy_reads=MagicMock())
    hooks: Final = MagicMock(async_service_success_hook=AsyncMock(), async_service_failure_hook=AsyncMock())
    with patch("litellm.proxy.proxy_server.proxy_logging_obj", MagicMock(service_logging_obj=hooks)):
        snapshot: Final = await repository.report_snapshot(
            _scope(), api_key_limit=5, include_entity_breakdown=True, include_guardrails=False
        )

    declares: Final = tuple(statement for statement in transaction.statements if statement.startswith("DECLARE "))
    assert len(declares) == 1
    assert "'groups' AS kind" in declares[0] and "'entities' AS kind" in declares[0]
    assert "UNION ALL" in declares[0]
    assert not any(
        statement.upper().startswith("SET TRANSACTION ISOLATION LEVEL") for statement in transaction.statements
    )
    assert transaction.read_only
    assert snapshot.groups.rows(None)[0].api_requests == 3
    assert snapshot.groups.rows(None)[0].prompt_tokens == 300
    assert snapshot.groups.api_keys == frozenset({"key-a"})
    assert snapshot.entities is not None
    assert snapshot.entities.entity_ids == frozenset({"user-1"})
    entity_rows: Final = snapshot.entities.rows("2026-01-05")
    assert [(row.entity_id, row.api_key_rolled, row.api_requests) for row in entity_rows] == [
        ("user-1", 1, 3),
        ("user-1", 0, 3),
    ]
    assert snapshot.guardrails is None
