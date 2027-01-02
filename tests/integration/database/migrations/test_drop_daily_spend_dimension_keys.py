"""The destructive migration that drops the daily spend keys without a model group, on real Postgres."""

import os
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Final, LiteralString, cast
from uuid import uuid4

import psycopg
import pytest
from litellm_proxy_extras.destructive_migrations import shipped_destructive_migrations, split_statements
from psycopg import sql

from litellm.proxy.db.daily_spend_bulk_upsert import (
    DAILY_SPEND_TABLES,
    DailySpendTable,
    build_bulk_upsert,
    merge_by_conflict_key,
    retired_key_columns,
)
from litellm.proxy.db.destructive_migrations import ASSUMED_RETIRED_KEYS, RETIRED_KEYS_SQL

_NAME: Final = "20261229211500_drop_daily_spend_dimension_keys"
_MIGRATION: Final = dict(shipped_destructive_migrations())[_NAME]
_ROLLBACK: Final = (
    Path(__file__).parents[4] / "litellm/scripts/db/restore_daily_spend_dimension_keys.sql"
).read_text()
_INDEXES: Final = {
    "agent": "LiteLLM_DailyAgentSpend_agent_id_date_api_key_model_custom__key",
    "end_user": "LiteLLM_DailyEndUserSpend_end_user_id_date_api_key_model_cu_key",
    "org": "LiteLLM_DailyOrganizationSpend_organization_id_date_api_key_key",
    "tag": "LiteLLM_DailyTagSpend_tag_date_api_key_model_custom_llm_pro_key",
    "team": "LiteLLM_DailyTeamSpend_team_id_date_api_key_model_custom_ll_key",
    "user": "LiteLLM_DailyUserSpend_user_id_date_api_key_model_custom_ll_key",
}
_COUNTERS: Final = (
    "prompt_tokens",
    "completion_tokens",
    "api_requests",
    "successful_requests",
    "failed_requests",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
    "compression_saved_tokens",
    "total_response_time_ms",
    "timed_requests",
)
_SPENDS: Final = (
    "spend",
    "compression_savings_spend",
    "prompt_caching_savings_spend",
    "gateway_injected_caching_savings_spend",
    "autorouter_savings_spend",
    "guardrail_spend",
    "customer_margin_spend",
)

Connection = psycopg.Connection[tuple[object, ...]]
_ENTITIES: Final = pytest.mark.parametrize("entity", sorted(_INDEXES))


def _create(connection: Connection, entity: str) -> None:
    table: Final = DAILY_SPEND_TABLES[entity]
    columns: Final = (
        *(f'"{column}" TEXT' for column in (*retired_key_columns(table), "model_group")),
        *(f'"{column}" BIGINT NOT NULL DEFAULT 0' for column in _COUNTERS),
        *(f'"{column}" DOUBLE PRECISION NOT NULL DEFAULT 0' for column in _SPENDS),
        *(('"request_id" TEXT',) if table.carries_request_id else ()),
        *(('"ptu_flat_cost" DOUBLE PRECISION NOT NULL DEFAULT 0',) if entity == "team" else ()),
        '"created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP',
        '"updated_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP',
    )
    connection.execute(f'CREATE TABLE "{table.name}" ("id" TEXT PRIMARY KEY, {", ".join(columns)})'.encode())
    key: Final = ", ".join(f'"{column}"' for column in retired_key_columns(table))
    connection.execute(f'CREATE UNIQUE INDEX "{_INDEXES[entity]}" ON "{table.name}" ({key})'.encode())


@pytest.fixture
def connection() -> Iterator[Connection]:
    schema: Final = f"daily_spend_keys_{uuid4().hex}"
    with psycopg.connect(os.environ["DATABASE_URL"].split("?")[0], autocommit=True) as opened:
        opened.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        opened.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(schema)))
        try:
            for entity in _INDEXES:
                _create(opened, entity)
            opened.execute('CREATE TABLE "LiteLLM_DestructiveMigration" ("migration_name" TEXT PRIMARY KEY)')
            yield opened
        finally:
            opened.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def _run(connection: Connection, statements: Sequence[str]) -> None:
    with connection.transaction():
        for statement in statements:
            connection.execute(statement.encode())


def _live_keys(connection: Connection) -> dict[str, tuple[str, ...]]:
    rows: Final = psycopg.RawCursor(connection).execute(
        cast(LiteralString, RETIRED_KEYS_SQL),  # cast-ok: a module constant, not user input
        (list(ASSUMED_RETIRED_KEYS),),
    )
    return {str(name): tuple(cast(list[str], columns)) for name, columns in rows}  # cast-ok: array_agg of text


def _write(connection: Connection, table: DailySpendTable, *rows: Mapping[str, object]) -> None:
    key: Final = _live_keys(connection).get(table.name, ())
    statement, params = build_bulk_upsert(table, merge_by_conflict_key(table, rows), key)
    psycopg.RawCursor(connection).execute(
        cast(LiteralString, statement),  # cast-ok: built from table constants, values are bound
        params,
    )


def _request(table: DailySpendTable, model_group: str | None, entity_id: str | None = "entity") -> dict[str, object]:
    return {
        table.entity_id_column: entity_id,
        "date": "2026-12-29",
        "api_key": "key",
        "model": "openai/gpt-5.4-nano",
        "custom_llm_provider": "openai",
        "mcp_namespaced_tool_name": None,
        "endpoint": "/chat/completions",
        "model_group": model_group,
        **{column: position for position, column in enumerate((*_COUNTERS, *_SPENDS), start=1)},
    }


def _by_group(connection: Connection, table: DailySpendTable) -> dict[object, tuple[int, float]]:
    rows: Final = connection.execute(
        f'SELECT "model_group", COUNT(*), SUM("api_requests") FROM "{table.name}" GROUP BY 1'.encode()
    ).fetchall()
    return {group: (int(str(count)), float(str(requests)) / 3) for group, count, requests in rows}


def _totals(connection: Connection, table: DailySpendTable) -> tuple[object, ...] | None:
    summed: Final = ", ".join(f'SUM("{column}")' for column in (*_COUNTERS, *_SPENDS))
    return connection.execute(f'SELECT {summed} FROM "{table.name}"'.encode()).fetchone()


@_ENTITIES
def test_requests_share_a_row_until_the_key_is_dropped_and_split_by_model_group_afterwards(
    connection: Connection, entity: str
):
    table: Final = DAILY_SPEND_TABLES[entity]
    _write(connection, table, _request(table, "tier-simple"))
    _write(connection, table, _request(table, "smart-router"))
    assert _by_group(connection, table) == {"tier-simple": (1, 2.0)}
    history: Final = connection.execute(f'SELECT * FROM "{table.name}"'.encode()).fetchall()

    _run(connection, _MIGRATION)
    _run(connection, _MIGRATION)
    for model_group in ("smart-router", "tier-simple", "smart-router"):
        _write(connection, table, _request(table, model_group))

    assert _by_group(connection, table) == {"tier-simple": (2, 3.0), "smart-router": (1, 2.0)}
    kept: Final = connection.execute(f'SELECT * FROM "{table.name}" ORDER BY "created_at"'.encode()).fetchall()
    assert history[0] in kept, "a row written before the drop is never rewritten"


@_ENTITIES
def test_rows_without_a_model_group_or_an_entity_keep_accumulating_in_one_row(connection: Connection, entity: str):
    table: Final = DAILY_SPEND_TABLES[entity]
    _run(connection, _MIGRATION)
    for model_group in (None, "", None):
        _write(connection, table, _request(table, model_group, entity_id=None))

    assert _by_group(connection, table) == {"": (1, 3.0)}


def test_the_live_key_read_reports_the_narrowest_key_and_nothing_once_they_are_dropped(connection: Connection):
    assert _live_keys(connection) == dict(ASSUMED_RETIRED_KEYS)

    narrow: Final = retired_key_columns(DAILY_SPEND_TABLES["team"])
    connection.execute('ALTER TABLE "LiteLLM_DailyTeamSpend" ADD COLUMN "user_id" TEXT, ADD COLUMN "ai_tool" TEXT')
    wide: Final = ", ".join(f'"{column}"' for column in (*narrow, "user_id", "ai_tool"))
    connection.execute(f'CREATE UNIQUE INDEX "wide" ON "LiteLLM_DailyTeamSpend" ({wide})'.encode())
    assert _live_keys(connection)["LiteLLM_DailyTeamSpend"] == narrow

    _run(connection, _MIGRATION)
    assert _live_keys(connection) == {"LiteLLM_DailyTeamSpend": (*narrow, "user_id", "ai_tool")}


@_ENTITIES
def test_the_rollback_script_lets_an_older_release_write_again_without_changing_a_total(
    connection: Connection, entity: str
):
    table: Final = DAILY_SPEND_TABLES[entity]
    _write(connection, table, _request(table, "tier-simple"))
    _run(connection, _MIGRATION)
    connection.execute('INSERT INTO "LiteLLM_DestructiveMigration" VALUES (%s), (%s)', (_NAME, "earlier"))
    for model_group in ("tier-simple", "smart-router"):
        _write(connection, table, _request(table, model_group), _request(table, model_group, entity_id="other"))
    totals: Final = _totals(connection, table)

    _run(connection, split_statements(_ROLLBACK))
    _run(connection, split_statements(_ROLLBACK))

    assert _totals(connection, table) == totals
    assert _live_keys(connection) == dict(ASSUMED_RETIRED_KEYS)
    assert connection.execute(f'SELECT COUNT(*) FROM "{table.name}"'.encode()).fetchone() == (2,)
    assert connection.execute('SELECT * FROM "LiteLLM_DestructiveMigration"').fetchall() == [("earlier",)]
    _write(connection, table, _request(table, "smart-router"))
    assert connection.execute(f'SELECT COUNT(*) FROM "{table.name}"'.encode()).fetchone() == (2,)
