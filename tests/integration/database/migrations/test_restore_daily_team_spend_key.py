"""The destructive migration that restores the seven column daily team spend key, on real Postgres."""

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Final
from uuid import uuid4

import psycopg
import pytest
from litellm_proxy_extras.destructive_migrations import split_statements
from psycopg import sql

from litellm.proxy.db.daily_spend_bulk_upsert import DAILY_SPEND_TABLES, build_bulk_upsert, merge_by_conflict_key
from litellm.proxy.db.destructive_migrations import WIDE_TEAM_SPEND_KEY_COLUMNS

_TEAM_TABLE: Final = DAILY_SPEND_TABLES["team"]
_NAME: Final = "20261210013000_restore_daily_team_spend_key"
_MIGRATION: Final = Path(__file__).parents[4] / (
    f"litellm/proxy-extras/litellm_proxy_extras/destructive_migrations/{_NAME}.sql"
)
_ADD_SOLE_USER_ID: Final = Path(__file__).parents[4] / (
    "litellm/proxy-extras/litellm_proxy_extras/migrations/20261228230000_add_daily_team_spend_sole_user_id/migration.sql"
)
_SUMMED: Final = (
    "prompt_tokens",
    "completion_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
    "compression_saved_tokens",
    "compression_savings_spend",
    "prompt_caching_savings_spend",
    "gateway_injected_caching_savings_spend",
    "autorouter_savings_spend",
    "guardrail_spend",
    "customer_margin_spend",
    "spend",
    "api_requests",
    "successful_requests",
    "failed_requests",
    "total_response_time_ms",
    "timed_requests",
    "ptu_flat_cost",
)
_TABLE: Final = sql.SQL(
    """
    CREATE TABLE "LiteLLM_DailyTeamSpend" (
        "id" TEXT PRIMARY KEY,
        "team_id" TEXT, "date" TEXT NOT NULL, "api_key" TEXT NOT NULL, "model" TEXT, "model_group" TEXT,
        "custom_llm_provider" TEXT, "mcp_namespaced_tool_name" TEXT, "endpoint" TEXT,
        "user_id" TEXT NOT NULL DEFAULT '', "ai_tool" TEXT NOT NULL DEFAULT '',
        {summed},
        "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
        "updated_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP
    )
    """
).format(
    summed=sql.SQL(", ").join(
        sql.SQL("{} DOUBLE PRECISION NOT NULL DEFAULT 0").format(sql.Identifier(column)) for column in _SUMMED
    )
)
_NINE_COLUMN_KEY: Final = """
    CREATE UNIQUE INDEX "LiteLLM_DailyTeamSpend_dimensions_key" ON "LiteLLM_DailyTeamSpend"(
        "team_id", "date", "api_key", "model", "custom_llm_provider", "mcp_namespaced_tool_name", "endpoint",
        "user_id", "ai_tool"
    )
"""
_INSERT: Final = sql.SQL(
    'INSERT INTO "LiteLLM_DailyTeamSpend" '
    '("id", "team_id", "date", "api_key", "model", "custom_llm_provider", "mcp_namespaced_tool_name", "endpoint",'
    " \"user_id\", \"ai_tool\", {summed}) VALUES (%s, %s, '2026-12-01', 'key', 'gpt', 'openai', '', '/chat',"
    " %s, %s, {values})"
).format(
    summed=sql.SQL(", ").join(sql.Identifier(column) for column in _SUMMED),
    values=sql.SQL(", ").join(sql.Placeholder() for _ in _SUMMED),
)
_TOTALS: Final = sql.SQL('SELECT {} FROM "LiteLLM_DailyTeamSpend"').format(
    sql.SQL(", ").join(sql.SQL("SUM({})").format(sql.Identifier(column)) for column in _SUMMED)
)
_ROWS: Final = (
    ("split-plain", "team-split", "", ""),
    ("split-user", "team-split", "user-1", ""),
    ("split-tool", "team-split", "user-1", "claude-code"),
    ("lone-plain", "team-plain", "", ""),
    ("lone-user", "team-user", "user-2", "cursor"),
)


@pytest.fixture
def connection() -> Iterator[psycopg.Connection[tuple[object, ...]]]:
    schema: Final = f"team_spend_key_{uuid4().hex}"
    with psycopg.connect(os.environ["DATABASE_URL"].split("?")[0], autocommit=True) as opened:
        opened.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        opened.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(schema)))
        try:
            opened.execute(_TABLE)
            yield opened
        finally:
            opened.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def _run_migration(connection: psycopg.Connection[tuple[object, ...]]) -> None:
    with connection.transaction():
        for statement in split_statements(_MIGRATION.read_text()):
            connection.execute(statement.encode())


def _unique_indexes(connection: psycopg.Connection[tuple[object, ...]]) -> set[object]:
    return {
        row[0]
        for row in connection.execute(
            "SELECT indexname FROM pg_indexes WHERE schemaname = current_schema()"
            " AND tablename = 'LiteLLM_DailyTeamSpend' AND indexdef LIKE 'CREATE UNIQUE%%' AND indexname NOT LIKE '%%pkey'"
        ).fetchall()
    }


def test_rows_split_by_the_nine_column_key_are_merged_and_every_total_survives(
    connection: psycopg.Connection[tuple[object, ...]],
):
    connection.execute(_NINE_COLUMN_KEY)
    for position, (row_id, team_id, user_id, ai_tool) in enumerate(_ROWS, start=1):
        connection.execute(
            _INSERT,
            (row_id, team_id, user_id, ai_tool, *(position * (offset + 1) for offset in range(len(_SUMMED)))),
        )
    totals_before: Final = connection.execute(_TOTALS).fetchone()

    _run_migration(connection)
    _run_migration(connection)

    assert connection.execute(_TOTALS).fetchone() == totals_before
    assert connection.execute(
        'SELECT "team_id", COUNT(*) FROM "LiteLLM_DailyTeamSpend" GROUP BY "team_id" ORDER BY "team_id"'
    ).fetchall() == [("team-plain", 1), ("team-split", 1), ("team-user", 1)]
    assert _unique_indexes(connection) == {"LiteLLM_DailyTeamSpend_team_id_date_api_key_model_custom_ll_key"}
    with pytest.raises(psycopg.errors.UniqueViolation):
        connection.execute(_INSERT, ("again", "team-split", "user-9", "", *(0 for _ in _SUMMED)))


def test_a_database_that_never_had_the_nine_column_key_keeps_its_rows(
    connection: psycopg.Connection[tuple[object, ...]],
):
    connection.execute(_INSERT, ("only", "team-plain", "", "", *(1 for _ in _SUMMED)))

    _run_migration(connection)

    assert connection.execute('SELECT "id" FROM "LiteLLM_DailyTeamSpend"').fetchall() == [("only",)]
    assert _unique_indexes(connection) == {"LiteLLM_DailyTeamSpend_team_id_date_api_key_model_custom_ll_key"}


def test_a_row_merged_with_what_a_dev_release_pod_wrote_for_somebody_else_names_nobody(
    connection: psycopg.Connection[tuple[object, ...]],
):
    connection.execute(_NINE_COLUMN_KEY)
    with connection.transaction():
        connection.execute(_ADD_SOLE_USER_ID.read_text().encode())
    alices_request: Final = {
        "team_id": "team",
        "date": "2026-12-01",
        "api_key": "key",
        "model": "gpt",
        "custom_llm_provider": "openai",
        "endpoint": "/chat",
        "user_id": "alice",
        "api_requests": 1,
    }
    statement, params = build_bulk_upsert(
        _TEAM_TABLE, merge_by_conflict_key(_TEAM_TABLE, (alices_request,)), WIDE_TEAM_SPEND_KEY_COLUMNS
    )
    psycopg.RawCursor(connection).execute(statement.encode(), params)
    connection.execute(_INSERT, ("dev", "team", "bob", "", *(1 for _ in _SUMMED)))

    _run_migration(connection)

    assert connection.execute('SELECT "sole_user_id", "api_requests" FROM "LiteLLM_DailyTeamSpend"').fetchall() == [
        ("", 2)
    ]
