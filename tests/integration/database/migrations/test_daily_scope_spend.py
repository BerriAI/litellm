import os
import re
from pathlib import Path
from typing import Final

import psycopg
import pytest
from litellm_proxy_extras.utils import ProxyExtrasDBManager

from litellm.proxy.db.daily_scope_spend import build_scope_upsert, scope_row_id, scope_rows
from litellm.proxy.db.daily_spend_bulk_upsert import DAILY_SPEND_TABLES, build_bulk_upsert, merge_by_conflict_key

_MIGRATION: Final = (
    Path(__file__).parents[4]
    / "litellm/proxy-extras/litellm_proxy_extras/migrations/20261208000000_add_daily_scope_spend/migration.sql"
)
_TEAM_KEY: Final = (
    '"team_id", "date", "api_key", "model", "custom_llm_provider", "mcp_namespaced_tool_name", "endpoint"'
)
_TEAM_TABLE: Final = f"""
CREATE TABLE "LiteLLM_DailyTeamSpend" (
    "id" TEXT PRIMARY KEY, "team_id" TEXT, "date" TEXT NOT NULL, "api_key" TEXT NOT NULL, "model" TEXT,
    "model_group" TEXT, "custom_llm_provider" TEXT, "mcp_namespaced_tool_name" TEXT, "endpoint" TEXT,
    "prompt_tokens" BIGINT NOT NULL DEFAULT 0, "completion_tokens" BIGINT NOT NULL DEFAULT 0,
    "cache_read_input_tokens" BIGINT NOT NULL DEFAULT 0, "cache_creation_input_tokens" BIGINT NOT NULL DEFAULT 0,
    "compression_saved_tokens" BIGINT NOT NULL DEFAULT 0,
    "compression_savings_spend" DOUBLE PRECISION NOT NULL DEFAULT 0,
    "prompt_caching_savings_spend" DOUBLE PRECISION NOT NULL DEFAULT 0,
    "gateway_injected_caching_savings_spend" DOUBLE PRECISION NOT NULL DEFAULT 0,
    "autorouter_savings_spend" DOUBLE PRECISION NOT NULL DEFAULT 0,
    "guardrail_spend" DOUBLE PRECISION NOT NULL DEFAULT 0,
    "customer_margin_spend" DOUBLE PRECISION NOT NULL DEFAULT 0,
    "spend" DOUBLE PRECISION NOT NULL DEFAULT 0, "api_requests" BIGINT NOT NULL DEFAULT 0,
    "successful_requests" BIGINT NOT NULL DEFAULT 0, "failed_requests" BIGINT NOT NULL DEFAULT 0,
    "total_response_time_ms" BIGINT NOT NULL DEFAULT 0, "timed_requests" BIGINT NOT NULL DEFAULT 0,
    "ptu_flat_cost" DOUBLE PRECISION NOT NULL DEFAULT 0,
    "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP, "updated_at" TIMESTAMP(3) NOT NULL
);
CREATE UNIQUE INDEX "LiteLLM_DailyTeamSpend_team_id_date_api_key_model_custom_ll_key"
    ON "LiteLLM_DailyTeamSpend"({_TEAM_KEY});
"""
_SPLIT_PER_MEMBER_AND_TOOL: Final = f"""
ALTER TABLE "LiteLLM_DailyTeamSpend"
    ADD COLUMN "user_id" TEXT NOT NULL DEFAULT '', ADD COLUMN "ai_tool" TEXT NOT NULL DEFAULT '';
CREATE UNIQUE INDEX "LiteLLM_DailyTeamSpend_dimensions_key"
    ON "LiteLLM_DailyTeamSpend"({_TEAM_KEY}, "user_id", "ai_tool");
DROP INDEX "LiteLLM_DailyTeamSpend_team_id_date_api_key_model_custom_ll_key";
"""
_PREVIOUS_RELEASE_UPSERT: Final = f"""
INSERT INTO "LiteLLM_DailyTeamSpend" ("id", {_TEAM_KEY}, "spend", "api_requests", "updated_at")
VALUES (gen_random_uuid()::text, %s, %s, 'key', 'gpt', 'openai', '', '', %s, 1, CURRENT_TIMESTAMP)
ON CONFLICT ({_TEAM_KEY}) DO UPDATE SET
    "spend" = "LiteLLM_DailyTeamSpend"."spend" + EXCLUDED."spend",
    "api_requests" = "LiteLLM_DailyTeamSpend"."api_requests" + EXCLUDED."api_requests"
"""

_NUMBERED: Final = re.compile(r"\$(\d+)")
Connection = psycopg.Connection[tuple[object, ...]]


def _migrate(connection: Connection) -> None:
    with connection.transaction():
        connection.execute(_MIGRATION.read_bytes())


def _team_totals(connection: Connection) -> list[tuple[object, ...]]:
    return connection.execute(
        'SELECT "team_id", "date", "spend", "api_requests", "prompt_tokens" FROM "LiteLLM_DailyTeamSpend" ORDER BY 1, 2'
    ).fetchall()


def _scope_totals(connection: Connection) -> list[tuple[object, ...]]:
    return connection.execute(
        'SELECT "id", "date", "team_id", "user_id", "ai_tool", "spend", "api_requests", "prompt_tokens" '
        'FROM "LiteLLM_DailyScopeSpend" ORDER BY "team_id", "date", "user_id", "ai_tool"'
    ).fetchall()


def _transaction(user_id: str, ai_tool: str, spend: float) -> dict[str, object]:
    return {
        "team_id": "team",
        "date": "2026-12-01",
        "api_key": "key",
        "model": "gpt",
        "custom_llm_provider": "openai",
        "mcp_namespaced_tool_name": "",
        "endpoint": "",
        "user_id": user_id,
        "ai_tool": ai_tool,
        "spend": spend,
        "api_requests": 1,
        "successful_requests": 1,
        "prompt_tokens": 10,
    }


def _execute(connection: Connection, sql: str, params: tuple[object, ...]) -> None:
    connection.execute(_NUMBERED.sub("%s", sql), tuple(params[int(index) - 1] for index in _NUMBERED.findall(sql)))


def _write(connection: Connection, transactions: tuple[dict[str, object], ...]) -> None:
    team: Final = DAILY_SPEND_TABLES["team"]
    _execute(
        connection, *build_bulk_upsert(table=team, batch=merge_by_conflict_key(table=team, transactions=transactions))
    )
    _execute(connection, *build_scope_upsert(scope_rows(transactions)))


def test_a_database_that_never_split_team_rows_keeps_the_key_the_previous_release_writes_against() -> None:
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as connection:
        connection.execute(_TEAM_TABLE)
        connection.execute(_PREVIOUS_RELEASE_UPSERT, ("team", "2026-12-01", 1.0))

        ProxyExtrasDBManager.raise_if_daily_team_spend_merge_pending()
        _migrate(connection)
        _migrate(connection)
        connection.execute(_PREVIOUS_RELEASE_UPSERT, ("team", "2026-12-01", 2.0))
        _write(connection, (_transaction("alice", "claude-code", 4.0), _transaction("bob", "cursor", 8.0)))

        assert _team_totals(connection) == [("team", "2026-12-01", 15.0, 4, 20)]
        assert _scope_totals(connection) == [
            (
                scope_row_id(("2026-12-01", "team", "alice", "claude-code")),
                "2026-12-01",
                "team",
                "alice",
                "claude-code",
                4.0,
                1,
                10,
            ),
            (scope_row_id(("2026-12-01", "team", "bob", "cursor")), "2026-12-01", "team", "bob", "cursor", 8.0, 1, 10),
        ]


def test_a_database_with_team_rows_split_per_member_and_tool_is_merged_back_without_losing_spend() -> None:
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as connection:
        connection.execute(_TEAM_TABLE)
        connection.execute(_PREVIOUS_RELEASE_UPSERT, ("team", "2026-11-30", 1.0))
        connection.execute(_SPLIT_PER_MEMBER_AND_TOOL)
        for index, (date, user_id, ai_tool, spend) in enumerate(
            (
                ("2026-12-01", "", "", 1.0),
                ("2026-12-01", "alice", "claude-code", 2.0),
                ("2026-12-01", "alice", "", 4.0),
                ("2026-12-01", "bob", "cürsor", 8.0),
            )
        ):
            connection.execute(
                f'INSERT INTO "LiteLLM_DailyTeamSpend" ("id", {_TEAM_KEY}, "user_id", "ai_tool", "spend", '
                '"api_requests", "prompt_tokens", "updated_at") '
                "VALUES (%s, 'team', %s, 'key', 'gpt', 'openai', '', '', %s, %s, %s, 1, 10, CURRENT_TIMESTAMP)",
                (f"row-{index}", date, user_id, ai_tool, spend),
            )
        with pytest.raises(psycopg.errors.InvalidColumnReference):
            connection.execute(_PREVIOUS_RELEASE_UPSERT, ("team", "2026-12-01", 16.0))
        with pytest.raises(RuntimeError, match="20261208000000_add_daily_scope_spend"):
            ProxyExtrasDBManager.raise_if_daily_team_spend_merge_pending()

        _migrate(connection)
        _migrate(connection)
        ProxyExtrasDBManager.raise_if_daily_team_spend_merge_pending()
        connection.execute(_PREVIOUS_RELEASE_UPSERT, ("team", "2026-12-01", 16.0))
        _write(connection, (_transaction("bob", "cürsor", 32.0),))

        assert _team_totals(connection) == [("team", "2026-11-30", 1.0, 1, 0), ("team", "2026-12-01", 63.0, 6, 50)]
        assert _scope_totals(connection) == [
            (scope_row_id(("2026-11-30", "team", "", "")), "2026-11-30", "team", "", "", 1.0, 1, 0),
            (scope_row_id(("2026-12-01", "team", "", "")), "2026-12-01", "team", "", "", 1.0, 1, 10),
            (scope_row_id(("2026-12-01", "team", "alice", "")), "2026-12-01", "team", "alice", "", 4.0, 1, 10),
            (
                scope_row_id(("2026-12-01", "team", "alice", "claude-code")),
                "2026-12-01",
                "team",
                "alice",
                "claude-code",
                2.0,
                1,
                10,
            ),
            (scope_row_id(("2026-12-01", "team", "bob", "cürsor")), "2026-12-01", "team", "bob", "cürsor", 40.0, 2, 20),
        ]
        assert (
            connection.execute(
                "SELECT column_name FROM information_schema.columns WHERE table_name = 'LiteLLM_DailyTeamSpend' "
                "AND column_name IN ('user_id', 'ai_tool')"
            ).fetchall()
            == []
        )
