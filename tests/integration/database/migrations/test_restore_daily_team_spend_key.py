import os
import re
from pathlib import Path
from typing import Final

import psycopg
import pytest

from litellm.proxy.db.daily_spend_bulk_upsert import DAILY_SPEND_TABLES, build_bulk_upsert, merge_by_conflict_key

_MIGRATIONS: Final = Path(__file__).parents[4] / "litellm/proxy-extras/litellm_proxy_extras/migrations"
_BUDGET_SCOPES: Final = _MIGRATIONS / "20261203000001_add_budget_scopes/migration.sql"
_RESTORE: Final = _MIGRATIONS / "20261208000000_restore_daily_team_spend_key/migration.sql"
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
_DAILY_TEAM_STATEMENTS: Final = re.compile(r'(ALTER TABLE "LiteLLM_DailyTeamSpend".*)', re.DOTALL)
_NUMBERED: Final = re.compile(r"\$(\d+)")
Connection = psycopg.Connection[tuple[object, ...]]


def _restore(connection: Connection) -> None:
    with connection.transaction():
        connection.execute(_RESTORE.read_bytes())


def _team_totals(connection: Connection) -> list[tuple[object, ...]]:
    return connection.execute(
        'SELECT "team_id", "date", "user_id", "ai_tool", "spend", "api_requests", "prompt_tokens" '
        'FROM "LiteLLM_DailyTeamSpend" ORDER BY 1, 2'
    ).fetchall()


def _write_as_this_release(connection: Connection, spend: float) -> None:
    team: Final = DAILY_SPEND_TABLES["team"]
    transaction: Final = {
        "team_id": "team",
        "date": "2026-12-01",
        "api_key": "key",
        "model": "gpt",
        "custom_llm_provider": "openai",
        "mcp_namespaced_tool_name": "",
        "endpoint": "",
        "spend": spend,
        "api_requests": 1,
        "successful_requests": 1,
        "prompt_tokens": 10,
    }
    sql, params = build_bulk_upsert(table=team, batch=merge_by_conflict_key(table=team, transactions=(transaction,)))
    connection.execute(_NUMBERED.sub("%s", sql), tuple(params[int(index) - 1] for index in _NUMBERED.findall(sql)))


def test_a_database_upgraded_from_a_release_before_budget_scopes_never_loses_the_key_that_release_writes_against() -> (
    None
):
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as connection:
        connection.execute(_TEAM_TABLE)
        connection.execute(_PREVIOUS_RELEASE_UPSERT, ("team", "2026-12-01", 1.0))

        daily_team_statements: Final = _DAILY_TEAM_STATEMENTS.search(_BUDGET_SCOPES.read_text())
        assert daily_team_statements is not None
        connection.execute(daily_team_statements.group(1).encode())
        connection.execute(_PREVIOUS_RELEASE_UPSERT, ("team", "2026-12-01", 2.0))
        _restore(connection)
        _restore(connection)
        connection.execute(_PREVIOUS_RELEASE_UPSERT, ("team", "2026-12-01", 4.0))
        _write_as_this_release(connection, 8.0)

        assert _team_totals(connection) == [("team", "2026-12-01", "", "", 15.0, 4, 10)]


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
                ("2026-12-01", "bob", "cursor", 8.0),
                ("2026-12-02", "bob", "cursor", 64.0),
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

        _restore(connection)
        _restore(connection)
        connection.execute(_PREVIOUS_RELEASE_UPSERT, ("team", "2026-12-01", 16.0))
        _write_as_this_release(connection, 32.0)

        assert _team_totals(connection) == [
            ("team", "2026-11-30", "", "", 1.0, 1, 0),
            ("team", "2026-12-01", "", "", 63.0, 6, 50),
            ("team", "2026-12-02", "", "", 64.0, 1, 10),
        ]
