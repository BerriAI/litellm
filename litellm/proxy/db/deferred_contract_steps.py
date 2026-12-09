"""Contract steps: the destructive half of an expand and contract schema change.

A step is not a Prisma migration, because those run while pods of the previous release
still serve. Each one is applied by ``deferred_contracts`` once every live worker has
reported this build's version for the whole quiet window. Statements must be idempotent, and
``pending_sql`` returns a row for as long as the shape the step removes is still there.
"""

from dataclasses import dataclass
from typing import Final

from typing_extensions import LiteralString


@dataclass(frozen=True, slots=True)
class ContractStep:
    name: str
    pending_sql: LiteralString
    statements: tuple[LiteralString, ...]


RESTORE_DAILY_TEAM_SPEND_KEY: Final = "restore_daily_team_spend_key"
WIDE_TEAM_SPEND_KEY_COLUMNS: Final = ("user_id", "ai_tool")

_MERGE_SPLIT_TEAM_SPEND_ROWS: Final = """
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_indexes
        WHERE schemaname = current_schema() AND indexname = 'LiteLLM_DailyTeamSpend_dimensions_key'
    ) THEN
        RETURN;
    END IF;

    LOCK TABLE "LiteLLM_DailyTeamSpend" IN ACCESS EXCLUSIVE MODE;

    CREATE TEMP TABLE "_litellm_split_team_spend" ON COMMIT DROP AS
    SELECT
        (array_agg("id" ORDER BY "created_at", "id"))[1] AS "kept_id",
        "team_id", "date", "api_key", "model", "custom_llm_provider", "mcp_namespaced_tool_name", "endpoint",
        MAX("model_group") AS "model_group",
        SUM("prompt_tokens") AS "prompt_tokens",
        SUM("completion_tokens") AS "completion_tokens",
        SUM("cache_read_input_tokens") AS "cache_read_input_tokens",
        SUM("cache_creation_input_tokens") AS "cache_creation_input_tokens",
        SUM("compression_saved_tokens") AS "compression_saved_tokens",
        SUM("compression_savings_spend") AS "compression_savings_spend",
        SUM("prompt_caching_savings_spend") AS "prompt_caching_savings_spend",
        SUM("gateway_injected_caching_savings_spend") AS "gateway_injected_caching_savings_spend",
        SUM("autorouter_savings_spend") AS "autorouter_savings_spend",
        SUM("guardrail_spend") AS "guardrail_spend",
        SUM("customer_margin_spend") AS "customer_margin_spend",
        SUM("spend") AS "spend",
        SUM("api_requests") AS "api_requests",
        SUM("successful_requests") AS "successful_requests",
        SUM("failed_requests") AS "failed_requests",
        SUM("total_response_time_ms") AS "total_response_time_ms",
        SUM("timed_requests") AS "timed_requests",
        SUM("ptu_flat_cost") AS "ptu_flat_cost",
        MIN("created_at") AS "created_at",
        MAX("updated_at") AS "updated_at"
    FROM "LiteLLM_DailyTeamSpend"
    JOIN (
        SELECT DISTINCT
            "team_id", "date", "api_key", "model", "custom_llm_provider", "mcp_namespaced_tool_name", "endpoint"
        FROM "LiteLLM_DailyTeamSpend"
        WHERE "user_id" <> '' OR "ai_tool" <> ''
    ) AS "split_candidates"
    USING ("team_id", "date", "api_key", "model", "custom_llm_provider", "mcp_namespaced_tool_name", "endpoint")
    GROUP BY "team_id", "date", "api_key", "model", "custom_llm_provider", "mcp_namespaced_tool_name", "endpoint"
    HAVING COUNT(*) > 1;

    DELETE FROM "LiteLLM_DailyTeamSpend" AS d
    USING "_litellm_split_team_spend" AS s
    WHERE d."team_id" = s."team_id" AND d."date" = s."date" AND d."api_key" = s."api_key" AND d."model" = s."model"
        AND d."custom_llm_provider" = s."custom_llm_provider"
        AND d."mcp_namespaced_tool_name" = s."mcp_namespaced_tool_name" AND d."endpoint" = s."endpoint"
        AND d."id" <> s."kept_id";

    UPDATE "LiteLLM_DailyTeamSpend" AS d
    SET "model_group" = s."model_group",
        "prompt_tokens" = s."prompt_tokens",
        "completion_tokens" = s."completion_tokens",
        "cache_read_input_tokens" = s."cache_read_input_tokens",
        "cache_creation_input_tokens" = s."cache_creation_input_tokens",
        "compression_saved_tokens" = s."compression_saved_tokens",
        "compression_savings_spend" = s."compression_savings_spend",
        "prompt_caching_savings_spend" = s."prompt_caching_savings_spend",
        "gateway_injected_caching_savings_spend" = s."gateway_injected_caching_savings_spend",
        "autorouter_savings_spend" = s."autorouter_savings_spend",
        "guardrail_spend" = s."guardrail_spend",
        "customer_margin_spend" = s."customer_margin_spend",
        "spend" = s."spend",
        "api_requests" = s."api_requests",
        "successful_requests" = s."successful_requests",
        "failed_requests" = s."failed_requests",
        "total_response_time_ms" = s."total_response_time_ms",
        "timed_requests" = s."timed_requests",
        "ptu_flat_cost" = s."ptu_flat_cost",
        "created_at" = s."created_at",
        "updated_at" = s."updated_at"
    FROM "_litellm_split_team_spend" AS s
    WHERE d."id" = s."kept_id";

    DROP INDEX IF EXISTS "LiteLLM_DailyTeamSpend_dimensions_key";
END
$$
"""

CONTRACT_STEPS: Final = (
    ContractStep(
        name=RESTORE_DAILY_TEAM_SPEND_KEY,
        pending_sql="""
        SELECT 1 FROM pg_indexes
        WHERE schemaname = current_schema() AND indexname = 'LiteLLM_DailyTeamSpend_dimensions_key'
        """,
        statements=(
            _MERGE_SPLIT_TEAM_SPEND_ROWS,
            """
            CREATE UNIQUE INDEX IF NOT EXISTS "LiteLLM_DailyTeamSpend_team_id_date_api_key_model_custom_ll_key"
            ON "LiteLLM_DailyTeamSpend"(
                "team_id", "date", "api_key", "model", "custom_llm_provider", "mcp_namespaced_tool_name", "endpoint"
            )
            """,
        ),
    ),
)
