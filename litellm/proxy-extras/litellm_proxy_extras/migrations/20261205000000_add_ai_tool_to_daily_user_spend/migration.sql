SET LOCAL lock_timeout = '10s';

ALTER TABLE "LiteLLM_DailyUserSpend" ADD COLUMN IF NOT EXISTS "ai_tool" TEXT NOT NULL DEFAULT '';

CREATE UNIQUE INDEX IF NOT EXISTS "LiteLLM_DailyUserSpend_dimensions_key"
    ON "LiteLLM_DailyUserSpend"("user_id", "date", "api_key", "model", "custom_llm_provider", "mcp_namespaced_tool_name", "endpoint", "ai_tool");
DROP INDEX IF EXISTS "LiteLLM_DailyUserSpend_user_id_date_api_key_model_custom_ll_key";
