SET LOCAL lock_timeout = '10s';

CREATE TABLE IF NOT EXISTS "LiteLLM_BudgetScope" (
    "scope_id" TEXT NOT NULL,
    "budget_id" TEXT NOT NULL,
    "anchor_type" TEXT NOT NULL,
    "anchor_id" TEXT NOT NULL,
    "match" JSONB NOT NULL,
    "group_by" TEXT[] DEFAULT ARRAY[]::TEXT[],
    "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "created_by" TEXT NOT NULL,
    "updated_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updated_by" TEXT NOT NULL,
    CONSTRAINT "LiteLLM_BudgetScope_pkey" PRIMARY KEY ("scope_id"),
    CONSTRAINT "LiteLLM_BudgetScope_budget_id_fkey" FOREIGN KEY ("budget_id")
        REFERENCES "LiteLLM_BudgetTable"("budget_id") ON DELETE RESTRICT ON UPDATE CASCADE
);

CREATE INDEX IF NOT EXISTS "LiteLLM_BudgetScope_anchor_type_anchor_id_idx" ON "LiteLLM_BudgetScope"("anchor_type", "anchor_id");
CREATE INDEX IF NOT EXISTS "LiteLLM_BudgetScope_budget_id_idx" ON "LiteLLM_BudgetScope"("budget_id");

ALTER TABLE "LiteLLM_SpendLogs" ADD COLUMN IF NOT EXISTS "ai_tool" TEXT;
ALTER TABLE "LiteLLM_DailyTeamSpend"
    ADD COLUMN IF NOT EXISTS "user_id" TEXT NOT NULL DEFAULT '',
    ADD COLUMN IF NOT EXISTS "ai_tool" TEXT NOT NULL DEFAULT '';

CREATE UNIQUE INDEX IF NOT EXISTS "LiteLLM_DailyTeamSpend_dimensions_key"
    ON "LiteLLM_DailyTeamSpend"("team_id", "date", "api_key", "model", "custom_llm_provider", "mcp_namespaced_tool_name", "endpoint", "user_id", "ai_tool");
DROP INDEX IF EXISTS "LiteLLM_DailyTeamSpend_team_id_date_api_key_model_custom_ll_key";
