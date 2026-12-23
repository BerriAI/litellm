SET LOCAL lock_timeout = '10s';

ALTER TABLE "LiteLLM_OrganizationTable" ADD COLUMN IF NOT EXISTS "total_spend" DOUBLE PRECISION NOT NULL DEFAULT 0.0;
ALTER TABLE "LiteLLM_TeamTable" ADD COLUMN IF NOT EXISTS "total_spend" DOUBLE PRECISION NOT NULL DEFAULT 0.0;
ALTER TABLE "LiteLLM_ProjectTable" ADD COLUMN IF NOT EXISTS "total_spend" DOUBLE PRECISION NOT NULL DEFAULT 0.0;
ALTER TABLE "LiteLLM_UserTable" ADD COLUMN IF NOT EXISTS "total_spend" DOUBLE PRECISION NOT NULL DEFAULT 0.0;
ALTER TABLE "LiteLLM_EndUserTable" ADD COLUMN IF NOT EXISTS "total_spend" DOUBLE PRECISION NOT NULL DEFAULT 0.0;
ALTER TABLE "LiteLLM_TagTable" ADD COLUMN IF NOT EXISTS "total_spend" DOUBLE PRECISION NOT NULL DEFAULT 0.0;
ALTER TABLE "LiteLLM_ModelAccessGroupBudgetTable" ADD COLUMN IF NOT EXISTS "total_spend" DOUBLE PRECISION NOT NULL DEFAULT 0.0;
ALTER TABLE "LiteLLM_OrganizationMembership" ADD COLUMN IF NOT EXISTS "total_spend" DOUBLE PRECISION NOT NULL DEFAULT 0.0;

ALTER TABLE "LiteLLM_BudgetTable" ADD COLUMN IF NOT EXISTS "budget_fallbacks" JSONB;

CREATE TABLE IF NOT EXISTS "LiteLLM_AppliedBudget" (
    "id" TEXT NOT NULL,
    "entity_type" TEXT NOT NULL,
    "entity_id" TEXT NOT NULL,
    "budget_id" TEXT NOT NULL,
    "spend" DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    "budget_reset_at" TIMESTAMP(3),
    "temp_budget_increase" DOUBLE PRECISION,
    "temp_budget_expiry" TIMESTAMP(3),
    "rollover_credit" DOUBLE PRECISION,
    "soft_budget_cooldown" BOOLEAN NOT NULL DEFAULT false,
    "is_out_of_sync_with_legacy" BOOLEAN NOT NULL DEFAULT false,
    "unrecorded_total_spend" DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updated_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT "LiteLLM_AppliedBudget_pkey" PRIMARY KEY ("id")
);

CREATE UNIQUE INDEX IF NOT EXISTS "LiteLLM_AppliedBudget_entity_type_entity_id_budget_id_key" ON "LiteLLM_AppliedBudget"("entity_type", "entity_id", "budget_id");

CREATE INDEX IF NOT EXISTS "LiteLLM_AppliedBudget_budget_id_idx" ON "LiteLLM_AppliedBudget"("budget_id");

CREATE INDEX IF NOT EXISTS "LiteLLM_AppliedBudget_budget_reset_at_idx" ON "LiteLLM_AppliedBudget"("budget_reset_at");

CREATE INDEX IF NOT EXISTS "LiteLLM_AppliedBudget_out_of_sync_idx" ON "LiteLLM_AppliedBudget"("entity_type", "entity_id") WHERE "is_out_of_sync_with_legacy";

CREATE INDEX IF NOT EXISTS "LiteLLM_AppliedBudget_unrecorded_total_spend_idx" ON "LiteLLM_AppliedBudget"("entity_type", "id") WHERE "unrecorded_total_spend" <> 0;

CREATE TABLE IF NOT EXISTS "LiteLLM_AppliedBudgetMigration" (
    "id" TEXT NOT NULL DEFAULT 'applied_budgets',
    "mode" TEXT NOT NULL DEFAULT 'off',
    "phase" TEXT NOT NULL DEFAULT 'done',
    "cursor" TEXT,
    "run" INTEGER NOT NULL DEFAULT 0,
    "updated_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT "LiteLLM_AppliedBudgetMigration_pkey" PRIMARY KEY ("id")
);

ALTER TABLE "LiteLLM_ProxyWorkerHeartbeat" ADD COLUMN IF NOT EXISTS "applied_budgets_state" TEXT;
