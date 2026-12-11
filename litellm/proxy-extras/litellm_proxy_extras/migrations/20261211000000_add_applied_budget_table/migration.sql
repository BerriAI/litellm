SET LOCAL lock_timeout = '10s';

-- CreateTable
CREATE TABLE IF NOT EXISTS "LiteLLM_AppliedBudget" (
    "id" TEXT NOT NULL,
    "entity_type" TEXT NOT NULL,
    "entity_id" TEXT NOT NULL,
    "budget_id" TEXT NOT NULL,
    "spend" DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    "window_start" TIMESTAMP(3),
    "budget_reset_at" TIMESTAMP(3),
    "temp_budget_increase" DOUBLE PRECISION,
    "temp_budget_expiry" TIMESTAMP(3),
    "rollover_credit" DOUBLE PRECISION,
    "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updated_at" TIMESTAMP(3) NOT NULL,

    CONSTRAINT "LiteLLM_AppliedBudget_pkey" PRIMARY KEY ("id")
);

-- CreateIndex
CREATE UNIQUE INDEX IF NOT EXISTS "LiteLLM_AppliedBudget_entity_type_entity_id_budget_id_key" ON "LiteLLM_AppliedBudget"("entity_type", "entity_id", "budget_id");

-- CreateIndex
CREATE INDEX IF NOT EXISTS "LiteLLM_AppliedBudget_budget_id_idx" ON "LiteLLM_AppliedBudget"("budget_id");

-- CreateIndex
CREATE INDEX IF NOT EXISTS "LiteLLM_AppliedBudget_budget_reset_at_idx" ON "LiteLLM_AppliedBudget"("budget_reset_at");
