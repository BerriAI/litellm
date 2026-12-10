SET LOCAL lock_timeout = '10s';

CREATE TABLE IF NOT EXISTS "LiteLLM_BudgetIncreaseRequest" (
    "request_id" TEXT NOT NULL,
    "entity_type" TEXT NOT NULL,
    "entity_id" TEXT NOT NULL,
    "requested_budget_id" TEXT NOT NULL,
    "justification" TEXT NOT NULL,
    "status" TEXT NOT NULL DEFAULT 'pending_review',
    "submitted_by" TEXT NOT NULL,
    "submitted_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "reviewed_by" TEXT,
    "reviewed_at" TIMESTAMP(3),
    "denial_reason" TEXT,
    CONSTRAINT "LiteLLM_BudgetIncreaseRequest_pkey" PRIMARY KEY ("request_id"),
    CONSTRAINT "LiteLLM_BudgetIncreaseRequest_requested_budget_id_fkey"
        FOREIGN KEY ("requested_budget_id") REFERENCES "LiteLLM_BudgetTable"("budget_id")
        ON DELETE RESTRICT ON UPDATE CASCADE
);

CREATE INDEX IF NOT EXISTS "LiteLLM_BudgetIncreaseRequest_entity_type_entity_id_idx" ON "LiteLLM_BudgetIncreaseRequest"("entity_type", "entity_id");
CREATE INDEX IF NOT EXISTS "LiteLLM_BudgetIncreaseRequest_entity_id_idx" ON "LiteLLM_BudgetIncreaseRequest"("entity_id");
CREATE INDEX IF NOT EXISTS "LiteLLM_BudgetIncreaseRequest_requested_budget_id_idx" ON "LiteLLM_BudgetIncreaseRequest"("requested_budget_id");
CREATE INDEX IF NOT EXISTS "LiteLLM_BudgetIncreaseRequest_status_submitted_at_idx" ON "LiteLLM_BudgetIncreaseRequest"("status", "submitted_at");
