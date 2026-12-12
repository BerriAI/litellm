SET LOCAL lock_timeout = '10s';

CREATE TABLE IF NOT EXISTS "LiteLLM_OrganizationBudgetEmail" (
    "organization_id" TEXT NOT NULL REFERENCES "LiteLLM_OrganizationTable"("organization_id") ON DELETE CASCADE ON UPDATE CASCADE,
    "period" TEXT NOT NULL,
    "percentage" TEXT NOT NULL,
    "budget_reset_at" TIMESTAMP(3),
    "spend" DOUBLE PRECISION NOT NULL,
    "max_budget" DOUBLE PRECISION NOT NULL,
    "pending" TEXT[] NOT NULL,
    "next_attempt_at" TIMESTAMP(3) DEFAULT CURRENT_TIMESTAMP,
    "attempt" INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY ("organization_id", "period", "percentage")
);

CREATE INDEX IF NOT EXISTS "organization_budget_email_due_idx" ON "LiteLLM_OrganizationBudgetEmail" ("next_attempt_at", "budget_reset_at");
