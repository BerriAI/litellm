SET LOCAL lock_timeout = '10s';

ALTER TABLE "LiteLLM_BudgetTable" ADD COLUMN IF NOT EXISTS "budget_period_start" TIMESTAMP(3);
ALTER TABLE "LiteLLM_VerificationToken" ADD COLUMN IF NOT EXISTS "budget_period_start" TIMESTAMP(3);
ALTER TABLE "LiteLLM_UserTable" ADD COLUMN IF NOT EXISTS "budget_period_start" TIMESTAMP(3);
ALTER TABLE "LiteLLM_TeamTable" ADD COLUMN IF NOT EXISTS "budget_period_start" TIMESTAMP(3);
