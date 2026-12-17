SET LOCAL lock_timeout = '10s';

ALTER TABLE "LiteLLM_BudgetTable" ADD COLUMN IF NOT EXISTS "budget_period_start" TIMESTAMP(3);
ALTER TABLE "LiteLLM_VerificationToken" ADD COLUMN IF NOT EXISTS "budget_period_start" TIMESTAMP(3);
ALTER TABLE "LiteLLM_UserTable" ADD COLUMN IF NOT EXISTS "budget_period_start" TIMESTAMP(3);
ALTER TABLE "LiteLLM_TeamTable" ADD COLUMN IF NOT EXISTS "budget_period_start" TIMESTAMP(3);
ALTER TABLE "LiteLLM_OrganizationTable" ADD COLUMN IF NOT EXISTS "budget_period_start" TIMESTAMP(3);
ALTER TABLE "LiteLLM_TeamMembership" ADD COLUMN IF NOT EXISTS "budget_period_start" TIMESTAMP(3);
ALTER TABLE "LiteLLM_EndUserTable" ADD COLUMN IF NOT EXISTS "budget_period_start" TIMESTAMP(3);
ALTER TABLE "LiteLLM_ProjectTable" ADD COLUMN IF NOT EXISTS "budget_period_start" TIMESTAMP(3);
ALTER TABLE "LiteLLM_TagTable" ADD COLUMN IF NOT EXISTS "budget_period_start" TIMESTAMP(3);
ALTER TABLE "LiteLLM_ModelAccessGroupBudgetTable" ADD COLUMN IF NOT EXISTS "budget_period_start" TIMESTAMP(3);
ALTER TABLE "LiteLLM_CustomerOrganizationTable" ADD COLUMN IF NOT EXISTS "budget_period_start" TIMESTAMP(3);
ALTER TABLE "LiteLLM_CustomerTeamTable" ADD COLUMN IF NOT EXISTS "budget_period_start" TIMESTAMP(3);
ALTER TABLE "LiteLLM_CustomerMemberTable" ADD COLUMN IF NOT EXISTS "budget_period_start" TIMESTAMP(3);
