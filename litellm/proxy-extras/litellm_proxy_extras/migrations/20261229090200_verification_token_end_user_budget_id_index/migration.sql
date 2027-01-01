CREATE INDEX CONCURRENTLY IF NOT EXISTS "LiteLLM_VerificationToken_end_user_budget_id_idx"
ON "LiteLLM_VerificationToken" ((metadata->>'end_user_budget_id')) WHERE metadata->>'end_user_budget_id' IS NOT NULL;
