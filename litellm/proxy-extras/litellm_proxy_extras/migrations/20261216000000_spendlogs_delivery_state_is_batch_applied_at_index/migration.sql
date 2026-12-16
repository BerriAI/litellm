CREATE INDEX CONCURRENTLY IF NOT EXISTS "LiteLLM_SpendLogDelivery_state_is_batch_applied_at_idx"
ON "LiteLLM_SpendLogDelivery" ("state", "is_batch", "applied_at");
