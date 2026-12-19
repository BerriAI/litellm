CREATE INDEX CONCURRENTLY IF NOT EXISTS "LiteLLM_UserTable_user_alias_lower_idx"
ON "LiteLLM_UserTable" (LOWER("user_alias") text_pattern_ops)
WHERE "user_alias" IS NOT NULL;
