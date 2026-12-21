CREATE INDEX CONCURRENTLY IF NOT EXISTS "LiteLLM_UserTable_teams_idx" ON "LiteLLM_UserTable" USING GIN ("teams");
