CREATE INDEX CONCURRENTLY IF NOT EXISTS "LiteLLM_TeamTable_created_at_team_id_idx"
ON "LiteLLM_TeamTable" ("created_at" DESC, "team_id");
