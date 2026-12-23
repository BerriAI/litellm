CREATE INDEX CONCURRENTLY IF NOT EXISTS "LiteLLM_DeletedTeamTable_created_at_team_id_idx"
ON "LiteLLM_DeletedTeamTable" ("created_at" DESC, "team_id");
