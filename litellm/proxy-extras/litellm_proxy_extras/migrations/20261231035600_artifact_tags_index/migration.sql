CREATE INDEX CONCURRENTLY IF NOT EXISTS "LiteLLM_ArtifactTable_tags_idx" ON "LiteLLM_ArtifactTable" USING GIN ("tags");
