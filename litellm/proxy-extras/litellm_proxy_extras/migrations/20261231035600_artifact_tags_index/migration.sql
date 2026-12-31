SET LOCAL lock_timeout = '10s';

CREATE INDEX IF NOT EXISTS "LiteLLM_ArtifactTable_tags_idx" ON "LiteLLM_ArtifactTable" USING GIN ("tags");
