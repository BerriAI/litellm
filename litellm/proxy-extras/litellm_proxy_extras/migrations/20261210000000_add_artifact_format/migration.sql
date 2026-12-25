SET LOCAL lock_timeout = '10s';

ALTER TABLE "LiteLLM_ArtifactTable" ADD COLUMN IF NOT EXISTS "format" TEXT NOT NULL DEFAULT 'html';
