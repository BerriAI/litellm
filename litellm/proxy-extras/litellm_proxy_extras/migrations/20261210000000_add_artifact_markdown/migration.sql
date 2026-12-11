SET LOCAL lock_timeout = '10s';

ALTER TABLE "LiteLLM_ArtifactPageTable" ADD COLUMN IF NOT EXISTS "markdown" TEXT;
