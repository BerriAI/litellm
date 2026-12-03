SET LOCAL lock_timeout = '10s';

-- AlterTable
ALTER TABLE "LiteLLM_MCPServerTable" ADD COLUMN IF NOT EXISTS "accepted_audiences" TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[];
ALTER TABLE "LiteLLM_MCPServerTable" ADD COLUMN IF NOT EXISTS "accepted_scopes" TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[];
