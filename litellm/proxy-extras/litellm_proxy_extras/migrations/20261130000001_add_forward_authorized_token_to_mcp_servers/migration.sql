SET LOCAL lock_timeout = '10s';

-- AlterTable
ALTER TABLE "LiteLLM_MCPServerTable" ADD COLUMN IF NOT EXISTS "forward_authorized_token" BOOLEAN NOT NULL DEFAULT false;
