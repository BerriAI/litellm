SET LOCAL lock_timeout = '10s';

ALTER TABLE "LiteLLM_MCPServerTable" ADD COLUMN IF NOT EXISTS "forward_client_meta" BOOLEAN NOT NULL DEFAULT false;
