SET LOCAL lock_timeout = '10s';

ALTER TABLE "LiteLLM_MCPServerTable" ADD COLUMN IF NOT EXISTS "authorization_servers" TEXT[] DEFAULT ARRAY[]::TEXT[];
