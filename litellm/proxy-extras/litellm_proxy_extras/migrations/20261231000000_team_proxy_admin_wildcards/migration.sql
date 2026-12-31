SET LOCAL lock_timeout = '10s';

ALTER TABLE "LiteLLM_TeamTable" ADD COLUMN IF NOT EXISTS "proxy_admin_wildcards" TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[];
