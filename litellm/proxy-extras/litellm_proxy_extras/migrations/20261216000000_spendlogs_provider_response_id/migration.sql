SET LOCAL lock_timeout = '10s';

ALTER TABLE "LiteLLM_SpendLogs" ADD COLUMN IF NOT EXISTS "provider_response_id" TEXT;
