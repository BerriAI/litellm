SET LOCAL lock_timeout = '10s';

ALTER TABLE "LiteLLM_GuardrailsTable" ADD COLUMN IF NOT EXISTS "activated_mounted_class" TEXT;
