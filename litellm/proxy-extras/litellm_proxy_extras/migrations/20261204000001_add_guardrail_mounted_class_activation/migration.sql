SET LOCAL lock_timeout = '10s';

ALTER TABLE "LiteLLM_GuardrailsTable" ADD COLUMN "activated_mounted_class" TEXT;
