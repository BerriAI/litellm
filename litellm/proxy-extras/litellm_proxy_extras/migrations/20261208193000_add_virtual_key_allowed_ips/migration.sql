SET LOCAL lock_timeout = '10s';

ALTER TABLE "LiteLLM_VerificationToken" ADD COLUMN IF NOT EXISTS "allowed_ips" TEXT[] DEFAULT ARRAY[]::TEXT[];
ALTER TABLE "LiteLLM_DeletedVerificationToken" ADD COLUMN IF NOT EXISTS "allowed_ips" TEXT[] DEFAULT ARRAY[]::TEXT[];
