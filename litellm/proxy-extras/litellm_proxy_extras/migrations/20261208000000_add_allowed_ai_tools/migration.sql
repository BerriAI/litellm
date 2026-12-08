SET LOCAL lock_timeout = '10s';

ALTER TABLE "LiteLLM_VerificationToken" ADD COLUMN IF NOT EXISTS "allowed_ai_tools" TEXT[] NOT NULL DEFAULT '{}';
ALTER TABLE "LiteLLM_UserTable" ADD COLUMN IF NOT EXISTS "allowed_ai_tools" TEXT[] NOT NULL DEFAULT '{}';
ALTER TABLE "LiteLLM_TeamTable" ADD COLUMN IF NOT EXISTS "allowed_ai_tools" TEXT[] NOT NULL DEFAULT '{}';
ALTER TABLE "LiteLLM_TeamMembership" ADD COLUMN IF NOT EXISTS "allowed_ai_tools" TEXT[] NOT NULL DEFAULT '{}';
