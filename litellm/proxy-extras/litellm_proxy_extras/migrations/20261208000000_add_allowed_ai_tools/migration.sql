ALTER TABLE "LiteLLM_VerificationToken" ADD COLUMN "allowed_ai_tools" TEXT[] NOT NULL DEFAULT '{}';
ALTER TABLE "LiteLLM_UserTable" ADD COLUMN "allowed_ai_tools" TEXT[] NOT NULL DEFAULT '{}';
ALTER TABLE "LiteLLM_TeamTable" ADD COLUMN "allowed_ai_tools" TEXT[] NOT NULL DEFAULT '{}';
ALTER TABLE "LiteLLM_TeamMembership" ADD COLUMN "allowed_ai_tools" TEXT[] NOT NULL DEFAULT '{}';
