SET LOCAL lock_timeout = '10s';

ALTER TABLE "LiteLLM_UserTable" ADD COLUMN IF NOT EXISTS "lens_collection_rule" BOOLEAN;
ALTER TABLE "LiteLLM_OrganizationTable" ADD COLUMN IF NOT EXISTS "lens_collection_rule" BOOLEAN;
