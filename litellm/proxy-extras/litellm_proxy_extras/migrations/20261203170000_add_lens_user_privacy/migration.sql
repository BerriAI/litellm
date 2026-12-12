SET LOCAL lock_timeout = '10s';

ALTER TABLE "LiteLLM_UserTable"
    ADD COLUMN IF NOT EXISTS "lens_self_opted_out" BOOLEAN NOT NULL DEFAULT false,
    ADD COLUMN IF NOT EXISTS "lens_admin_excluded" BOOLEAN NOT NULL DEFAULT false;
