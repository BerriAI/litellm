SET LOCAL lock_timeout = '10s';

ALTER TABLE "LiteLLM_CredentialsTable"
    ADD COLUMN IF NOT EXISTS "user_id" TEXT,
    ADD COLUMN IF NOT EXISTS "team_id" TEXT,
    ADD COLUMN IF NOT EXISTS "expires_at" TIMESTAMPTZ(3);

CREATE INDEX IF NOT EXISTS "LiteLLM_CredentialsTable_user_id_idx" ON "LiteLLM_CredentialsTable"("user_id");
CREATE INDEX IF NOT EXISTS "LiteLLM_CredentialsTable_team_id_idx" ON "LiteLLM_CredentialsTable"("team_id");
CREATE INDEX IF NOT EXISTS "LiteLLM_CredentialsTable_expires_at_idx" ON "LiteLLM_CredentialsTable"("expires_at");
