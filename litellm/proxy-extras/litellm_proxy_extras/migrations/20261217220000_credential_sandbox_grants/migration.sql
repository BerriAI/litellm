SET LOCAL lock_timeout = '10s';

ALTER TABLE "LiteLLM_CredentialsTable"
    ADD COLUMN IF NOT EXISTS "credential_b64" TEXT,
    ADD COLUMN IF NOT EXISTS "sandbox_grants" JSONB NOT NULL DEFAULT '{}';

CREATE INDEX IF NOT EXISTS "LiteLLM_CredentialsTable_sandbox_grants_idx"
    ON "LiteLLM_CredentialsTable" USING GIN ("sandbox_grants");

DO $$ BEGIN
    ALTER TABLE "LiteLLM_CredentialsTable" ADD CONSTRAINT "LiteLLM_CredentialsTable_user_id_fkey"
        FOREIGN KEY ("user_id") REFERENCES "LiteLLM_UserTable"("user_id") ON DELETE CASCADE ON UPDATE CASCADE NOT VALID;
EXCEPTION WHEN duplicate_object THEN NULL;
END $$;

DO $$ BEGIN
    ALTER TABLE "LiteLLM_CredentialsTable" ADD CONSTRAINT "LiteLLM_CredentialsTable_team_id_fkey"
        FOREIGN KEY ("team_id") REFERENCES "LiteLLM_TeamTable"("team_id") ON DELETE CASCADE ON UPDATE CASCADE NOT VALID;
EXCEPTION WHEN duplicate_object THEN NULL;
END $$;

-- Older proxies read credential_values on every row. Only global credentials may populate it.
DO $$ BEGIN
    ALTER TABLE "LiteLLM_CredentialsTable" ADD CONSTRAINT "LiteLLM_CredentialsTable_scope_check"
    CHECK (
        (user_id IS NULL AND team_id IS NULL AND credential_b64 IS NULL
            AND expires_at IS NULL AND sandbox_grants = '{}'::jsonb)
        OR (num_nonnulls(user_id, team_id) = 1 AND credential_b64 IS NOT NULL
            AND credential_values = '{}'::jsonb AND jsonb_typeof(sandbox_grants) = 'object'
            AND (credential_info ->> 'kind' = 'exchange') IS TRUE
            AND (credential_info ->> 'session_id' IS NOT NULL) = (expires_at IS NOT NULL)
            AND (team_id IS NULL OR expires_at IS NULL))
    ) NOT VALID;
EXCEPTION WHEN duplicate_object THEN NULL;
END $$;
