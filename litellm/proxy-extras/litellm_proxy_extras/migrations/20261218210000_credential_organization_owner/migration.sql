SET LOCAL lock_timeout = '10s';

ALTER TABLE "LiteLLM_CredentialsTable" ADD COLUMN IF NOT EXISTS "organization_id" TEXT;

CREATE INDEX IF NOT EXISTS "LiteLLM_CredentialsTable_organization_id_idx"
    ON "LiteLLM_CredentialsTable"("organization_id");

DO $$ BEGIN
    ALTER TABLE "LiteLLM_CredentialsTable" ADD CONSTRAINT "LiteLLM_CredentialsTable_organization_id_fkey"
        FOREIGN KEY ("organization_id") REFERENCES "LiteLLM_OrganizationTable"("organization_id")
        ON DELETE CASCADE ON UPDATE CASCADE NOT VALID;
EXCEPTION WHEN duplicate_object THEN NULL;
END $$;

DO $$ BEGIN
    ALTER TABLE "LiteLLM_CredentialsTable" DROP CONSTRAINT IF EXISTS "LiteLLM_CredentialsTable_scope_check";
    ALTER TABLE "LiteLLM_CredentialsTable" ADD CONSTRAINT "LiteLLM_CredentialsTable_scope_check"
    CHECK (
        (num_nonnulls(user_id, team_id, organization_id) = 0 AND credential_b64 IS NULL
            AND expires_at IS NULL AND sandbox_grants = '{}'::jsonb)
        OR (num_nonnulls(user_id, team_id, organization_id) = 1 AND credential_b64 IS NOT NULL
            AND credential_values = '{}'::jsonb AND jsonb_typeof(sandbox_grants) = 'object'
            AND (credential_info ->> 'kind' = 'exchange') IS TRUE
            AND (credential_info ->> 'session_id' IS NOT NULL) = (expires_at IS NOT NULL)
            AND (user_id IS NOT NULL OR expires_at IS NULL))
    ) NOT VALID;
END $$;
