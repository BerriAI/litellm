SET LOCAL lock_timeout = '10s';

CREATE TABLE IF NOT EXISTS "LiteLLM_ScopedCredentials" (
    "id" TEXT PRIMARY KEY,
    "name" TEXT NOT NULL,
    "target" TEXT NOT NULL,
    "policy" TEXT NOT NULL,
    "credential_b64" TEXT NOT NULL,
    "user_id" TEXT,
    "team_id" TEXT,
    "session_id" TEXT,
    "expires_at" TIMESTAMPTZ(3),
    "created_at" TIMESTAMPTZ(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK (num_nonnulls("user_id", "team_id") = 1),
    CHECK (("session_id" IS NULL) = ("expires_at" IS NULL))
);
CREATE INDEX IF NOT EXISTS "LiteLLM_ScopedCredentials_user_id_idx" ON "LiteLLM_ScopedCredentials"("user_id");
CREATE INDEX IF NOT EXISTS "LiteLLM_ScopedCredentials_team_id_idx" ON "LiteLLM_ScopedCredentials"("team_id");
CREATE INDEX IF NOT EXISTS "LiteLLM_ScopedCredentials_expires_at_idx" ON "LiteLLM_ScopedCredentials"("expires_at");

CREATE TABLE IF NOT EXISTS "LiteLLM_CredentialGrant" (
    "sandbox_id" TEXT NOT NULL,
    "credential_id" TEXT NOT NULL REFERENCES "LiteLLM_ScopedCredentials"("id") ON DELETE CASCADE ON UPDATE CASCADE,
    "user_id" TEXT NOT NULL,
    "resource" TEXT,
    "expires_at" TIMESTAMPTZ(3) NOT NULL,
    PRIMARY KEY ("sandbox_id", "credential_id")
);
CREATE INDEX IF NOT EXISTS "LiteLLM_CredentialGrant_credential_id_idx" ON "LiteLLM_CredentialGrant"("credential_id");
CREATE INDEX IF NOT EXISTS "LiteLLM_CredentialGrant_expires_at_idx" ON "LiteLLM_CredentialGrant"("expires_at");
