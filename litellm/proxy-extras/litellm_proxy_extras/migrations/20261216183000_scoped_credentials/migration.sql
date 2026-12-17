SET LOCAL lock_timeout = '10s';

CREATE TABLE IF NOT EXISTS "LiteLLM_ScopedCredentials" (
    "id" TEXT PRIMARY KEY,
    "display_name" TEXT NOT NULL,
    "credential_b64" TEXT NOT NULL,
    "version" INTEGER NOT NULL DEFAULT 1,
    "paused" BOOLEAN NOT NULL DEFAULT FALSE,
    "created_by" TEXT NOT NULL,
    "updated_by" TEXT NOT NULL,
    "created_at" TIMESTAMPTZ(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updated_at" TIMESTAMPTZ(3) NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS "LiteLLM_CredentialAssignment" (
    "credential_id" TEXT PRIMARY KEY REFERENCES "LiteLLM_ScopedCredentials"("id") ON DELETE CASCADE ON UPDATE CASCADE,
    "installation" TEXT NOT NULL,
    "user_id" TEXT,
    "team_id" TEXT,
    "organization_id" TEXT,
    "session_id" TEXT,
    "expires_at" TIMESTAMPTZ(3),
    "allowed_use" TEXT NOT NULL CHECK ("allowed_use" IN ('shell', 'tool')),
    "target" TEXT NOT NULL,
    "policy" TEXT NOT NULL,
    "env" TEXT,
    CHECK ("session_id" IS NULL OR "user_id" IS NOT NULL),
    CHECK (num_nonnulls("user_id", "team_id", "organization_id") = 1),
    CHECK (("session_id" IS NULL) = ("expires_at" IS NULL))
);
CREATE INDEX IF NOT EXISTS "LiteLLM_CredentialAssignment_installation_session_id_idx" ON "LiteLLM_CredentialAssignment"("installation", "session_id");
CREATE INDEX IF NOT EXISTS "LiteLLM_CredentialAssignment_expires_at_idx" ON "LiteLLM_CredentialAssignment"("expires_at");

CREATE TABLE IF NOT EXISTS "LiteLLM_CredentialNonce" (
    "nonce" TEXT PRIMARY KEY,
    "expires_at" TIMESTAMPTZ(3) NOT NULL
);
CREATE INDEX IF NOT EXISTS "LiteLLM_CredentialNonce_expires_at_idx" ON "LiteLLM_CredentialNonce"("expires_at");
