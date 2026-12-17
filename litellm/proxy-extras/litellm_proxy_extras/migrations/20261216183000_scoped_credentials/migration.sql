SET LOCAL lock_timeout = '10s';

ALTER TABLE "LiteLLM_CredentialsTable" ADD COLUMN "kind" TEXT NOT NULL DEFAULT 'gateway';

CREATE TABLE "LiteLLM_CredentialAssignment" (
    "credential_id" TEXT PRIMARY KEY REFERENCES "LiteLLM_CredentialsTable"("credential_id") ON DELETE CASCADE ON UPDATE CASCADE,
    "installation" TEXT NOT NULL,
    "user_id" TEXT,
    "team_id" TEXT,
    "organization_id" TEXT,
    "session_id" TEXT,
    "expires_at" TIMESTAMPTZ(3),
    "allowed_use" TEXT NOT NULL CHECK ("allowed_use" IN ('shell', 'tool')),
    "target" TEXT NOT NULL,
    CHECK (num_nonnulls("user_id", "team_id", "organization_id") = 1),
    CHECK (("session_id" IS NULL) = ("expires_at" IS NULL))
);
CREATE INDEX "LiteLLM_CredentialAssignment_installation_session_id_idx" ON "LiteLLM_CredentialAssignment"("installation", "session_id");
CREATE INDEX "LiteLLM_CredentialAssignment_expires_at_idx" ON "LiteLLM_CredentialAssignment"("expires_at");

CREATE TABLE "LiteLLM_CredentialNonce" (
    "nonce" TEXT PRIMARY KEY,
    "expires_at" TIMESTAMPTZ(3) NOT NULL
);
CREATE INDEX "LiteLLM_CredentialNonce_expires_at_idx" ON "LiteLLM_CredentialNonce"("expires_at");
