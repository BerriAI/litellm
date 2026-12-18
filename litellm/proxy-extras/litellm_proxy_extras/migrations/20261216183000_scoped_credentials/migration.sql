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
    "grants" JSONB NOT NULL DEFAULT '{}',
    "created_at" TIMESTAMPTZ(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK (num_nonnulls("user_id", "team_id") = 1),
    CHECK (("session_id" IS NULL) = ("expires_at" IS NULL))
);
CREATE INDEX IF NOT EXISTS "LiteLLM_ScopedCredentials_user_id_idx" ON "LiteLLM_ScopedCredentials"("user_id");
CREATE INDEX IF NOT EXISTS "LiteLLM_ScopedCredentials_team_id_idx" ON "LiteLLM_ScopedCredentials"("team_id");
CREATE INDEX IF NOT EXISTS "LiteLLM_ScopedCredentials_expires_at_idx" ON "LiteLLM_ScopedCredentials"("expires_at");
CREATE INDEX IF NOT EXISTS "LiteLLM_ScopedCredentials_grants_idx" ON "LiteLLM_ScopedCredentials" USING GIN ("grants");
