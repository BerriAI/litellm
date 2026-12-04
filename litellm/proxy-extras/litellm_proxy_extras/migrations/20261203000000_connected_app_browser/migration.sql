SET LOCAL lock_timeout = '10s';

ALTER TABLE "LiteLLM_ConnectedAppCode" ADD COLUMN IF NOT EXISTS "grant_deadline" TIMESTAMPTZ;

CREATE TABLE IF NOT EXISTS "LiteLLM_ConnectedAppBrowserFlow" (
    "nonce_hash" BYTEA PRIMARY KEY CHECK (octet_length(nonce_hash) = 32),
    "client_id" TEXT NOT NULL REFERENCES "LiteLLM_ConnectedAppClient"("client_id") ON DELETE CASCADE ON UPDATE CASCADE,
    "parameters" JSONB NOT NULL,
    "expires_at" TIMESTAMPTZ NOT NULL
);

CREATE INDEX IF NOT EXISTS "LiteLLM_ConnectedAppBrowserFlow_client_id_idx" ON "LiteLLM_ConnectedAppBrowserFlow" ("client_id");
CREATE INDEX IF NOT EXISTS "LiteLLM_ConnectedAppBrowserFlow_expires_at_idx" ON "LiteLLM_ConnectedAppBrowserFlow" ("expires_at");
