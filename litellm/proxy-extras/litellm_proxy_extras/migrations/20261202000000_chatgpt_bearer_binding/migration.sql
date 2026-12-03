SET LOCAL lock_timeout = '10s';

CREATE TABLE IF NOT EXISTS "LiteLLM_ChatGPTBearerBinding" (
    "bearer_hash" TEXT PRIMARY KEY,
    "key_hash" TEXT,
    "expires_at" TIMESTAMPTZ(3) NOT NULL,
    CONSTRAINT "LiteLLM_ChatGPTBearerBinding_key_hash_fkey" FOREIGN KEY ("key_hash")
        REFERENCES "LiteLLM_VerificationToken"("token") ON DELETE CASCADE ON UPDATE SET NULL
);

CREATE INDEX IF NOT EXISTS "LiteLLM_ChatGPTBearerBinding_key_hash_idx"
    ON "LiteLLM_ChatGPTBearerBinding"("key_hash");

CREATE INDEX IF NOT EXISTS "LiteLLM_ChatGPTBearerBinding_expires_at_idx"
    ON "LiteLLM_ChatGPTBearerBinding"("expires_at");
