SET LOCAL lock_timeout = '10s';

CREATE TABLE IF NOT EXISTS "LiteLLM_PersonalAccessToken" (
    "token_id" TEXT NOT NULL,
    "token_hash" TEXT NOT NULL,
    "name" TEXT NOT NULL,
    "user_id" TEXT NOT NULL,
    "owner_created_at" TIMESTAMP(3),
    "grants" JSONB NOT NULL DEFAULT '[]',
    "expires_at" TIMESTAMP(3),
    "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT "LiteLLM_PersonalAccessToken_pkey" PRIMARY KEY ("token_id")
);

CREATE UNIQUE INDEX IF NOT EXISTS "LiteLLM_PersonalAccessToken_token_hash_key" ON "LiteLLM_PersonalAccessToken"("token_hash");

CREATE INDEX IF NOT EXISTS "LiteLLM_PersonalAccessToken_user_id_idx" ON "LiteLLM_PersonalAccessToken"("user_id");
