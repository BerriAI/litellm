SET LOCAL lock_timeout = '10s';

-- CreateTable
CREATE TABLE IF NOT EXISTS "LiteLLM_PassThroughObjectOwner" (
    "provider" TEXT NOT NULL,
    "provider_account" TEXT NOT NULL,
    "kind" TEXT NOT NULL,
    "object_id" TEXT NOT NULL,
    "user_id" TEXT,
    "team_id" TEXT,
    "key_hash" TEXT,
    "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT "LiteLLM_PassThroughObjectOwner_pkey" PRIMARY KEY ("provider", "provider_account", "kind", "object_id")
);

-- CreateIndex
CREATE INDEX IF NOT EXISTS "LiteLLM_PassThroughObjectOwner_key_hash_idx" ON "LiteLLM_PassThroughObjectOwner"("key_hash");

-- CreateIndex
CREATE INDEX IF NOT EXISTS "LiteLLM_PassThroughObjectOwner_created_at_idx" ON "LiteLLM_PassThroughObjectOwner"("created_at");
