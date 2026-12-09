SET LOCAL lock_timeout = '10s';

CREATE TABLE IF NOT EXISTS "LiteLLM_UserIdentity" (
    "identity" TEXT NOT NULL,
    "user_id" TEXT NOT NULL,
    "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "created_by" TEXT NOT NULL,

    CONSTRAINT "LiteLLM_UserIdentity_pkey" PRIMARY KEY ("identity")
);

CREATE INDEX IF NOT EXISTS "LiteLLM_UserIdentity_user_id_idx" ON "LiteLLM_UserIdentity"("user_id");
