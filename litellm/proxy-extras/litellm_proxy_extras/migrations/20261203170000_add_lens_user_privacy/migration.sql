SET LOCAL lock_timeout = '10s';

CREATE TABLE IF NOT EXISTS "LiteLLM_LensUserPrivacy" (
    "user_id" TEXT NOT NULL,
    "opted_out" BOOLEAN NOT NULL DEFAULT false,
    "excluded" BOOLEAN NOT NULL DEFAULT false,
    CONSTRAINT "LiteLLM_LensUserPrivacy_pkey" PRIMARY KEY ("user_id"),
    CONSTRAINT "LiteLLM_LensUserPrivacy_user_id_fkey" FOREIGN KEY ("user_id")
        REFERENCES "LiteLLM_UserTable" ("user_id") ON DELETE CASCADE ON UPDATE CASCADE
);

CREATE INDEX IF NOT EXISTS "LiteLLM_LensUserPrivacy_excluded_user_id_idx" ON "LiteLLM_LensUserPrivacy"("excluded", "user_id");
