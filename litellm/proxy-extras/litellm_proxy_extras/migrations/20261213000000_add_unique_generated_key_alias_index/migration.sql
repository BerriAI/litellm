SET lock_timeout = '10s';

-- Mark generated aliases separately so legacy/manual aliases are not affected by the unique index.
ALTER TABLE "LiteLLM_VerificationToken"
    ADD COLUMN IF NOT EXISTS "key_alias_generated" BOOLEAN NOT NULL DEFAULT FALSE;

-- Build concurrently to avoid blocking key reads/writes during index creation.
CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS "LiteLLM_VerificationToken_generated_key_alias_key"
    ON "LiteLLM_VerificationToken" ("key_alias")
    WHERE "key_alias_generated" = TRUE AND "key_alias" IS NOT NULL;
