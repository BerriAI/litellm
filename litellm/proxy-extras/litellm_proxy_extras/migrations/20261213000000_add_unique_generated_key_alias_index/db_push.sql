SET lock_timeout = '10s';

CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS "LiteLLM_VerificationToken_generated_key_alias_key"
    ON "LiteLLM_VerificationToken" ("key_alias")
    WHERE "key_alias_generated" = TRUE AND "key_alias" IS NOT NULL;
