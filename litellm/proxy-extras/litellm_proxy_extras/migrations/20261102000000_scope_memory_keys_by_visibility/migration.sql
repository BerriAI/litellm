SET LOCAL lock_timeout = '10s';

-- Memory reads are scoped by user_id OR team_id. Keep key uniqueness inside
-- each visible scope, but allow unrelated tenants to reuse the same key.
--
-- Existing rows are globally unique, so these scoped indexes can be created
-- before removing the old global key index without requiring a data rewrite.
CREATE UNIQUE INDEX IF NOT EXISTS "LiteLLM_MemoryTable_key_user_id_key"
    ON "LiteLLM_MemoryTable"("key", "user_id")
    WHERE "user_id" IS NOT NULL;

CREATE UNIQUE INDEX IF NOT EXISTS "LiteLLM_MemoryTable_key_team_id_key"
    ON "LiteLLM_MemoryTable"("key", "team_id")
    WHERE "team_id" IS NOT NULL;

CREATE UNIQUE INDEX IF NOT EXISTS "LiteLLM_MemoryTable_key_global_key"
    ON "LiteLLM_MemoryTable"("key")
    WHERE "user_id" IS NULL AND "team_id" IS NULL;

DROP INDEX IF EXISTS "LiteLLM_MemoryTable_key_key";
