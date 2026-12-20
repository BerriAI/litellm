CREATE INDEX CONCURRENTLY IF NOT EXISTS "LiteLLM_MemoryTable_scope_scope_id_updated_at_idx"
    ON "LiteLLM_MemoryTable" ("scope", "scope_id", "updated_at");
