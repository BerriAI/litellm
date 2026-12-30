CREATE INDEX CONCURRENTLY IF NOT EXISTS "LiteLLM_MemoryTable_scoped_text_idx"
    ON "LiteLLM_MemoryTable" USING GIN (to_tsvector('english', value)) WHERE scope IS NOT NULL;
