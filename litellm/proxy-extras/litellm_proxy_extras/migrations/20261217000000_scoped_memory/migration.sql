SET LOCAL lock_timeout = '10s';

ALTER TABLE "LiteLLM_MemoryTable" ADD COLUMN IF NOT EXISTS "scope" TEXT,
                                  ADD COLUMN IF NOT EXISTS "scope_id" TEXT,
                                  ADD COLUMN IF NOT EXISTS "vector_key" TEXT,
                                  ADD COLUMN IF NOT EXISTS "embedding_model" TEXT,
                                  ADD COLUMN IF NOT EXISTS "embedding" DOUBLE PRECISION[] DEFAULT ARRAY[]::DOUBLE PRECISION[];
CREATE INDEX IF NOT EXISTS "LiteLLM_MemoryTable_scope_scope_id_updated_at_idx"
    ON "LiteLLM_MemoryTable" ("scope", "scope_id", "updated_at");
CREATE INDEX IF NOT EXISTS "LiteLLM_MemoryTable_scoped_text_idx"
    ON "LiteLLM_MemoryTable" USING GIN (to_tsvector('english', value)) WHERE scope IS NOT NULL;
