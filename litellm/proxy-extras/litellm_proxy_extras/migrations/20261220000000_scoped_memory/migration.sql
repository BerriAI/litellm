SET LOCAL lock_timeout = '10s';

ALTER TABLE "LiteLLM_MemoryTable" ADD COLUMN IF NOT EXISTS "scope" TEXT,
                                  ADD COLUMN IF NOT EXISTS "scope_id" TEXT,
                                  ADD COLUMN IF NOT EXISTS "vector_key" TEXT,
                                  ADD COLUMN IF NOT EXISTS "embedding_model" TEXT,
                                  ADD COLUMN IF NOT EXISTS "embedding" DOUBLE PRECISION[] DEFAULT ARRAY[]::DOUBLE PRECISION[];
