SET LOCAL lock_timeout = '10s';

-- CreateTable
CREATE TABLE IF NOT EXISTS "LiteLLM_ArtifactTable" (
    "artifact_id" TEXT NOT NULL,
    "title" TEXT NOT NULL,
    "description" TEXT,
    "tags" TEXT[] DEFAULT ARRAY[]::TEXT[],
    "user_id" TEXT NOT NULL,
    "team_id" TEXT,
    "visibility" TEXT NOT NULL DEFAULT 'private',
    "shared_with_user_ids" TEXT[] DEFAULT ARRAY[]::TEXT[],
    "shared_by_admin" BOOLEAN NOT NULL DEFAULT false,
    "storage_url" TEXT NOT NULL,
    "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updated_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT "LiteLLM_ArtifactTable_pkey" PRIMARY KEY ("artifact_id")
);

-- CreateIndex
CREATE INDEX IF NOT EXISTS "LiteLLM_ArtifactTable_user_id_idx" ON "LiteLLM_ArtifactTable"("user_id");

-- CreateIndex
CREATE INDEX IF NOT EXISTS "LiteLLM_ArtifactTable_team_id_idx" ON "LiteLLM_ArtifactTable"("team_id");

-- CreateIndex
CREATE INDEX IF NOT EXISTS "LiteLLM_ArtifactTable_shared_with_user_ids_idx" ON "LiteLLM_ArtifactTable" USING GIN ("shared_with_user_ids");
