SET LOCAL lock_timeout = '10s';

-- CreateTable
CREATE TABLE IF NOT EXISTS "LiteLLM_ArtifactTable" (
    "artifact_id" TEXT NOT NULL,
    "user_id" TEXT NOT NULL,
    "team_id" TEXT,
    "title" TEXT NOT NULL,
    "visibility" TEXT NOT NULL DEFAULT 'private',
    "storage_url" TEXT,
    "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updated_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT "LiteLLM_ArtifactTable_pkey" PRIMARY KEY ("artifact_id")
);

-- CreateTable
CREATE TABLE IF NOT EXISTS "LiteLLM_ArtifactShareTable" (
    "artifact_id" TEXT NOT NULL,
    "user_id" TEXT NOT NULL,

    CONSTRAINT "LiteLLM_ArtifactShareTable_pkey" PRIMARY KEY ("artifact_id","user_id")
);

-- CreateTable
CREATE TABLE IF NOT EXISTS "LiteLLM_ArtifactPageTable" (
    "artifact_id" TEXT NOT NULL,
    "html" TEXT NOT NULL,

    CONSTRAINT "LiteLLM_ArtifactPageTable_pkey" PRIMARY KEY ("artifact_id")
);

-- CreateIndex
CREATE INDEX IF NOT EXISTS "LiteLLM_ArtifactTable_user_id_idx" ON "LiteLLM_ArtifactTable"("user_id");

-- CreateIndex
CREATE INDEX IF NOT EXISTS "LiteLLM_ArtifactTable_team_id_idx" ON "LiteLLM_ArtifactTable"("team_id");

-- CreateIndex
CREATE INDEX IF NOT EXISTS "LiteLLM_ArtifactShareTable_user_id_idx" ON "LiteLLM_ArtifactShareTable"("user_id");

-- AddForeignKey
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'LiteLLM_ArtifactTable_user_id_fkey') THEN
        ALTER TABLE "LiteLLM_ArtifactTable" ADD CONSTRAINT "LiteLLM_ArtifactTable_user_id_fkey" FOREIGN KEY ("user_id") REFERENCES "LiteLLM_UserTable"("user_id") ON DELETE CASCADE ON UPDATE CASCADE;
    END IF;
END $$;

-- AddForeignKey
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'LiteLLM_ArtifactTable_team_id_fkey') THEN
        ALTER TABLE "LiteLLM_ArtifactTable" ADD CONSTRAINT "LiteLLM_ArtifactTable_team_id_fkey" FOREIGN KEY ("team_id") REFERENCES "LiteLLM_TeamTable"("team_id") ON DELETE SET NULL ON UPDATE CASCADE;
    END IF;
END $$;

-- AddForeignKey
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'LiteLLM_ArtifactShareTable_artifact_id_fkey') THEN
        ALTER TABLE "LiteLLM_ArtifactShareTable" ADD CONSTRAINT "LiteLLM_ArtifactShareTable_artifact_id_fkey" FOREIGN KEY ("artifact_id") REFERENCES "LiteLLM_ArtifactTable"("artifact_id") ON DELETE CASCADE ON UPDATE CASCADE;
    END IF;
END $$;

-- AddForeignKey
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'LiteLLM_ArtifactShareTable_user_id_fkey') THEN
        ALTER TABLE "LiteLLM_ArtifactShareTable" ADD CONSTRAINT "LiteLLM_ArtifactShareTable_user_id_fkey" FOREIGN KEY ("user_id") REFERENCES "LiteLLM_UserTable"("user_id") ON DELETE CASCADE ON UPDATE CASCADE;
    END IF;
END $$;

-- AddForeignKey
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'LiteLLM_ArtifactPageTable_artifact_id_fkey') THEN
        ALTER TABLE "LiteLLM_ArtifactPageTable" ADD CONSTRAINT "LiteLLM_ArtifactPageTable_artifact_id_fkey" FOREIGN KEY ("artifact_id") REFERENCES "LiteLLM_ArtifactTable"("artifact_id") ON DELETE CASCADE ON UPDATE CASCADE;
    END IF;
END $$;
