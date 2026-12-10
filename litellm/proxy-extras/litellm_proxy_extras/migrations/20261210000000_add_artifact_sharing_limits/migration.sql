SET LOCAL lock_timeout = '10s';

-- CreateTable
CREATE TABLE IF NOT EXISTS "LiteLLM_ArtifactSharingLimitTable" (
    "limit_id" TEXT NOT NULL,
    "organization_id" TEXT,
    "team_id" TEXT,
    "user_id" TEXT,
    "artifact_id" TEXT,
    "max_audience" TEXT NOT NULL,
    "updated_by" TEXT,
    "updated_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT "LiteLLM_ArtifactSharingLimitTable_pkey" PRIMARY KEY ("limit_id")
);

-- CreateIndex
CREATE UNIQUE INDEX IF NOT EXISTS "LiteLLM_ArtifactSharingLimitTable_organization_id_key" ON "LiteLLM_ArtifactSharingLimitTable"("organization_id");

-- CreateIndex
CREATE UNIQUE INDEX IF NOT EXISTS "LiteLLM_ArtifactSharingLimitTable_team_id_key" ON "LiteLLM_ArtifactSharingLimitTable"("team_id");

-- CreateIndex
CREATE UNIQUE INDEX IF NOT EXISTS "LiteLLM_ArtifactSharingLimitTable_user_id_key" ON "LiteLLM_ArtifactSharingLimitTable"("user_id");

-- CreateIndex
CREATE UNIQUE INDEX IF NOT EXISTS "LiteLLM_ArtifactSharingLimitTable_artifact_id_key" ON "LiteLLM_ArtifactSharingLimitTable"("artifact_id");

-- AddForeignKey
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'LiteLLM_ArtifactSharingLimitTable_organization_id_fkey') THEN
        ALTER TABLE "LiteLLM_ArtifactSharingLimitTable" ADD CONSTRAINT "LiteLLM_ArtifactSharingLimitTable_organization_id_fkey" FOREIGN KEY ("organization_id") REFERENCES "LiteLLM_OrganizationTable"("organization_id") ON DELETE CASCADE ON UPDATE CASCADE;
    END IF;
END $$;

-- AddForeignKey
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'LiteLLM_ArtifactSharingLimitTable_team_id_fkey') THEN
        ALTER TABLE "LiteLLM_ArtifactSharingLimitTable" ADD CONSTRAINT "LiteLLM_ArtifactSharingLimitTable_team_id_fkey" FOREIGN KEY ("team_id") REFERENCES "LiteLLM_TeamTable"("team_id") ON DELETE CASCADE ON UPDATE CASCADE;
    END IF;
END $$;

-- AddForeignKey
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'LiteLLM_ArtifactSharingLimitTable_user_id_fkey') THEN
        ALTER TABLE "LiteLLM_ArtifactSharingLimitTable" ADD CONSTRAINT "LiteLLM_ArtifactSharingLimitTable_user_id_fkey" FOREIGN KEY ("user_id") REFERENCES "LiteLLM_UserTable"("user_id") ON DELETE CASCADE ON UPDATE CASCADE;
    END IF;
END $$;

-- AddForeignKey
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'LiteLLM_ArtifactSharingLimitTable_artifact_id_fkey') THEN
        ALTER TABLE "LiteLLM_ArtifactSharingLimitTable" ADD CONSTRAINT "LiteLLM_ArtifactSharingLimitTable_artifact_id_fkey" FOREIGN KEY ("artifact_id") REFERENCES "LiteLLM_ArtifactTable"("artifact_id") ON DELETE CASCADE ON UPDATE CASCADE;
    END IF;
END $$;
