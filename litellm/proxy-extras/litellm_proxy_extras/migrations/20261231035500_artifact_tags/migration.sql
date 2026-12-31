ALTER TABLE "LiteLLM_ArtifactTable" ADD COLUMN "tags" TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[];

CREATE INDEX "LiteLLM_ArtifactTable_tags_idx" ON "LiteLLM_ArtifactTable" USING GIN ("tags");
