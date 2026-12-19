SET LOCAL lock_timeout = '10s';

-- CreateTable
CREATE TABLE IF NOT EXISTS "LiteLLM_ArtifactCommentTable" (
    "comment_id" TEXT NOT NULL,
    "artifact_id" TEXT NOT NULL,
    "parent_id" TEXT,
    "user_id" TEXT NOT NULL,
    "body" TEXT NOT NULL,
    "quote" TEXT,
    "quote_start" INTEGER,
    "quote_end" INTEGER,
    "content_hash" TEXT,
    "resolved_at" TIMESTAMP(3),
    "resolved_by" TEXT,
    "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT "LiteLLM_ArtifactCommentTable_pkey" PRIMARY KEY ("comment_id")
);

-- CreateIndex
CREATE INDEX IF NOT EXISTS "LiteLLM_ArtifactCommentTable_artifact_id_created_at_idx" ON "LiteLLM_ArtifactCommentTable"("artifact_id", "created_at");

-- CreateIndex
CREATE INDEX IF NOT EXISTS "LiteLLM_ArtifactCommentTable_user_id_idx" ON "LiteLLM_ArtifactCommentTable"("user_id");

-- CreateIndex
CREATE INDEX IF NOT EXISTS "LiteLLM_ArtifactCommentTable_parent_id_idx" ON "LiteLLM_ArtifactCommentTable"("parent_id");

-- AddForeignKey
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'LiteLLM_ArtifactCommentTable_artifact_id_fkey') THEN
        ALTER TABLE "LiteLLM_ArtifactCommentTable" ADD CONSTRAINT "LiteLLM_ArtifactCommentTable_artifact_id_fkey" FOREIGN KEY ("artifact_id") REFERENCES "LiteLLM_ArtifactTable"("artifact_id") ON DELETE CASCADE ON UPDATE CASCADE;
    END IF;
END $$;

-- AddForeignKey
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'LiteLLM_ArtifactCommentTable_user_id_fkey') THEN
        ALTER TABLE "LiteLLM_ArtifactCommentTable" ADD CONSTRAINT "LiteLLM_ArtifactCommentTable_user_id_fkey" FOREIGN KEY ("user_id") REFERENCES "LiteLLM_UserTable"("user_id") ON DELETE CASCADE ON UPDATE CASCADE;
    END IF;
END $$;

-- AddForeignKey
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'LiteLLM_ArtifactCommentTable_parent_id_fkey') THEN
        ALTER TABLE "LiteLLM_ArtifactCommentTable" ADD CONSTRAINT "LiteLLM_ArtifactCommentTable_parent_id_fkey" FOREIGN KEY ("parent_id") REFERENCES "LiteLLM_ArtifactCommentTable"("comment_id") ON DELETE CASCADE ON UPDATE CASCADE;
    END IF;
END $$;
