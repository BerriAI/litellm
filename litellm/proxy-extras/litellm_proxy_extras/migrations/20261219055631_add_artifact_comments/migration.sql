SET LOCAL lock_timeout = '10s';

CREATE TABLE IF NOT EXISTS "LiteLLM_ArtifactCommentTable" (
    "artifact_id" TEXT NOT NULL REFERENCES "LiteLLM_ArtifactTable"("artifact_id") ON DELETE CASCADE ON UPDATE CASCADE,
    "comment_id" TEXT NOT NULL,
    "user_id" TEXT REFERENCES "LiteLLM_UserTable"("user_id") ON DELETE SET NULL ON UPDATE CASCADE,
    "parent_id" TEXT,
    "body" TEXT NOT NULL,
    "passage" TEXT,
    "resolved" BOOLEAN NOT NULL DEFAULT false,
    "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY ("artifact_id", "comment_id"),
    FOREIGN KEY ("artifact_id", "parent_id") REFERENCES "LiteLLM_ArtifactCommentTable"("artifact_id", "comment_id") ON DELETE CASCADE,
    CHECK ("parent_id" <> "comment_id")
);

CREATE INDEX IF NOT EXISTS "artifact_comment_thread_idx" ON "LiteLLM_ArtifactCommentTable" ("artifact_id", "parent_id", "created_at");
CREATE INDEX IF NOT EXISTS "LiteLLM_ArtifactCommentTable_user_id_idx" ON "LiteLLM_ArtifactCommentTable" ("user_id");
