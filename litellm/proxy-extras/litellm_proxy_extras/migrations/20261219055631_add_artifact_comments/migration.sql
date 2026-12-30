SET LOCAL lock_timeout = '10s';

CREATE TABLE IF NOT EXISTS "LiteLLM_ArtifactCommentTable" (
    "artifact_id" TEXT NOT NULL REFERENCES "LiteLLM_ArtifactTable"("artifact_id") ON DELETE CASCADE ON UPDATE CASCADE,
    "comment_id" TEXT NOT NULL,
    "user_id" TEXT REFERENCES "LiteLLM_UserTable"("user_id") ON DELETE SET NULL ON UPDATE CASCADE,
    "parent_id" TEXT,
    "body" TEXT,
    "content_hash" TEXT,
    "quote_start" INTEGER,
    "quote_end" INTEGER,
    "quote" TEXT,
    "resolved" BOOLEAN NOT NULL DEFAULT false,
    "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY ("artifact_id", "comment_id"),
    FOREIGN KEY ("artifact_id", "parent_id") REFERENCES "LiteLLM_ArtifactCommentTable"("artifact_id", "comment_id") ON DELETE NO ACTION,
    CHECK ("parent_id" <> "comment_id"),
    CHECK ("body" IS NOT NULL OR ("parent_id" IS NULL AND "user_id" IS NULL)),
    CHECK ("parent_id" IS NULL OR (NOT "resolved" AND "content_hash" IS NULL)),
    CHECK (
        num_nonnulls("content_hash", "quote_start", "quote_end", "quote") = 0 OR (
            num_nonnulls("content_hash", "quote_start", "quote_end", "quote") = 4
            AND "content_hash" ~ '^[a-f0-9]{64}$'
            AND "quote_start" >= 0 AND "quote_end" > "quote_start"
            AND char_length("quote") BETWEEN 1 AND 2000
        )
    )
);

CREATE INDEX IF NOT EXISTS "artifact_comment_thread_idx" ON "LiteLLM_ArtifactCommentTable" ("artifact_id", "parent_id", "created_at");
CREATE INDEX IF NOT EXISTS "LiteLLM_ArtifactCommentTable_user_id_idx" ON "LiteLLM_ArtifactCommentTable" ("user_id");
