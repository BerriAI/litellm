SET LOCAL lock_timeout = '10s';

CREATE TABLE IF NOT EXISTS "LiteLLM_DailyLensSession" (
    "date" TEXT NOT NULL,
    "session_id" TEXT NOT NULL,
    "root_session_id" TEXT NOT NULL,
    "user_id" TEXT NOT NULL DEFAULT '',
    "team_id" TEXT NOT NULL DEFAULT '',
    "harness" TEXT NOT NULL DEFAULT '',
    "spend" DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    "requests" BIGINT NOT NULL DEFAULT 0,
    "tokens" BIGINT NOT NULL DEFAULT 0,
    "edits" BIGINT NOT NULL DEFAULT 0,
    "lines_added" BIGINT NOT NULL DEFAULT 0,
    "lines_removed" BIGINT NOT NULL DEFAULT 0,
    "commits" BIGINT NOT NULL DEFAULT 0,
    "pushes" BIGINT NOT NULL DEFAULT 0,
    "test_runs" BIGINT NOT NULL DEFAULT 0,
    "test_failures" BIGINT NOT NULL DEFAULT 0,
    "prs_created" BIGINT NOT NULL DEFAULT 0,
    "pushed" JSONB NOT NULL DEFAULT '[]',
    "prs" JSONB NOT NULL DEFAULT '[]',
    "first_seen" TIMESTAMP(3),
    "last_seen" TIMESTAMP(3),
    "updated_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY ("date", "session_id")
);

CREATE INDEX IF NOT EXISTS "LiteLLM_DailyLensSession_root_session_id_idx" ON "LiteLLM_DailyLensSession" ("root_session_id");
CREATE INDEX IF NOT EXISTS "LiteLLM_DailyLensSession_team_id_date_idx" ON "LiteLLM_DailyLensSession" ("team_id", "date");
