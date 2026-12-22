SET LOCAL lock_timeout = '10s';

CREATE TABLE IF NOT EXISTS "LiteLLM_LensPullRequest" (
    "id" TEXT NOT NULL,
    "provider" TEXT NOT NULL,
    "repo" TEXT NOT NULL,
    "pr_number" INTEGER NOT NULL,
    "session_id" TEXT,
    "user_id" TEXT,
    "team_id" TEXT,
    "api_key" TEXT,
    "author_login" TEXT,
    "author_email" TEXT,
    "head_branch" TEXT,
    "match_source" TEXT NOT NULL DEFAULT 'none',
    "opened_at" TIMESTAMP(3),
    "merged_at" TIMESTAMP(3),
    "state" TEXT,
    "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updated_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT "LiteLLM_LensPullRequest_pkey" PRIMARY KEY ("id")
);

CREATE UNIQUE INDEX IF NOT EXISTS "LiteLLM_LensPullRequest_provider_repo_pr_number_key" ON "LiteLLM_LensPullRequest"("provider", "repo", "pr_number");
