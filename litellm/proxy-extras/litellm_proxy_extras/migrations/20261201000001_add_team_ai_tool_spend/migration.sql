SET LOCAL lock_timeout = '10s';

CREATE TABLE IF NOT EXISTS "LiteLLM_TeamAIToolSpend" (
    "team_id" TEXT NOT NULL,
    "tool_id" TEXT NOT NULL,
    "spend" DOUBLE PRECISION NOT NULL DEFAULT 0,
    "max_budget" DOUBLE PRECISION,
    "default_member_max_budget" DOUBLE PRECISION,
    "budget_duration" TEXT,
    "window_spend" DOUBLE PRECISION NOT NULL DEFAULT 0,
    "window_end" TIMESTAMP(3),
    CONSTRAINT "LiteLLM_TeamAIToolSpend_pkey" PRIMARY KEY ("team_id", "tool_id"),
    CONSTRAINT "LiteLLM_TeamAIToolSpend_team_id_fkey" FOREIGN KEY ("team_id")
        REFERENCES "LiteLLM_TeamTable"("team_id") ON DELETE CASCADE ON UPDATE CASCADE
);

ALTER TABLE "LiteLLM_TeamMemberAIToolSpend"
    ADD COLUMN IF NOT EXISTS "budget_duration" TEXT,
    ADD COLUMN IF NOT EXISTS "window_spend" DOUBLE PRECISION NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS "window_end" TIMESTAMP(3);
