SET LOCAL lock_timeout = '10s';

ALTER TABLE "LiteLLM_AgentsTable"
    ADD COLUMN IF NOT EXISTS "max_budget" DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS "budget_duration" TEXT,
    ADD COLUMN IF NOT EXISTS "budget_reset_at" TIMESTAMP(3),
    ADD COLUMN IF NOT EXISTS "window_spend" DOUBLE PRECISION NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS "window_end" TIMESTAMP(3);

CREATE TABLE IF NOT EXISTS "LiteLLM_TeamAgentSpend" (
    "team_id" TEXT NOT NULL,
    "agent_id" TEXT NOT NULL,
    "spend" DOUBLE PRECISION NOT NULL DEFAULT 0,
    "max_budget" DOUBLE PRECISION,
    "default_member_max_budget" DOUBLE PRECISION,
    "budget_duration" TEXT,
    "window_spend" DOUBLE PRECISION NOT NULL DEFAULT 0,
    "window_end" TIMESTAMP(3),
    CONSTRAINT "LiteLLM_TeamAgentSpend_pkey" PRIMARY KEY ("team_id", "agent_id"),
    CONSTRAINT "LiteLLM_TeamAgentSpend_team_id_fkey" FOREIGN KEY ("team_id")
        REFERENCES "LiteLLM_TeamTable"("team_id") ON DELETE CASCADE ON UPDATE CASCADE
);

CREATE TABLE IF NOT EXISTS "LiteLLM_TeamMemberAgentSpend" (
    "team_id" TEXT NOT NULL,
    "user_id" TEXT NOT NULL,
    "agent_id" TEXT NOT NULL,
    "spend" DOUBLE PRECISION NOT NULL DEFAULT 0,
    "max_budget" DOUBLE PRECISION,
    "budget_duration" TEXT,
    "window_spend" DOUBLE PRECISION NOT NULL DEFAULT 0,
    "window_end" TIMESTAMP(3),
    CONSTRAINT "LiteLLM_TeamMemberAgentSpend_pkey" PRIMARY KEY ("team_id", "user_id", "agent_id"),
    CONSTRAINT "LiteLLM_TeamMemberAgentSpend_user_id_team_id_fkey" FOREIGN KEY ("user_id", "team_id")
        REFERENCES "LiteLLM_TeamMembership"("user_id", "team_id") ON DELETE CASCADE ON UPDATE CASCADE
);

CREATE TABLE IF NOT EXISTS "LiteLLM_UserAgentSpend" (
    "user_id" TEXT NOT NULL,
    "agent_id" TEXT NOT NULL,
    "spend" DOUBLE PRECISION NOT NULL DEFAULT 0,
    "max_budget" DOUBLE PRECISION,
    "budget_duration" TEXT,
    "window_spend" DOUBLE PRECISION NOT NULL DEFAULT 0,
    "window_end" TIMESTAMP(3),
    CONSTRAINT "LiteLLM_UserAgentSpend_pkey" PRIMARY KEY ("user_id", "agent_id"),
    CONSTRAINT "LiteLLM_UserAgentSpend_user_id_fkey" FOREIGN KEY ("user_id")
        REFERENCES "LiteLLM_UserTable"("user_id") ON DELETE CASCADE ON UPDATE CASCADE
);
