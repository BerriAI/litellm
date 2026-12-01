SET LOCAL lock_timeout = '10s';

CREATE TABLE IF NOT EXISTS "LiteLLM_TeamMemberAIToolSpend" (
    "team_id" TEXT NOT NULL,
    "user_id" TEXT NOT NULL,
    "tool_id" TEXT NOT NULL,
    "spend" DOUBLE PRECISION NOT NULL DEFAULT 0,
    "max_budget" DOUBLE PRECISION,
    CONSTRAINT "LiteLLM_TeamMemberAIToolSpend_pkey" PRIMARY KEY ("team_id", "user_id", "tool_id"),
    CONSTRAINT "LiteLLM_TeamMemberAIToolSpend_user_id_team_id_fkey" FOREIGN KEY ("user_id", "team_id")
        REFERENCES "LiteLLM_TeamMembership"("user_id", "team_id") ON DELETE CASCADE ON UPDATE CASCADE
);
