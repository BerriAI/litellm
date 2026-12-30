SET LOCAL lock_timeout = '10s';

-- Not named user_id: v1.114.0-dev.1 and dev.2 left a column with that name behind, and once their wider
-- key is gone it can hold the name of one user on a row that several users share.
ALTER TABLE "LiteLLM_DailyTeamSpend" ADD COLUMN IF NOT EXISTS "sole_user_id" TEXT;
