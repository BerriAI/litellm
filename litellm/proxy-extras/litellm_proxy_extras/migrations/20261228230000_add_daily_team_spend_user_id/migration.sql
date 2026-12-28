SET LOCAL lock_timeout = '10s';

ALTER TABLE "LiteLLM_DailyTeamSpend" ADD COLUMN IF NOT EXISTS "user_id" TEXT;

-- v1.114.0-dev.2 created this column as NOT NULL
ALTER TABLE "LiteLLM_DailyTeamSpend" ALTER COLUMN "user_id" DROP NOT NULL;
