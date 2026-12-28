SET LOCAL lock_timeout = '10s';

ALTER TABLE "LiteLLM_DailyTagSpend" ADD COLUMN IF NOT EXISTS "user_id" TEXT;
