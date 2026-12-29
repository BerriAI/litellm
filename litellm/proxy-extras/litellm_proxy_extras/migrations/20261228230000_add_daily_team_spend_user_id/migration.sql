SET LOCAL lock_timeout = '10s';

-- v1.114.0-dev.2 left this column behind. Where its wider key is already gone, users' rows were
-- merged under the first user's name, so the leftover names are dropped instead of reused.
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_indexes
        WHERE schemaname = current_schema() AND indexname = 'LiteLLM_DailyTeamSpend_dimensions_key'
    ) THEN
        ALTER TABLE "LiteLLM_DailyTeamSpend" DROP COLUMN IF EXISTS "user_id";
    END IF;
END
$$;

ALTER TABLE "LiteLLM_DailyTeamSpend" ADD COLUMN IF NOT EXISTS "user_id" TEXT;
ALTER TABLE "LiteLLM_DailyTeamSpend" ALTER COLUMN "user_id" DROP NOT NULL;
