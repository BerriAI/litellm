UPDATE "LiteLLM_UserTable" AS r
SET ("max_budget", "budget_duration", "budget_reset_at", "budget_limits", "updated_at") = (
    SELECT CASE WHEN $2::jsonb ? 'max_budget' THEN v."max_budget" ELSE r."max_budget" END,
        CASE WHEN $2::jsonb ? 'budget_duration' THEN v."budget_duration" ELSE r."budget_duration" END,
        CASE WHEN $2::jsonb ? 'budget_reset_at' THEN v."budget_reset_at" ELSE r."budget_reset_at" END,
        CASE WHEN $2::jsonb ? 'budget_limits' THEN ($2::jsonb ->> 'budget_limits')::jsonb ELSE r."budget_limits" END,
        (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
    FROM jsonb_populate_record(NULL::"LiteLLM_UserTable", $2::jsonb) AS v
)
WHERE r."user_id" = ANY($1::text[])
