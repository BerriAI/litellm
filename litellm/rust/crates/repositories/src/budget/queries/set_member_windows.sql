UPDATE "LiteLLM_BudgetTable" AS r
SET ("budget_duration", "budget_reset_at", "updated_at") = (
    SELECT CASE WHEN $2::jsonb ? 'budget_duration' THEN v."budget_duration" ELSE r."budget_duration" END,
        CASE WHEN $2::jsonb ? 'budget_reset_at' THEN v."budget_reset_at" ELSE r."budget_reset_at" END,
        (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
    FROM jsonb_populate_record(NULL::"LiteLLM_BudgetTable", $2::jsonb) AS v
)
WHERE r."budget_id" = ANY($1::text[])
