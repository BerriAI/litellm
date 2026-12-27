UPDATE "LiteLLM_BudgetTable" AS b
SET budget_reset_at = due.reset_at,
    budget_reset_count = b.budget_reset_count + 1,
    updated_at = date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC'
FROM jsonb_to_recordset($1::jsonb) AS due(budget_id text, reset_at timestamp)
WHERE b.budget_id = due.budget_id
