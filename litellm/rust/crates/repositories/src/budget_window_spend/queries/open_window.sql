INSERT INTO "LiteLLM_BudgetWindowSpend"
    (entity_type, entity_id, window_duration, window_start, spend, created_at, updated_at)
VALUES ($1, $2, $3, $4, 0, $4, $4)
ON CONFLICT (entity_type, entity_id, window_duration) DO UPDATE
SET window_start = EXCLUDED.window_start, spend = 0, updated_at = EXCLUDED.updated_at
WHERE "LiteLLM_BudgetWindowSpend".window_start <= $5
