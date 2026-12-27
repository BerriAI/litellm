INSERT INTO "LiteLLM_BudgetTable" AS r ("budget_id", "allowed_models", "created_by", "updated_by", "updated_at")
SELECT CASE WHEN batch.item ? 'budget_id' THEN v."budget_id" ELSE gen_random_uuid()::text END,
        CASE WHEN batch.item ? 'allowed_models' THEN v."allowed_models" ELSE '{}' END,
        v."created_by",
        v."updated_by",
        (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
FROM jsonb_array_elements($1::jsonb) AS batch(item)
CROSS JOIN LATERAL jsonb_populate_record(NULL::"LiteLLM_BudgetTable", batch.item) AS v
