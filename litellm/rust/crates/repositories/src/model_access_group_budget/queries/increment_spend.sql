UPDATE "LiteLLM_ModelAccessGroupBudgetTable"
SET spend = spend + $2,
    updated_at = CURRENT_TIMESTAMP AT TIME ZONE 'UTC'
WHERE access_group_name = $1
