UPDATE "LiteLLM_BudgetTable"
SET max_budget = $2, budget_duration = $3, updated_by = $4, updated_at = CURRENT_TIMESTAMP
WHERE budget_id = $1
