INSERT INTO "LiteLLM_BudgetTable" (budget_id, max_budget, budget_duration, created_by, updated_by, updated_at)
VALUES ($1, $2, $3, $4, $4, CURRENT_TIMESTAMP)
