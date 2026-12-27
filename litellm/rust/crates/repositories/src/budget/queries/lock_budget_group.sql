SELECT budget_id FROM "LiteLLM_BudgetTable" WHERE budget_id = ANY($1::text[]) ORDER BY budget_id FOR UPDATE
