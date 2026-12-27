SELECT r.spend, to_jsonb(b) AS "budget?: Json<Budget>"
FROM "LiteLLM_CustomerTeamTable" AS r
LEFT JOIN "LiteLLM_BudgetTable" AS b USING (budget_id)
WHERE r.customer_team_id = $1
