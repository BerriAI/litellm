SELECT r.spend, to_jsonb(b) AS "budget?: Json<Budget>"
FROM "LiteLLM_CustomerOrganizationTable" AS r
LEFT JOIN "LiteLLM_BudgetTable" AS b USING (budget_id)
WHERE r.customer_org_id = $1
