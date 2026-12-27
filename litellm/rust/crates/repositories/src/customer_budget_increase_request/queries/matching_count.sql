SELECT COUNT(*) AS "count!"
FROM "LiteLLM_CustomerBudgetIncreaseRequest" AS r
WHERE ($1::text IS NULL OR status = $1) AND ($2::text IS NULL OR customer_member_id = $2)
