SELECT count(*) AS "count!"
FROM "LiteLLM_CustomerBudgetIncreaseRequest" AS r
WHERE r."customer_member_id" = $1
  AND r."status" = $2
