SELECT count(*) AS "count!"
FROM "LiteLLM_CustomerMemberTable" AS r
WHERE r."budget_id" IS NOT DISTINCT FROM $1
