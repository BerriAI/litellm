SELECT count(*) AS "count!"
FROM "LiteLLM_CustomerMemberTable" AS r
WHERE r."budget_id" = ANY($1::text[])
