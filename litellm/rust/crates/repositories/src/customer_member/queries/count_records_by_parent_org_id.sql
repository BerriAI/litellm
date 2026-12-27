SELECT count(*) AS "count!"
FROM "LiteLLM_CustomerMemberTable" AS r
WHERE r."parent_org_id" = $1
