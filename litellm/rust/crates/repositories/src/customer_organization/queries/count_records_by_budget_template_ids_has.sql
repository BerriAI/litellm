SELECT count(*) AS "count!"
FROM "LiteLLM_CustomerOrganizationTable" AS r
WHERE r."budget_template_ids" @> ARRAY[$1]::text[]
