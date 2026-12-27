SELECT COUNT(*) AS "count!"
FROM "LiteLLM_CustomerOrganizationTable" AS r
WHERE ($1 = '' OR alias ILIKE $1 OR customer_org_id ILIKE $1)
