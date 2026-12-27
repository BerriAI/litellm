SELECT COUNT(*) AS "locked!" FROM (
    SELECT 1 AS locked FROM "LiteLLM_CustomerOrganizationTable" WHERE budget_id = ANY($1::text[]) ORDER BY customer_org_id COLLATE "C" FOR UPDATE
) AS locked_rows
