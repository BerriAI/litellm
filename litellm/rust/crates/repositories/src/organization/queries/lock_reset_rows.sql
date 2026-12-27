SELECT COUNT(*) AS "locked!" FROM (
    SELECT 1 AS locked FROM "LiteLLM_OrganizationTable" WHERE budget_id = ANY($1::text[]) ORDER BY organization_id COLLATE "C" FOR UPDATE
) AS locked_rows
