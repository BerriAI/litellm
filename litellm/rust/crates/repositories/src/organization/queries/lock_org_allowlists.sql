SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT 1 AS locked FROM "LiteLLM_OrganizationTable" WHERE $1 = ANY("models") ORDER BY organization_id COLLATE "C" FOR UPDATE
) AS result
