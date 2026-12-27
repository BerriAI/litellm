SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT 1 AS locked FROM "LiteLLM_OrganizationMembership" WHERE organization_id = $1 ORDER BY organization_id COLLATE "C", user_id COLLATE "C" FOR UPDATE
) AS result
