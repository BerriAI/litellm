SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT 1 AS present FROM "LiteLLM_RoleAssignment" WHERE user_id = $1 LIMIT 1
) AS result
