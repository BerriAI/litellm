SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT 1 AS present WHERE to_regclass('"LiteLLM_RoleAssignment"') IS NOT NULL
) AS result
