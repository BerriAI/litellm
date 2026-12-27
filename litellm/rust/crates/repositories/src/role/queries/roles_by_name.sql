SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT role_id, name, description, permissions, version FROM "LiteLLM_Role" ORDER BY name
) AS result
