WITH result AS (
DELETE FROM "LiteLLM_Role"
WHERE role_id = $1 AND NOT EXISTS (SELECT 1 FROM "LiteLLM_RoleAssignment" WHERE role_id = $1)
RETURNING role_id, name, description, permissions, version
)
SELECT to_jsonb(result) AS "row!: crate::RawJson" FROM result
