WITH result AS (
INSERT INTO "LiteLLM_Role" (role_id, name, description, permissions, created_by, updated_by)
VALUES ($1, $2, $3, $4::text[], $5, $5)
RETURNING role_id, name, description, permissions, version
)
SELECT to_jsonb(result) AS "row!: crate::RawJson" FROM result
