WITH result AS (
UPDATE "LiteLLM_Role"
SET name = $3, description = $4, permissions = $5::text[], updated_by = $6,
    updated_at = CURRENT_TIMESTAMP, version = version + 1
WHERE role_id = $1 AND version = $2::int
RETURNING role_id, name, description, permissions, version
)
SELECT to_jsonb(result) AS "row!: crate::RawJson" FROM result
