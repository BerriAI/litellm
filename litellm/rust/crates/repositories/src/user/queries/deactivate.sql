UPDATE "LiteLLM_UserTable"
SET metadata = CASE WHEN jsonb_typeof(metadata) = 'object' THEN metadata ELSE '{}'::jsonb END
    || '{"scim_active": false}'::jsonb
WHERE user_id = $1
RETURNING metadata AS "metadata!: RawJson"
