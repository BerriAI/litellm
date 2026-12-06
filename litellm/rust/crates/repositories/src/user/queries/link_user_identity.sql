INSERT INTO "LiteLLM_UserIdentity" (identity, user_id, created_at, created_by)
SELECT $1, $2, NOW() AT TIME ZONE 'UTC', $3
WHERE EXISTS (SELECT 1 FROM "LiteLLM_UserTable" WHERE user_id = $2)
  AND NOT EXISTS (SELECT 1 FROM "LiteLLM_UserTable" WHERE user_id = $1)
ON CONFLICT (identity) DO NOTHING
RETURNING user_id
